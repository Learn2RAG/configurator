import logging
from typing import Any, AsyncIterator, Iterable, List, Mapping, Optional, Set

from azure.identity import ClientSecretCredential
from msgraph import GraphServiceClient # type: ignore[attr-defined]
from msgraph.generated.drives.item.drive_item_request_builder import DriveItemRequestBuilder
from msgraph.generated.models.permission import Permission
from msgraph.generated.models.share_point_identity_set import SharePointIdentitySet

from learn2rag.pipeline.authorization_filter import AuthorizationFilter
from learn2rag.utils.user_auth import is_logged_in

logger = logging.getLogger(__name__)


async def _iterate_pages(request_builder: Any, description: str) -> AsyncIterator[Any]:
    """Yield the items of all pages of a Graph collection, following ``odata_next_link``.

    An error on the first page is raised. An error on a later page is logged as an error and
    ends the iteration with the items read so far: the filter only knows grants, so missing
    items can only hide documents, never show them. The error log is the only hint that an answer
    is worse than it could be, because the user cannot tell a partial result from a missing permission.
    """
    response = await request_builder.get()
    while response is not None:
        for item in response.value or []:
            yield item
        next_link = response.odata_next_link
        if not next_link:
            return
        try:
            response = await request_builder.with_url(next_link).get()
        except Exception as e:
            logger.error('Could not read a further page of %s, continuing with the pages read so far, '
                         'so documents may be missing for the user: %s', description, e)
            return


MEMBERS_SITE_GROUP_ID = '5'
"""ID that SharePoint gives the members group when it creates a group-connected team site."""


class _SiteMembers:
    """The M365 group behind the members SharePoint group of the site, read at most once per request.

    Graph cannot list the members of a SharePoint group. On a group-connected team site, the members
    SharePoint group stands for the M365 group that owns the document library. It is recognized by its ID
    and its name, so that a renamed or reassigned group stays denied instead of being guessed.
    """

    def __init__(self, graph_client: Any, site_id: str, document_library_id: str):
        self.graph_client = graph_client
        self.site_id = site_id
        self.document_library_id = document_library_id
        self._loaded = False
        self._group_id: Optional[str] = None
        self._names: Set[str] = set()

    async def _load(self) -> None:
        self._loaded = True
        try:
            drive = await self.graph_client.drives.by_drive_id(self.document_library_id).get()
            owner = drive.owner if drive is not None else None
            group = (owner.additional_data or {}).get('group') if owner is not None else None
            group_id = group.get('id') if isinstance(group, dict) else None
            if not group_id:
                logger.debug('Document library %s is not owned by an M365 group', self.document_library_id)
                return
            site = await self.graph_client.sites.by_site_id(self.site_id).get()
            site_name = site.display_name if site is not None else None
            if not site_name:
                logger.warning('Site %s has no name, its members group is not recognized', self.site_id)
                return
        except Exception as e:
            logger.warning('Could not read the M365 group of site %s, its members group is not recognized: %s',
                           self.site_id, e)
            return
        self._group_id = str(group_id)
        self._names = {f'Mitglieder von {site_name}', f'{site_name} Members'}

    async def group_for(self, site_group: Any) -> Optional[str]:
        """Return the M365 group a SharePoint group stands for, or ``None`` if it cannot be resolved."""
        if site_group.id != MEMBERS_SITE_GROUP_ID:
            return None
        if not self._loaded:
            await self._load()
        if site_group.display_name not in self._names:
            return None
        return self._group_id


class SharepointAuthorizationFilter(AuthorizationFilter):
    """Authorization Filter for files uploaded to sharepoint
    Required permissions(application): Directory.Read.All, Files.Read.All"""

    def __init__(
            self,
            loader_id: str,
            client_id: str,
            client_secret: str,
            tenant_id: str,
            site_id: str,
            document_library_id: str
    ):
        """
        Initialize the SharePoint authorization filter.

        Args:
            loader_id: Unique identifier for this loader
            client_id: Azure AD application client ID
            client_secret: Azure AD application client secret
            tenant_id: Azure AD tenant ID
            site_id: SharePoint site ID
            document_library_id: SharePoint document library ID
        """
        self.loader_id = loader_id
        self.client_id = client_id
        self.client_secret = client_secret
        self.tenant_id = tenant_id
        self.site_id = site_id
        self.document_library_id = document_library_id

        scopes = ['https://graph.microsoft.com/.default']
        credential = ClientSecretCredential(
            tenant_id=tenant_id,
            client_id=client_id,
            client_secret=client_secret)
        self.graph_client = GraphServiceClient(credential, scopes)

    def _get_drive(self) -> DriveItemRequestBuilder:
        """Get the SharePoint drive for the configured site."""
        return self.graph_client.drives.by_drive_id(self.document_library_id)

    async def _get_groups(self, user_id: str) -> List[str]:
        builder = self.graph_client.users.by_user_id(user_id).transitive_member_of
        return [group.id async for group in _iterate_pages(builder, f'the groups of user {user_id}') if group.id]

    async def _get_owned_groups(self, user_id: str) -> List[str]:
        builder = self.graph_client.users.by_user_id(user_id).owned_objects.graph_group
        return [group.id async for group in _iterate_pages(builder, f'the owned groups of user {user_id}') if group.id]

    @staticmethod
    def _is_owner_permission(permission: SharePointIdentitySet) -> bool:

        site_user = permission.site_user
        if site_user is None:
            return False
        group = permission.group
        if group is None:
            return False
        return site_user.login_name == f"c:0o.c|federateddirectoryclaimprovider|{group.id}_o"

    @staticmethod
    def _granted_identities(permission: Permission) -> Iterable[SharePointIdentitySet]:
        """Return the identities a permission grants access to.

        A direct grant (``granted_to_v2``) always counts. Sharing links only count if they are limited to
        specific people (``scope == 'users'``). Links for the whole organization or for anyone mean
        "whoever has the link", so they grant nothing here.
        """
        identities: List[SharePointIdentitySet] = []
        if permission.granted_to_v2 is not None:
            identities.append(permission.granted_to_v2)
        if permission.link is not None and permission.link.scope == 'users':
            identities += permission.granted_to_identities_v2 or []
        return identities

    @staticmethod
    def _identity_grants_access(
            identity: SharePointIdentitySet,
            user_id: str,
            group_ids: List[str],
            owned_group_ids: List[str],
    ) -> bool:
        if identity.user is not None and identity.user.id == user_id:
            return True
        group = identity.group
        if group is not None:
            if SharepointAuthorizationFilter._is_owner_permission(identity):
                return group.id in owned_group_ids
            return group.id in group_ids
        return False

    @staticmethod
    async def _user_has_access(
            user_id: str,
            document_id: str,
            drive: DriveItemRequestBuilder,
            group_ids: List[str],
            owned_group_ids: List[str],
            site_members: Optional[_SiteMembers] = None,
        ) -> bool:
        """
        Check if a user has access to a specific file.

        Args:
            user_id: Object ID of the user in Entra
            document_id: The id of the drive item in sharepoint
            drive: SharePoint drive object
            site_members: resolves the members SharePoint group of the site; without it SharePoint groups never match

        Returns:
            True if the user has access, False otherwise
        """
        try:
            # Navigate to the file
            item = drive.items.by_drive_item_id(document_id)
            if not item:
                return False

            # Check if the user has access through any permission of any page
            async for permission in _iterate_pages(item.permissions, f'the permissions of document {document_id}'):
                for identity in SharepointAuthorizationFilter._granted_identities(permission):
                    if SharepointAuthorizationFilter._identity_grants_access(
                            identity, user_id, group_ids, owned_group_ids):
                        return True
                    if identity.site_group is not None and site_members is not None:
                        # Other SharePoint groups (e.g. visitors) cannot be resolved yet and stay denied
                        m365_group_id = await site_members.group_for(identity.site_group)
                        if m365_group_id is not None and m365_group_id in group_ids:
                            return True
            return False
        except Exception as e:
            logger.warning('Could not read the permissions of document %s, treating it as not authorized: %s',
                           document_id, e)
            return False

    async def filter_documents(self, user_auth: Any, documents: Mapping[str, Any]) -> Set[str]:
        """
        Filter document IDs based on SharePoint permissions.

        Args:
            user_auth: the ``user_auths`` session entry of this data source, a `MicrosoftUserAuth`
            documents: documents by their SharePoint item ID

        Returns:
            Set of authorized document IDs
        """
        user_id: Optional[str] = user_auth.get('oid') if is_logged_in(user_auth) else None
        if not user_id:
            logger.debug('User is not logged in at loader %s, treating %s documents as not authorized',
                         self.loader_id, len(documents))
            return set()

        try:
            drive = self._get_drive()
            member_group_ids = await self._get_groups(user_id)
            owned_group_ids = await self._get_owned_groups(user_id)
            site_members = _SiteMembers(self.graph_client, self.site_id, self.document_library_id)
            authorized_ids = []
            for doc_id in documents:
                is_authorized = await self._user_has_access(
                    user_id, doc_id, drive, member_group_ids, owned_group_ids, site_members)
                if is_authorized:
                    authorized_ids.append(doc_id)

            return set(authorized_ids)
        except Exception as e:
            logger.warning(
                "Could not authorize user %s for loader %s, treating %s documents as not authorized: %s",
                user_id, self.loader_id, len(documents), e)
            return set()
