import time
import unittest
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock

from msgraph.generated.models.identity import Identity
from msgraph.generated.models.permission import Permission
from msgraph.generated.models.share_point_identity import SharePointIdentity
from msgraph.generated.models.share_point_identity_set import SharePointIdentitySet
from msgraph.generated.models.sharing_link import SharingLink

from ..authorization_sharepoint import SharepointAuthorizationFilter

USER = 'user-oid'
OTHER_USER = 'other-oid'
MEMBER_GROUP = 'member-group'
OWNER_GROUP = 'owner-group'
SITE_GROUP = 'site-m365-group'
SITE_NAME = 'DEV-AI-LEARN2RAG'


def _page(values: List[Any], next_link: str | None = None) -> MagicMock:
    page = MagicMock()
    page.value = values
    page.odata_next_link = next_link
    return page


def _group(group_id: str) -> MagicMock:
    group = MagicMock()
    group.id = group_id
    return group


def _builder(pages: List[Any]) -> MagicMock:
    """Request builder whose get() returns the first page and with_url(link).get() the following ones.

    A page that is an exception is raised instead of returned.
    """
    builder = MagicMock()

    def result(page: Any) -> Any:
        if isinstance(page, Exception):
            raise page
        return page

    builder.get = AsyncMock(side_effect=lambda *args, **kwargs: result(pages[0]))
    by_link = {f'next-{i}': page for i, page in enumerate(pages[1:], start=1)}

    def with_url(link: str) -> MagicMock:
        next_builder = MagicMock()
        next_builder.get = AsyncMock(side_effect=lambda *args, **kwargs: result(by_link[link]))
        return next_builder

    builder.with_url = MagicMock(side_effect=with_url)
    return builder


def _pages(values_per_page: List[Any]) -> List[Any]:
    """Build pages that link to each other as next-1, next-2, ..."""
    pages = []
    for i, values in enumerate(values_per_page):
        if isinstance(values, Exception):
            pages.append(values)
            continue
        next_link = f'next-{i + 1}' if i + 1 < len(values_per_page) else None
        pages.append(_page(values, next_link))
    return pages


def _user_permission(user_id: str) -> Permission:
    return Permission(granted_to_v2=SharePointIdentitySet(user=Identity(id=user_id)))


def _group_permission(group_id: str) -> Permission:
    return Permission(granted_to_v2=SharePointIdentitySet(group=Identity(id=group_id)))


def _owner_permission(group_id: str) -> Permission:
    return Permission(granted_to_v2=SharePointIdentitySet(
        group=Identity(id=group_id),
        site_user=SharePointIdentity(login_name=f'c:0o.c|federateddirectoryclaimprovider|{group_id}_o'),
    ))


def _site_group_permission(group_id: str, name: str) -> Permission:
    return Permission(granted_to_v2=SharePointIdentitySet(
        site_group=SharePointIdentity(id=group_id, display_name=name, login_name=name)))


def _members_permission() -> Permission:
    return _site_group_permission('5', f'Mitglieder von {SITE_NAME}')


def _link_permission(scope: str, user_id: str) -> Permission:
    return Permission(
        link=SharingLink(scope=scope),
        granted_to_identities_v2=[SharePointIdentitySet(user=Identity(id=user_id))],
    )


def _logged_in(oid: str = USER) -> Dict[str, Any]:
    return {'oid': oid, 'expires_at': time.time() + 3600}


class _FilterTestBase(unittest.IsolatedAsyncioTestCase):
    """Filter with a mocked Graph client; holds no tests itself."""

    def setUp(self) -> None:
        self.filter = SharepointAuthorizationFilter(
            loader_id='sp', client_id='client', client_secret='secret',
            tenant_id='tenant', site_id='site', document_library_id='library',
        )
        self.graph = MagicMock()
        self.filter.graph_client = self.graph
        self.set_groups([[_group(MEMBER_GROUP)]], [[_group(OWNER_GROUP)]])
        self.permissions: Dict[str, MagicMock] = {}
        drive = self.graph.drives.by_drive_id.return_value
        drive.items.by_drive_item_id.side_effect = self._item
        self.set_site(SITE_GROUP, SITE_NAME)

    def set_site(self, owner_group_id: str | None, site_name: str | None) -> None:
        """Let the document library belong to an M365 group (or none) on a site with the given name."""
        drive = MagicMock()
        drive.owner.additional_data = {'group': {'id': owner_group_id}} if owner_group_id else {}
        self.graph.drives.by_drive_id.return_value.get = AsyncMock(return_value=drive)
        site = MagicMock()
        site.display_name = site_name
        self.graph.sites.by_site_id.return_value.get = AsyncMock(return_value=site)

    def _item(self, document_id: str) -> MagicMock:
        item = MagicMock()
        item.permissions = self.permissions[document_id]
        return item

    def set_groups(self, member_pages: List[Any], owned_pages: List[Any]) -> None:
        user = self.graph.users.by_user_id.return_value
        user.transitive_member_of = _builder(_pages(member_pages))
        user.owned_objects.graph_group = _builder(_pages(owned_pages))

    def set_permissions(self, document_id: str, pages: List[Any]) -> None:
        self.permissions[document_id] = _builder(_pages(pages))


class SharepointAuthorizationFilterTestCase(_FilterTestBase):
    async def test_not_logged_in(self) -> None:
        self.set_permissions('a', [[_user_permission(USER)]])
        self.assertEqual(await self.filter.filter_documents(None, {'a': {}}), set())
        self.assertEqual(await self.filter.filter_documents({}, {'a': {}}), set())
        self.graph.users.by_user_id.assert_not_called()

    async def test_without_oid(self) -> None:
        self.set_permissions('a', [[_user_permission(USER)]])
        self.assertEqual(await self.filter.filter_documents({'expires_at': time.time() + 60}, {'a': {}}), set())
        self.graph.users.by_user_id.assert_not_called()

    async def test_expired(self) -> None:
        self.set_permissions('a', [[_user_permission(USER)]])
        user_auth = {'oid': USER, 'expires_at': time.time() - 1}
        self.assertEqual(await self.filter.filter_documents(user_auth, {'a': {}}), set())
        self.graph.users.by_user_id.assert_not_called()

    async def test_logged_in_uses_oid(self) -> None:
        self.set_permissions('a', [[_user_permission(USER)]])
        self.assertEqual(await self.filter.filter_documents(_logged_in(), {'a': {}}), {'a'})
        self.graph.users.by_user_id.assert_called_with(USER)

    async def test_direct_permission(self) -> None:
        self.set_permissions('mine', [[_user_permission(USER)]])
        self.set_permissions('other', [[_user_permission(OTHER_USER)]])
        result = await self.filter.filter_documents(_logged_in(), {'mine': {}, 'other': {}})
        self.assertEqual(result, {'mine'})

    async def test_group_permission(self) -> None:
        self.set_permissions('member', [[_group_permission(MEMBER_GROUP)]])
        self.set_permissions('foreign', [[_group_permission('foreign-group')]])
        result = await self.filter.filter_documents(_logged_in(), {'member': {}, 'foreign': {}})
        self.assertEqual(result, {'member'})

    async def test_owner_group_permission(self) -> None:
        self.set_permissions('owners', [[_owner_permission(OWNER_GROUP)]])
        # Member of the group, but the permission is for the owners of the group only
        self.set_permissions('owners_of_member_group', [[_owner_permission(MEMBER_GROUP)]])
        result = await self.filter.filter_documents(_logged_in(), {'owners': {}, 'owners_of_member_group': {}})
        self.assertEqual(result, {'owners'})

    async def test_no_permission(self) -> None:
        self.set_permissions('a', [[]])
        self.assertEqual(await self.filter.filter_documents(_logged_in(), {'a': {}}), set())

    async def test_link_for_specific_people(self) -> None:
        self.set_permissions('users', [[_link_permission('users', USER)]])
        self.set_permissions('users_other', [[_link_permission('users', OTHER_USER)]])
        result = await self.filter.filter_documents(_logged_in(), {'users': {}, 'users_other': {}})
        self.assertEqual(result, {'users'})

    async def test_organization_and_anonymous_links_do_not_count(self) -> None:
        self.set_permissions('organization', [[_link_permission('organization', USER)]])
        self.set_permissions('anonymous', [[_link_permission('anonymous', USER)]])
        result = await self.filter.filter_documents(_logged_in(), {'organization': {}, 'anonymous': {}})
        self.assertEqual(result, set())

    async def test_direct_grant_on_a_wide_link_still_counts(self) -> None:
        wide_link = _link_permission('organization', OTHER_USER)
        wide_link.granted_to_v2 = SharePointIdentitySet(user=Identity(id=USER))
        self.set_permissions('a', [[wide_link]])
        self.assertEqual(await self.filter.filter_documents(_logged_in(), {'a': {}}), {'a'})

    async def test_graph_error_on_groups(self) -> None:
        self.set_groups([RuntimeError('Graph down')], [[]])
        self.set_permissions('a', [[_user_permission(USER)]])
        with self.assertLogs('learn2rag.pipeline.authorization_sharepoint', 'WARNING') as logs:
            result = await self.filter.filter_documents(_logged_in(), {'a': {}})
        self.assertEqual(result, set())
        self.assertIn('loader sp', logs.output[0])
        self.assertIn('1 documents', logs.output[0])

    async def test_graph_error_on_permissions(self) -> None:
        self.set_permissions('broken', [RuntimeError('Graph down')])
        self.set_permissions('ok', [[_user_permission(USER)]])
        with self.assertLogs('learn2rag.pipeline.authorization_sharepoint', 'WARNING') as logs:
            result = await self.filter.filter_documents(_logged_in(), {'broken': {}, 'ok': {}})
        self.assertEqual(result, {'ok'})
        self.assertIn('broken', logs.output[0])

    async def test_groups_on_second_page(self) -> None:
        self.set_groups([[_group('first')], [_group(MEMBER_GROUP)]], [[], [_group(OWNER_GROUP)]])
        self.set_permissions('member', [[_group_permission(MEMBER_GROUP)]])
        self.set_permissions('owners', [[_owner_permission(OWNER_GROUP)]])
        result = await self.filter.filter_documents(_logged_in(), {'member': {}, 'owners': {}})
        self.assertEqual(result, {'member', 'owners'})

    async def test_permission_on_second_page(self) -> None:
        self.set_permissions('a', [[_user_permission(OTHER_USER)], [_user_permission(USER)]])
        self.assertEqual(await self.filter.filter_documents(_logged_in(), {'a': {}}), {'a'})

    async def test_error_on_second_group_page_keeps_first_page(self) -> None:
        self.set_groups([[_group(MEMBER_GROUP)], RuntimeError('throttled')], [[]])
        self.set_permissions('member', [[_group_permission(MEMBER_GROUP)]])
        with self.assertLogs('learn2rag.pipeline.authorization_sharepoint', 'ERROR') as logs:
            result = await self.filter.filter_documents(_logged_in(), {'member': {}})
        self.assertEqual(result, {'member'})
        self.assertIn('further page', logs.output[0])

    async def test_error_on_second_permission_page_keeps_first_page(self) -> None:
        self.set_permissions('first', [[_user_permission(USER)], RuntimeError('throttled')])
        self.set_permissions('second', [[_user_permission(OTHER_USER)], RuntimeError('throttled')])
        with self.assertLogs('learn2rag.pipeline.authorization_sharepoint', 'ERROR') as logs:
            result = await self.filter.filter_documents(_logged_in(), {'first': {}, 'second': {}})
        # 'first' matches on page 1 and needs no further page, 'second' stays hidden
        self.assertEqual(result, {'first'})
        self.assertIn('further page', logs.output[0])


class SharepointSiteMembersTestCase(_FilterTestBase):
    """The members SharePoint group of a group-connected site counts as its M365 group (design.md D10)."""

    def setUp(self) -> None:
        super().setUp()
        self.set_groups([[_group(SITE_GROUP)]], [[]])

    async def test_member_of_site_group(self) -> None:
        self.set_permissions('a', [[_members_permission()]])
        self.assertEqual(await self.filter.filter_documents(_logged_in(), {'a': {}}), {'a'})

    async def test_english_name(self) -> None:
        self.set_permissions('a', [[_site_group_permission('5', f'{SITE_NAME} Members')]])
        self.assertEqual(await self.filter.filter_documents(_logged_in(), {'a': {}}), {'a'})

    async def test_not_member_of_site_group(self) -> None:
        self.set_groups([[_group(MEMBER_GROUP)]], [[]])
        self.set_permissions('a', [[_members_permission()]])
        self.assertEqual(await self.filter.filter_documents(_logged_in(), {'a': {}}), set())

    async def test_visitors_group_not_resolved_yet(self) -> None:
        # Not the desired behavior: visitors may read the document in SharePoint. Graph cannot list the
        # members of the visitors group, so it stays denied until SharePoint groups are resolved via
        # SharePoint REST (follow-up ticket, see design.md D10). Then this expectation changes.
        self.set_permissions('a', [[_site_group_permission('4', f'Besucher von {SITE_NAME}')]])
        self.assertEqual(await self.filter.filter_documents(_logged_in(), {'a': {}}), set())
        self.graph.drives.by_drive_id.return_value.get.assert_not_called()

    async def test_wrong_name_or_id(self) -> None:
        self.set_permissions('renamed', [[_site_group_permission('5', 'Team Members')]])
        self.set_permissions('other_id', [[_site_group_permission('7', f'Mitglieder von {SITE_NAME}')]])
        result = await self.filter.filter_documents(_logged_in(), {'renamed': {}, 'other_id': {}})
        self.assertEqual(result, set())

    async def test_library_without_m365_group(self) -> None:
        self.set_site(None, SITE_NAME)
        self.set_permissions('a', [[_members_permission()]])
        self.assertEqual(await self.filter.filter_documents(_logged_in(), {'a': {}}), set())

    async def test_error_reading_drive(self) -> None:
        self.graph.drives.by_drive_id.return_value.get = AsyncMock(side_effect=RuntimeError('Graph down'))
        self.set_permissions('a', [[_members_permission()]])
        with self.assertLogs('learn2rag.pipeline.authorization_sharepoint', 'WARNING') as logs:
            result = await self.filter.filter_documents(_logged_in(), {'a': {}})
        self.assertEqual(result, set())
        self.assertIn('members group is not recognized', logs.output[0])

    async def test_error_reading_site(self) -> None:
        self.graph.sites.by_site_id.return_value.get = AsyncMock(side_effect=RuntimeError('Graph down'))
        self.set_permissions('a', [[_members_permission()]])
        with self.assertLogs('learn2rag.pipeline.authorization_sharepoint', 'WARNING') as logs:
            result = await self.filter.filter_documents(_logged_in(), {'a': {}})
        self.assertEqual(result, set())
        self.assertIn('members group is not recognized', logs.output[0])

    async def test_drive_and_site_read_once_per_request(self) -> None:
        self.set_permissions('a', [[_members_permission()]])
        self.set_permissions('b', [[_members_permission()]])
        self.set_permissions('c', [[_site_group_permission('5', 'Team Members')]])
        result = await self.filter.filter_documents(_logged_in(), {'a': {}, 'b': {}, 'c': {}})
        self.assertEqual(result, {'a', 'b'})
        self.graph.drives.by_drive_id.return_value.get.assert_awaited_once()
        self.graph.sites.by_site_id.return_value.get.assert_awaited_once()
