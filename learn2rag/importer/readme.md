# Learn2RAG Importer

An importer for document sources used within the Learn2RAG pipeline. It reads a `config.json`, delegates loading to the appropriate loader, enriches documents with metadata, and ingests them directly into Qdrant.

**Author:** IFDT, KM  
**Version:** 0.1.1

---

## Installation

Install system dependencies required for file type detection and document parsing:

**Linux**
```bash
apt install libgl1 libmagic1
```

**Windows**  
Install `magic1.dll` manually and add it to your PATH.

**macOS**
```bash
brew install libmagic
```

Install Python dependencies via Poetry:
```bash
poetry install
```

---

## Architecture

```mermaid
graph TD
    A[config.json] --> B[Importer Main]
    B --> C{Loader Type}
    C -->|DirectoryLoader| D[Scan directory]
    C -->|CSVLoader| E[Parse CSV file]
    C -->|HTMLLoader| F[Fetch webpage]
    C -->|SharepointLoader| G[Query SharePoint API]
    C -->|DrupalLoader| H[Query Drupal JSON:API]
    C -->|JiraLoader| M[Query Jira REST API]
    C -->|MediaWikiLoader| N[Query MediaWiki API]
    D --> I[Extract documents]
    E --> I
    F --> I
    G --> I
    H --> I
    M --> I
    N --> I
    I --> J[Enrich metadata]
    J --> L[Qdrant]
    J -.->|--save-documents| K[loaded_documents.json]

    classDef purple fill:#9370db,stroke:#000000,stroke-width:2px
    A:::purple
    B:::purple
    C:::purple
    D:::purple
    E:::purple
    F:::purple
    G:::purple
    H:::purple
    I:::purple
    J:::purple
    K:::purple
    L:::purple
```

---

## Running the importer

```bash
python -m learn2rag.importer [OPTIONS]
```

### CLI options

| Option | Default | Description |
|---|---|---|
| `--config PATH` | bundled `config.json` | Path to the importer config JSON file |
| `--state-file PATH` | `import_state.json` next to `--config` | Path to the import-state JSON file that persists per-loader timestamps across runs |
| `--delta` | off | Run a delta import instead of a full import (see [Delta import](#delta-import)) |
| `--save-documents` | off | Write all loaded documents to `loaded_documents.json` in the working directory (debug / backwards compatibility) |

### Environment variables

The importer reads the pipeline configuration directly from environment variables. These must be set (or the default paths must exist) before running.

| Variable | Default | Description |
|---|---|---|
| `PIPELINE_USER_CONFIG` | `learn2rag/pipeline/user_config.json` | Path to the pipeline `user_config.json` |
| `PIPELINE_OPT_CONFIG` | `learn2rag/pipeline/opt_config.json` | Path to the pipeline `opt_config.json` |

### Examples

**Full import** — loads all documents and ingests them into Qdrant:
```bash
python -m learn2rag.importer --config /data/config.json
```

**Delta import** — only processes new or changed documents:
```bash
python -m learn2rag.importer --config /data/config.json --delta
```

**Full import with debug output:**
```bash
python -m learn2rag.importer --config /data/config.json --save-documents
```

---

## Delta import

With `--delta` the importer uses a loader-specific strategy to minimise the number of documents re-processed:

- **Intelligent loaders** (DrupalLoader, SharepointLoader, JiraLoader, MediaWikiLoader): 2-pass approach — fetch all current document IDs to detect deletions, then load only documents changed since the last successful run via a server-side timestamp filter.
- **Plain loaders** (DirectoryLoader, HTMLLoader, CSVLoader): full load followed by SHA-256 content-hash comparison against the existing Qdrant index to detect additions, changes, and deletions.

For MediaWiki, the delta flow contains a fail-safe guard: if the source is unavailable or returns an inconsistent empty snapshot while indexed documents already exist, the run is skipped and no delete/update operations are applied to the index.

The import timestamp for each loader is only persisted after a **successful** run. A failed run will therefore be retried in full on the next call.

On the **very first run** (empty state file or empty Qdrant collection) a full import is performed automatically regardless of the `--delta` flag.

---

## Configuration

Edit `config/config.json` to define one or more loaders. Each entry requires at minimum a `loader_type` and a `loader_id`. Multiple loaders of different types can be combined freely.

```json
{
    "loaders": [
        {
            "loader_type": "<LOADER_TYPE>",
            "loader_id": "<UNIQUE_ID>",
            ...loader-specific options...
        }
    ]
}
```

> **Note:** `loader_id` is strongly recommended. It is added to the metadata of every document produced by that loader and makes it easy to trace documents back to their source configuration.

For a complete multi-loader example, see `config/config.example.json`.

---

## Output

By default, documents are ingested **directly into Qdrant** without writing any local file. The `loaded_documents.json` file is only written when `--save-documents` is passed (useful for debugging or backwards compatibility).

Each document entry contains a `metadata` object and a `content` string:

```json
[
    {
        "metadata": {
            "source": "<origin URL or file path>",
            "loader_id": "<your loader_id>",
            "content_hash": "<sha256 of content>",
            ...additional fields depending on loader...
        },
        "content": "The extracted plain text content of the document."
    }
]
```

---

## Available Loaders

### DirectoryLoader

Scans a local directory for supported files and extracts their text content.

**Supported file types:** `.docx`, `.pptx`, `.xlsx`, `.pdf`, `.txt`, `.csv`, `.html`, `.md`, `.rtf`, `.odt`, `.epub`,

> Pandoc is required for some file types - if not present user is informed and system will try to install interactivly

**Configuration:**

```json
{
    "loader_type": "DirectoryLoader",
    "loader_id": "my_docs",
    "path": "C:\\Users\\foo\\documents",
    "recursive": "True",
    "silent_errors": "True"
}
```

| Parameter | Required | Description |
|---|---|---|
| `path` | yes | Absolute path to the directory to scan |
| `recursive` | yes | `"True"` to include subdirectories, `"False"` for top-level only |
| `silent_errors` | no | `"True"` (default) skips unreadable files silently; `"False"` raises errors and will interupt loader|

**Example output entry:**

```json
{
    "metadata": {
        "source": "C:\\Users\\foo\\documents\\report.docx",
        "loader_id": "my_docs",
        "content_hash": "e18e509d138cf86c22df0b0dfafc5ca5b8f1e266f5e3470de68190f3ebe495b0",
        "source_path": "C:\\Users\\foo\\documents",
        "file_extension": "docx",
        "process_date": "2026-03-17",
        "process_time": "14:42:02",
        "loader_type": "DirectoryLoader"
    },
    "content": "Executive Summary ..."
}
```

---

### CSVLoader

Loads a CSV file where each row becomes a separate document.

**Configuration:**

```json
{
    "loader_type": "CSVLoader",
    "loader_id": "product_catalog",
    "path": "C:\\data\\products.csv"
}
```

| Parameter | Required | Description |
|---|---|---|
| `path` | yes | Absolute path to the CSV file |

**Example output entry:**

```json
{
    "metadata": {
        "source": "C:\\data\\products.csv",
        "loader_id": "product_catalog",
        "loader_type": "CSVLoader",
        "process_date": "2026-03-17",
        "process_time": "09:00:00"
    },
    "content": "row: 1 | name: Widget A | price: 9.99 | ..."
}
```

---

### HTMLLoader

Fetches a web page and extracts its text content. Optionally follows links recursively.

**Configuration:**

```json
{
    "loader_type": "HTMLLoader",
    "loader_id": "company_website",
    "url": "https://www.example.com",
    "depth": 1
}
```

| Parameter | Required | Description |
|---|---|---|
| `url` | yes | The URL of the page to load |
| `depth` | no | Link traversal depth (default `0`). `0` = only the given page, `1` = also follow all direct links, `2` = follow links on linked pages, etc. Use `-1` to crawl the entire site (see below). Each URL is only loaded once. |

#### depth = -1 — Entire site crawl

Setting `depth` to `-1` enables a full site crawl. The loader follows **all links** it finds, with two restrictions:

1. **Same domain** — only URLs whose host matches the root URL are followed (external links are skipped).
2. **Same path prefix** — only URLs whose path starts with the path of the root URL are followed. This means you can restrict crawling to a subtree, e.g. starting at `https://example.com/docs/` will not follow links to `https://example.com/blog/`.

Duplicate URLs are automatically skipped via a `visited` set, so there are no infinite loops.

```json
{
    "loader_type": "HTMLLoader",
    "loader_id": "full_docs",
    "url": "https://www.example.com/docs/",
    "depth": -1
}
```

**Example output entry:**

```json
{
    "metadata": {
        "source": "https://www.example.com/about",
        "loader_id": "company_website",
        "content_hash": "a1b2c3...",
        "process_date": "2026-03-17",
        "process_time": "10:15:00"
    },
    "content": "About us – Example Company was founded in ..."
}
```

---

### SharepointLoader

Loads documents from a SharePoint document library using App-Only authentication (client credentials).

**Prerequisites:**
1. Register an app in Microsoft Entra (*App registrations* → *New registration*, single tenant).
   Note down *Application (client) ID* (`client_id`) and *Directory (tenant) ID* (`tenant_id`).
2. *Certificates & secrets* → *New client secret*: copy its *Value* (`client_secret`). The secret
   expires (at most after 24 months); after that import, access control and login fail.
3. *API permissions* → *Microsoft Graph* → *Application permissions* → `Sites.Read.All`; with access
   control (see below) also `Files.Read.All` and `Directory.Read.All`. Grant admin consent; this
   requires a tenant administrator, so ask an admin to do so if you don't have that role.
4. Look up `site_id` and `document_library_id`. The easiest way is the
   [Graph Explorer](https://developer.microsoft.com/graph/graph-explorer), a Microsoft web tool for
   running Graph API requests in the browser. Sign in with a work account that can read the site,
   enter each request below into the address bar (method `GET`) and click *Run query*:
   - `GET https://graph.microsoft.com/v1.0/sites/<tenant>.sharepoint.com:/sites/<site-name>` →
     `id` is the `site_id` (form `<host>,<GUID>,<GUID>`, enter it completely).
   - `GET https://graph.microsoft.com/v1.0/sites/<site_id>/drives` → `id` of the library (usually
     starting with `b!`) is the `document_library_id`.

**Configuration:**

```json
{
    "loader_type": "SharepointLoader",
    "loader_id": "sp_policies",
    "client_id": "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx",
    "client_secret": "your-client-secret",
    "tenant_id": "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx",
    "document_library_id": "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx",
    "site_id": "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx",
    "folder_path": "/General/Policies",
    "recursive": "True",
    "auth_with_token": "False",
    "reset_token": "False"
}
```

| Parameter | Required | Description |
|---|---|---|
| `client_id` | yes | Azure AD application client ID |
| `client_secret` | yes | Azure AD application client secret |
| `tenant_id` | yes | Azure AD tenant ID |
| `document_library_id` | yes | SharePoint document library ID |
| `site_id` | no | SharePoint site ID (required with `user_auth_type: "oauth"` and in the admin UI); without it the root site is used |
| `folder_path` | no | Relative path within the library to restrict loading |
| `folder_id` | no | Folder ID (alternative to `folder_path`) |
| `recursive` | no | `"True"` to include subfolders (default `"False"`) |
| `auth_with_token` | no | Use cached token instead of client credentials (default `"False"`) |
| `reset_token` | no | Force re-authentication and discard cached token (default `"False"`) |
| `user_auth_type` | no | `"oauth"`: users only get content from documents they may open in SharePoint (see below); `"none"` (default): all users get all documents |

**Access control (`user_auth_type: "oauth"`):**

Users log in with their Microsoft account in the chat. The login uses the same app registration
(`client_id`, `client_secret`) and `tenant_id` as the import. `site_id` is required, and `tenant_id`
must be a concrete tenant (GUID or domain such as `example.onmicrosoft.com`, not `common`). For each
chat request the permissions are checked with the app token, so the app additionally needs the
application permissions `Files.Read.All` and `Directory.Read.All`.

Set up in Entra (Microsoft Entra admin center → *App registrations* → the app):

1. *Authentication* → *Add a platform* → *Web*, redirect URI:
   `<public URL of the chat>/auth/oauth/callback`, e.g. `https://l2r.example.com/auth/oauth/callback`.
   - Entra only accepts `http://` for `localhost`, so outside of development the chat needs HTTPS
     (`TLS` in `config.yml` or a proxy).
   - Behind a proxy, set `CHAT.forwarded-allow-ips` in `config.yml`, otherwise the chat builds the
     redirect URI with its internal address. A path prefix (e.g. `https://example.com/learn2rag/`) is
     not supported.
   - Further redirect URIs can be added, e.g. `http://localhost:9001/auth/oauth/callback` for development.
2. *API permissions* → *Add a permission* → *Microsoft Graph* → *Delegated permissions* → `User.Read`.
   Grant admin consent if the tenant requires it.

If the redirect URI does not match, Microsoft shows the error `AADSTS50011` with the redirect URI the
chat sent. Enter exactly this value in Entra. The same value is the `redirect_uri` parameter in the
address of the Microsoft login page.

Limitations: SharePoint groups (`siteGroup`, e.g. the visitors group), "People in your organization"
and "Anyone" links do not grant access in the chat. The exception is the members group of a
group-connected team site: it counts as the M365 group of the site, recognized by its ID and name. The
chat does not check that the M365 group is still a member of it. If an admin removes the M365 group
from the members group, its members lose access in SharePoint but still see the documents in the
chat. A login is valid for about one hour; afterwards the chat shows "Not logged in" and the user
logs in again.

**Example output entry:**

```json
{
    "metadata": {
        "source": "https://example.sharepoint.com/sites/HR/Policies/leave-policy.pdf",
        "loader_id": "sp_policies",
        "content_hash": "d3f1a2...",
        "file_name": "leave-policy.pdf",
        "file_extension": "pdf"
    },
    "content": "Leave Policy 2026 – Section 1: Annual Leave ..."
}
```

---

### DrupalLoader

Loads content nodes from a Drupal 8/9/10/11 site via the built-in JSON:API module. Endpoint URLs are auto-discovered from the JSON:API index, so language-prefixed paths (e.g. `/en/jsonapi/`) are handled automatically.

**Prerequisites:**
- The **JSON:API** core module must be enabled in Drupal (`Extend` → JSON:API).
- The content types to be loaded must be accessible (check permissions under `People` → `Permissions` → JSON:API).

**Configuration:**

```json
{
    "loader_type": "DrupalLoader",
    "loader_id": "drupal_main",
    "base_url": "https://your-drupal-site.example.com",
    "content_types": ["article", "page"],
    "text_fields": ["title", "field_body", "body"],
    "auth_type": "basic",
    "username": "api-user",
    "password": "secret",
    "language": "en",
    "page_size": 50
}
```

| Parameter | Required | Description |
|---|---|---|
| `base_url` | yes | Base URL of the Drupal site (without trailing slash) |
| `content_types` | yes | List of content type machine names to import, e.g. `["article", "page"]` |
| `text_fields` | no | Fields to use as document text content. Defaults to `["title", "field_body", "body"]`. Run the importer once and check the log for `available non-null attribute fields` to find the correct field names for your installation. |
| `auth_type` | no | Authentication: `"none"` (default), `"basic"` (username + password), or `"token"` (Bearer token) |
| `username` | no | Username — required when `auth_type` is `"basic"` |
| `password` | no | Password — required when `auth_type` is `"basic"` |
| `token` | no | Bearer token — required when `auth_type` is `"token"` |
| `language` | no | Language filter, e.g. `"en"` or `"de"`. Sets the `Accept-Language` request header. |
| `page_size` | no | Number of nodes per API request (default `50`) |

> **Tip:** If `content` only shows the title, the body field name differs from the default. Check the log output for the line `available non-null attribute fields for '<type>'` and add the correct field name to `text_fields`.

**Example output entry:**

```json
{
    "metadata": {
        "source": "https://your-drupal-site.example.com/node/42",
        "loader_id": "drupal_main",
        "content_type": "article",
        "node_id": "42",
        "title": "Getting started with Drupal",
        "created": "2026-03-15T10:39:51+00:00",
        "changed": "2026-03-15T10:39:51+00:00",
        "langcode": "en",
        "status": true,
        "content_hash": "c8f474..."
    },
    "content": "Getting started with Drupal\n\nDrupal is a flexible CMS ..."
}
```

---

### JiraLoader

Loads issues from Jira via the Jira REST API and maps one issue to one document.

**Supported authentication modes:**
- `basic` (recommended for Jira Cloud: email + API token)
- `token` (Bearer token)
- `none` (only for publicly accessible Jira instances)

**Configuration:**

```json
{
    "loader_type": "JiraLoader",
    "loader_id": "jira_main",
    "base_url": "https://your-company.atlassian.net",
    "auth_type": "basic",
    "username": "jira-user@example.com",
    "password": "your-jira-api-token",
    "jql": "project = DOCS ORDER BY updated DESC",
    "issue_types": ["Task", "Story", "Bug"],
    "include_comments": true,
    "page_size": 50
}
```

| Parameter | Required | Description |
|---|---|---|
| `base_url` | yes | Jira base URL, e.g. `https://your-company.atlassian.net` |
| `auth_type` | no | `"basic"` (default), `"token"`, or `"none"` |
| `username` | no | Required for `auth_type = "basic"` |
| `password` | no | Required for `auth_type = "basic"` (Jira API token for cloud) |
| `token` | no | Required for `auth_type = "token"` |
| `jql` | no* | JQL filter for issues to import |
| `projects` | no* | Alternative to `jql`, e.g. `["DOCS", "HELP"]` |
| `issue_types` | no | Optional issue type filter list |
| `include_comments` | no | Include issue comments in page content (default `false`) |
| `page_size` | no | Jira page size (default `50`, max `100`) |

\* At least one of `jql` or `projects` is required.

**Example output entry:**

```json
{
    "metadata": {
        "source": "https://your-company.atlassian.net/browse/DOCS-123",
        "loader_id": "jira_main",
        "loader": "JiraLoader",
        "issue_key": "DOCS-123",
        "issue_id": "10001",
        "status": "In Progress",
        "project_key": "DOCS",
        "updated": "2026-05-18T10:00:00.000+0000",
        "content_hash": "bfe2c1..."
    },
    "content": "Issue: DOCS-123\n\nSummary: Improve importer docs ..."
}
```

---

### MediaWikiLoader

Loads MediaWiki pages via the MediaWiki API and maps one page to one document.

**Supported authentication modes:**
- `basic` (works with MediaWiki BotPasswords)
- `token` (Bearer token)
- `none` (public wikis)

**Configuration:**

```json
{
    "loader_type": "MediaWikiLoader",
    "loader_id": "mediawiki_main",
    "base_url": "https://www.mediawiki.org/api.php",
    "auth_type": "basic",
    "namespaces": [0],
    "page_size": 50
}
```

| Parameter | Required | Description |
|---|---|---|
| `base_url` | yes | MediaWiki API URL, e.g. `https://www.mediawiki.org/api.php` |
| `auth_type` | no | `"none"` (default), `"basic"`, or `"token"` |
| `username` | no | Required for `auth_type = "basic"` |
| `password` | no | Required for `auth_type = "basic"` (BotPassword supported) |
| `token` | no | Required for `auth_type = "token"` |
| `namespaces` | no | Namespace IDs to import, default `[0]` |
| `page_size` | no | API page size (default `50`) |

Set a bot passwort in Mediawiki using the page Special:BotPasswords with the appropriate access rights.


---

## Complete Example (all loaders)

You can copy this to `config/config.json` and replace the placeholders:

```json
{
    "loaders": [
        {
            "loader_type": "DirectoryLoader",
            "loader_id": "local_docs",
            "path": "C:\\path\\to\\your\\documents",
            "recursive": "True",
            "silent_errors": "True"
        },
        {
            "loader_type": "CSVLoader",
            "loader_id": "csv_data",
            "path": "C:\\path\\to\\your\\data.csv"
        },
        {
            "loader_type": "HTMLLoader",
            "loader_id": "website",
            "url": "https://your-website.example.com",
            "depth": 1
        },
        {
            "loader_type": "SharepointLoader",
            "loader_id": "sharepoint_docs",
            "client_id": "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx",
            "client_secret": "your-client-secret",
            "tenant_id": "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx",
            "document_library_id": "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx",
            "site_id": "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx",
            "folder_path": "/General",
            "recursive": "True",
            "auth_with_token": "False",
            "reset_token": "False"
        },
        {
            "loader_type": "DrupalLoader",
            "loader_id": "drupal_main",
            "base_url": "https://your-drupal-site.example.com",
            "content_types": ["article", "page"],
            "text_fields": ["title", "field_body", "body"],
            "auth_type": "basic",
            "username": "api-user",
            "password": "secret",
            "language": "en",
            "page_size": 50
        },
        {
            "loader_type": "JiraLoader",
            "loader_id": "jira_main",
            "base_url": "https://your-company.atlassian.net",
            "auth_type": "basic",
            "username": "jira-user@example.com",
            "password": "your-jira-api-token",
            "jql": "project = DOCS ORDER BY updated DESC",
            "issue_types": ["Task", "Story", "Bug"],
            "include_comments": true,
            "page_size": 50
        },
        {
            "loader_type": "MediaWikiLoader",
            "loader_id": "mediawiki_main",
            "base_url": "https://www.mediawiki.org",
            "auth_type": "none",
            "namespaces": [0],
            "page_size": 50
        }
    ]
}
```

All results will be written to the the loaded_documents.json for each File in the path an entry like this will be generated 

```
 {
        "metadata": {
            "source": "https://learn2rag.de",
            "content_hash": "ad31e0478b3390eb4425c5b26d41c8677f79e70b6a9c1021256c04b1db091636",
            "process_date": "2025-07-28",
            "process_time": "14:42:02",
            "loader_type": "HTMLLoader",
            "meta_properties": {
                "description": "Website",
                "og:type": "website",
                "og:locale": "de_DE",
                "og:site_name": "Learn2RAG",
                "og:title": "Learn2RAG",
                "og:url": "https://learn2rag.de//",
                "og:description": "Website",
                "og:image": "https://learn2rag.de//assets/images/Learn2RAG_Header.png",
                "viewport": "width=device-width, initial-scale=1.0"
            }
        },
        "content": "\n\nWorkshops 2025\n\nIm September und Oktober 2025 organisieren wir Workshops zum Thema RAG. Mehr dazu hier\n\nIn der heutigen schnelllebigen Geschäftswelt sind Unternehmen und öffentliche Einrichtungen gefordert, ihre Daten effizient zu nutzen, um w..."
    }
```

where
- medatdata will contain metadata to the pages processed
    - mata_properties will hold all meta_tags set in the webpage itself
- content will hold the actual text content of the page as text


## Changelog
- v0.0.1
  - initial testing release, allows to import files from a directory (DirectoryLoader)
- v0.0.2
  - added import of Webpages (HTMLReader)
- v0.0.3
  - added content hash for HTMLReader and config examples
- v0.0.4
  - updated dependencies
  - better ouput description for files loaded
  - fixed error if only HTMLLoader is used
- v0.0.5
  - removed keyboard monitoring, since not running interactive mode
  - changed to relative path config
  - supress magic warning
  - added permission info for metadata in directory loader
- v0.0.6
  - removed permission information from metadata in directory loader
  - added SharePoint Loader
- v0.0.7 
  - added type checks
- v0.0.8
  - added loader_id for all loaders
  - improved error handling and dependency checking for directory loader
  - added drupal_loader
- v0.0.9
  - unified `source` field as document identifier across all loaders in metadata (directory: file path, HTML: URL, SharePoint: web URL, Drupal: node URL, CSV: file path)
  - delta import now uses `get_documents` from the pipeline
  - hash comparison now uses sorted chunk hashes per source for stable results
  - **Breaking change:** Qdrant payload field renamed from `path` → `source`; existing collections must be deleted and re-imported
- v0.0.10
    - added JiraLoader documentation
    - added complete multi-loader configuration example
  - **Breaking change:** Qdrant payload field renamed from `path` → `source`; existing collections must be deleted and re-imported
- v0.1.0
  - documents are now ingested directly into Qdrant instead of being written to `loaded_documents.json`
  - added `--delta` flag to run a delta import (hash/timestamp comparison, direct Qdrant update)
  - added `--state-file` flag to override the path of the per-loader import-state JSON
  - added `--save-documents` flag to optionally write `loaded_documents.json` for debugging / backwards compatibility
  - pipeline configuration (`user_config`, `opt_config`) is now read from `PIPELINE_USER_CONFIG` / `PIPELINE_OPT_CONFIG` environment variables
  - loop variable `index` renamed to `entry_idx` to avoid shadowing the `index()` import from `learn2rag.pipeline.ingestion`
- v0.1.1
  - added MediaWikiLoader
  - always store last index time (also for full imports)
- v0.1.2
  - added exit code 3 on failed loaders, exit code 2 on config error
  - added `failure_threshold` (default = 5) as a configuration option to all loaders, after which documents are to be purged
  - added: once a loader's `consecutive_failures` reaches `failure_threshold`, all of its documents are purged from Qdrant with an explicit error log message
  - added: import summary now also logs the number of succeeded loaders and failed loaders
