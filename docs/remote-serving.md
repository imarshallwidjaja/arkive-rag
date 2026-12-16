# Serving a snapshot remotely

`arkive-rag-remote` serves one snapshot over HTTPS to AI assistants on other machines. At startup it downloads the snapshot from S3-compatible object storage, checks that the file is exactly the one you pinned by its SHA-256 digest, and opens it. Only then does it start accepting connections. Every request except a health check must carry a secret bearer token.

This page explains how the remote server behaves, how to deploy it on Railway from a template, and what it costs in data and money. [Building and serving a snapshot](how-it-works.md) covers the local `arkive-rag serve` command.

## How the remote server works

1. **Configuration from the environment only.** The server reads its settings from environment variables. It never reads a `.env` file, so a stray file in the working directory cannot change what it serves or leak an OpenAI key into it.
2. **A pinned snapshot.** You name one object in a bucket and give the SHA-256 digest of the snapshot file you uploaded. The server streams the object to a private temporary file, stops as soon as the download passes the size limit, and compares the digest before it keeps the file. A missing object, an interrupted download, a size over the limit, a different digest or a file that is not a valid snapshot stops the server with an error. It never falls back to an older copy.
3. **Optional cache directory.** Without a cache directory, the snapshot lives in a temporary folder that disappears when the server stops, so every start downloads it again. With a cache directory, such as a mounted volume, the server hashes the cached file at every start and reuses it without contacting the bucket when the digest still matches. A cached regular file that fails the check is deleted and downloaded again. If the cached name holds anything other than a regular file, such as a symbolic link or a directory, the server stops with an error and leaves it in place for you to remove.
4. **Authenticated HTTP.** The assistant connects to `https://<your host>/mcp` and sends `Authorization: Bearer <token>`. The path must be exactly `/mcp`: `/mcp/` gets `404 Not Found`, with no redirect. A request with no token, a wrong token, two `Authorization` headers or a token in the URL gets `401 Unauthorized` before the server reads its body. The token is never accepted from the query string.
5. **Health check.** `GET /healthz` answers `ok` without a token. It reveals nothing else, and it answers only once the snapshot is open.
6. **Host and origin checks.** After the token check, the server accepts only requests addressed to the public host you configure. It also refuses browser requests from any other web origin, so a web page on another site cannot call it from a user's browser.
7. **Bounded work.** The server rejects request bodies over a fixed size and refuses new requests while a fixed number are already running. A client that hits either limit receives `413` or `503` and can retry. [The architecture reference](architecture.md#remote-serving) gives the exact values.

The same eleven tools are served as by `arkive-rag serve`. The server keeps no per-client session: each request stands alone, and responses are plain JSON. Because the snapshot never changes while the server runs, the server does not offer change notifications: an assistant that asks to subscribe to updates gets a standard "method not found" answer instead of a connection held open.

## Data sent off the server, and cost

Unlike the local server, which runs on your own machine, the remote server has hosting costs. Railway, or another container host, bills the running service, the bucket's stored bytes and any volume under its own pricing.

- **Object storage.** The server downloads the snapshot at startup, or reads only the cached copy when it still matches. When a storage request fails with a transient error, such as a timeout or a server error, the storage client retries it up to three times, so a request makes at most four attempts. Railway does not charge for bucket egress; check your provider's terms if you use another one.
- **GitHub.** When you attach skills, GitHub receives anonymous requests for the configured public repository refs, trees and files at startup. The requests contain no snapshot content, assistant requests, service token or bucket credentials.
- **OpenAI.** Nothing is sent unless you set `OPENAI_API_KEY` on the service. With a key, the server sends the text of each `search` query and the start of the project notes given to `prepare_draft` to OpenAI to compute embeddings, exactly as the local server does. Each such call is billed to that key, whoever makes it. The server sets no spending limit on these calls. Without a key, `search` returns an error that names the offline tools, and drafting ranks past work by keywords alone.
- **Assistants.** Tool results go to whichever assistant holds the token, and from there to the model that assistant uses.

The token is the only access control. Anyone with it can read the whole snapshot through the tools and, when the service has an OpenAI key, make embedding calls billed to that key. There is one token per service, with no per-user scopes. Treat it as you would a read credential for the documents themselves.

## Memory after startup

Downloading the snapshot, or checking the digest of a cached copy, reads the whole file. Linux keeps the data it read in its page cache, and a container host such as Railway counts that cache toward the service's memory. So on Linux, once the snapshot is open and before the server accepts connections, the server tells the kernel that it no longer needs the cached pages of the snapshot file. This is advice: the kernel usually drops those pages, but it may keep some, and the server does not check how much memory was freed.

The trade-off is a cold start for reads. When the kernel drops the pages, the first requests that touch a part of the snapshot read it from disk again, so they can be slower than later requests, which find those pages cached. Pages that requests read stay cached and count toward memory again. The server gives the advice only once, at startup.

The step changes nothing about which file is served or how it is checked. The server skips it on systems other than Linux and when its Python build does not offer the advice call. It also skips it, with a warning, when the snapshot file also has another name (a hard link) or was replaced after it was opened. If the kernel refuses the advice, the server logs a warning and serves as usual.

## Settings

| Variable | Required | Meaning |
| --- | --- | --- |
| `ARKIVE_MCP_TOKEN` | Yes | The bearer token clients must send: at least 32 printable ASCII characters with no spaces. |
| `ARKIVE_PUBLIC_URL` | Yes | The public HTTPS origin, such as `https://arkive.example.com`: a host and an optional port, with no path, query or credentials. Its host is the only one the server answers. |
| `ARKIVE_S3_ENDPOINT` | Yes | The storage endpoint, such as `https://storage.example.com`: an `https://` host and an optional port, with no path, query or credentials. Keys go in their own variables, never in the URL. |
| `ARKIVE_S3_REGION` | Yes | The storage region, for example `auto`. |
| `ARKIVE_S3_BUCKET` | Yes | The bucket name used by the S3 API. |
| `ARKIVE_S3_ACCESS_KEY_ID` and `ARKIVE_S3_SECRET_ACCESS_KEY` | Yes | The storage credentials. They are the only credentials the server uses: AWS profiles, shared config files and instance roles are ignored. |
| `ARKIVE_S3_KEY` | Yes | The object key of the snapshot, for example `snapshots/coastal-survey-projects.arkive.db`. |
| `ARKIVE_SNAPSHOT_SHA256` | Yes | The SHA-256 digest of the snapshot file, as 64 lowercase hexadecimal characters. |
| `ARKIVE_S3_ADDRESSING_STYLE` | No | `virtual` (default) or `path`, as your storage provider requires. |
| `ARKIVE_SNAPSHOT_DIR` | No | An existing directory, such as a mounted volume, to keep the verified snapshot between restarts. Only one server process may use it at a time. |
| `ARKIVE_SNAPSHOT_MAX_BYTES` | No | The largest snapshot the server accepts. The default is 1 GiB (1073741824 bytes). |
| `ARKIVE_SKILL_URLS` | No | A JSON array of public GitHub skill URLs. Omit or set to `[]` to serve no skills. |
| `PORT` | No | The port to listen on. The default is 8000. Railway sets it for you. |
| `OPENAI_API_KEY` | No | Enables `search` and embedding-ranked drafting, with the data flow described above. |

Pass secrets as environment variables, never as command-line arguments, which other processes on a host can read.

A setting that fails these checks stops the server with an error that names the variable but does not repeat its value, because a malformed URL may contain credentials.

### Attaching skills from GitHub

Set `ARKIVE_SKILL_URLS` on the service, for example:

```json
["https://github.com/<owner>/<repo>/tree/main/.apm%2Fskills%2Fsurvey-notes", "https://raw.githubusercontent.com/<owner>/<repo>/main/skills/field-review/SKILL.md"]
```

Each entry is a public GitHub link to a skill folder or to its `SKILL.md`. These forms are accepted:

- A folder link, `https://github.com/<owner>/<repo>/tree/<ref>/<folder>`. `tree/<ref>` alone attaches a skill at the repository root.
- A `SKILL.md` link through `blob/<ref>/` or `raw/<ref>/` on `github.com`, as GitHub's **Raw** button produces.
- A `SKILL.md` link on `raw.githubusercontent.com`.

Every form attaches the whole folder that holds `SKILL.md`. The service only reads the owner, repository, ref and folder from the link, then fetches from GitHub's API and raw file host itself, so redirects and other hosts play no part. Local directories are available only through the local `serve --skill` option.

The ref is the single path segment after `tree/`, `blob/` or `raw/`, or after an explicit `refs/heads/` or `refs/tags/`. It may contain characters such as `+`, written literally or percent-encoded, but not `/`. For a branch whose name contains `/`, use the commit SHA. A bare 40-digit hexadecimal ref is a commit pin, and the service refuses to start if GitHub resolves it to anything else. Use `refs/heads/<name>` or `refs/tags/<name>` to select a branch or tag explicitly, including one whose name looks like a SHA. Each link resolves its own ref, so a tag link and a bare link of the same name can select different commits.

The service resolves each ref to a commit once at startup and logs the commit SHA it serves. Every read until the next start returns those files. A plain restart resolves the same configured URLs again, so a branch link picks up new commits and a SHA link does not change. To roll back, change the URL's ref to the earlier commit SHA, apply the changed variable and redeploy. On Railway, a changed variable takes effect only once you deploy it. Skill URIs stay the same across versions.

The skills load before the health check answers. Railway moves traffic to a new deployment only after its health check passes. So on a service that uses `/healthz` as its health check and has no volume, a skill that fails to load in a new deployment leaves the previous deployment serving. A restart replaces the running process in place, so a skill that fails to load during a restart can interrupt service. An unavailable file, invalid skill metadata, a GitHub rate limit or an incomplete tree stops the new process. GitHub transfers share a deadline that fits inside Railway's default health check wait. [The architecture reference](architecture.md#attached-skill-resources) gives that deadline and the size limits.

Attach only a repository you trust, and prefer a SHA link to a commit you have reviewed. Arkive serves every regular file in the folder, including hidden files and files that `SKILL.md` does not mention. It never runs them, but an assistant that loads the skill may act on its instructions or run its scripts.

## Logs

The server's own messages report startup: which snapshot digest was fetched or reused from the cache, whether it advised the kernel to drop the page cache left by startup, and the port it serves on. Messages from the libraries it uses can quote request content, such as the text of a failed tool call or a rejected `Host` header, so the remote server shows only their logger name, level and error type, followed by `message withheld`. A storage failure is reported by category, such as "the object does not exist (NoSuchKey)" or "the storage endpoint timed out", never with the storage service's own message. Startup errors do not name local paths. If the pinned file is not a snapshot this version can serve, the error says only that; run `arkive-rag inspect` on a copy of the file to see why. An unexpected failure at startup prints only the error type, with no traceback.

The server writes no request log. The local `arkive-rag serve` command keeps its usual logging.

## Deploying on Railway

The quickest path is the deploy button, which creates a new Railway project from this repository's template:

[![Deploy on Railway](https://railway.com/button.svg)](https://railway.com/deploy/1uJmHM)

The template builds the service from the `main` branch of this repository with the Dockerfile at `deploy/remote-server/Dockerfile`, and adds a bucket for the snapshot. You deploy one project per collection, then follow [Deploying a collection](#deploying-a-collection) to upload a snapshot and pin it. Collection names, bucket keys, digests and tokens live only in Railway variables, never in this repository or the template.

A service deployed with the button keeps building from this repository's `main` branch, so later changes to `main` can reach your service when it rebuilds. To decide yourself which code serves your documents, eject the service into your own GitHub repository after deploying: in the service's **Settings**, under **Source**, find **Upstream Repo** and choose **Eject**.

The template is linked publicly from this repository, and it holds no secrets. Every deployment generates its own token and gets its own bucket, and Railway bills each deployment to the account that deploys it. If you make your own template, never put a secret into it: anyone with a template's link can deploy a copy, even when the template is not published to the marketplace.

### Creating the template

To build from your own fork or branch, make your own template instead of using the button. In your Railway workspace, open **Templates**, choose **New Template**, and add these resources:

1. **A bucket.** Give it a name, for example `snapshots`, and choose its region. The region cannot change later.
2. **A service from GitHub.** Use the repository and branch that hold this code, for example `https://github.com/<owner>/arkive-rag/tree/<branch>`.
   - Under **Settings**, enable public networking with a Railway domain, set the healthcheck path to `/healthz`, and set the restart policy to **On Failure** with a small retry limit.
   - Under **Variables**, add the values below. `${{snapshots.ENDPOINT}}` and the other references point at the bucket; replace `snapshots` with your bucket's name.

```text
RAILWAY_DOCKERFILE_PATH=deploy/remote-server/Dockerfile
ARKIVE_MCP_TOKEN=${{secret(64, "abcdef0123456789")}}
ARKIVE_PUBLIC_URL=https://${{RAILWAY_PUBLIC_DOMAIN}}
ARKIVE_S3_ENDPOINT=${{snapshots.ENDPOINT}}
ARKIVE_S3_REGION=${{snapshots.REGION}}
ARKIVE_S3_BUCKET=${{snapshots.BUCKET}}
ARKIVE_S3_ACCESS_KEY_ID=${{snapshots.ACCESS_KEY_ID}}
ARKIVE_S3_SECRET_ACCESS_KEY=${{snapshots.SECRET_ACCESS_KEY}}
ARKIVE_S3_KEY=
ARKIVE_SNAPSHOT_SHA256=
ARKIVE_SKILL_URLS=[]
```

Leave `ARKIVE_S3_KEY` and `ARKIVE_SNAPSHOT_SHA256` empty in the template, so every deployment supplies its own. `secret(64, "abcdef0123456789")` generates a new 256-bit hexadecimal token for each deployment. Choose **Create Template** and do not publish it to the marketplace.

Railway builds the service from the GitHub branch, so the build sees only files committed to that branch.

If your bucket's Credentials tab says the bucket needs path-style URLs, also set `ARKIVE_S3_ADDRESSING_STYLE=path`.

### Deploying a collection

A new bucket is empty, so the first deployment cannot start until you upload a snapshot. Follow these steps in order:

1. Build the snapshot on your own machine with `arkive-rag build`, and compute its digest:

   ```sh
   sha256sum /tmp/arkive-examples/coastal-survey-projects.arkive.db
   ```

2. Deploy the template into a new Railway project, either with the deploy button above or from your own template. The service fails its first start with an error that names the missing setting or object. That failure is expected: nothing is served yet.
3. Upload the snapshot file to the bucket, either from the bucket's **Files** view or with any S3 client using the bucket's credentials.
4. Set `ARKIVE_S3_KEY` to the object key you uploaded and `ARKIVE_SNAPSHOT_SHA256` to the digest from step 1, then redeploy the service.
5. Check the deployment logs for `fetched and verified` and confirm that the healthcheck passed.

The template does not set `OPENAI_API_KEY`, so a new deployment serves the offline tools only. To enable `search` and embedding-ranked drafting, add `OPENAI_API_KEY` to the service's variables and redeploy. Every embedding call is then billed to that key, as [Data sent off the server, and cost](#data-sent-off-the-server-and-cost) describes.

To serve a new version of the collection, upload the new file under a new key, update both variables together, and redeploy. If the new object is missing or wrong, the new deployment fails its healthcheck. On a service without a volume, the previous deployment keeps serving until you fix it.

Railway waits up to five minutes for the healthcheck by default, and the download happens within that time. For a large snapshot, raise `RAILWAY_HEALTHCHECK_TIMEOUT_SEC` and, if needed, `ARKIVE_SNAPSHOT_MAX_BYTES`.

### Keeping the snapshot on a volume

For a collection that holds private documents, prefer the default: no volume. The server then runs as the unprivileged user (UID 10001) the image sets up, and the snapshot lives in a temporary folder that disappears when the server stops.

To avoid downloading the snapshot on every restart, you can attach a volume to the service, for example at `/data`, and set `ARKIVE_SNAPSHOT_DIR=/data`. Three constraints apply:

- Railway mounts volumes owned by root, so the unprivileged user cannot write to it. Railway's documented workaround is the variable `RAILWAY_RUN_UID=0`, which runs the server as root. That removes the separation the UID 10001 user gives: the server process, and anything that compromises it, then has root's rights inside the container. Weigh that against the download time you save.
- The cache directory belongs to one server process. At startup the server deletes leftover partial downloads in it, so do not point two services, or a service and another tool, at the same directory.
- A service with a volume cannot run replicas. Railway stops the old deployment before starting the new one, so each redeploy has a short gap, and a redeploy that fails leaves nothing serving.

### Using a custom domain

The service starts on a Railway domain such as `https://<your-service>.up.railway.app`. To serve it from your own host instead, for example `mcp.example.com`:

1. In the service's **Settings**, add the custom domain with target port 8000.
2. At your DNS provider, create the records Railway shows: a CNAME record from your host to the Railway target, and a `_railway-verify` TXT record.
3. Wait until Railway shows the domain as verified and its certificate as issued. Then check that `https://mcp.example.com/healthz` answers `ok`. Do not change `ARKIVE_PUBLIC_URL` before this check passes, because the change cuts off clients that use the Railway domain.
4. Set `ARKIVE_PUBLIC_URL` to `https://mcp.example.com` and redeploy the service.
5. Change the `url` in each assistant's configuration to `https://mcp.example.com/mcp`, and confirm that an authenticated request works, for example by having the assistant list the tools.

The server answers only the host in `ARKIVE_PUBLIC_URL`. After the change, an authenticated MCP request (a `POST` to `/mcp` with a valid token) addressed to the `up.railway.app` domain gets `421 Misdirected Request`. A request without a valid token gets `401 Unauthorized` instead, because the token check runs first. `/healthz` still answers on any host, and Railway's healthcheck relies on that.

### Connecting an assistant

Copy the token from the service's variables and give it to the assistant through an environment variable. For OpenCode, for example:

```jsonc
{
  "experimental": { "mcp_skills": true },
  "mcp": {
    "servers": {
      "arkive": {
        "type": "remote",
        "url": "https://<your-service>.up.railway.app/mcp",
        "protocol": "2026-07-28",
        "oauth": false,
        "headers": { "Authorization": "Bearer {env:ARKIVE_MCP_TOKEN}" }
      }
    }
  }
}
```

Attached skills need `experimental.mcp_skills` turned on and a connection that uses MCP protocol version `2026-07-28`. The `protocol` setting pins that version. The configuration above was tested with the pin; an OpenCode version that negotiates `2026-07-28` on its own does not need it. With both, OpenCode lists the skills as `arkive:<name>` and loads one when the assistant activates it, checking each file's size and digest. Without them, the tools work as before, and the skill files stay readable as MCP resources at their `skill://` URIs, but OpenCode does not offer them as skills. OpenCode 2.4.5 may also leave out a skill whose name has characters outside ASCII, such as `café-notes`. Arkive still serves that skill, and its files stay readable at their `skill://` URIs.

OpenCode resolves `{env:ARKIVE_MCP_TOKEN}` from the environment of the OpenCode process. When OpenCode runs as a background service, set the variable in that service's environment, because a value exported in your shell does not reach it. A password manager's run command can also supply the variable, but only to the process it starts. When OpenCode runs as a background service, the run command has to start that service, or the service's environment must hold the variable. Wrapping only a client that connects to an already-running service does not pass the token.

The server has no OAuth sign-in, so turn off any OAuth discovery the client attempts. To revoke access, change `ARKIVE_MCP_TOKEN` on the service and redeploy; every client then needs the new token.

## Running the image elsewhere

The image runs on any container host that terminates HTTPS in front of it. Build it from the committed files only, so nothing untracked in your working copy, such as a `.env` file, a snapshot or notes, can enter the image:

```sh
git archive --format=tar HEAD | docker build -f deploy/remote-server/Dockerfile -t arkive-rag-remote -
```

`git archive` sends Docker the files of the `HEAD` commit, and the root `.dockerignore` then admits only the package's Python files, `pyproject.toml`, `uv.lock` and `README.md`. Use the same export for any other upload, such as `railway up`: extract `git archive HEAD` into an empty directory and upload that directory, not your working copy.

Run it with the settings above. Do not expose the container port directly to the internet without TLS in front of it: the bearer token would cross the network in clear text.
