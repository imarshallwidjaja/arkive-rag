# Image for `arkive-rag-remote`: one digest-pinned snapshot fetched from S3-compatible storage
# at startup and optional public GitHub skills from ARKIVE_SKILL_URLS. Both are served over
# authenticated streamable HTTP. Build from a tracked-only export of
# the repository (see docs/remote-serving.md); the root .dockerignore admits only the package's
# Python files, the lockfile, pyproject.toml and README.md.
FROM ghcr.io/astral-sh/uv:0.13.5@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff AS uv

FROM python:3.14-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604 AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/arkive
WORKDIR /src
COPY pyproject.toml uv.lock README.md ./
COPY src/arkive_rag/*.py ./src/arkive_rag/
RUN uv sync --locked --no-dev --extra remote --no-editable

FROM python:3.14-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin arkive
COPY --from=build /opt/arkive /opt/arkive
ENV PATH=/opt/arkive/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 10001
EXPOSE 8000
ENTRYPOINT ["arkive-rag-remote"]
