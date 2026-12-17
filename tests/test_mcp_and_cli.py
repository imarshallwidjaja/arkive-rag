from __future__ import annotations

import base64
import errno
import gzip
import hashlib
import io
import json
import logging
import os
import random
import re
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

import anyio
import httpx2
import pytest
from botocore.exceptions import (
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
    ResponseStreamingError,
    SSLError,
)
from botocore.response import StreamingBody
from botocore.stub import Stubber
from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, ImageContent, TextContent
from PIL import Image
from starlette.responses import PlainTextResponse
from starlette.testclient import TestClient
from starlette.types import ASGIApp, Message
from typer.testing import CliRunner

from arkive_rag import __version__, cli
from arkive_rag.cli import app
from arkive_rag.compiler import compile_corpus, encode_page_image
from arkive_rag.induction import WriteGlossary
from arkive_rag.models import (
    ArkiveError,
    GlossaryDraft,
    GlossaryEntryDraft,
    ObservationDraft,
    SenseDraft,
    SnapshotIntegrityError,
    TopicPage,
    document_id,
)
from arkive_rag.pinned_snapshot import (
    ObjectStream,
    SnapshotFetchError,
    SnapshotPin,
    prepare_pinned_snapshot,
)
from arkive_rag.remote import (
    DEFAULT_LIMITS,
    BearerGate,
    PublicOrigin,
    RemoteSettings,
    RequestLimits,
    S3Location,
    S3ObjectStore,
    remote_app,
    remote_log_handler,
    serve_remote,
)
from arkive_rag.server import TopicCatalog, create_mcp_server
from arkive_rag.skill_sources import GitHubSkill
from arkive_rag.snapshot import (
    DRAFTING_GUIDANCE,
    MAX_TABLE_QUERY,
    RESPONSE_MAX_BYTES,
    RESPONSE_MAX_LINES,
    TOPIC_PAGE_MARGIN_BYTES,
    QueryEmbedder,
    TopicSnapshot,
    response_text,
    write_snapshot,
)
from tests.support import (
    BATHYMETRY_CORPUS,
    ESTUARY_PROPOSAL,
    HARBOUR_MEMO,
    MARKETING_CORPUS,
    FakeGateway,
    ScriptedOpenAI,
    compile_snapshot,
    go_body,
    mock_go,
    refusal_body,
    structured_body,
    usage,
    write_pdf,
)

CHART_MEMO = document_id("p101-harbour-lidar/harbour-chart-memo.pdf")
PDF_PAGES = [
    ["# Rainfall", "Nine Year Median = 330.9 mm"],
    ["# Outputs", "Raster estuary_2024_grid.tif"],
]


@pytest.fixture
def snapshots(tmp_path: Path) -> tuple[Path, Path]:
    marine = compile_snapshot(
        tmp_path,
        BATHYMETRY_CORPUS,
        topic="bathymetry",
        pdfs={"p101-harbour-lidar/harbour-chart-memo.pdf": PDF_PAGES},
    )
    soils = compile_snapshot(
        tmp_path, {"p900-soils/soils-memo.md": "# Soils\n\nClay loam at 330 sites."}, topic="soils"
    )
    return marine, soils


def call_tools(
    paths: tuple[Path, ...], calls: list[tuple[str, dict[str, Any]]], embed: QueryEmbedder | None
) -> list[CallToolResult]:
    async def run() -> list[CallToolResult]:
        with TopicCatalog(paths) as catalog:
            async with Client(create_mcp_server(catalog, embed)) as client:
                return [await client.call_tool(name, args) for name, args in calls]

    return anyio.run(run)


def data(result: CallToolResult) -> Any:
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return result.structured_content.get("result", result.structured_content)


def error_text(result: CallToolResult) -> str:
    assert result.is_error
    (content,) = result.content
    assert isinstance(content, TextContent)
    return content.text


def test_mcp_session_exercises_every_tool_across_isolated_topics(
    snapshots: tuple[Path, Path],
) -> None:
    marine = "bathymetry"
    results = call_tools(
        snapshots,
        [
            ("list_topics", {}),
            ("get_topic_guide", {"topic": marine}),
            ("list_documents", {"topic": marine, "filters": {"project": "p101-harbour-lidar"}}),
            ("get_document_outline", {"topic": marine, "doc_id": CHART_MEMO}),
            ("search", {"topic": marine, "query": "nine year median rainfall", "top_k": 3}),
            ("grep", {"topic": marine, "pattern": "330.9"}),
            ("read_section", {"topic": marine, "section_id": f"{CHART_MEMO}_sec_002"}),
            ("view_page", {"topic": marine, "doc_id": CHART_MEMO, "page_number": 2}),
            ("list_documents", {"topic": "soils"}),
            ("grep", {"topic": "soils", "pattern": "330.9"}),
            ("lookup_glossary", {"topic": marine}),
            ("lookup_glossary", {"topic": marine, "query": "lowest astronomical"}),
            (
                "prepare_draft",
                {
                    "topic": marine,
                    "project_inputs": "A harbour lidar memo on rainfall and soundings.",
                    "deliverable_type": "Survey Memorandum",
                },
            ),
            ("list_documents", {"topic": marine, "limit": 1, "offset": 1}),
            ("query_tables", {"topic": marine, "columns": ["FILE"], "query": "dry season"}),
            ("grep", {"topic": marine, "pattern": "dry_depth"}),
        ],
        FakeGateway().embed_query,
    )
    topics, guide, memos, outline, hits, matches, section, page, soils, soils_grep = results[:10]
    terms, lat, packet, page_two, layers, row = results[10:]

    assert [(t["topic"], t["document_count"]) for t in data(topics)["topics"]] == [
        ("bathymetry", 4),
        ("soils", 1),
    ]
    assert [len(t["corpus_fingerprint"]) for t in data(topics)["topics"]] == [64, 64]
    project, client = data(topics)["topics"][0]["facets"]
    assert (project["name"], project["values"]) == (
        "project",
        ["p101-harbour-lidar", "p102-estuary-multibeam", "p103-reef-sonar"],
    )
    # Coverage counts citable documents: the curator note holds a project but is not one.
    assert data(topics)["topics"][0]["citable_document_count"] == 3
    assert (project["document_count"], client["document_count"]) == (3, 2)
    assert [f["document_count"] for f in data(guide)["facets"]] == [3, 2]
    assert data(guide)["citable_document_count"] == 3
    assert f"[{CHART_MEMO}:" in data(guide)["guide_markdown"]
    assert [
        (t["deliverable_type"], t["document_count"]) for t in data(guide)["deliverable_types"]
    ] == [("document", 1), ("proposal", 1), ("survey memorandum", 1)]
    assert data(topics)["topics"][0]["deliverable_types"] == [
        "document",
        "proposal",
        "survey memorandum",
    ]
    assert (data(topics)["total"], data(topics)["next_offset"]) == (2, None)
    draft = data(packet)
    assert draft["deliverable_type"] == "survey memorandum"
    assert draft["exemplars"][0]["doc_id"] == HARBOUR_MEMO
    assert all(s["included"] for s in draft["exemplars"][0]["sections"])
    assert draft["drafting_guidance"] == DRAFTING_GUIDANCE
    assert [d["rel_path"] for d in data(page_two)["documents"]] == [
        "p101-harbour-lidar/harbour-memo.md"
    ]
    assert (data(page_two)["total"], data(page_two)["next_offset"]) == (4, 2)
    assert data(guide)["glossary_terms"] == ["LAT"]
    assert data(guide)["curator_notes"][0]["scope_path"] == "p103-reef-sonar/AGENTS.md"
    assert [d["rel_path"] for d in data(memos)["documents"]] == [
        "p101-harbour-lidar/harbour-chart-memo.pdf",
        "p101-harbour-lidar/harbour-memo.md",
    ]
    assert [s["heading_path"] for s in data(outline)["sections"]] == ["Rainfall", "Outputs"]
    assert len(data(hits)["hits"]) == 3 and "330.9" in data(hits)["hits"][0]["content"]
    assert data(hits)["excluded_superseded_count"] == 0
    assert {m["doc_id"] for m in data(matches)["matches"]} == {CHART_MEMO, HARBOUR_MEMO}
    assert data(matches)["truncated"] is False
    (table,) = data(layers)["tables"]
    assert (table["table_id"], table["doc_id"]) == (f"{HARBOUR_MEMO}_sec_002_tbl_001", HARBOUR_MEMO)
    assert (table["headers"], table["matched_rows"], table["omitted_columns"]) == (
        ["Layer", "File"],
        1,
        0,
    )
    assert table["rows"] == [
        {"row_ordinal": 1, "cells": ["Dry season", "harbour_dry_depth_thresh.tif"]}
    ]
    assert (table["deliverable_type"], table["version_status"]) == ("survey memorandum", "sole")
    # A matching table row comes after its header row.
    (match,) = data(row)["matches"]
    assert match["snippet"] == "| Layer | File |\n| Dry season | harbour_dry_depth_thresh.tif |"
    assert data(section)["markdown"] == "# Outputs\n\nRaster estuary_2024_grid.tif"
    assert data(section)["prev_section_id"] == f"{CHART_MEMO}_sec_001"
    text, image = page.content
    assert isinstance(text, TextContent) and "page 2 of 2" in text.text
    assert isinstance(image, ImageContent) and image.mime_type == "image/webp"
    assert base64.b64decode(image.data)[8:12] == b"WEBP"
    assert [d["rel_path"] for d in data(soils)["documents"]] == ["p900-soils/soils-memo.md"]
    assert data(soils_grep)["matches"] == []
    assert [(t["term"], t["defined"]) for t in data(terms)["terms"]] == [("LAT", True)]
    (entry,) = data(lat)["matches"]
    assert entry["aliases"] == ["lowest astronomical tide"]
    assert entry["senses"][0]["citations"] == [f"{HARBOUR_MEMO}_sec_003"]


def test_topic_guides_are_prepared_when_the_server_is_created(
    snapshots: tuple[Path, Path], tmp_path: Path
) -> None:
    """A guide call must never wait on the snapshot connection, which a cold search can hold
    for seconds: with every served connection closed after the server is created, each guide
    still equals the one a separately opened snapshot builds, a topic whose guide does not fit
    fails alone, and unknown topics still fail."""
    corpus_dir = tmp_path / "oversized-title"
    corpus_dir.mkdir()
    (corpus_dir / "memo.md").write_text("# Memo\n\nGauge datum.", encoding="utf-8")
    oversized = tmp_path / "oversized-title.arkive.db"
    write_snapshot(
        compile_corpus(corpus_dir, FakeGateway(), topic="long-title", title="X" * 45_001),
        oversized,
    )
    paths = (*snapshots, oversized)
    expected: dict[str, Any] = {}
    for path in paths:
        with TopicSnapshot.open(path) as snapshot:
            if snapshot.topic == "long-title":
                with pytest.raises(SnapshotIntegrityError) as raised:
                    snapshot.guide()
                expected[snapshot.topic] = str(raised.value)
            else:
                expected[snapshot.topic] = snapshot.guide().model_dump(mode="json")

    async def run() -> list[CallToolResult]:
        with TopicCatalog(paths) as catalog:
            server = create_mcp_server(catalog)
            for snapshot in catalog.snapshots:
                snapshot.close()
            async with Client(server) as client:
                return [
                    await client.call_tool("get_topic_guide", {"topic": topic})
                    for topic in ("bathymetry", "long-title", "soils", "long-title", "missing")
                ]

    marine, long_title, soils, again, missing = anyio.run(run)
    assert data(marine) == expected["bathymetry"]
    assert data(soils) == expected["soils"]
    assert "the topic guide does not fit one tool result" in expected["long-title"]
    assert error_text(long_title) == error_text(again)
    assert error_text(long_title).endswith(expected["long-title"])
    assert "unknown topic 'missing'" in error_text(missing)


def test_mcp_errors_name_valid_options_and_offline_search_explains_itself(
    snapshots: tuple[Path, Path],
) -> None:
    results = call_tools(
        snapshots,
        [
            ("search", {"topic": "bathymetry", "query": "rainfall"}),
            ("grep", {"topic": "bathymetry", "pattern": "Sentinel-2", "max_matches": 1}),
            ("read_section", {"topic": "bathymetry", "section_id": f"{CHART_MEMO}_sec_001"}),
            ("view_page", {"topic": "bathymetry", "doc_id": CHART_MEMO, "page_number": 1}),
            ("list_documents", {"topic": "mining"}),
            ("list_documents", {"topic": "bathymetry", "filters": {"project": "p999"}}),
            ("view_page", {"topic": "bathymetry", "doc_id": CHART_MEMO, "page_number": 9}),
            ("grep", {"topic": "bathymetry", "pattern": "x", "filters": {"stage": "memo"}}),
            ("lookup_glossary", {"topic": "bathymetry", "query": " "}),
            (
                "prepare_draft",
                {"topic": "bathymetry", "project_inputs": "x", "deliverable_type": "press release"},
            ),
            ("prepare_draft", {"topic": "bathymetry", "project_inputs": "Rainfall memo."}),
            ("grep", {"topic": "bathymetry", "pattern": "x", "max_matches": 51}),
        ],
        None,
    )
    search, grep, section, page, bad_topic, bad_project, bad_page, bad_facet, blank = results[:9]
    bad_type, offline_draft, too_many = results[9:]

    assert "OPENAI_API_KEY" in error_text(search) and "query_tables" in error_text(search)
    assert len(data(grep)["matches"]) == 1 and data(grep)["truncated"] is True
    assert data(section)["section_id"] == f"{CHART_MEMO}_sec_001"
    assert isinstance(page.content[1], ImageContent)
    assert error_text(bad_topic).endswith("unknown topic 'mining'; valid topics: bathymetry, soils")
    assert "valid values: p101-harbour-lidar" in error_text(bad_project)
    assert error_text(bad_page).endswith(f"{CHART_MEMO} has no page 9; it has pages 1-2")
    assert error_text(bad_facet).endswith("unknown facet 'stage'; valid facets: project, client")
    assert "glossary query must not be blank" in error_text(blank)
    assert error_text(bad_type).endswith(
        "valid types: document (1), proposal (1), survey memorandum (1)"
    )
    # Drafting needs no API key: without one, exemplars are ranked by BM25 alone.
    assert data(offline_draft)["exemplars"]
    assert "between 1 and 50" in error_text(too_many)


def test_query_tables_description_states_its_limit_range_and_how_to_page() -> None:
    async def published() -> str:
        with TopicCatalog([]) as catalog:
            async with Client(create_mcp_server(catalog)) as session:
                listed = await session.list_tools()
        (tool,) = [t for t in listed.tools if t.name == "query_tables"]
        return tool.description or ""

    description = anyio.run(published)
    stated = re.search(r"\b1 to (\d+) tables\b", description)
    assert stated is not None and int(stated.group(1)) == MAX_TABLE_QUERY, description
    assert "pass it as offset" in description and "next_offset" in description, description


# OpenCode cuts a tool result at 51,200 bytes or 2,000 lines; Arkive keeps every result
# within its own lower bounds.
OPENCODE_MAX_BYTES = 51_200
OPENCODE_MAX_LINES = 2_000


def _with_large_catalogue(path: Path, topic: str | None = None) -> None:
    """Edit a snapshot past what a build writes: a content facet with a 20,000-character
    description and 1,600 values of about 110 characters, 1,300 more deliverable types with
    2,000-character descriptions, and optionally another topic name."""
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO facets VALUES ('region', 99, ?, 'content')", ("Region. " * 2_500,))
        values = [f"region-{n:04d}-" + "x" * 100 for n in range(1_600)]
        db.executemany(
            "INSERT INTO facet_values VALUES ('region', ?, ?, 'A region.', '[]')",
            [(v, n) for n, v in enumerate(values, start=1)],
        )
        db.executemany(
            "INSERT INTO facet_aliases VALUES ('region', ?, ?, ?)", [(v, v, v) for v in values]
        )
        db.executemany(
            "INSERT INTO deliverable_types VALUES (?, ?, ?)",
            [(f"type {n:04d} " + "y" * 90, 1_000 + n, "Kind. " * 330) for n in range(1_300)],
        )
        if topic is not None:
            db.execute("UPDATE corpus_meta SET value = ? WHERE key = 'topic'", (topic,))
    db.close()


def _oversized_snapshot(tmp_path: Path) -> Path:
    """A topic built to overflow every tool result: a 600-section manual defining a term in
    each section, a full-length section of two-byte characters, 30 long curator notes, 15
    reviews with long lessons, 150 small documents, 30 tables of 40 columns and 20 rows, a
    table with a 5,000-character cell and a two-page PDF. The snapshot is then
    edited past what a build writes: the manual's summary is 60,000 characters and its title
    and second clause heading 20,000 three-byte characters each, the small documents are
    drafts it supersedes, one glossary term has four senses citing 500 sections each, the
    guide is 24,000 bytes of three-byte characters, the PDF's second page has 2,100 lines of
    native text and 3,000 of visual summary, and the catalogue is large
    (`_with_large_catalogue`)."""
    clauses = "".join(
        f"\n## Clause {i}\n\n**TERM{i:04d}** means clause {i} of the field manual. "
        + "The crew records the gauge datum at each station. " * 3
        + "\n"
        for i in range(600)
    )
    files = {
        "handbook/manual.md": f"# Field Manual\n\nDeliverable: field manual\n{clauses}",
        # Sections hold at most 32,000 characters; in Cyrillic that is about 60,000 bytes.
        "long/section.md": "# Long\n\n"
        + "\n".join(f"\u0421\u0442\u0440\u043e\u043a\u0430 {i} " * 4 for i in range(1_500)),
        **{
            f"notes-{i:02d}/AGENTS.md": f"# Note {i}\n\n" + f"Curator guidance {i}. " * 150
            for i in range(30)
        },
        **{
            f"reviews/review-{k:02d}.md": (
                f"# Review {k}\n\nDeliverable: field manual review\n\n"
                f"Reviewer: State the datum of every station in each clause, lesson {k}, "
                + "and keep the gauge tables in one order. "
                * 8
            )
            for k in range(15)
        },
        **{f"zz-drafts/draft-{n:03d}.md": f"# Draft {n}\n\nDraft {n}." for n in range(150)},
        **{
            f"tables/wide-{t:02d}.md": f"# Gauges {t}\n\n"
            + "| "
            + " | ".join(f"Gauge datum {c}" for c in range(40))
            + " |\n|"
            + " --- |" * 40
            + "\n"
            + "".join(
                "| " + " | ".join(f"datum value r{r}c{c}" for c in range(40)) + " |\n"
                for r in range(20)
            )
            for t in range(30)
        },
        "tables/long-cell.md": "# Long cell\n\n| Station | Gauge datum note |\n| --- | --- |\n"
        + "| S1 | "
        + "datum " * 850
        + "|\n",
    }
    path = compile_snapshot(
        tmp_path, files, topic="oversized", pdfs={"scans/scan.pdf": [["# Scan"], ["# Page"]]}
    )
    manual = document_id("handbook/manual.md")
    wide = "\u6587" * 20_000
    with sqlite3.connect(path) as db:
        db.execute(
            "UPDATE documents SET summary = ?, title = ? WHERE doc_id = ?",
            ("Long. " * 10_000, wide, manual),
        )
        db.execute(
            "UPDATE sections SET heading_path = ? WHERE section_id = ?", (wide, f"{manual}_sec_002")
        )
        db.execute(
            "UPDATE corpus_meta SET value = ? WHERE key = 'guide_markdown'", ("\u6587" * 8_000,)
        )
        db.execute(
            "UPDATE pages SET native_text = ?, visual_summary = ? WHERE page_number = 2",
            (
                "\n".join(f"\u884c {i}" for i in range(2_100)),
                "\n".join(f"Shape {i}." for i in range(3_000)),
            ),
        )
        db.execute(
            "UPDATE documents SET family_id = ?, version_status = 'superseded',"
            " superseded_by = ? WHERE rel_path LIKE 'zz-drafts/%'",
            (manual, manual),
        )
        db.execute("UPDATE documents SET version_status = 'latest' WHERE doc_id = ?", (manual,))
        (ordinal, entry_json) = db.execute(
            "SELECT ordinal, entry_json FROM glossary WHERE term = 'TERM0001'"
        ).fetchone()
        entry = json.loads(entry_json)
        cited = [f"{manual}_sec_{k:03d}" for k in range(2, 502)]
        entry["senses"] = [{"definition": f"Sense {n}.", "citations": cited} for n in range(4)]
        db.execute(
            "UPDATE glossary SET entry_json = ? WHERE ordinal = ?", (json.dumps(entry), ordinal)
        )
    db.close()
    _with_large_catalogue(path)
    return path


def test_every_tool_result_fits_one_opencode_tool_result(tmp_path: Path) -> None:
    path = _oversized_snapshot(tmp_path)
    # Nineteen more topics, each with the large catalogue, so the topics need several pages.
    small = compile_snapshot(tmp_path / "small", {"p1/memo.md": "# Memo\n\nGauge datum."})
    others = []
    for n in range(19):
        copy = tmp_path / f"topic-{n:02d}.arkive.db"
        copy.write_bytes(small.read_bytes())
        _with_large_catalogue(copy, topic=f"topic-{n:02d}")
        others.append(copy)
    manual = document_id("handbook/manual.md")
    long_section = f"{document_id('long/section.md')}_sec_001"
    scan = document_id("scans/scan.pdf")
    topic = "oversized"
    calls: list[tuple[str, dict[str, Any]]] = [
        ("list_topics", {}),
        ("get_topic_guide", {"topic": topic}),
        ("list_documents", {"topic": topic, "limit": 100}),
        ("get_document_outline", {"topic": topic, "doc_id": manual}),
        ("search", {"topic": topic, "query": "gauge datum station clause", "top_k": 50}),
        ("grep", {"topic": topic, "pattern": "gauge datum", "max_matches": 50}),
        ("read_section", {"topic": topic, "section_id": long_section}),
        ("lookup_glossary", {"topic": topic}),
        ("lookup_glossary", {"topic": topic, "query": "term"}),
        ("lookup_glossary", {"topic": topic, "query": "TERM0001"}),
        (
            "prepare_draft",
            {
                "topic": topic,
                "project_inputs": "A field manual of gauge datum clauses for every station.",
                "deliverable_type": "field manual",
            },
        ),
        ("lookup_glossary", {"topic": topic, "query": "term " * 400}),
        ("view_page", {"topic": topic, "doc_id": scan, "page_number": 2}),
        ("grep", {"topic": topic, "pattern": "clause 0 of the field manual", "max_matches": 1}),
        ("read_section", {"topic": topic, "section_id": f"{manual}_sec_002"}),
        ("list_documents", {"topic": topic, "filters": {"region": "z" * 5_000}}),
        ("prepare_draft", {"topic": topic, "project_inputs": "x", "deliverable_type": "q" * 5_000}),
        ("get_topic_guide", {"topic": "t" * 5_000}),
        ("read_section", {"topic": topic, "section_id": "s" * 5_000}),
        ("query_tables", {"topic": topic, "columns": ["gauge datum"], "limit": 50}),
        ("query_tables", {"topic": topic, "query": "datum value", "limit": 50}),
    ]

    results = call_tools((path, *others), calls, FakeGateway().embed_query)
    pages = [data(results[0])]
    while pages[-1]["next_offset"] is not None:
        (more,) = call_tools(
            (path, *others), [("list_topics", {"offset": pages[-1]["next_offset"]})], None
        )
        assert len(response_text_of(more).encode()) <= RESPONSE_MAX_BYTES
        pages.append(data(more))

    assert RESPONSE_MAX_BYTES < OPENCODE_MAX_BYTES and RESPONSE_MAX_LINES < OPENCODE_MAX_LINES
    for (name, _), result in zip(calls, results, strict=True):
        texts = [c.text for c in result.content if isinstance(c, TextContent)]
        rendered = "\n\n".join(texts)
        assert len(rendered.encode()) <= RESPONSE_MAX_BYTES, name
        assert rendered.count("\n") + 1 <= RESPONSE_MAX_LINES, name
        if not result.is_error and name != "view_page":
            # One compact JSON block, the same value as the structured result.
            (text,) = texts
            assert json.loads(text) == data(result), name
    topics, guide, page, outline, hits, matches, part, terms, matched, entry, packet = [
        data(r) for r in results[:11]
    ]
    assert "at most 1000" in error_text(results[11])
    view, long_heading, long_part = results[12], data(results[13]), data(results[14])
    bad_value, bad_type, bad_topic, bad_section = (error_text(r) for r in results[15:19])
    by_column, by_query = data(results[19]), data(results[20])
    # Twenty topics come in several pages, each topic once and in order.
    assert len(pages) > 1 and topics["total"] == 20
    listed = [t["topic"] for p in pages for t in p["topics"]]
    assert listed == ["oversized", *(f"topic-{n:02d}" for n in range(19))]
    (region,) = [f for f in pages[0]["topics"][0]["facets"] if f["name"] == "region"]
    assert len(region["values"]) + region["omitted_values"] == 1_600
    assert len(region["values"]) <= 50
    assert hits and matches
    # A 24,000-byte guide still comes with every facet name and the types that fit.
    assert guide["guide_markdown"] == "\u6587" * 8_000
    assert guide["omitted_deliverable_types"] > 0 and guide["deliverable_types"]
    assert "region" in [f["name"] for f in guide["facets"]]
    assert guide["omitted_curator_notes"] > 0 or guide["curator_notes"]
    assert guide["omitted_glossary_terms"] > 0
    # The page image comes whole beside a caption cut to the bound, saying what it left out.
    caption, image = view.content
    assert isinstance(caption, TextContent) and isinstance(image, ImageContent)
    assert caption.text.count("\n") < 1_500 and "lines omitted ..." in caption.text
    assert "\u884c 0" in caption.text and "Shape 0." in caption.text
    # A match in a section with a 20,000-character heading is returned with the heading cut.
    (match,) = long_heading["matches"]
    assert match["section_id"] == f"{manual}_sec_002"
    assert match["heading_path"].endswith("\u2026") and len(match["heading_path"]) == 500
    assert match["doc_title"].endswith("\u2026") and len(match["doc_title"]) == 500
    assert long_part["heading_path"].endswith("\u2026") and long_part["markdown"]
    # Errors quote at most 200 characters of the input and name at most 40 choices.
    assert "valid values: region-0000-" in bad_value and "(+1560 more)" in bad_value
    assert re.search(r", \.\.\. \(\+\d+ more\)$", bad_type) and "(5000 characters)" in bad_type
    assert "unknown topic" in bad_topic and "(5000 characters)" in bad_topic
    assert "unknown section" in bad_section and "(5000 characters)" in bad_section
    assert page["documents"][0]["summary"].endswith("\u2026")
    # The manual supersedes the 150 drafts, so the page of current versions leaves them out.
    assert page["excluded_superseded_count"] == 150
    assert page["documents"][0]["omitted_superseded_doc_ids"] == 150 - 24
    # Tables come in pages: each shows at most 24 columns, 20 rows and cells cut to 300.
    for tables in (by_column, by_query):
        assert tables["total_tables"] == 31 and 1 < len(tables["tables"]) < 31
        assert tables["next_offset"] == len(tables["tables"])
        for item in tables["tables"]:
            assert len(item["headers"]) <= 24 and len(item["rows"]) <= 20
            assert all(len(c) <= 300 for row in item["rows"] for c in row["cells"])
            assert item["omitted_rows"] + len(item["rows"]) == (
                item["matched_rows"] or item["row_count"]
            )
    (long_cell,) = [t for t in by_column["tables"] if t["column_count"] == 2]
    assert long_cell["rows"][0]["cells"][1].endswith("\u2026")
    wide = by_column["tables"][1]
    assert (wide["column_count"], len(wide["headers"]), wide["omitted_columns"]) == (40, 24, 16)
    assert (outline["total_sections"], outline["offset"]) == (601, 0)
    assert 0 < len(outline["sections"]) == outline["next_offset"] < 601
    assert part["next_offset"] == len(part["markdown"]) < part["total_chars"]
    assert part["markdown"].endswith("\n")
    assert terms["total"] == matched["total"] == 600 and matched["next_offset"]
    (term,) = entry["matches"]
    for sense in term["senses"]:
        assert sense["omitted_citations"] > 0
        assert len(sense["citations"]) + sense["omitted_citations"] == 500
    (exemplar,) = [e for e in packet["exemplars"] if e["doc_id"] == manual]
    assert len(exemplar["title"]) == 500
    assert exemplar["summary"].endswith("\u2026") and exemplar["omitted_family_members"] > 0
    assert len(exemplar["family_doc_ids"]) + exemplar["omitted_family_members"] == 150
    assert packet["lessons"] and packet["omitted_lessons"] > 0
    assert packet["curator_notes"] and packet["omitted_curator_notes"] > 0


def response_text_of(result: CallToolResult) -> str:
    return "\n\n".join(c.text for c in result.content if isinstance(c, TextContent))


def test_list_topics_summarises_only_its_page_and_inspect_shows_the_whole_topic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    small = compile_snapshot(tmp_path / "small", {"p1/memo.md": "# Memo\n\nGauge datum."})
    paths = []
    for n in range(12):
        copy = tmp_path / f"topic-{n:02d}.arkive.db"
        copy.write_bytes(small.read_bytes())
        _with_large_catalogue(copy, topic=f"topic-{n:02d}")
        paths.append(copy)
    # The first topic's title makes its summary 44,990 bytes uncut: a result on its own, but
    # not inside a page.
    with TopicSnapshot.open(paths[0]) as snap:
        rest = len(response_text(snap.summary()).encode()) - len(snap.title)
    title = "T" * (44_990 - rest)
    # The second topic has more facet values than one summary can name.
    with sqlite3.connect(paths[1]) as db:
        db.execute("UPDATE corpus_meta SET value = ? WHERE key = 'title'", (title,))
        for k in range(7):
            zone = f"zone{k}"
            values = [f"{zone}-{n:04d}-" + "z" * 100 for n in range(60)]
            db.execute("INSERT INTO facets VALUES (?, ?, 'Zone.', 'content')", (zone, 100 + k))
            db.executemany(
                "INSERT INTO facet_values VALUES (?, ?, ?, 'A zone.', '[]')",
                [(zone, v, n) for n, v in enumerate(values, start=1)],
            )
            db.executemany(
                "INSERT INTO facet_aliases VALUES (?, ?, ?, ?)", [(zone, v, v, v) for v in values]
            )
    db.close()
    with sqlite3.connect(paths[0]) as db:
        db.execute("UPDATE corpus_meta SET value = ? WHERE key = 'title'", (title,))
    db.close()
    summarised: list[str] = []
    summary = TopicSnapshot.summary

    def counted(self: TopicSnapshot) -> Any:
        summarised.append(self.topic)
        return summary(self)

    monkeypatch.setattr(TopicSnapshot, "summary", counted)

    pages: list[dict[str, Any]] = []
    offset: int | None = 0
    while offset is not None:
        summarised.clear()
        (result,) = call_tools(tuple(paths), [("list_topics", {"offset": offset})], None)
        assert len(response_text_of(result).encode()) <= RESPONSE_MAX_BYTES
        pages.append(data(result))
        listed = [t["topic"] for t in pages[-1]["topics"]]
        offset = pages[-1]["next_offset"]
        # Only the page's topics are summarised, and the one that did not fit after them.
        assert summarised == [*listed, *([f"topic-{offset:02d}"] if offset else [])]
    monkeypatch.undo()

    assert len(pages) > 1
    assert [t["topic"] for p in pages for t in p["topics"]] == [f"topic-{n:02d}" for n in range(12)]
    first, crowded = pages[0]["topics"][0], pages[1]["topics"][0]
    assert first["title"] == "T" * 499 + "\u2026" and crowded["title"] == first["title"]
    zones = [f for f in crowded["facets"] if f["name"].startswith("zone")]
    assert zones and all(f["omitted_values"] > 10 for f in zones)
    with TopicSnapshot.open(paths[1]) as snap:
        alone = TopicPage(topics=[snap.summary()], total=1, offset=0, next_offset=None)
    assert len(response_text(alone).encode()) <= RESPONSE_MAX_BYTES - TOPIC_PAGE_MARGIN_BYTES

    inspected = CliRunner().invoke(app, ["inspect", str(paths[1])])
    assert inspected.exit_code == 0, inspected.output
    whole = json.loads(inspected.stdout)
    assert whole["title"] == title
    assert [len(f["values"]) for f in whole["facets"] if f["name"].startswith("zone")] == [60] * 7
    assert len(whole["deliverable_types"]) > 1_300


def test_catalog_rejects_two_snapshots_with_the_same_topic(
    snapshots: tuple[Path, Path], tmp_path: Path
) -> None:
    copy = tmp_path / "copy.arkive.db"
    copy.write_bytes(snapshots[0].read_bytes())
    with pytest.raises(ArkiveError, match="topic 'bathymetry' is served by both"):
        TopicCatalog([snapshots[0], copy])


def test_cli_inspect_and_grep_work_offline(
    snapshots: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    inspected = runner.invoke(app, ["inspect", str(snapshots[0])])
    grepped = runner.invoke(
        app,
        [
            "grep",
            str(snapshots[0]),
            "sentinel-2",
            "--filter",
            "project=p101-harbour-lidar",
            "--filter",
            "client=Northwind",
        ],
    )
    bad_facet = runner.invoke(app, ["grep", str(snapshots[0]), "x", "--filter", "stage=draft"])
    twice = ["--filter", "project=p101-harbour-lidar", "--filter", "project=p103-reef-sonar"]
    repeated = runner.invoke(app, ["grep", str(snapshots[0]), "x", *twice])
    malformed = runner.invoke(app, ["grep", str(snapshots[0]), "x", "--filter", "project"])
    search = runner.invoke(app, ["search", str(snapshots[0]), "rainfall"])
    typed = runner.invoke(
        app, ["grep", str(snapshots[0]), "sentinel-2", "--type", "PROPOSAL", "--versions", "all"]
    )
    bad_versions = runner.invoke(app, ["grep", str(snapshots[0]), "x", "--versions", "some"])

    assert inspected.exit_code == 0, inspected.output
    summary = json.loads(inspected.stdout)
    assert (summary["topic"], summary["document_count"]) == ("bathymetry", 4)
    with TopicSnapshot.open(snapshots[0]) as snap:
        assert summary["corpus_fingerprint"] == snap.corpus_fingerprint
    assert summary["arkive_version"] == __version__
    source = snapshots[0].parent / "bathymetry-corpus" / "p101-harbour-lidar/harbour-chart-memo.pdf"
    assert summary["documents"][0] == {
        "doc_id": CHART_MEMO,
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "rel_path": "p101-harbour-lidar/harbour-chart-memo.pdf",
        "format": "pdf",
        "title": "Rainfall",
        "doc_date": None,
        "date": None,
        "deliverable_type": "document",
        "page_count": 2,
        "is_curator_note": False,
        "is_feedback": False,
        "feedback_for_types": [],
        "family_id": CHART_MEMO,
        "version_status": summary["documents"][0]["version_status"],
        "superseded_by": None,
        "superseded_doc_ids": [],
        "omitted_superseded_doc_ids": 0,
        "facets": {"project": ["p101-harbour-lidar"]},
        "attributes": [],
        "omitted_attributes": 0,
        "sections": 2,
    }
    assert [f["name"] for f in summary["facets"]] == ["project", "client"]
    assert [e["term"] for e in summary["glossary"]] == ["LAT"]
    assert [t["deliverable_type"] for t in summary["deliverable_types"]] == [
        "document",
        "proposal",
        "survey memorandum",
    ]
    assert summary["feedback_lessons"] == []
    with TopicSnapshot.open(snapshots[0]) as snap:
        assert summary["recurring_units"] == snap.recurring_unit_count
    assert summary["build_report"]["dropped_feedback_lessons"] == 0
    assert summary["build_settings"]["efforts"]["observe"] == "low"
    assert summary["build_report"]["discarded_unlocated_quotes"] == 0
    assert grepped.exit_code == 0, grepped.output
    assert [m["doc_id"] for m in json.loads(grepped.stdout)["matches"]] == [HARBOUR_MEMO]
    assert typed.exit_code == 0, typed.output
    assert json.loads(typed.stdout) | {"matches": []} == {
        "matches": [],
        "excluded_superseded_count": 0,
        "truncated": False,
    }
    assert {m["deliverable_type"] for m in json.loads(typed.stdout)["matches"]} == {"proposal"}
    assert bad_versions.exit_code == 2
    assert bad_facet.exit_code == 1 and "valid facets: project, client" in bad_facet.stderr
    assert repeated.exit_code == 2 and "given twice" in repeated.output
    assert malformed.exit_code == 2 and "not FACET=VALUE" in malformed.output
    assert search.exit_code == 1 and "OPENAI_API_KEY" in search.stderr


ARKIVE_RAG = Path(sys.executable).with_name("arkive-rag")
# No OPENAI_API_KEY, and no bytecode written into the checkout.
CHILD_ENV = {"PATH": os.environ["PATH"], "PYTHONDONTWRITEBYTECODE": "1"}


def test_installed_cli_serves_snapshots_over_stdio(
    snapshots: tuple[Path, Path], tmp_path: Path
) -> None:
    params = StdioServerParameters(
        command=str(ARKIVE_RAG),
        args=["serve", str(snapshots[0]), str(snapshots[1])],
        env=CHILD_ENV,
        cwd=tmp_path,
    )

    async def run() -> tuple[str | None, Any, CallToolResult, CallToolResult]:
        async with Client(params) as client:
            info = client.server_info
            tools = client.server_capabilities.tools
            grep = await client.call_tool("grep", {"topic": "bathymetry", "pattern": "330.9"})
            search = await client.call_tool("search", {"topic": "bathymetry", "query": "rainfall"})
            return (info.version if info else None), tools, grep, search

    version, tools, grep, search = anyio.run(run)

    assert version == __version__
    # Local serving keeps the SDK default: change notifications are advertised.
    assert tools is not None and tools.list_changed is True
    assert {m["doc_id"] for m in data(grep)["matches"]} == {CHART_MEMO, HARBOUR_MEMO}
    assert "OPENAI_API_KEY" in error_text(search)


@contextmanager
def _installed_cli_over_local_http(snapshot: Path, cwd: Path) -> Iterator[str]:
    """`arkive-rag serve --transport streamable-http` on a free loopback port; yields its URL."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    http = ["--transport", "streamable-http", "--port", str(port)]
    process = subprocess.Popen(
        [str(ARKIVE_RAG), "serve", str(snapshot), *http],
        env=CHILD_ENV,
        cwd=cwd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                assert process.poll() is None and time.monotonic() < deadline
                time.sleep(0.05)
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        process.terminate()
        process.wait(timeout=30)


def test_installed_cli_returns_a_whole_large_page_over_local_http(
    snapshots: tuple[Path, Path], tmp_path: Path
) -> None:
    # A noisy page encoded as a build encodes it: well past the MCP client's 1 MiB limit on one
    # server-sent event once base64-encoded.
    noise = Image.frombytes("RGB", (1_400, 1_400), random.Random(7).randbytes(1_400 * 1_400 * 3))
    webp = encode_page_image(noise)
    assert len(base64.b64encode(webp)) > 1024 * 1024
    with sqlite3.connect(snapshots[0]) as db:
        db.execute(
            "UPDATE pages SET webp_bytes = ? WHERE doc_id = ? AND page_number = 2",
            (webp, CHART_MEMO),
        )
    db.close()
    page = {"topic": "bathymetry", "doc_id": CHART_MEMO, "page_number": 2}

    async def run() -> dict[str, Any]:
        seen: dict[str, Any] = {}
        with _installed_cli_over_local_http(snapshots[0], tmp_path) as url:
            for mode in ("legacy", "auto"):
                with anyio.fail_after(60):
                    async with Client(url, mode=mode) as client:
                        seen[client.protocol_version] = await client.call_tool("view_page", page)
                        if mode == "auto":
                            async with client.listen(tools_list_changed=True) as subscription:
                                seen["listen"] = subscription.honored
        return seen

    seen = anyio.run(run)

    for era in ("2025-11-25", "2026-07-28"):
        result = seen[era]
        assert not result.is_error, result.content
        caption, image = result.content
        assert isinstance(caption, TextContent) and "page 2 of 2" in caption.text
        assert isinstance(image, ImageContent) and base64.b64decode(image.data) == webp
    # Change notifications still reach a modern client on its listen stream.
    assert seen["listen"].tools_list_changed is True


def test_cli_refuses_non_loopback_http_without_explicit_opt_in(
    snapshots: tuple[Path, Path], tmp_path: Path
) -> None:
    http = ["--transport", "streamable-http", "--host", "0.0.0.0"]
    result = subprocess.run(
        [str(ARKIVE_RAG), "serve", str(snapshots[0]), *http],
        capture_output=True,
        text=True,
        timeout=60,
        env=CHILD_ENV,
        cwd=tmp_path,
        check=False,
    )

    assert result.returncode == 1
    assert "unauthenticated" in result.stderr and "--allow-nonlocal" in result.stderr


def test_cli_build_rejects_outputs_in_the_corpus_before_any_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    corpus = tmp_path / "corpus"
    (corpus / "p1").mkdir(parents=True)
    (corpus / "p1" / "memo.md").write_text("# Memo\n\nText")
    runner = CliRunner()

    inside = runner.invoke(app, ["build", str(corpus), "-o", str(corpus / "t.arkive.db")])
    shared = tmp_path / "t.db"
    same = runner.invoke(app, ["build", str(corpus), "-o", str(shared), "--cache", str(shared)])

    refused = [
        runner.invoke(app, ["build", str(corpus), "-o", str(shared), "--max-cost", limit])
        for limit in ("0", "inf", "nan")
    ]
    keyless = runner.invoke(app, ["build", str(corpus), "-o", str(shared), "--max-cost", "1"])

    assert inside.exit_code == 1 and "inside the corpus directory" in inside.stderr
    assert same.exit_code == 1 and "must be different files" in same.stderr
    for result in refused:
        message = " ".join(result.output.replace("\u2502", " ").split())
        assert result.exit_code == 2 and "--max-cost must be a positive finite" in message
    # A build that stops still reports what it spent.
    assert keyless.exit_code == 1 and "OPENAI_API_KEY" in keyless.stderr
    assert "usage: 0 provider calls" in keyless.stdout
    assert sorted(p.name for p in tmp_path.iterdir()) == ["corpus"]
    assert sorted(p.name for p in (corpus / "p1").iterdir()) == ["memo.md"]


def _build_api(monkeypatch: pytest.MonkeyPatch) -> ScriptedOpenAI:
    api = ScriptedOpenAI()
    default = api._default

    def serve(path: str, body: dict[str, Any]) -> dict[str, Any]:
        result = default(path, body)
        if path == "/responses":
            result.update(service_tier=body.get("service_tier"), model=body["model"])
        return result

    monkeypatch.setattr(api, "_default", serve)
    monkeypatch.setattr(cli, "OpenAIGateway", api.gateway)
    return api


FACET_MAP = (
    b'{"name":"stage","description":"Review stage",'
    b'"values":{"Ready":"For issue","In-progress":"Under review"},'
    b'"assignments":{"b.md":"Ready","p/a.md":"In-progress"}}'
)


@pytest.mark.parametrize(
    ("original", "replacement", "reason"),
    [
        (b"stage", b"\xff", "UTF-8"),
        (b"{", b"[", "JSON"),
        (b"stage", b"\\ud800", "name"),
        (b'{"name"', b'{"name":"stage","name"', "duplicate"),
        (b'{"name"', b'{"extra":0,"name"', "extra"),
        (b'"name"', b'"wrong"', "name"),
        (b"stage", b" stage", "snake_case"),
        (b"stage", b" ", "snake_case"),
        (b"Review stage", b" ", "blank"),
        (b'"For issue"', b'{"aliases":[]}', "values"),
        (b'"Ready":"For issue"', b'"Ready":"x","Ready":"For issue"', "duplicate"),
        (b'"Ready":"For issue"', b'"IN\\u2013PROGRESS":"x"', "twice"),
        (b"Ready", b" Ready", "whitespace"),
        (b"Ready", b" ", "whitespace"),
        pytest.param(b"Ready", b"R" * 601, "600 characters", id="oversized-label"),
        (b'"Ready":"For issue",', b"", "undeclared"),
        (b'"b.md":"Ready"', b'"b.md":["Ready"]', "assignments"),
        (b'"b.md":"Ready"', b'"b.md":"Ready","b.md":"Ready"', "duplicate"),
        (b'"b.md":"Ready"', b'"b.md":"In-progress"', "unused"),
        (b'"b.md":"Ready",', b"", "missing assignment"),
        (b'"p/a.md"', b'"p/AGENTS.md":"Ready","p/a.md"', "unexpected path"),
        (b"p/a.md", b"/p/a.md", "unexpected path"),
        (b"p/a.md", b"p/../p/a.md", "unexpected path"),
        (b"p/a.md", b"p/*.md", "unexpected path"),
        (b"p/a.md", b"p\\\\a.md", "unexpected path"),
        (b"p/a.md", b"p//a.md", "unexpected path"),
        (b"p/a.md", b"p/A.md", "unexpected path"),
        (b"p/a.md", b"p/.hidden.md", "unexpected path"),
        (
            FACET_MAP,
            b'{"name":"stage","description":"Stage","values":{"A":"First"},'
            b'"assignments":{"b.md":"A","p/a.md":"A"}}',
            "at least two",
        ),
    ],
)
def test_cli_invalid_facet_map_stops_before_reading_documents_or_opening_the_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original: bytes,
    replacement: bytes,
    reason: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    api = _build_api(monkeypatch)
    (tmp_path / "docs/p").mkdir(parents=True)
    for name in ("b.md", "p/a.md", "p/AGENTS.md", "p/.hidden.md"):
        (tmp_path / "docs" / name).write_bytes(b"\xff")  # Reading a document would fail.
    Path("map.json").write_bytes(FACET_MAP.replace(original, replacement))
    Path("old.db").write_bytes(b"previous snapshot")
    result = CliRunner().invoke(
        app, ["build", "docs", "-o", "old.db", "--cache", "cache", "--facet-map", "map.json"]
    )
    assert result.exit_code == 1 and "facet map" in result.stderr, result.output
    assert reason in result.stderr
    assert api.request_count == 0 and not Path("cache").exists()
    assert Path("old.db").read_bytes() == b"previous snapshot"


def test_cli_protects_the_facet_map_from_build_outputs_and_rejects_unsafe_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    Path("docs/p").mkdir(parents=True)
    Path("docs/p/a.md").write_bytes(FACET_MAP)
    Path("docs/b.md").write_text("B")
    Path("map").write_bytes(FACET_MAP)
    Path("alias").symlink_to("map")
    Path("link").hardlink_to("map")
    Path("source-copy").hardlink_to("docs/p/a.md")
    Path("data-wal").write_bytes(FACET_MAP)
    Path("docs/.map").write_bytes(FACET_MAP)
    for path, output, cache, reason in [
        ("map", "map", "cache", "overlaps"),
        ("map", "alias", "cache", "overlaps"),
        ("map", "out", "link", "overlaps"),
        ("map", "out", "map", "overlaps"),
        ("data-wal", "out", "data", "overlaps"),
        ("source-copy", "out", "cache", "corpus file"),
        ("docs/.map", "out", "cache", "outside"),
        ("alias", "out", "cache", "regular file"),
        ("docs", "out", "cache", "regular file"),
        ("absent", "out", "cache", "cannot read"),
    ]:
        result = CliRunner().invoke(
            app, ["build", "docs", "-o", output, "--cache", cache, "--facet-map", path]
        )
        assert result.exit_code == 1 and reason in result.stderr, result.output
        assert Path("map").read_bytes() == FACET_MAP
        assert not Path("out").exists() and not Path("cache").exists()


def test_cli_facet_map_reuses_readings_and_reaches_guide_embeddings_and_filtered_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for key in ("ARKIVE_ROUTING", "ARKIVE_SERVICE_TIER"):
        monkeypatch.delenv(key, raising=False)
    api = _build_api(monkeypatch)
    Path("docs/p").mkdir(parents=True)
    Path("docs/p/AGENTS.md").write_text("Treat stage as content-bound.")
    Path("docs/p/a.md").write_text("# Review\n\nInspect the harbour.")
    Path("docs/b.md").write_text("# Heading only")
    # A heading-only document still carries the full label in paged results.
    ready = "Ready" + "\u00e9" * 595
    data = FACET_MAP.replace(b"Ready", ready.encode())
    Path("map.json").write_bytes(data)
    args = ["build", "docs", "-o", "out.db", "--cache", "cache"]
    runner = CliRunner()

    ordinary = runner.invoke(app, args)
    assert ordinary.exit_code == 0, ordinary.output
    with TopicSnapshot.open(Path("out.db")) as snap:
        assert "facet_map" not in snap.build_settings and not snap.facets
        fingerprint = snap.corpus_fingerprint
    initial = api.request_count
    mapped = runner.invoke(app, [*args, "--facet-map", "map.json"])
    assert mapped.exit_code == 0, mapped.output
    assert [e.path for e in api.exchanges[initial:]] == ["/responses", "/embeddings"]
    guide, embed = api.exchanges[initial:]
    assert guide.body["text"]["format"]["name"] == "GuideDraft"
    prompt = guide.body["input"][0]["content"][0]["text"]
    assert "stage (curator-assigned" in prompt and "In-progress, Ready" in prompt
    assert "not inferred" in prompt and "even if curator notes disagree" in prompt
    assert "p/a.md" not in prompt and "b.md" not in prompt
    assert [s.startswith("[stage: In-progress |") for s in embed.body["input"]] == [False, True]

    warm = runner.invoke(app, [*args, "--facet-map", "map.json"])
    assert warm.exit_code == 0 and api.request_count == initial + 2, warm.output
    with TopicSnapshot.open(Path("out.db")) as snap:
        assert snap.build_settings["facet_map"] == {
            "name": "stage",
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        assert snap.corpus_fingerprint == fingerprint
        (stage,) = snap.guide().facets
        assert (stage.binding, stage.document_count) == ("content", 2)
        assert [(v.value, v.description, v.folders, v.aliases) for v in stage.values] == [
            ("In-progress", "Under review", (), ()),
            (ready, "For issue", (), ()),
        ]
        assert {d.rel_path: d.facets for d in snap.list_documents()} == {
            "b.md": {"stage": [ready]},
            "p/AGENTS.md": {},
            "p/a.md": {"stage": ["In-progress"]},
        }
        page = snap.list_documents_page(filters={"stage": ready.lower()})
        assert [(d.doc_id, d.facets["stage"]) for d in page.documents] == [
            (document_id("b.md"), [ready])
        ]
        embed_query = api.gateway().embed_query
        hits = snap.search("harbour", embed_query, filters={"stage": "IN\u2013PROGRESS"}).hits
        assert [h.doc_id for h in hits] == [document_id("p/a.md")]
        assert not snap.search("harbour", embed_query, filters={"stage": ready}).hits


def test_cli_build_that_reaches_the_spend_limit_exits_with_its_usage_and_no_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ARKIVE_ROUTING", raising=False)
    monkeypatch.delenv("ARKIVE_SERVICE_TIER", raising=False)
    corpus = tmp_path / "corpus"
    (corpus / "p1").mkdir(parents=True)
    (corpus / "p1" / "memo.md").write_text("# Memo\n\nSeagrass at 59,494 ha.")
    api = ScriptedOpenAI()
    # Observing the one document costs $0.30, so the organisation call that follows is refused.
    card = ObservationDraft(
        title="Memo",
        doc_date=None,
        deliverable_type="memorandum",
        summary="Seagrass.",
        attributes=[],
        terms=[],
    )
    api.script(
        "/responses",
        structured_body(card, tokens=usage(100_000, 10_000)) | {"service_tier": "default"},
    )
    monkeypatch.setattr(cli, "OpenAIGateway", api.gateway)
    output = tmp_path / "t.arkive.db"

    result = CliRunner().invoke(app, ["build", str(corpus), "-o", str(output), "--max-cost", "0.3"])

    assert result.exit_code == 1, result.output
    assert "reached the $0.3 limit" in result.stderr
    assert "usage: 1 provider calls" in result.stdout and "estimated $0.3000" in result.stdout
    assert "observe gpt-6.1-sol standard: calls=1 $0.300000" in result.stdout
    assert api.request_count == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["corpus"]


def test_cli_build_routing_precedence_metadata_and_cache_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for key in ("ARKIVE_ROUTING", "ARKIVE_SERVICE_TIER"):
        os.environ.pop(key, None)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "memo.md").write_text("# Memo\n\nSite inspection.")
    api = _build_api(monkeypatch)

    def build(name: str, *options: str) -> dict[str, Any]:
        output = tmp_path / f"{name}.db"
        args = ["arkive-rag", "build", str(corpus), "-o", str(output), "--cache", "cache.db"]
        monkeypatch.setattr(sys, "argv", [*args, *options])
        with pytest.raises(SystemExit) as result:
            cli.main()
        assert result.value.code == 0
        with TopicSnapshot.open(output) as snap:
            return snap.build_settings

    quality = build("defaults")
    assert (quality["routing"], quality["service_tier"]) == ("quality", "standard")
    assert quality["go_transcription_fallback"]["enabled"] is False
    assert quality["reader_model_overrides"] == {}
    assert quality["rendering"]["single_raster_pdf"] == "embedded_resolution"
    assert {b["model"] for b in api.requests("/responses")} == {"gpt-6.1-sol"}
    assert {b["service_tier"] for b in api.requests("/responses")} == {"default"}
    initial_calls = api.request_count

    (tmp_path / ".env").write_text("ARKIVE_ROUTING=economy\nARKIVE_SERVICE_TIER=flex\n")
    economy = build("from-file")
    assert (economy["routing"], economy["service_tier"]) == ("economy", "flex")
    assert economy["reader_model_overrides"] == {
        "textless_pdf": "gpt-6.1-terra",
        "md": "gpt-6.1-terra",
    }
    # Same observation result, so all subsequent Sol calls and the embeddings are cache hits.
    (new,) = api.exchanges[initial_calls:]
    assert (new.body["text"]["format"]["name"], new.body["model"], new.body["service_tier"]) == (
        "ObservationDraft",
        "gpt-6.1-terra",
        "flex",
    )
    os.environ.update(ARKIVE_ROUTING="balanced", ARKIVE_SERVICE_TIER="standard")
    balanced = build("from-env")
    assert (balanced["routing"], balanced["service_tier"]) == ("balanced", "standard")
    assert balanced["reader_model_overrides"] == {"textless_pdf": "gpt-6.1-terra"}
    explicit = build("explicit", "--routing", "quality", "--service-tier", "flex")
    assert (explicit["routing"], explicit["service_tier"]) == ("quality", "flex")
    assert api.request_count == initial_calls + 1


@pytest.mark.parametrize(
    "key", [None, "  ", "op://vault/item/secret", "${MISSING}", "invalid\u200bkey", "bad\x07key"]
)
def test_cli_go_requires_a_resolved_key_before_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str | None
) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("OPENAI_API_KEY", "OPENCODE_GO_API_KEY", "ARKIVE_ROUTING", "ARKIVE_SERVICE_TIER"):
        monkeypatch.delenv(name, raising=False)
    if key is not None:
        monkeypatch.setenv("OPENCODE_GO_API_KEY", key)
    (tmp_path / "corpus").mkdir()
    args = ["build", "corpus", "-o", "out.db", "--cache", "cache.db"]
    result = CliRunner().invoke(app, [*args, "--allow-go-transcription-fallback"])
    assert not (tmp_path / "cache.db").exists()
    assert result.exit_code == 1 and "OPENCODE_GO_API_KEY" in result.output


@pytest.mark.parametrize("routing", ["quality", "balanced", "economy"])
def test_cli_go_is_opt_in_and_reports_effective_use_on_a_warm_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, routing: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ARKIVE_SERVICE_TIER", raising=False)
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "go-secret")
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    write_pdf(corpus / "cover.pdf", [[]])
    requests = mock_go(monkeypatch, go_body())
    api = ScriptedOpenAI()
    default = api._default

    def serve(path: str, body: dict[str, Any]) -> dict[str, Any]:
        if path == "/responses" and body["text"]["format"]["name"] == "PageExtraction":
            return refusal_body() | {"service_tier": "default"}
        return default(path, body) | {"service_tier": "default"}

    monkeypatch.setattr(api, "_default", serve)
    monkeypatch.setattr(cli, "OpenAIGateway", api.gateway)
    runner = CliRunner()
    args = ["build", "corpus", "-o", "out.db", "--cache", "cache.db", "--routing", routing]
    for hits in (0, 1):
        before = api.request_count
        result = runner.invoke(app, [*args, "--allow-go-transcription-fallback"])
        assert result.exit_code == 0, result.output
        assert f"uses=1, cache hits={hits}" in result.output and "go-secret" not in result.output
        if hits:
            assert api.request_count == before and "usage: 0 provider calls" in result.output
        else:
            assert "transcribe_page deepseek-v4.1-flash go: calls=1 $0.001011" in result.output
        with TopicSnapshot.open(tmp_path / "out.db") as snap:
            assert snap.build_settings["go_transcription_fallback"] == {
                "enabled": True,
                "model": "deepseek-v4.1-flash",
                "uses": 1,
            }
    before = api.request_count
    assert runner.invoke(app, args).exit_code == 1
    assert api.request_count == before + 1 and len(requests) == 1


@pytest.mark.parametrize("key", ["ARKIVE_ROUTING", "ARKIVE_SERVICE_TIER"])
def test_cli_rejects_bad_build_settings_before_creating_a_cache(
    key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv(key, "unknown")
    (tmp_path / "corpus").mkdir()
    result = CliRunner().invoke(app, ["build", "corpus", "-o", "out.db", "--cache", "cache.db"])
    assert result.exit_code == 2 and "unknown" in result.output
    assert not (tmp_path / "cache.db").exists()


def test_cli_builds_differently_organised_corpora_into_different_knowledge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "OpenAIGateway", lambda **options: FakeGateway())
    runner = CliRunner()
    summaries = {}
    for name, files in (("bathymetry", BATHYMETRY_CORPUS), ("campaigns", MARKETING_CORPUS)):
        corpus = tmp_path / name
        for rel_path, text in files.items():
            (corpus / rel_path).parent.mkdir(parents=True, exist_ok=True)
            (corpus / rel_path).write_text(text, encoding="utf-8")
        output = tmp_path / f"{name}.arkive.db"
        built = runner.invoke(app, ["build", str(corpus), "-o", str(output)])
        assert built.exit_code == 0, built.output
        assert "build report: {" in built.stdout and f"wrote {output}" in built.stdout
        inspected = runner.invoke(app, ["inspect", str(output)])
        summaries[name] = json.loads(inspected.stdout)

    def knowledge(name: str) -> tuple[list[tuple[str, str]], list[str], list[str]]:
        summary = summaries[name]
        return (
            [(f["name"], f["binding"]) for f in summary["facets"]],
            [e["term"] for e in summary["glossary"]],
            [t["deliverable_type"] for t in summary["deliverable_types"]],
        )

    assert knowledge("bathymetry") == (
        [("project", "path"), ("client", "content")],
        ["LAT"],
        ["proposal", "survey memorandum"],
    )
    assert [
        (lesson["statement"], lesson["target_types"])
        for lesson in summaries["campaigns"]["feedback_lessons"]
    ] == [("Cut the jargon from the opening line.", ["campaign brief"])]
    assert knowledge("campaigns") == (
        [("campaign", "path"), ("author", "content"), ("channel", "content")],
        ["Churn", "CTA", "ICP"],
        ["campaign brief", "review notes"],
    )


def test_cli_build_prints_glossary_omissions_that_the_snapshot_does_not_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for key in ("ARKIVE_ROUTING", "ARKIVE_SERVICE_TIER"):
        monkeypatch.delenv(key, raising=False)
    # The proposal's budget section says only "LAT", which this entry does not publish, on the
    # first run and on the rerun alike.
    unmatched = GlossaryDraft(
        entries=[
            GlossaryEntryDraft(
                term="Lowest astronomical tide",
                kind="acronym",
                aliases=[],
                senses=[SenseDraft(definition=None, citations=[f"{ESTUARY_PROPOSAL}_sec_002"])],
            )
        ]
    )
    gateway = FakeGateway(glossary_script=[unmatched, unmatched])
    monkeypatch.setattr(cli, "OpenAIGateway", lambda **options: gateway)
    corpus = tmp_path / "bathymetry"
    for rel_path, text in BATHYMETRY_CORPUS.items():
        (corpus / rel_path).parent.mkdir(parents=True, exist_ok=True)
        (corpus / rel_path).write_text(text, encoding="utf-8")
    output = tmp_path / "bathymetry.arkive.db"

    built = CliRunner().invoke(app, ["build", str(corpus), "-o", str(output)])

    assert built.exit_code == 0, built.output
    lines = built.stdout.splitlines()
    report = next(i for i, line in enumerate(lines) if line.startswith("build report: {"))
    assert lines[report + 1] == (
        "glossary omissions (not stored in the snapshot): citations=1 senses=1 terms=1"
    )
    assert lines[report + 2].startswith(f"wrote {output}: ")
    first, rerun = gateway.of_type(WriteGlossary)
    assert first.feedback is None and rerun.feedback is not None
    # The snapshot keeps the reduced glossary and the build report it always had.
    with TopicSnapshot.open(output) as snap:
        assert snap.glossary == []
        assert snap.build_report.model_dump_json() == lines[report].removeprefix("build report: ")
    with sqlite3.connect(output) as db:
        (meta,) = db.execute("SELECT group_concat(key || value) FROM corpus_meta").fetchone()
    db.close()
    assert "omission" not in meta


# Remote serving: `arkive-rag-remote` behind the bearer gate, fed by a digest-pinned object.

REMOTE_HOST = "arkive.example.test"
REMOTE_TOKEN = "fictional-token-0123456789abcdefghijklmnop"
AUTHORIZED = {
    "authorization": f"Bearer {REMOTE_TOKEN}",
    "accept": "application/json, text/event-stream",
}
SNAPSHOT_KEY = "snapshots/bathymetry.arkive.db"


@pytest.fixture(scope="module")
def remote_snapshot(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    root = tmp_path_factory.mktemp("remote")
    path = compile_snapshot(
        root,
        BATHYMETRY_CORPUS,
        pdfs={"p101-harbour-lidar/harbour-chart-memo.pdf": PDF_PAGES},
    )
    return path.read_bytes()


@pytest.fixture(scope="module")
def remote_catalog(
    remote_snapshot: bytes, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[TopicCatalog]:
    path = tmp_path_factory.mktemp("remote-catalog") / "bathymetry.arkive.db"
    path.write_bytes(remote_snapshot)
    with TopicCatalog([path]) as catalog:
        yield catalog


def _remote_app(catalog: TopicCatalog, limits: RequestLimits = DEFAULT_LIMITS) -> ASGIApp:
    server = create_mcp_server(catalog, change_notifications=False)
    return remote_app(server, PublicOrigin(REMOTE_HOST), REMOTE_TOKEN, limits)


def _rpc(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}


def _tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return _rpc("tools/call", {"name": name, "arguments": arguments})


async def _asgi_request(
    app: ASGIApp, method: str, path: str, headers: list[tuple[str, str]], query: bytes = b""
) -> Message:
    """One request straight through ASGI whose body must never be read; returns the response
    start message."""
    sent: list[Message] = []

    async def receive() -> Message:
        raise AssertionError("the request body was read")

    async def send(message: Message) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "query_string": query,
        "headers": [(name.encode(), value.encode()) for name, value in headers],
    }
    await app(scope, receive, send)
    return sent[0]


def test_remote_app_serves_the_tools_to_the_token_holder(remote_catalog: TopicCatalog) -> None:
    with TestClient(_remote_app(remote_catalog), base_url=f"https://{REMOTE_HOST}") as client:
        listed = client.post("/mcp", headers=AUTHORIZED, json=_rpc("tools/list"))
        grep = client.post(
            "/mcp",
            headers=AUTHORIZED,
            json=_tool_call("grep", {"topic": "bathymetry", "pattern": "330.9"}),
        )
        section = client.post(
            "/mcp",
            headers=AUTHORIZED,
            json=_tool_call(
                "read_section", {"topic": "bathymetry", "section_id": f"{CHART_MEMO}_sec_002"}
            ),
        )
        page = client.post(
            "/mcp",
            headers=AUTHORIZED,
            json=_tool_call(
                "view_page", {"topic": "bathymetry", "doc_id": CHART_MEMO, "page_number": 2}
            ),
        )
        stream = client.get("/mcp", headers=AUTHORIZED)
        slashed = client.post("/mcp/", headers=AUTHORIZED, json=_rpc("tools/list"))
        health = client.get("/healthz", headers={"host": "healthcheck.railway.app"})

    assert listed.headers["content-type"] == "application/json"
    assert len(listed.json()["result"]["tools"]) == 11
    matches = grep.json()["result"]["structuredContent"]["matches"]
    assert {m["doc_id"] for m in matches} == {CHART_MEMO, HARBOUR_MEMO}
    assert section.json()["result"]["structuredContent"]["markdown"] == (
        "# Outputs\n\nRaster estuary_2024_grid.tif"
    )
    caption, image = page.json()["result"]["content"]
    assert "page 2 of 2" in caption["text"] and image["mimeType"] == "image/webp"
    assert stream.status_code == 405
    # Only the exact path serves MCP; a near miss is not redirected to it.
    assert slashed.status_code == 404 and "location" not in slashed.headers
    assert (health.status_code, health.text) == (200, "ok")


MODERN_PROTOCOL = "2026-07-28"


def _modern_post(
    client: TestClient, method: str, params: dict[str, Any] | None = None
) -> dict[str, Any]:
    """One stateless 2026-07-28 request: the protocol envelope in `_meta` and its headers."""
    meta = {
        "io.modelcontextprotocol/protocolVersion": MODERN_PROTOCOL,
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    body = _rpc(method, {**(params or {}), "_meta": meta})
    headers = {**AUTHORIZED, "mcp-protocol-version": MODERN_PROTOCOL, "mcp-method": method}
    if method == "tools/call":
        headers["mcp-name"] = body["params"]["name"]
    if method == "resources/read":
        headers["mcp-name"] = body["params"]["uri"]
    reply = client.post("/mcp", headers=headers, json=body)
    assert reply.headers["content-type"].startswith("application/json")
    return reply.json()  # type: ignore[no-any-return]


def test_remote_server_offers_no_change_notifications_to_modern_clients(
    remote_snapshot: bytes, tmp_path: Path
) -> None:
    replies: dict[str, dict[str, Any]] = {}

    def modern_session(app: ASGIApp, port: int) -> None:
        with TestClient(app, base_url=f"https://{REMOTE_HOST}") as client:
            replies["discover"] = _modern_post(client, "server/discover")
            capabilities = replies["discover"]["result"]["capabilities"]
            # Checked before any listen request, so a server that would open a stream fails here.
            assert capabilities["tools"].get("listChanged") is not True
            replies["tools"] = _modern_post(client, "tools/list")
            replies["grep"] = _modern_post(
                client,
                "tools/call",
                {"name": "grep", "arguments": {"topic": "bathymetry", "pattern": "330.9"}},
            )
            replies["listen"] = _modern_post(
                client, "subscriptions/listen", {"notifications": {"toolsListChanged": True}}
            )

    serve_remote(
        _remote_settings(remote_snapshot, tmp_path),
        FakeObjectStore(remote_snapshot),
        modern_session,
    )

    capabilities = replies["discover"]["result"]["capabilities"]
    assert set(capabilities) == {"prompts", "resources", "tools"}
    for advertised in capabilities.values():
        assert advertised.get("listChanged") is not True and advertised.get("subscribe") is not True
    assert len(replies["tools"]["result"]["tools"]) == 11
    assert len(replies["grep"]["result"]["structuredContent"]["matches"]) == 2
    assert replies["listen"]["error"]["code"] == -32601


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/mcp"),
        ("GET", "/mcp"),
        ("DELETE", "/mcp"),
        ("OPTIONS", "/mcp"),
        ("PUT", "/unknown"),
        ("GET", "/healthz/"),
        ("HEAD", "/healthz"),
        ("POST", "/healthz"),
    ],
)
@pytest.mark.parametrize(
    ("authorization", "query"),
    [
        ([], b""),
        ([f"Bearer {REMOTE_TOKEN[:-1]}"], b""),
        ([f"Bearer {REMOTE_TOKEN}x"], b""),
        ([f"Basic {REMOTE_TOKEN}"], b""),
        ([f"Bearer {REMOTE_TOKEN}", f"Bearer {REMOTE_TOKEN}"], b""),
        ([], f"access_token={REMOTE_TOKEN}&token={REMOTE_TOKEN}".encode()),
    ],
    ids=["missing", "truncated", "extended", "basic", "duplicated", "query"],
)
def test_remote_app_rejects_unauthenticated_requests_before_reading_them(
    remote_catalog: TopicCatalog, method: str, path: str, authorization: list[str], query: bytes
) -> None:
    headers = [("host", REMOTE_HOST), *(("authorization", value) for value in authorization)]
    start = anyio.run(_asgi_request, _remote_app(remote_catalog), method, path, headers, query)

    assert start["status"] == 401
    assert (b"www-authenticate", b"Bearer") in start["headers"]


def test_remote_app_checks_host_origin_and_body_size_after_authentication(
    remote_catalog: TopicCatalog,
) -> None:
    limits = RequestLimits(max_request_bytes=4_096, max_in_flight=8)
    app = _remote_app(remote_catalog, limits)
    call = json.dumps(_rpc("tools/list")).encode()

    def chunked(size: int) -> Iterator[bytes]:
        yield call[:-1] + b" " * (size - len(call)) + call[-1:]

    with TestClient(app, base_url=f"https://{REMOTE_HOST}") as client:
        foreign_host = client.post("/mcp", headers={**AUTHORIZED, "host": "x.test"}, json={})
        unauthenticated_host = client.post("/mcp", headers={"host": "x.test"}, json={})
        foreign_origin = client.post(
            "/mcp", headers={**AUTHORIZED, "origin": "https://x.test"}, json=_rpc("tools/list")
        )
        own_origin = client.post(
            "/mcp",
            headers={**AUTHORIZED, "origin": f"https://{REMOTE_HOST}"},
            json=_rpc("tools/list"),
        )
        # A generator body goes out chunked, with no Content-Length to refuse it up front.
        within = client.post(
            "/mcp",
            headers={**AUTHORIZED, "content-type": "application/json"},
            content=chunked(4_096),
        )
        beyond = client.post(
            "/mcp",
            headers={**AUTHORIZED, "content-type": "application/json"},
            content=chunked(4_097),
        )

    assert (foreign_host.status_code, unauthenticated_host.status_code) == (421, 401)
    assert (foreign_origin.status_code, own_origin.status_code) == (403, 200)
    assert (within.status_code, beyond.status_code) == (200, 413)


@pytest.mark.parametrize(
    ("configured", "client_origin"),
    [
        (f"https://{REMOTE_HOST}:443", f"https://{REMOTE_HOST}"),
        (f"https://{REMOTE_HOST}:08443", f"https://{REMOTE_HOST}:8443"),
    ],
    ids=["default port", "zero-prefixed port"],
)
def test_remote_app_accepts_its_public_origin_as_clients_write_it(
    remote_catalog: TopicCatalog, configured: str, client_origin: str
) -> None:
    server = create_mcp_server(remote_catalog, change_notifications=False)
    app = remote_app(server, PublicOrigin.parse(configured), REMOTE_TOKEN, DEFAULT_LIMITS)
    call = _rpc("tools/list")

    # The client writes Host from the configured URL itself: no port for 443, digits as a number.
    with TestClient(app, base_url=configured) as client:
        statuses = [
            client.post("/mcp", headers=AUTHORIZED, json=call).status_code,
            client.post(
                "/mcp", headers={**AUTHORIZED, "origin": client_origin}, json=call
            ).status_code,
            client.post(
                "/mcp", headers={**AUTHORIZED, "host": f"{REMOTE_HOST}:9443"}, json=call
            ).status_code,
        ]

    assert statuses == [200, 200, 421]


def test_bearer_gate_refuses_requests_beyond_its_in_flight_limit() -> None:
    async def scenario() -> list[int]:
        with anyio.fail_after(10):
            return await requests()

    async def requests() -> list[int]:
        entered, release = anyio.Event(), anyio.Event()

        async def slow(scope: Any, receive: Any, send: Any) -> None:
            # Fails at once rather than waiting out the deadline when the gate lets a second
            # request in while the first still holds the only slot.
            assert release.is_set() or not entered.is_set(), "a request entered beyond the limit"
            entered.set()
            await release.wait()
            await PlainTextResponse("done")(scope, receive, send)

        gate = BearerGate(slow, REMOTE_TOKEN, max_in_flight=1)
        statuses: list[int] = []

        async def request() -> None:
            start = await _asgi_request(gate, "POST", "/mcp", list(AUTHORIZED.items()))
            statuses.append(start["status"])

        async with anyio.create_task_group() as group:
            group.start_soon(request)
            await entered.wait()
            await request()
            release.set()
        await request()
        return statuses

    assert anyio.run(scenario) == [503, 200, 200]


class FakeObjectStore:
    """Serves `data` under `SNAPSHOT_KEY` in 64 KiB chunks, optionally declaring another length
    or failing partway, and counts how often it is opened."""

    def __init__(
        self, data: bytes, *, declared: int | None = None, fail_at: int | None = None
    ) -> None:
        self.data, self.declared, self.fail_at = data, declared, fail_at
        self.opened = self.served = 0

    @contextmanager
    def stream(self, key: str) -> Iterator[ObjectStream]:
        assert key == SNAPSHOT_KEY
        self.opened += 1

        def chunks() -> Iterator[bytes]:
            for start in range(0, len(self.data), 65_536):
                if self.fail_at is not None and start >= self.fail_at:
                    raise SnapshotFetchError("connection reset")
                self.served += len(self.data[start : start + 65_536])
                yield self.data[start : start + 65_536]

        declared = len(self.data) if self.declared is None else self.declared
        yield ObjectStream(declared, chunks())


def _remote_settings(data: bytes, directory: Path, max_bytes: int = 10**8) -> RemoteSettings:
    return RemoteSettings(
        token=REMOTE_TOKEN,
        public_origin=PublicOrigin(REMOTE_HOST),
        storage=S3Location("https://s3.example.test", "auto", "bucket", "id", "secret"),
        pin=SnapshotPin(SNAPSHOT_KEY, hashlib.sha256(data).hexdigest(), max_bytes),
        snapshot_dir=directory,
        port=8000,
    )


class RecordingRunner:
    """Stands in for the listener: records each start and greps the served app once."""

    def __init__(self) -> None:
        self.matches: list[int] = []

    def __call__(self, app: ASGIApp, port: int) -> None:
        with TestClient(app, base_url=f"https://{REMOTE_HOST}") as client:
            reply = client.post(
                "/mcp",
                headers=AUTHORIZED,
                json=_tool_call("grep", {"topic": "bathymetry", "pattern": "330.9"}),
            )
        self.matches.append(len(reply.json()["result"]["structuredContent"]["matches"]))


def test_remote_startup_publishes_the_pinned_snapshot_and_reuses_it_without_the_store(
    remote_snapshot: bytes, tmp_path: Path
) -> None:
    settings = _remote_settings(remote_snapshot, tmp_path)
    runner = RecordingRunner()
    (tmp_path / ".arkive-download-crashed.partial").write_bytes(b"left by a crash")

    store = FakeObjectStore(remote_snapshot)
    serve_remote(settings, store, runner)
    serve_remote(settings, FakeObjectStore(b"must not be fetched"), runner)

    published = tmp_path / f"{settings.pin.sha256}.arkive.db"
    assert runner.matches == [2, 2]
    assert store.opened == 1
    assert [p.name for p in tmp_path.iterdir()] == [published.name]
    assert published.read_bytes() == remote_snapshot
    assert published.stat().st_mode & 0o777 == 0o600


# Linux's value, used when this Python build lacks the constant.
LINUX_POSIX_FADV_DONTNEED = 4


def _simulate_page_cache_advice(
    monkeypatch: pytest.MonkeyPatch, advise: Callable[..., None]
) -> None:
    """Replace `os.posix_fadvise` with `advise`, adding it and `POSIX_FADV_DONTNEED` when this
    Python build lacks them, so the advice paths run on any Linux Python."""
    monkeypatch.setattr(os, "posix_fadvise", advise, raising=False)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", LINUX_POSIX_FADV_DONTNEED)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", dontneed, raising=False)


@pytest.mark.skipif(sys.platform != "linux", reason="page cache advice is Linux-only")
def test_remote_startup_advises_dropping_the_snapshot_page_cache_before_serving(
    remote_snapshot: bytes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _remote_settings(remote_snapshot, tmp_path)
    events: list[object] = []
    descriptors: list[int] = []

    def advise(descriptor: int, offset: int, length: int, advice: int) -> None:
        descriptors.append(descriptor)
        events.append((os.fstat(descriptor).st_ino, offset, length, advice))

    def serve(app: ASGIApp, port: int) -> None:
        # Still open while serving: closing it would drop the catalog's SQLite locks.
        events.append(("served", os.fstat(descriptors[-1]).st_ino))

    _simulate_page_cache_advice(monkeypatch, advise)
    caplog.set_level(logging.INFO)
    for store in (FakeObjectStore(remote_snapshot), FakeObjectStore(b"must not be fetched")):
        serve_remote(settings, store, serve)
        with pytest.raises(OSError):
            os.fstat(descriptors[-1])

    # The whole published file, after the fresh download and again after the verified reuse.
    inode = (tmp_path / settings.pin.file_name).stat().st_ino
    whole_file = (inode, 0, 0, os.POSIX_FADV_DONTNEED)
    assert events == [whole_file, ("served", inode), whole_file, ("served", inode)]
    assert caplog.text.count("advised the kernel that its cached pages are not needed") == 2


@pytest.mark.skipif(sys.platform != "linux", reason="page cache advice is Linux-only")
@pytest.mark.parametrize(
    "case", ["second link", "advice refused", "not linux", "no posix_fadvise", "no DONTNEED"]
)
def test_remote_startup_serves_without_page_cache_advice_when_it_cannot_give_it(
    remote_snapshot: bytes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    settings = _remote_settings(remote_snapshot, cache)
    published = prepare_pinned_snapshot(settings.pin, FakeObjectStore(remote_snapshot), cache)
    advised: list[tuple[int, ...]] = []

    def advise(*arguments: int) -> None:
        advised.append(arguments)
        if case == "advice refused":
            raise OSError(errno.ESPIPE, os.strerror(errno.ESPIPE))

    _simulate_page_cache_advice(monkeypatch, advise)
    if case == "second link":
        os.link(published, tmp_path / "another-name.db")
    if case == "not linux":
        monkeypatch.setattr(sys, "platform", "darwin")
    if case == "no posix_fadvise":
        monkeypatch.delattr(os, "posix_fadvise")
    if case == "no DONTNEED":
        monkeypatch.delattr(os, "POSIX_FADV_DONTNEED")
    caplog.set_level(logging.INFO)
    started: list[int] = []

    serve_remote(settings, FakeObjectStore(b"must not be fetched"), lambda _, p: started.append(p))

    assert started == [8000]
    assert len(advised) == (1 if case == "advice refused" else 0)
    assert "advised the kernel" not in caplog.text
    warning = {
        "second link": "no page cache advice: the file has other links",
        "advice refused": f"no page cache advice: {os.strerror(errno.ESPIPE)}",
    }.get(case)
    if warning is None:
        assert "page cache" not in caplog.text
    else:
        assert warning in caplog.text
    assert str(tmp_path) not in caplog.text


def test_remote_log_keeps_startup_records_and_withholds_caller_input(
    remote_snapshot: bytes, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    replies: list[Any] = []

    def canary_requests(app: ASGIApp, port: int) -> None:
        with TestClient(app, base_url=f"https://{REMOTE_HOST}") as client:
            replies.append(
                client.post(
                    "/mcp",
                    headers=AUTHORIZED,
                    json=_tool_call("grep", {"topic": "topic-canary", "pattern": "x"}),
                )
            )
            replies.append(
                client.post("/mcp", headers={**AUTHORIZED, "host": "host-canary.test"}, json={})
            )
            replies.append(
                client.post(
                    "/mcp",
                    headers={**AUTHORIZED, "origin": "https://origin-canary.test"},
                    json=_rpc("tools/list"),
                )
            )
        try:
            raise ValueError("exception-canary")
        except ValueError:
            logging.getLogger("uvicorn.error").exception("Exception in ASGI application")

    stream = io.StringIO()
    handler = remote_log_handler(stream)
    root = logging.getLogger()
    caplog.set_level(logging.INFO)
    root.addHandler(handler)
    try:
        serve_remote(
            _remote_settings(remote_snapshot, tmp_path),
            FakeObjectStore(remote_snapshot),
            canary_requests,
        )
    finally:
        root.removeHandler(handler)

    logged = stream.getvalue()
    tool_error = replies[0].json()["result"]
    assert tool_error["isError"] and "topic-canary" in tool_error["content"][0]["text"]
    assert [reply.status_code for reply in replies[1:]] == [421, 403]
    # The dependencies did log the canaries; the remote handler passed none of them on.
    for canary in ("topic-canary", "host-canary", "origin-canary", "exception-canary"):
        assert canary in caplog.text
        assert canary not in logged
    assert "INFO arkive_rag.pinned_snapshot: snapshot " in logged
    assert "WARNING mcp.server.transport_security: message withheld" in logged
    assert "ERROR uvicorn.error: message withheld (ValueError)" in logged


@pytest.mark.parametrize(
    "case", ["digest mismatch", "declared oversize", "lying length", "short transfer", "reset"]
)
def test_remote_startup_fails_closed_on_a_bad_transfer(
    remote_snapshot: bytes, tmp_path: Path, case: str
) -> None:
    settings = _remote_settings(remote_snapshot, tmp_path, max_bytes=len(remote_snapshot))
    store = {
        "digest mismatch": FakeObjectStore(remote_snapshot[:-1] + b"\0"),
        "declared oversize": FakeObjectStore(remote_snapshot + b"\0"),
        "lying length": FakeObjectStore(remote_snapshot * 8, declared=10),
        "short transfer": FakeObjectStore(remote_snapshot[:65_536], declared=len(remote_snapshot)),
        "reset": FakeObjectStore(remote_snapshot, fail_at=65_536),
    }[case]
    runner = RecordingRunner()

    with pytest.raises(SnapshotFetchError):
        serve_remote(settings, store, runner)

    assert runner.matches == []
    assert list(tmp_path.iterdir()) == []
    # The byte limit holds while streaming, whatever length the store declared.
    assert store.served <= len(remote_snapshot) + 65_536


def test_remote_startup_refuses_pinned_bytes_that_are_not_a_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b"SQLite format 3\0 but nothing else"
    started: list[int] = []
    # Page cache advice follows a successful open, so a file the catalog refuses gets none.
    monkeypatch.setattr(os, "posix_fadvise", lambda *_: pytest.fail("advised"), raising=False)

    with pytest.raises(SnapshotIntegrityError):
        serve_remote(
            _remote_settings(data, tmp_path),
            FakeObjectStore(data),
            lambda app, port: started.append(port),
        )

    assert started == []


def test_remote_startup_never_serves_a_copy_that_differs_from_the_pin(
    remote_snapshot: bytes, tmp_path: Path
) -> None:
    settings = _remote_settings(remote_snapshot, tmp_path)
    runner = RecordingRunner()
    serve_remote(settings, FakeObjectStore(remote_snapshot), runner)
    published = tmp_path / f"{settings.pin.sha256}.arkive.db"
    published.write_bytes(remote_snapshot[:-1] + b"\0")

    # A corrupted local copy is fetched again; when the store fails, nothing is served.
    with pytest.raises(SnapshotFetchError):
        serve_remote(settings, FakeObjectStore(remote_snapshot, fail_at=0), runner)
    assert list(tmp_path.iterdir()) == []
    refetch = FakeObjectStore(remote_snapshot)
    serve_remote(settings, refetch, runner)
    # A new pin with an unreachable object does not fall back to the copy already on disk.
    with pytest.raises(SnapshotFetchError):
        serve_remote(
            _remote_settings(remote_snapshot + b"\0", tmp_path),
            FakeObjectStore(remote_snapshot, fail_at=0),
            runner,
        )

    assert (refetch.opened, runner.matches) == (1, [2, 2])
    assert published.read_bytes() == remote_snapshot


REMOTE_ENV = {
    "ARKIVE_MCP_TOKEN": REMOTE_TOKEN,
    "ARKIVE_PUBLIC_URL": f"https://{REMOTE_HOST}",
    "ARKIVE_S3_ENDPOINT": "https://s3.example.test",
    "ARKIVE_S3_REGION": "auto",
    "ARKIVE_S3_BUCKET": "fictional-bucket",
    "ARKIVE_S3_KEY": SNAPSHOT_KEY,
    "ARKIVE_S3_ACCESS_KEY_ID": "fictional-key-id",
    "ARKIVE_S3_SECRET_ACCESS_KEY": "fictional-secret-key",
    "ARKIVE_SNAPSHOT_SHA256": "a" * 64,
}


SKILL_NAMES = ("café-notes", "field-review")
SKILL_URLS = [
    "https://github.com/example/workflows/tree/main/.apm%2Fskills%2Fcaf%C3%A9-notes",
    "https://raw.githubusercontent.com/example/workflows/main/.apm/skills/field-review/SKILL.md",
]


def _skill_content(name: str, revision: str) -> dict[str, bytes]:
    return {
        "SKILL.md": (
            f"---\r\nname: {name}\r\ndescription: Review notes\r\n"
            f"extra: [1, false, on, 2026-12-10, 0o17, 017, ~]\r\n---\r\nReview {revision}.\r\n"
        ).encode(),
        "references/café.md": f"\ufeff{name}: {revision}\r\n".encode(),
        "assets/sample.md.gz": gzip.compress(revision.encode(), mtime=0),
    }


class PublicSkillRepo:
    def __init__(self) -> None:
        self.head = "a" * 40
        self.requests: list[str] = []

    def reply(self, request: httpx2.Request) -> httpx2.Response:
        assert "authorization" not in request.headers and "cookie" not in request.headers
        url = request.url
        self.requests.append(str(url))
        if url.host == "api.github.com" and url.path.startswith(
            "/repos/example/workflows/commits/"
        ):
            ref = url.raw_path.decode().removeprefix("/repos/example/workflows/commits/")
            refs = {
                "main": self.head,
                "v1": "a" * 40,
                "tags%2Fv1": "b" * 40,
                f"heads%2F{'c' * 40}": "a" * 40,
                "v1%2Bbuild": "b" * 40,
            }
            assert ref in refs or re.fullmatch("[0-9a-fA-F]{40}", ref), ref
            revision = refs.get(ref, ref)
            self.head = "b" * 40  # Branch moves before the file list is fetched.
            return httpx2.Response(200, content=revision.encode())
        if url.host == "api.github.com":
            revision = url.path.removeprefix("/repos/example/workflows/git/trees/")
            assert revision in {"a" * 40, "b" * 40} and url.query == b"recursive=1"
            tree = []
            for name in SKILL_NAMES:
                for path, data in _skill_content(name, revision).items():
                    sha = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                    tree.append(
                        {
                            "path": f".apm/skills/{name}/{path}",
                            "sha": sha,
                            "size": len(data),
                            "type": "blob",
                            "mode": "100644",
                        }
                    )
            return httpx2.Response(200, json={"tree": tree, "truncated": False})
        assert url.host == "raw.githubusercontent.com"
        _, _, revision, _, _, name, path = url.path.lstrip("/").split("/", 6)
        assert revision in {"a" * 40, "b" * 40}
        return httpx2.Response(200, content=_skill_content(name, revision)[path])


def _check_skill_resources(client: TestClient, entry: dict[str, Any], revision: str) -> None:
    name = entry["frontmatter"]["name"]
    assert entry["frontmatter"] == {
        "name": name,
        "description": "Review notes",
        "extra": [1, False, "on", "2026-12-10", 15, 17, None],
    }
    expected = _skill_content(name, revision)
    base = f"skill://{quote(name)}/"
    assert entry["uri"] == base + "SKILL.md"
    assert len(entry["resources"]) == len(expected)
    for item in entry["resources"]:
        path = item["uri"].removeprefix(base).replace("caf%C3%A9", "café")
        data = expected.pop(path)
        assert item["digest"] == "sha256:" + hashlib.sha256(data).hexdigest()
        assert item["size"] == len(data)
        read = _modern_post(client, "resources/read", {"uri": item["uri"]})
        (content,) = read["result"]["contents"]
        assert content["uri"] == item["uri"]
        if path.endswith(".gz"):
            assert content["mimeType"] == "application/octet-stream"
            assert base64.b64decode(content["blob"], validate=True) == data
        else:
            assert content["text"].encode() == data


def test_github_skills_remain_pinned_until_restart(
    remote_snapshot: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = PublicSkillRepo()

    async def github(transport: Any, request: httpx2.Request) -> httpx2.Response:
        return repo.reply(request)

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", github)
    a, b, c = "a" * 40, "b" * 40, "c" * 40
    folder = "https://github.com/example/workflows/{}/{}/.apm/skills/{}"
    for (survey, field), resolutions, urls in [
        ((a, a), 1, SKILL_URLS),
        ((b, b), 1, SKILL_URLS),  # A restart resolves the same branch URL again.
        ((a, a), 1, [url.replace("/main/", "/v1/") for url in SKILL_URLS]),
        (
            (a, a),
            1,
            [
                url.replace("main", a).replace("/tree/", "/blob/")
                + ("/SKILL.md" if "/tree/" in url else "")
                for url in SKILL_URLS
            ],
        ),
        # A tag-qualified link does not change what a bare ref of the same name selects.
        (
            (a, b),
            2,
            [
                SKILL_URLS[0].replace("/main/", "/v1/"),
                SKILL_URLS[1].replace("/main/", "/refs/tags/v1/"),
            ],
        ),
        # A qualified branch named like a SHA is a branch, not a pin; '+' may be literal.
        (
            (b, a),
            2,
            [
                folder.format("tree", "v1+build", "café-notes/"),
                folder.format("raw", f"refs/heads/{c}", "field-review/SKILL.md"),
            ],
        ),
        (
            (b, b),
            1,
            [
                folder.format("tree", "v1+build", "café-notes"),
                folder.format("blob", "v1%2Bbuild", "field-review/SKILL.md"),
            ],
        ),
    ]:
        revision = {"café-notes": survey, "field-review": field}
        settings = RemoteSettings.from_environ(
            {
                **REMOTE_ENV,
                "ARKIVE_SKILL_URLS": json.dumps(urls),
                "ARKIVE_SNAPSHOT_DIR": str(tmp_path),
                "ARKIVE_SNAPSHOT_SHA256": hashlib.sha256(remote_snapshot).hexdigest(),
            }
        )
        repo.requests.clear()

        def check(app: ASGIApp, port: int, revision: dict[str, str] = revision) -> None:
            with TestClient(app, base_url=f"https://{REMOTE_HOST}") as client:
                discover = _modern_post(client, "server/discover")["result"]
                assert discover["capabilities"]["extensions"] == {
                    "io.modelcontextprotocol/skills": {}
                }
                assert "resources" in discover["capabilities"]
                listing = _modern_post(client, "skills/list")["result"]
                assert [s["frontmatter"]["name"] for s in listing["skills"]] == sorted(SKILL_NAMES)
                for entry in listing["skills"]:
                    _check_skill_resources(client, entry, revision[entry["frontmatter"]["name"]])
                    assert entry["uri"] in discover["instructions"]
                    get = _modern_post(client, "skills/get", {"uri": entry["uri"]})["result"]
                    assert get["skill"] == entry
                    for result in (get, listing):
                        assert (result["resultType"], result["ttlMs"], result["cacheScope"]) == (
                            "complete",
                            0,
                            "private",
                        )
                unknown = _modern_post(client, "skills/get", {"uri": "skill://missing/SKILL.md"})
                assert unknown["error"]["code"] == -32602
                legacy = client.post("/mcp", headers=AUTHORIZED, json=_rpc("resources/list"))
                resources = legacy.json()["result"]["resources"]
                assert len(resources) == 6
                assert sorted(
                    (r["name"], r["description"]) for r in resources if "description" in r
                ) == [(name, "Review notes") for name in sorted(SKILL_NAMES)]
                denied = client.post("/mcp", json=_rpc("resources/read", {"uri": entry["uri"]}))
                assert denied.status_code == 401

        serve_remote(settings, FakeObjectStore(remote_snapshot), check)
        # One commit resolution and one tree per distinct ref, then six files.
        assert len(repo.requests) == 2 * resolutions + 6


def test_local_skill_snapshot_via_installed_cli(
    remote_catalog: TopicCatalog, tmp_path: Path
) -> None:
    roots = [tmp_path / name for name in SKILL_NAMES]
    args = ["serve", str(remote_catalog.snapshots[0].path)]
    for root in roots:
        for path, data in _skill_content(root.name, "local").items():
            file = root / path
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_bytes(data)
        args.extend(["--skill", str(root)])

    async def read() -> None:
        params = StdioServerParameters(
            command=str(ARKIVE_RAG), args=args, env=CHILD_ENV, cwd=tmp_path
        )
        async with Client(params) as client:
            for root in roots:
                (root / "SKILL.md").unlink()
                result = await client.read_resource(f"skill://{quote(root.name)}/SKILL.md")
                (content,) = result.contents
                assert (
                    hasattr(content, "text")
                    and content.text.encode() == _skill_content(root.name, "local")["SKILL.md"]
                )

    anyio.run(read)


@pytest.mark.parametrize(
    "invalid", ["duplicate", "symlink", "missing", "wrong-name", "uppercase", "yaml", "oversized"]
)
def test_cli_refuses_incomplete_skills(
    remote_catalog: TopicCatalog, tmp_path: Path, invalid: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "survey-notes"
    root.mkdir()
    file = root / "SKILL.md"
    file.write_bytes(_skill_content(root.name, "local")["SKILL.md"])
    args = ["serve", str(remote_catalog.snapshots[0].path), "--skill", str(root)]
    match invalid:
        case "duplicate":
            args.extend(["--skill", str(root)])
        case "symlink":
            (root / "reference").symlink_to(tmp_path)
        case "missing":
            file.unlink()
        case "wrong-name":
            file.write_bytes(_skill_content("another-name", "local")["SKILL.md"])
        case "uppercase":
            upper = root.rename(tmp_path / "Survey-notes")
            (upper / "SKILL.md").write_bytes(_skill_content(upper.name, "local")["SKILL.md"])
            args[-1] = str(upper)
        case "oversized":
            with (root / "asset").open("wb") as output:
                output.truncate(16 * 1024**2 + 1)
        case "yaml":
            file.write_bytes(
                b"---\nname: survey-notes\nname: survey-notes\ndescription: review\n---\n"
            )
    monkeypatch.setattr(MCPServer, "run", lambda *_: None)
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1 and "error:" in result.stderr
    if invalid == "uppercase":
        assert "invalid skill directory name" in result.stderr


@pytest.mark.parametrize("status", [302, 404, 429])
def test_unavailable_github_skill_prevents_startup(
    remote_snapshot: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    async def refuse(transport: Any, request: httpx2.Request) -> httpx2.Response:
        assert request.url.host == "api.github.com"
        return httpx2.Response(status, headers={"Location": "https://elsewhere.example/"})

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", refuse)
    settings = RemoteSettings.from_environ(
        {
            **REMOTE_ENV,
            "ARKIVE_SKILL_URLS": json.dumps(SKILL_URLS),
            "ARKIVE_SNAPSHOT_DIR": str(tmp_path),
            "ARKIVE_SNAPSHOT_SHA256": hashlib.sha256(remote_snapshot).hexdigest(),
        }
    )
    with pytest.raises(ArkiveError, match=f"HTTP {status}"):
        serve_remote(settings, FakeObjectStore(remote_snapshot), lambda *_: pytest.fail("started"))


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("partial", "truncated"),
        ("link", "symlink"),
        ("length", "byte limit"),
        ("blob", "does not match"),
        ("absent", "no root SKILL.md"),
        ("pin", "requested commit SHA"),
    ],
)
def test_invalid_git_tree_prevents_startup(
    remote_catalog: TopicCatalog, monkeypatch: pytest.MonkeyPatch, fault: str, message: str
) -> None:
    repo = PublicSkillRepo()

    async def damaged(transport: Any, request: httpx2.Request) -> httpx2.Response:
        reply = repo.reply(request)
        if fault == "pin" and "/commits/" in request.url.path:
            return httpx2.Response(200, content=b"b" * 40)
        if "/git/trees/" not in request.url.path:
            return reply
        tree = reply.json()
        entry = tree["tree"][0]
        match fault:
            case "partial":
                tree["truncated"] = True
            case "link":
                entry["mode"] = "120000"
            case "length":
                entry["size"] -= 1
            case "blob":
                entry["sha"] = "0" * 40
            case "absent":
                tree["tree"].remove(entry)
        return httpx2.Response(200, json=tree)

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", damaged)
    monkeypatch.setattr(MCPServer, "run", lambda *_: None)
    args = ["serve", str(remote_catalog.snapshots[0].path), "--skill", SKILL_URLS[0]]
    if fault == "pin":
        args[-1] = SKILL_URLS[0].replace("/main/", f"/{'A' * 40}/")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1 and message in result.stderr


@pytest.mark.parametrize(
    ("url", "selected"),
    [
        ("https://github.com/Example/Repo/tree/main", ("example/repo", "main", "")),
        ("https://github.com/example/repo/tree/main/", ("example/repo", "main", "")),
        ("https://github.com/example/repo/blob/main/SKILL.md", ("example/repo", "main", "")),
        (
            "https://github.com/example/repo/tree/main/.apm%2Fskills%2Fdesign-precedents/",
            ("example/repo", "main", ".apm/skills/design-precedents"),
        ),
        (
            "https://github.com/example/repo/raw/refs/heads/main/a/SKILL.md",
            ("example/repo", "refs/heads/main", "a"),
        ),
        (
            "https://raw.githubusercontent.com/example/repo/refs/tags/v1%2B2/a/b/SKILL.md",
            ("example/repo", "refs/tags/v1+2", "a/b"),
        ),
    ],
)
def test_github_skill_urls_select_one_ref_and_directory(
    url: str, selected: tuple[str, str, str]
) -> None:
    skill = GitHubSkill.parse(url)
    assert (skill.repo, skill.ref, skill.directory) == selected


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ARKIVE_SKILL_URLS", "not json"),
        ("ARKIVE_SKILL_URLS", '["/tmp/canary"]'),
        ("ARKIVE_SKILL_URLS", '["https://canary@example.org/sample/repo/tree/main/root"]'),
        ("ARKIVE_SKILL_URLS", '["https://github.com/example/test/tree/main/%2E%2E/root"]'),
        ("ARKIVE_SKILL_URLS", '["https://github.com/example/test/blob/main//SKILL.md"]'),
        ("ARKIVE_SKILL_URLS", '["https://github.com/example/test/tree/main//"]'),
        ("ARKIVE_SKILL_URLS", '["https://github.com/example/test/tree/a%2Fb/root"]'),
        ("ARKIVE_SKILL_URLS", '["https://github.com/example/test/tree/a%0Ab/root"]'),
        ("ARKIVE_SKILL_URLS", '["https://github.com/example/test/tree/../root"]'),
        ("ARKIVE_SKILL_URLS", '["https://www.github.com/example/test/tree/main/root"]'),
        ("ARKIVE_MCP_TOKEN", "short-token"),
        ("ARKIVE_MCP_TOKEN", "fictional token with spaces 0123456789"),
        ("ARKIVE_PUBLIC_URL", f"http://{REMOTE_HOST}"),
        ("ARKIVE_PUBLIC_URL", f"https://{REMOTE_HOST}/mcp"),
        ("ARKIVE_PUBLIC_URL", f"https://{REMOTE_HOST}:canary"),
        ("ARKIVE_PUBLIC_URL", f"https://{REMOTE_HOST}:0"),
        ("ARKIVE_S3_ENDPOINT", "http://s3.example.test"),
        ("ARKIVE_S3_ENDPOINT", "https://canary-id:canary-secret@s3.example.test"),
        ("ARKIVE_S3_ENDPOINT", "https://s3.example.test/?canary=1"),
        ("ARKIVE_S3_ENDPOINT", "https://s3.example.test/#canary"),
        ("ARKIVE_S3_ENDPOINT", "https://s3.example.test/canary-bucket"),
        ("ARKIVE_S3_ENDPOINT", "https://:9000"),
        ("ARKIVE_S3_ENDPOINT", "https://s3.example.test:"),
        ("ARKIVE_S3_ENDPOINT", "https://s3.example.test:99999"),
        ("ARKIVE_S3_ENDPOINT", "https://s3.example.test:\u00b9"),
        ("ARKIVE_S3_ENDPOINT", "https://[canary"),
        ("ARKIVE_S3_KEY", ""),
        ("ARKIVE_SNAPSHOT_SHA256", "A" * 64),
        ("ARKIVE_SNAPSHOT_MAX_BYTES", "0"),
        ("ARKIVE_SNAPSHOT_MAX_BYTES", "\u00b2"),
        ("ARKIVE_SNAPSHOT_MAX_BYTES", "9" * 5000),
        ("PORT", "70000"),
        ("PORT", "+8000"),
    ],
)
def test_remote_settings_reject_unsafe_configuration(name: str, value: str) -> None:
    with pytest.raises(ArkiveError, match=name) as refused:
        RemoteSettings.from_environ({**REMOTE_ENV, name: value})

    # A refused value is never echoed: a malformed URL may carry credentials.
    assert "canary" not in str(refused.value)


def test_remote_settings_keep_credentials_out_of_their_representation() -> None:
    settings = RemoteSettings.from_environ(
        {
            **REMOTE_ENV,
            "ARKIVE_S3_ENDPOINT": "https://S3.Example.test:09000/",
            "ARKIVE_SNAPSHOT_DIR": "/data",
            "PORT": "8080",
        }
    )

    assert (settings.public_origin.origin, settings.port) == (f"https://{REMOTE_HOST}", 8080)
    assert settings.storage.endpoint == "https://s3.example.test:9000"
    assert settings.snapshot_dir == Path("/data")
    assert settings.pin.max_bytes == 1024**3
    assert REMOTE_TOKEN not in repr(settings) and "fictional-secret-key" not in repr(settings)


def _run_installed_remote(cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(ARKIVE_RAG.with_name("arkive-rag-remote"))],
        capture_output=True,
        text=True,
        timeout=60,
        env={**CHILD_ENV, **env},
        cwd=cwd,
        check=False,
    )


def test_installed_remote_server_reads_no_env_file(tmp_path: Path) -> None:
    # Were the file read, its valid token would pass and its bad digest would be reported.
    dotenv = {**REMOTE_ENV, "ARKIVE_SNAPSHOT_SHA256": "A" * 64}
    (tmp_path / ".env").write_text(
        "".join(f"{name}={value}\n" for name, value in dotenv.items()), encoding="utf-8"
    )
    result = _run_installed_remote(tmp_path, {})

    assert result.returncode == 1
    assert "ARKIVE_MCP_TOKEN must be" in result.stderr


@pytest.mark.parametrize("case", ["invalid metadata", "missing directory", "not a regular file"])
def test_installed_remote_server_reports_startup_refusals_without_paths_or_contents(
    remote_snapshot: bytes, tmp_path: Path, case: str
) -> None:
    # Each case fails before the store is asked for anything, so no network call is made.
    directory = tmp_path / "canary-directory"
    directory.mkdir()
    sha256 = "a" * 64
    if case == "invalid metadata":
        # A cached copy whose digest matches its pin, so it is reused and then opened.
        copy = tmp_path / "copy.arkive.db"
        copy.write_bytes(remote_snapshot)
        with sqlite3.connect(copy) as db:
            db.execute("UPDATE corpus_meta SET value = 'canary' WHERE key = 'embedding_dimensions'")
        db.close()
        sha256 = hashlib.sha256(copy.read_bytes()).hexdigest()
        copy.rename(directory / f"{sha256}.arkive.db")
        expected = "error: the pinned object is not a snapshot this Arkive version can serve"
    elif case == "missing directory":
        directory.rmdir()
        expected = "error: the snapshot directory does not exist"
    else:
        (directory / f"{sha256}.arkive.db").mkdir()
        expected = f"error: {sha256}.arkive.db in the snapshot directory exists and is not a"
    env = {**REMOTE_ENV, "ARKIVE_SNAPSHOT_SHA256": sha256, "ARKIVE_SNAPSHOT_DIR": str(directory)}
    result = _run_installed_remote(tmp_path, env)

    assert result.returncode == 1
    assert expected in result.stderr
    assert "serving on port" not in result.stderr
    assert "canary" not in result.stderr and "Traceback" not in result.stderr


def test_installed_remote_server_reports_unexpected_failures_without_details(
    tmp_path: Path,
) -> None:
    # A directory where leftover partial downloads are removed cannot be unlinked, whatever
    # the user, so startup fails before the store with an OSError naming the path.
    directory = tmp_path / "canary-directory"
    (directory / ".arkive-download-canary.partial").mkdir(parents=True)
    result = _run_installed_remote(tmp_path, {**REMOTE_ENV, "ARKIVE_SNAPSHOT_DIR": str(directory)})

    assert result.returncode == 1
    assert result.stderr.strip().endswith("error: stopped by an unexpected IsADirectoryError")
    assert "canary" not in result.stderr and "Traceback" not in result.stderr


def test_s3_object_store_uses_only_its_own_credentials_and_hides_them_in_errors(
    remote_snapshot: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AWS_PROFILE", "profile-that-does-not-exist")
    settings = _remote_settings(remote_snapshot, tmp_path)
    store = S3ObjectStore.connect(settings.storage)
    stubber = Stubber(store._client)
    stubber.add_response(
        "get_object",
        {
            "Body": StreamingBody(io.BytesIO(remote_snapshot), len(remote_snapshot)),
            "ContentLength": len(remote_snapshot),
        },
        {"Bucket": "bucket", "Key": SNAPSHOT_KEY},
    )
    stubber.add_client_error("get_object", "NoSuchKey", "The specified key does not exist.")
    stubber.add_client_error(
        "get_object", "CanaryCode", "canary text chosen by the service", http_status_code=418
    )

    with stubber:
        path = prepare_pinned_snapshot(settings.pin, store, tmp_path)
        path.unlink()
        with pytest.raises(SnapshotFetchError) as missing:
            prepare_pinned_snapshot(settings.pin, store, tmp_path)
        with pytest.raises(SnapshotFetchError) as refused:
            prepare_pinned_snapshot(settings.pin, store, tmp_path)

    assert str(missing.value).endswith("the object does not exist (NoSuchKey)")
    assert str(refused.value).endswith("refused the request with HTTP status 418")
    assert "canary" not in str(refused.value).lower() and missing.value.__cause__ is None
    assert list(tmp_path.iterdir()) == []


CANARY_URL = "https://canary-id:canary-secret@s3.example.test/canary?X-Amz-Signature=canary"


class FailingS3Client:
    """A botocore client stand-in whose `get_object`, or the body it returns, raises."""

    def __init__(self, on_request: Exception | None, on_read: Exception | None) -> None:
        self.on_request, self.on_read = on_request, on_read

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if self.on_request is not None:
            raise self.on_request
        on_read = self.on_read

        class Body:
            def iter_chunks(self, size: int) -> Iterator[bytes]:
                yield b"partial"
                assert on_read is not None
                raise on_read

            def close(self) -> None:
                pass

        return {"Body": Body(), "ContentLength": 100}


@pytest.mark.parametrize(
    ("on_request", "on_read", "expected"),
    [
        (EndpointConnectionError(endpoint_url=CANARY_URL), None, "cannot be reached"),
        (ConnectTimeoutError(endpoint_url=CANARY_URL), None, "timed out"),
        (SSLError(endpoint_url=CANARY_URL, error="canary"), None, "TLS connection"),
        (None, ReadTimeoutError(endpoint_url=CANARY_URL), "transfer failed: the storage endpoint"),
        (None, ResponseStreamingError(error="canary"), "(ResponseStreamingError)"),
    ],
)
def test_s3_object_store_reports_failures_by_category_without_their_text(
    tmp_path: Path, on_request: Exception | None, on_read: Exception | None, expected: str
) -> None:
    store = S3ObjectStore(FailingS3Client(on_request, on_read), "bucket")
    pin = SnapshotPin(SNAPSHOT_KEY, "a" * 64, 1000)

    with pytest.raises(SnapshotFetchError) as refused:
        prepare_pinned_snapshot(pin, store, tmp_path)

    assert expected in str(refused.value)
    assert "canary" not in str(refused.value)
    assert refused.value.__suppress_context__ and refused.value.__cause__ is None


def test_s3_object_store_setup_failure_names_only_the_settings() -> None:
    location = S3Location("https://s3.example.test", "canary region!", "bucket", "id", "secret")

    with pytest.raises(ArkiveError, match="ARKIVE_S3_REGION") as refused:
        S3ObjectStore.connect(location)

    assert "canary" not in str(refused.value)
