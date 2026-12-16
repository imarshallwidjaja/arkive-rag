from __future__ import annotations

import hashlib
import itertools
import json
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import wait
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import BaseModel

from arkive_rag import induction
from arkive_rag.compiler import (
    MappedCorpus,
    assemble_sections,
    compile_corpus,
    encode_page_image,
    parse_markdown_blocks,
)
from arkive_rag.induction import (
    EVIDENCE_WINDOW_CHARS,
    FEEDBACK_BATCH_CHARS,
    MAX_CURATOR_NOTES_PROMPT_CHARS,
    MAX_GUIDE_TEXT_CHARS,
    MAX_PROMPT_CHARS,
    MAX_VERSION_COMPONENT_DOCS,
    MAX_VERSION_PARTNERS,
    VERSION_COMMON_POSTING,
    CanonicaliseFacets,
    CanonicaliseTypes,
    Checked,
    CorpusView,
    ExtractFeedbackLessons,
    InductionExecutor,
    OrganiseCorpus,
    PartitionVersions,
    TypeLabel,
    WriteGlossary,
    WriteGuide,
    canonical_aliases,
    check_facets,
    check_types,
    generate_checked,
    induce,
    term_clusters,
)
from arkive_rag.llm import BuildCache, StructuredRequest
from arkive_rag.models import (
    ArkiveError,
    CanonicalTypeDraft,
    ChunkKind,
    ChunkPiece,
    CompiledCorpus,
    CorpusDocument,
    CuratorNote,
    DocumentDate,
    DocumentReading,
    DocumentRoleDraft,
    Facet,
    FacetCanonicalisationDraft,
    FacetDraft,
    FacetGroupDraft,
    FacetGroupingDraft,
    FacetValue,
    FacetValueDraft,
    FeedbackLessonDraft,
    FeedbackLessonsDraft,
    GlossaryDraft,
    GlossaryEntryDraft,
    GlossaryOmissions,
    LocatedAttribute,
    ObservationCard,
    OrganisationDraft,
    ProposedVersionFamily,
    ProviderError,
    ReadSection,
    RejectedOutputError,
    RenderedPage,
    SenseDraft,
    TermObservation,
    TypeCanonicalisationDraft,
    VersionPartitionDraft,
    document_id,
)
from tests.support import (
    BATHYMETRY_CORPUS,
    ESTUARY_PROPOSAL,
    HARBOUR_MEMO,
    HOUSE_DISCLOSURE,
    LOYALTY_BRIEF,
    MARKETING_CORPUS,
    SPRING_BRIEF,
    SPRING_REVIEW,
    FakeGateway,
    ScriptedOpenAI,
    decision_body,
    sec,
    structured_body,
)


def compile_files(
    root: Path, files: dict[str, str], gateway: FakeGateway | None = None
) -> CompiledCorpus:
    """Compile on one worker, so scripted responses meet requests in submission order."""
    for rel_path, text in files.items():
        (root / rel_path).parent.mkdir(parents=True, exist_ok=True)
        (root / rel_path).write_text(text, encoding="utf-8")
    return compile_corpus(root, gateway or FakeGateway(), topic="t", title="T", max_concurrency=1)


def facets_by_doc(corpus: CompiledCorpus) -> dict[str, dict[str, tuple[str, ...]]]:
    return {d.rel_path: d.facets for d in corpus.documents}


def reading(
    markdowns: Sequence[str],
    terms: Sequence[TermObservation] = (),
    *,
    title: str = "Memo",
    deliverable_type: str = "memorandum",
    summary: str = "Memo.",
    date: str | None = None,
    sha256: str | None = None,
    attributes: Sequence[LocatedAttribute] = (),
    headings: Sequence[str] | None = None,
) -> DocumentReading:
    """A reading whose source hash, unless given, is that of its text and title: readings that
    differ are different files, and the same text is the same bytes."""
    source = repr((tuple(markdowns), title, tuple(headings or ()))).encode()
    return DocumentReading(
        sha256=sha256 or hashlib.sha256(source).hexdigest(),
        format="md",
        is_curator_note=False,
        sections=tuple(
            ReadSection(
                ordinal=i,
                heading_path=headings[i - 1] if headings else f"Part {i}",
                level=1,
                page_start=1,
                page_end=1,
                markdown=markdown,
                pieces=(),
            )
            for i, markdown in enumerate(markdowns, start=1)
        ),
        pages=(),
        card=ObservationCard(
            title=title,
            doc_date=date,
            deliverable_type=deliverable_type,
            summary=summary,
            attributes=tuple(attributes),
            terms=tuple(terms),
        ),
        date=None if date is None else DocumentDate(iso=date, basis="printed"),
        discarded_quotes=0,
    )


def view_of(*docs: tuple[str, DocumentReading]) -> CorpusView:
    """Documents in argument order, which must be path order."""
    return CorpusView(tuple(CorpusDocument(document_id(p), p, r) for p, r in docs))


def prompt_chars(request: Any) -> int:
    return len(request.instructions) + len(request.text())


# Validate and retry.


def test_generate_checked_reruns_once_naming_the_rejections_then_raises() -> None:
    feedbacks: list[str | None] = []

    def produce(feedback: str | None) -> int:
        feedbacks.append(feedback)
        return len(feedbacks)

    def accept_second(value: int) -> Checked[int]:
        return Checked.accept(value) if value == 2 else Checked.reject(["too early"])

    assert generate_checked("probe", produce, accept_second) == 2
    assert feedbacks[0] is None and feedbacks[1] is not None and "- too early" in feedbacks[1]

    feedbacks.clear()
    with pytest.raises(RejectedOutputError, match="probe still rejected after one rerun: never"):
        generate_checked("probe", produce, lambda value: Checked.reject(["never"]))
    assert len(feedbacks) == 2

    # A reduced result is accepted only after the rerun.
    feedbacks.clear()
    reduced = generate_checked("probe", produce, lambda v: Checked.reduce(["lost one"], v * 10))
    assert (reduced, len(feedbacks)) == (20, 2)


def test_guide_citation_rerun_lists_only_the_tried_documents_tokens_then_raises(
    tmp_path: Path,
) -> None:
    files = {
        "p1/memo.md": "# Results\n\nSeagrass mapped.",
        "p1/AGENTS.md": "# Note\n\nDraft.",
        "p2/other.md": "# Other\n\nKelp mapped.\n\n## More\n\nStill kelp.",
    }
    memo, note = document_id("p1/memo.md"), document_id("p1/AGENTS.md")
    valid = f"[{memo}:{sec('p1/memo.md')}]"
    gateway = FakeGateway(guide_script=[f"See [{memo}:bad_sec].", f"See {valid}."])

    corpus = compile_files(tmp_path / "ok", files, gateway)

    assert corpus.guide_markdown == f"See {valid}."
    first, rerun = gateway.of_type(WriteGuide)
    assert first.feedback is None and rerun.feedback is not None
    assert f"[{memo}:bad_sec]" in rerun.feedback and valid in rerun.feedback
    # Only the document the guide tried to cite: never every section of the corpus.
    assert document_id("p2/other.md") not in rerun.feedback
    # The curator note is not citable: citing it names no known document, so the rerun shows
    # sample catalog tokens instead.
    note_token = f"[{note}:{sec('p1/AGENTS.md')}]"
    stubborn = FakeGateway(guide_script=[f"See {note_token}.", f"Still {note_token}."])
    with pytest.raises(RejectedOutputError, match=re.escape(note_token)):
        compile_files(tmp_path / "bad", files, stubborn)
    feedback = stubborn.of_type(WriteGuide)[1].feedback
    assert feedback is not None and "unknown documents; valid tokens include" in feedback
    assert valid in feedback


@pytest.mark.parametrize(
    ("filler", "measured"),
    [
        # 9,000 three-byte characters: 27,000 bytes, which `get_topic_guide` could not serve.
        ("\u6587" * 9_000, "(27042 bytes as a JSON string)"),
        # 4,000 control characters are 4,000 UTF-8 bytes but 24,000 as JSON escapes.
        ("\u0001" * 4_000, "(24042 bytes as a JSON string)"),
    ],
)
def test_a_guide_over_the_json_byte_bound_is_rejected_though_under_the_character_bound(
    tmp_path: Path, filler: str, measured: str
) -> None:
    files = {"p1/memo.md": "# Results\n\nSeagrass mapped."}
    valid = f"[{document_id('p1/memo.md')}:{sec('p1/memo.md')}]"
    gateway = FakeGateway(guide_script=[f"{filler} {valid}", f"See {valid}."])

    corpus = compile_files(tmp_path, files, gateway)

    assert corpus.guide_markdown == f"See {valid}."
    rerun = gateway.of_type(WriteGuide)[1]
    assert rerun.feedback is not None and measured in rerun.feedback


def test_a_long_citation_rejection_reaches_the_rerun_with_its_repair_instruction_first() -> None:
    # Forty documents of 200 sections each, a guide citing each of them wrongly, and invalid
    # tokens of any length.
    view = view_of(
        *(
            (f"p{n:02d}/memo.md", reading([f"Part {k}." for k in range(200)], title=f"M{n}"))
            for n in range(40)
        )
    )
    bad = [f"[{d.doc_id}:{'x' * 3_000}]" for d in view.citable] + [
        "[doc_ffffffffff:doc_ffffffffff_sec_001]"
    ]

    rejection = induction.citation_feedback(bad, view)
    feedback = induction.rejection_feedback([rejection, "another rejection"])

    assert len(rejection) <= induction.MAX_CITATION_FEEDBACK_CHARS
    assert rejection.startswith("fix the citations: cite only catalog tokens")
    assert "unknown documents; valid tokens include" in rejection
    assert f"valid citations of {view.citable[0].doc_id}:" in rejection
    # The rerun shows the whole rejection, then the next one.
    assert f"- {rejection}\n- another rejection" in feedback
    assert len(feedback) <= induction.MAX_REJECTION_FEEDBACK_CHARS


@pytest.mark.parametrize(
    ("markdown", "bad"),
    [
        # A section ID of another document, and a pre-hash ID, never resolve.
        (f"See [{HARBOUR_MEMO}:{ESTUARY_PROPOSAL}_sec_001].", True),
        ("See [doc_001:doc_001_sec_001].", True),
        # Prose in brackets that only starts with "doc" is not a citation token.
        (f"Open the [docx] and [documents] files [{HARBOUR_MEMO}:{HARBOUR_MEMO}_sec_001].", False),
    ],
)
def test_guide_citation_tokens_name_a_section_of_their_own_document(
    markdown: str, bad: bool
) -> None:
    view = view_of(
        ("p101-harbour-lidar/harbour-memo.md", reading(["# A\n\nText."])),
        ("p102-estuary-multibeam/estuary-proposal.md", reading(["# A\n\nText."])),
    )

    assert bool(induction.invalid_citations(markdown, view)) is bad


# Organisation.


def value(name: str, *folders: str, aliases: Sequence[str] = ()) -> FacetValueDraft:
    return FacetValueDraft(
        value=name, description=name, aliases=list(aliases), folders=list(folders)
    )


def role(doc_id: str, deliverable_type: str = "memorandum", *reviewed: str) -> DocumentRoleDraft:
    return DocumentRoleDraft(
        doc_id=doc_id,
        deliverable_type=deliverable_type,
        is_feedback=bool(reviewed),
        feedback_for_types=list(reviewed),
    )


BATHYMETRY_ROLES = (role(HARBOUR_MEMO, "survey memorandum"), role(ESTUARY_PROPOSAL, "proposal"))


def organisation(
    *facets: FacetDraft, roles: Sequence[DocumentRoleDraft] = BATHYMETRY_ROLES
) -> OrganisationDraft:
    return OrganisationDraft(facets=list(facets), documents=list(roles))


BROKEN = organisation(
    FacetDraft(
        name="project",
        description="Folder.",
        values=[value("p101", "p101-harbour-lidar"), value("loose")],
    ),
    FacetDraft(
        name="client",
        description="Client.",
        values=[
            value("Northwind Marine", aliases=["NM"]),
            value("Contoso Ports", aliases=["nm"]),
        ],
    ),
    FacetDraft(name="Region", description="Region.", values=[value("north", "nowhere")]),
    roles=[
        role("doc_009"),
        role(HARBOUR_MEMO),
        role(HARBOUR_MEMO),
        DocumentRoleDraft(
            doc_id=ESTUARY_PROPOSAL, deliverable_type=" ", is_feedback=True, feedback_for_types=[]
        ),
    ],
)


def test_structurally_invalid_organisation_is_rerun_once_then_raises(tmp_path: Path) -> None:
    gateway = FakeGateway(organise_script=[BROKEN, BROKEN])

    with pytest.raises(RejectedOutputError) as raised:
        compile_files(tmp_path, BATHYMETRY_CORPUS, gateway)

    message = str(raised.value)
    assert "facet 'project' mixes values with folders and values without" in message
    assert "facet 'client': 'nm' names both 'Northwind Marine' and 'Contoso Ports'" in message
    assert "facet name 'Region' is not snake_case" in message
    assert "unknown folder 'nowhere'" in message
    assert "'doc_009' is not a document of this batch" in message
    assert f"'{HARBOUR_MEMO}' is classified twice" in message
    assert f"'{ESTUARY_PROPOSAL}' has a blank deliverable_type" in message
    assert f"'{ESTUARY_PROPOSAL}' is feedback but names no feedback_for_types" in message
    first, rerun = gateway.of_type(OrganiseCorpus)
    assert first.feedback is None and rerun.feedback is not None and "doc_009" in rerun.feedback
    # A batch missing a document is rejected too.
    missing = check_batch_of(organisation(roles=[role(HARBOUR_MEMO)]))
    assert any(f"no entry for the documents {ESTUARY_PROPOSAL}" in r for r in missing.rejections)


def check_batch_of(draft: OrganisationDraft) -> Checked[induction.BatchOrganisation]:
    return induction.check_batch(draft, [HARBOUR_MEMO, ESTUARY_PROPOSAL], frozenset())


def test_organisation_normalises_repetition_within_a_value_so_the_snapshot_stores_it(
    tmp_path: Path,
) -> None:
    from arkive_rag.snapshot import TopicSnapshot, write_snapshot

    clients = FacetDraft(
        name="client",
        description="Client.",
        values=[
            value(" Northwind Marine ", aliases=["nm", "NM", " ", "northwind marine", "NM "]),
            value("Contoso Ports", aliases=["CP"]),
        ],
    )
    gateway = FakeGateway(organise_script=[organisation(clients)])

    corpus = compile_files(tmp_path / "corpus", BATHYMETRY_CORPUS, gateway)
    write_snapshot(corpus, tmp_path / "t.arkive.db")

    assert gateway.calls.count("organise_corpus") == 1
    with TopicSnapshot.open(tmp_path / "t.arkive.db") as snap:
        (client,) = snap.facets
        assert [(v.value, v.aliases) for v in client.values] == [
            ("Northwind Marine", ("NM",)),
            ("Contoso Ports", ("CP",)),
        ]
        assert snap.resolve_filters({"client": "nm"}) == frozenset({HARBOUR_MEMO})


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([value("Contoso Ports"), value("Contoso Ports")], "gives the value 'Contoso Ports' twice"),
        (
            [value("Contoso Ports"), value("contoso ports ")],
            "gives the value 'contoso ports' twice",
        ),
        (
            [value("Northwind Marine", aliases=["NM"]), value("Contoso Ports", aliases=["nm"])],
            "'nm' names both 'Northwind Marine' and 'Contoso Ports'",
        ),
        (
            [value("Northwind Marine"), value("Contoso Ports", aliases=["NORTHWIND MARINE"])],
            "'northwind marine' names both 'Northwind Marine' and 'Contoso Ports'",
        ),
        ([value("  "), value("Contoso Ports")], "facet 'client' has a blank value"),
    ],
)
def test_organisation_rejects_values_a_filter_could_not_tell_apart(
    values: list[FacetValueDraft], message: str
) -> None:
    _, rejections = check_facets(
        [FacetDraft(name="client", description="Client.", values=values)], frozenset()
    )

    assert any(message in r for r in rejections), rejections


TYPE_NAMES = (
    "technical memorandum",
    "survey proposal",
    "campaign brief",
    "consultation response letter",
    "noise assessment report",
    "quotation",
    "slide deck",
    "data inventory",
    "field log",
    "method statement",
    "risk register",
    "post-project review",
)


def scale_corpus(documents: int = 260, sections: int = 30) -> CorpusView:
    """A synthetic corpus of `documents` citable documents of 13 deliverable types (one held by
    a single document), each with `sections` sections under long headings, long titles,
    summaries and stated attributes, and curator notes larger than a prompt may show."""
    docs = []
    for n in range(documents):
        dtype = "annual statement" if n == 0 else TYPE_NAMES[n % len(TYPE_NAMES)]
        rel_path = f"client-{n % 17:02d}/project-{n:04d}/{dtype.replace(' ', '-')}-{n}.md"
        bodies = [
            f"# Section {k} of document {n}\n\nWord{n}x{k} "
            + " ".join(f"w{n}y{k}z{i}" for i in range(12))
            for k in range(sections)
        ]
        headings = [
            f"Document {n} > " + "Long heading words " * 40 + str(k) for k in range(sections)
        ]
        docs.append(
            (
                rel_path,
                reading(
                    bodies,
                    title=f"{dtype.title()} for client {n % 17} on site {n} " + "about " * 30,
                    deliverable_type=dtype,
                    summary="A summary sentence that runs on and on. " * 12,
                    attributes=[
                        LocatedAttribute(name="client", value=f"Client {n % 17}", section_ordinal=1)
                    ],
                    headings=headings,
                ),
            )
        )
    return view_of(*docs)


def uneven_folders() -> CorpusView:
    memo = reading(["Body."], title="Long title " * 16, summary="Long summary " * 16)
    note = memo.model_copy(update={"is_curator_note": True})
    return view_of(
        *((f"a/{n:03d}/memo.md", memo) for n in range(500)),
        ("notes/AGENTS.md", note),
        *((f"root-{n:03d}.md", memo) for n in range(240)),
        *((f"z/sub/{n:03d}.md", memo) for n in range(18)),
    )


def test_organisation_spreads_small_folders_through_late_batches_in_path_order() -> None:
    view = uneven_folders()
    gateway = FakeGateway()
    with InductionExecutor(1) as pool:
        result = induction.organise(gateway, view, [], pool)

    batches = gateway.of_type(OrganiseCorpus)
    assert len(batches) > 5
    assert sorted(d.doc_id for b in batches for d in b.digests) == sorted(view.citable_order)
    for batch in batches:
        paths = [d.rel_path for d in batch.digests]
        assert paths == sorted(paths)
        assert len("\n".join(d.line() for d in batch.digests)) <= 44_000
        assert "notes" in batch.folders
        assert {f for f in batch.folders if f.startswith("a/")} == {
            p.rsplit("/", 1)[0] for p in paths if p.startswith("a/")
        }
        # The final partial batch need not be large enough to contain every folder.
        if batch is not batches[-1]:
            assert {"a", "z", "z/sub"} <= set(batch.folders)
            assert any("/" not in p for p in paths)
    assert list(result.roles) == list(view.citable_order)

    # Half the documents share one folder; the rest each have their own. Equal-length
    # digests leave room for 120 per batch, so both halves should span all eight.
    paths = [f"a/report-{n:03d}.md" for n in range(480)]
    paths += [f"b{n:04d}/report.md" for n in range(480)]
    digests = [
        induction.DocumentDigest(document_id(p), p, "md", None, "memo", "T" * 120, "S" * 180, ())
        for p in paths
    ]
    mixed = induction.digest_batches(digests)
    assert sorted(d.rel_path for batch in mixed for d in batch) == paths
    counts = [sum(d.rel_path.startswith("a/") for d in batch) for batch in mixed]
    assert all(59 <= count <= 61 for count in counts), counts


def test_oversized_guide_shares_space_by_top_folder_and_counts_omissions_on_retry() -> None:
    view = uneven_folders()
    gateway = FakeGateway(guide_script=["Missing citations."])
    induce(view.documents, [], gateway, topic="t", max_concurrency=2)

    initial, rerun = gateway.of_type(WriteGuide)
    for request in (initial, rerun):
        text = request.text()
        assert len(text) <= MAX_GUIDE_TEXT_CHARS
        catalog = text.split("CATALOG:\n")[1].split("\n\n")[0]
        assert len(catalog) <= induction.MAX_GUIDE_CATALOG_CHARS
        shown = re.findall(r"^\[(doc_\w+):\1_sec_001\]", catalog, re.MULTILINE)
        assert catalog.endswith(f"({len(view.citable) - len(shown)} more documents not listed)")
        # Nested folders of a/ share a turn, as do all files in the root. Once z/ runs
        # out, a/ and the root continue to alternate until the budget runs out.
        large, root, small = view.citable[:500], view.citable[500:740], view.citable[740:]
        remaining = len(shown) - len(small)
        expected = large[: (remaining + 1) // 2] + root[: remaining // 2] + small
        assert shown == [d.doc_id for d in expected]


def test_single_batch_full_catalog_and_truncated_flat_catalog_keep_path_order() -> None:
    paths = ("a/x.md", "a/y.md", "b.md", "c.md", "d.md", "z/memo.md")
    view = view_of(*((p, reading([p])) for p in paths))
    gateway = FakeGateway()
    induce(view.documents, [], gateway, topic="t")

    (batch,) = gateway.of_type(OrganiseCorpus)
    (guide,) = gateway.of_type(WriteGuide)
    assert tuple(d.rel_path for d in batch.digests) == paths
    lines = [f"[{document_id(p)}:{sec(p)}] Memo (no date, memorandum)" for p in paths]
    assert guide.text().endswith("\n".join(f"{line}: Memo." for line in lines))
    # The three root files alone, with room for two lean entries and the omission count.
    flat = induction.render_catalog(guide.catalog[2:5], 196)
    assert flat == f"{lines[2]}\n{lines[3]}\n(1 more documents not listed)"


def test_organisation_scales_in_bounded_batches_and_keeps_every_deliverable_type() -> None:
    view = scale_corpus()
    notes = [
        CuratorNote(scope_path=f"client-{i:02d}/AGENTS.md", content="Curator intent. " * 400)
        for i in range(8)
    ]
    gateway = FakeGateway()

    knowledge = induce(view.documents, notes, gateway, topic="t", max_concurrency=4)

    sections = sum(len(d.reading.sections) for d in view.citable)
    assert len(view.citable) == 260 and sections == 7_800
    batches = gateway.of_type(OrganiseCorpus)
    assert len(batches) >= 2
    assert {d.doc_id for b in batches for d in b.digests} == set(view.citable_order)
    # One canonicalisation over every batch's labels; no cap on how many types survive, and the
    # single-document type is a type of its own.
    (canonical,) = gateway.of_type(CanonicaliseTypes)
    assert [t.name for t in knowledge.deliverable_types] == sorted(
        [*TYPE_NAMES, "annual statement"]
    )
    assert sum(r.deliverable_type == "annual statement" for r in knowledge.roles.values()) == 1
    assert len(knowledge.roles) == 260
    # Every prompt of the build stays bounded, and so does every judge request's evidence.
    structured = [r for r in gateway.requests if hasattr(r, "instructions")]
    assert {type(r).__name__ for r in structured} >= {
        "OrganiseCorpus",
        "CanonicaliseTypes",
        "WriteGuide",
        "ExtractFeedbackLessons",
    }
    assert max(prompt_chars(r) for r in structured) <= MAX_PROMPT_CHARS
    (guide,) = gateway.of_type(WriteGuide)
    assert len(guide.text()) <= MAX_GUIDE_TEXT_CHARS
    assert all(len(evidence) <= EVIDENCE_WINDOW_CHARS for _, evidence, _ in gateway.judged)
    # The notes are cut to the prompt's share, and the cut is reported.
    assert batches[0].notes.count("Curator intent.") * 16 <= MAX_CURATOR_NOTES_PROMPT_CHARS
    assert knowledge.report.truncated_curator_notes >= 1
    assert len(canonical.labels) == 13


def content_facet(name: str, *values: FacetValue) -> Facet:
    return Facet(name=name, description=f"The {name}.", binding="content", values=values)


def facet_value(name: str, *aliases: str, folders: Sequence[str] = ()) -> FacetValue:
    return FacetValue(value=name, description=name, aliases=aliases, folders=tuple(folders))


def test_small_canonicalisation_requests_keep_their_cache_inputs() -> None:
    # A previously accepted response may have a blank description. It needs no paid rerun.
    cached = TypeCanonicalisationDraft(
        types=[
            CanonicalTypeDraft(name="Memo", description="", labels=["memo"]),
            CanonicalTypeDraft(name="Review", description="A review.", labels=["review"]),
        ]
    )
    gateway = FakeGateway(types_script=[cached])
    view = view_of(
        ("a.md", reading(["A"], title="A", deliverable_type="memo")),
        ("b.md", reading(["B"], title="B", deliverable_type="review")),
    )
    with InductionExecutor(1) as pool:
        induction.organise(gateway, view, [], pool)
        induction.canonicalise_facets(gateway, "Keep project.", [[PROJECT], [PROJECT]], pool)

    (types,) = gateway.of_type(CanonicaliseTypes)
    assert types.text() == (
        "TYPE LABELS:\n- memo (1 document(s); e.g. A; reviewed in B)\n"
        "- review (1 document(s); e.g. B)"
    )
    (facets,) = gateway.of_type(CanonicaliseFacets)
    assert facets.text() == (
        "CURATOR NOTES:\nKeep project.\n\nPROPOSED FACETS:\n"
        "- facet project (path-bound; proposed by 2 batch(es)): Project folder.\n"
        "  - value 'Harbour' | Harbour | folders: [\"p1\"]\n"
        "  - value 'Estuary' | Estuary | folders: [\"p2\"]"
    )


def test_thousands_of_distinct_types_survive_bounded_canonicalisation() -> None:
    labels = [f"Single document kind {n:04d}" for n in range(4_000)]
    view = view_of(
        *((f"{i:04d}.md", reading(["A"], deliverable_type=t)) for i, t in enumerate(labels))
    )
    gateway = FakeGateway()
    with InductionExecutor(2) as pool:
        result = induction.organise(gateway, view, [], pool)

    requests = gateway.of_type(CanonicaliseTypes)
    assert len(requests) > 1
    assert sorted(t.label for r in requests for t in r.labels) == labels
    for request in requests:
        assert len(request.labels) <= 160
        assert len(request.text().removeprefix("TYPE LABELS:\n")) <= induction.MAX_TYPE_LABELS_CHARS
        assert prompt_chars(request) <= MAX_PROMPT_CHARS
    assert [t.name for t in result.deliverable_types] == labels
    assert all(t.description for t in result.deliverable_types)
    assert [result.roles[d.doc_id].deliverable_type for d in view.citable] == labels


def test_a_single_oversized_type_label_fails_before_canonicalisation() -> None:
    gateway = FakeGateway()
    view = view_of(("a.md", reading(["A"], deliverable_type="x" * 60_000)))
    with (
        InductionExecutor(1) as pool,
        pytest.raises(ArkiveError, match=r"single deliverable type label.*60000"),
    ):
        induction.organise(gateway, view, [], pool)
    assert not gateway.of_type(CanonicaliseTypes)


def test_type_merges_compose_across_batches_including_reviewed_only_labels() -> None:
    class Synonyms(TimedGateway):
        def answer(self, request: object) -> BaseModel:
            if not isinstance(request, CanonicaliseTypes):
                return super().answer(request)
            groups: dict[str, list[str]] = {}
            for label in request.labels:
                if label.label.startswith("form "):
                    name = "Form" if request.labels[0].label == "form 0000" else "FORM"
                elif label.label.startswith("sheet "):
                    name = "Sheet"
                elif label.label == "Form":
                    name = "Registration"
                else:
                    name = "Worksheet"
                groups.setdefault(name, []).append(label.label)
            return TypeCanonicalisationDraft(
                types=[
                    CanonicalTypeDraft(name=k, description=f"A {k}.", labels=v)
                    for k, v in groups.items()
                ]
            )

    labels = tuple(
        [TypeLabel(f"form {i:04d}", 1, ("Title",)) for i in range(2_000)]
        + [TypeLabel(f"sheet {i:04d}", 0, (), ("Review",)) for i in range(1_000)]
    )
    gateway = Synonyms()
    with InductionExecutor(2) as pool:
        result = induction.canonicalise_types(gateway, labels, pool)
    assert gateway.peak == 2
    assert result.canonical == {
        **{f"form {i:04d}": "Registration" for i in range(2_000)},
        **{f"sheet {i:04d}": "Worksheet" for i in range(1_000)},
    }
    assert [(t.name, t.description) for t in result.types] == [
        ("Registration", "A Registration."),
        ("Worksheet", "A Worksheet."),
    ]
    form, sheet = gateway.of_type(CanonicaliseTypes)[-1].labels
    assert form.documents == 2_000 and form.examples[0] == "Title"
    assert sheet.documents == 0 and sheet.reviewed_in[0] == "Review"


def test_types_share_the_first_spelling_and_first_nonblank_description() -> None:
    # Each label needs a separate request even without examples.
    labels = [TypeLabel(c * 30_000, 1, ()) for c in "abc"]
    gateway = FakeGateway(
        types_script=[
            TypeCanonicalisationDraft(
                types=[CanonicalTypeDraft(name=name, description=description, labels=[label.label])]
            )
            for label, (name, description) in zip(
                labels, [("Memo", ""), ("MEMO", "A memo."), ("Plan", "A plan.")], strict=True
            )
        ]
    )
    with InductionExecutor(1) as pool:
        result = induction.canonicalise_types(gateway, labels, pool)
    assert [(t.name, t.description) for t in result.types] == [
        ("Memo", "A memo."),
        ("Plan", "A plan."),
    ]
    assert result.canonical[labels[1].label] == "Memo"


SENSING = content_facet(
    "sensing_technology", facet_value("Fibre optic", "FO"), facet_value("Vibrating wire")
)
MONITORING = content_facet(
    "monitoring_technology", facet_value("fibre-optic"), facet_value("Laser scanning", "TLS")
)
PROJECT = Facet(
    name="project",
    description="Project folder.",
    binding="path",
    values=(facet_value("Harbour", folders=["p1"]), facet_value("Estuary", folders=["p2"])),
)
MERGED_TECHNOLOGY = FacetCanonicalisationDraft(
    facets=[
        FacetDraft(
            name="monitoring_technology",
            description="The sensing or monitoring method.",
            values=[
                value("Fibre optic", aliases=["fibre-optic", "FO"]),
                value("Vibrating wire"),
                value("Laser scanning", aliases=["TLS"]),
            ],
        ),
        FacetDraft(
            name="project",
            description="Project folder.",
            values=[value("Harbour", "p1"), value("Estuary", "p2")],
        ),
    ]
)


def test_facet_proposals_keep_every_batch_facet_and_count_the_batches_proposing_it() -> None:
    proposals = induction.facet_proposals([[SENSING, PROJECT], [MONITORING, PROJECT], [SENSING]])

    assert [(p.facet, p.batches) for p in proposals] == [
        (SENSING, 2),
        (PROJECT, 2),
        (MONITORING, 1),
    ]
    text = CanonicaliseFacets("(none)", proposals).text()
    assert "- facet sensing_technology (content-bound; proposed by 2 batch(es))" in text
    assert "- facet monitoring_technology (content-bound; proposed by 1 batch(es))" in text
    assert "value 'Fibre optic' | Fibre optic | aliases: 'FO'" in text
    assert "value 'Harbour' | Harbour | folders: [\"p1\"]" in text


def test_synonymous_facets_of_several_batches_canonicalise_into_one_with_folder_aliases() -> None:
    gateway = FakeGateway(facets_script=[MERGED_TECHNOLOGY])
    notes = "### AGENTS.md\nFilter by monitoring technology."

    with InductionExecutor(1) as pool:
        facets = induction.canonicalise_facets(
            gateway, notes, [[SENSING, PROJECT], [MONITORING, PROJECT]], pool
        )

    (request,) = gateway.of_type(CanonicaliseFacets)
    assert request.notes == notes and "CURATOR NOTES:\n### AGENTS.md" in request.text()
    assert [p.facet.name for p in request.proposals] == [
        "sensing_technology",
        "project",
        "monitoring_technology",
    ]
    technology, project = facets
    assert (technology.name, technology.binding) == ("monitoring_technology", "content")
    assert [(v.value, v.aliases) for v in technology.values] == [
        ("Fibre optic", ("FO", "fibre-optic")),
        ("Vibrating wire", ()),
        ("Laser scanning", ("TLS",)),
    ]
    # A path-bound value also answers to its folder paths.
    assert [(v.value, v.aliases) for v in project.values] == [
        ("Harbour", ("p1",)),
        ("Estuary", ("p2",)),
    ]
    assert induction.INDUCTION_EFFORTS["canonicalise_facets"] == "medium"


def test_invalid_facet_canonicalisation_is_rerun_once_then_raises() -> None:
    invalid = FacetCanonicalisationDraft(
        facets=[
            FacetDraft(
                name="technology",
                description="Method.",
                values=[value("Fibre optic", aliases=["FO"]), value("Laser", aliases=["fo"])],
            ),
            FacetDraft(
                name="project",
                description="Folder.",
                values=[value("Harbour", "p1"), value("Estuary"), value("Reef", "p9")],
            ),
            *(
                FacetDraft(name="technology", description="Again.", values=[value(f"v{n}")])
                for n in range(5)
            ),
        ]
    )
    gateway = FakeGateway(facets_script=[invalid, invalid])

    with InductionExecutor(1) as pool, pytest.raises(RejectedOutputError) as raised:
        induction.canonicalise_facets(gateway, "(none)", [[SENSING], [MONITORING, PROJECT]], pool)

    message = str(raised.value)
    assert "facet canonicalisation still rejected after one rerun" in message
    assert "7 facets; give at most 6" in message
    assert "facet 'technology': 'fo' names both 'Fibre optic' and 'Laser'" in message
    assert "facet 'project' mixes values with folders and values without" in message
    assert "unknown folder 'p9'" in message
    assert "facet 'technology' is given twice" in message
    first, rerun = gateway.of_type(CanonicaliseFacets)
    assert first.feedback is None and rerun.feedback is not None and "p9" in rerun.feedback


def test_facet_canonicalisation_may_use_only_folders_the_proposals_list() -> None:
    # p3 is a real corpus folder, but no batch proposal lists it.
    invented = FacetCanonicalisationDraft(
        facets=[
            FacetDraft(
                name="project",
                description="Project folder.",
                values=[value("Harbour", "p1"), value("Estuary", "p2"), value("Reef", "p3")],
            )
        ]
    )
    gateway = FakeGateway(facets_script=[invented, invented])

    with (
        InductionExecutor(1) as pool,
        pytest.raises(RejectedOutputError, match="unknown folder 'p3'"),
    ):
        induction.canonicalise_facets(gateway, "(none)", [[PROJECT]], pool)

    # Folder lists render as JSON, so a folder name holding the separator stays one folder.
    joined = Facet(
        name="project",
        description="Project folder.",
        binding="path",
        values=(facet_value("Both", folders=["a; b", "c"]),),
    )
    text = CanonicaliseFacets("(none)", induction.facet_proposals([[joined]])).text()
    assert 'folders: ["a; b", "c"]' in text


def test_facets_are_canonicalised_for_one_batch_and_skipped_when_none_is_proposed(
    tmp_path: Path,
) -> None:
    gateway = FakeGateway()
    corpus = compile_files(tmp_path, BATHYMETRY_CORPUS, gateway)

    # Even a single batch gets a chance to merge synonymous facets.
    (request,) = gateway.of_type(CanonicaliseFacets)
    assert [p.facet.name for p in request.proposals] == ["project", "client"]
    assert [f.name for f in corpus.facets] == ["project", "client"]
    silent = FakeGateway()
    with InductionExecutor(1) as pool:
        assert induction.canonicalise_facets(silent, "(none)", [[], []], pool) == ()
    assert silent.calls == []


def test_large_facet_lists_keep_every_value_alias_and_folder() -> None:
    folders = [f"collection/item/{i:05d}" for i in range(25_000)]
    batches = [
        [
            PROJECT.model_copy(
                update={
                    "values": (
                        facet_value("Harbour", f"H{i}", folders=folders[i : i + 50]),
                        facet_value("Estuary", folders=["p2"]),
                    )
                }
            ),
            content_facet("client", facet_value(f"Client {i}", f"C{i}")),
        ]
        for i in range(0, len(folders), 50)
    ]
    notes = "Keep project and client.".ljust(MAX_CURATOR_NOTES_PROMPT_CHARS)
    gateway = TimedGateway()
    with InductionExecutor(2) as pool:
        project, client = induction.canonicalise_facets(gateway, notes, batches, pool)

    assert gateway.peak == 2
    assert (project.binding, client.binding) == ("path", "content")
    harbour, estuary = project.values
    assert list(harbour.folders) == folders
    assert set(harbour.aliases) == {*folders, *(f"H{i}" for i in range(0, len(folders), 50))}
    assert estuary.folders == estuary.aliases == ("p2",)
    assert {v.value: v.aliases for v in client.values} == {
        f"Client {i}": (f"C{i}",) for i in range(0, len(folders), 50)
    }
    assert len(gateway.requests) > 1
    for request in gateway.requests:
        assert isinstance(request, induction.SelectFacets | induction.GroupFacetValues)
        if isinstance(request, induction.GroupFacetValues):
            assert len(request.facet.values) <= 160
        assert notes in request.text()
        assert prompt_chars(request) <= MAX_PROMPT_CHARS
        assert len(request.text().split("\n\n", 1)[1]) <= induction.MAX_FACET_PROPOSALS_CHARS


def test_repeated_facet_selection_stays_bounded_and_deterministic() -> None:
    batches = [
        [content_facet(f"property_{i}", facet_value(f"Value {i}", "A" * 60))] for i in range(600)
    ]
    first, second = FakeGateway(), TimedGateway()
    with InductionExecutor(1) as serial, InductionExecutor(2) as concurrent:
        facets = induction.canonicalise_facets(first, "(none)", batches, serial)
        assert induction.canonicalise_facets(second, "(none)", batches, concurrent) == facets
    assert len(facets) == induction.MAX_FACETS
    assert second.peak == 2
    requests = first.of_type(induction.SelectFacets)
    assert len(requests) > 1
    assert max(len(r.candidates) for r in requests) <= 160
    again = second.of_type(induction.SelectFacets)
    assert sorted(r.text() for r in requests) == sorted(r.text() for r in again)
    assert max(prompt_chars(r) for r in requests) <= MAX_PROMPT_CHARS


def test_one_wide_facet_keeps_all_values_and_shrinks_descriptions_first() -> None:
    wide = content_facet(
        "client", *(facet_value(f"Client {n} " + "name " * 20 + "Ltd") for n in range(1_000))
    )
    gateway = FakeGateway()
    with InductionExecutor(2) as pool:
        (facet,) = induction.canonicalise_facets(gateway, "(none)", [[wide]], pool)
    assert [v.value for v in facet.values] == [v.value for v in wide.values]
    assert max(prompt_chars(r) for r in gateway.requests) <= MAX_PROMPT_CHARS
    # Value descriptions shrink before any value is left out.
    described = content_facet(
        "client",
        *(
            FacetValue(value=f"C{n}", description="d " * 500, aliases=(), folders=())
            for n in range(300)
        ),
    )
    text = induction.facet_proposal_text(induction.facet_proposals([[described]]))
    assert len(text) <= induction.MAX_FACET_PROPOSALS_CHARS and text.count("value 'C") == 300


def test_a_numbered_value_can_fill_one_request_but_not_exceed_it() -> None:
    name = "x" * (induction.MAX_FACET_PROPOSALS_CHARS - len("1. ''"))
    gateway = FakeGateway()
    wide = content_facet("client", facet_value("First"), facet_value(name))
    with InductionExecutor(1) as pool:
        (facet,) = induction.canonicalise_facets(gateway, "(none)", [[wide]], pool)
    assert [v.value for v in facet.values] == ["First", name]
    assert any(
        r.text().endswith(f"1. '{name}'") for r in gateway.of_type(induction.GroupFacetValues)
    )
    too_wide = content_facet("client", facet_value(name + "x"))
    with (
        InductionExecutor(1) as pool,
        pytest.raises(ArkiveError, match=r"single value of facet 'client'.*54001.*54000"),
    ):
        induction.canonicalise_facets(gateway, "(none)", [[too_wide]], pool)


def test_alias_links_survive_value_batch_boundaries_in_both_orders() -> None:
    first = content_facet("client", facet_value("Acme Corporation", "Acme"))
    middle = content_facet("client", *(facet_value(f"Client {i}") for i in range(3_000)))
    last = content_facet("client", facet_value("Acme", "acme limited", "AC"))
    linked = content_facet("client", facet_value("Acme Limited", "ac"))
    for batches in ([[first], [middle], [last], [linked]], [[linked], [last], [middle], [first]]):
        gateway = FakeGateway()
        with InductionExecutor(2) as pool:
            (facet,) = induction.canonicalise_facets(gateway, "(none)", batches, pool)
        assert len(facet.values) == 3_001
        (acme,) = [v for v in facet.values if v.value.startswith("Acme")]
        assert {acme.value, *acme.aliases} == {"Acme Corporation", "Acme", "AC", "Acme Limited"}
        requests = gateway.of_type(induction.GroupFacetValues)
        assert sum(len(r.facet.values) for r in requests) == 3_001


def test_shared_abbreviation_is_removed_before_grouping_distinct_values() -> None:
    first = content_facet("regulator", facet_value("EPA Victoria", "EPA", "EPA Vic"))
    second = content_facet("regulator", facet_value("EPA Western Australia", "epa", "EPA WA"))
    others = content_facet("regulator", *(facet_value(f"Regulator {n}") for n in range(2_500)))
    gateway = FakeGateway()
    with InductionExecutor(2) as pool:
        (facet,) = induction.canonicalise_facets(
            gateway, "(none)", [[first], [others], [second]], pool
        )

    expected = {"EPA Victoria": ("EPA Vic",), "EPA Western Australia": ("EPA WA",)}
    proposed = [v for r in gateway.of_type(induction.GroupFacetValues) for v in r.facet.values]
    for values in (proposed, facet.values):
        assert {v.value: v.aliases for v in values if v.value.startswith("EPA")} == expected


def test_a_chain_of_shared_aliases_does_not_merge_unrelated_values() -> None:
    batches = [
        [content_facet("region", facet_value("Washington", "WA"))],
        [content_facet("region", facet_value("Western Australia", "WA", "West"))],
        [content_facet("region", facet_value("West Coast", "west", "WC"))],
        [content_facet("region", *(facet_value(f"Region {i}") for i in range(2_500)))],
    ]
    with InductionExecutor(2) as pool:
        (facet,) = induction.canonicalise_facets(FakeGateway(), "(none)", batches, pool)
    assert [(v.value, v.aliases) for v in facet.values[:3]] == [
        ("Washington", ()),
        ("Western Australia", ()),
        ("West Coast", ("WC",)),
    ]


def test_a_model_chosen_value_merges_with_an_alias_from_another_batch() -> None:
    class Rename(FakeGateway):
        def answer(self, request: object) -> BaseModel:
            answer = super().answer(request)
            if isinstance(request, induction.GroupFacetValues):
                assert isinstance(answer, FacetGroupingDraft)
                for i, group in enumerate(answer.groups):
                    if group.name == "Acme Limited":
                        answer.groups[i] = group.model_copy(update={"name": "Acme"})
            return answer

    wide = content_facet(
        "client",
        facet_value("Acme Corporation", "Acme"),
        *(facet_value(f"Client {i}") for i in range(3_000)),
        facet_value("Acme Limited"),
    )
    with InductionExecutor(2) as pool:
        (facet,) = induction.canonicalise_facets(Rename(), "(none)", [[wide]], pool)
    assert len(facet.values) == 3_001
    assert facet.values[0].aliases == ("Acme", "Acme Limited")


def test_folder_aliases_count_distinct_owners_of_a_folded_path() -> None:
    project = PROJECT.model_copy(
        update={
            "values": (
                facet_value("North", folders=["Area-A", "Area-B", "area-a"]),
                facet_value("South", folders=["area-b"]),
            )
        }
    )
    north, south = induction.with_folder_aliases(project).values
    assert north.aliases == ("Area-A",)
    assert south.aliases == ()


def test_overflow_retries_mixed_bindings_and_incomplete_value_groups() -> None:
    class MergeProjects(FakeGateway):
        def answer(self, request: object) -> BaseModel:
            if isinstance(request, induction.SelectFacets) and not request.feedback:
                return FacetGroupingDraft(
                    groups=[FacetGroupDraft(name="project", description="P", members=[1, 2])],
                    omitted=[],
                )
            if isinstance(request, induction.GroupFacetValues) and request.facet.name == "project":
                return FacetGroupingDraft(
                    groups=[
                        FacetGroupDraft(
                            name="Combined",
                            description="P",
                            members=[1, 2] if request.feedback else [1],
                        )
                    ],
                    omitted=[] if request.feedback else [2],
                )
            return super().answer(request)

    folders = [f"p1/record-{i}" for i in range(4_000)]
    project = PROJECT.model_copy(
        update={"values": (facet_value("Port", "Port town", folders=folders), PROJECT.values[1])}
    )
    gateway = MergeProjects()
    with InductionExecutor(1) as pool:
        merged, content = induction.canonicalise_facets(
            gateway, "Keep both.", [[project, SENSING]], pool
        )
    assert content == SENSING
    (combined,) = merged.values
    assert combined.value == "Combined"
    assert set(combined.folders) == {*folders, "p2"}
    assert set(combined.aliases) == {*folders, "p2", "Port", "Port town", "Estuary"}
    _, selection_retry = gateway.of_type(induction.SelectFacets)
    assert selection_retry.feedback and "mixes" in selection_retry.feedback
    _, value_retry, _ = gateway.of_type(induction.GroupFacetValues)
    assert value_retry.feedback and "keep every value" in value_retry.feedback


def test_type_labels_must_each_map_to_exactly_one_canonical_type() -> None:
    labels = (TypeLabel("Tech memo", 2, ()), TypeLabel("technical memorandum", 1, ()))
    good = TypeCanonicalisationDraft(
        types=[
            CanonicalTypeDraft(
                name="technical memorandum",
                description="A memo.",
                labels=["tech memo", "Technical Memorandum"],
            )
        ]
    )
    bad = TypeCanonicalisationDraft(
        types=[
            CanonicalTypeDraft(name="memo", description="", labels=["Tech memo", "proposal"]),
            CanonicalTypeDraft(name="Memo ", description="", labels=["Tech memo"]),
        ]
    )

    accepted = check_types(good, labels).result
    rejected = check_types(bad, labels)

    assert accepted is not None and accepted.canonical == {
        "tech memo": "technical memorandum",
        "technical memorandum": "technical memorandum",
    }
    assert rejected.result is None
    assert "type 'memo': 'proposal' is not a given label" in rejected.rejections
    assert "type 'Memo' is given twice" in rejected.rejections
    assert "no type lists the labels 'technical memorandum'" in rejected.rejections


def test_feedback_documents_keep_their_own_type_and_name_the_types_they_review(
    tmp_path: Path,
) -> None:
    merged = TypeCanonicalisationDraft(
        types=[
            CanonicalTypeDraft(
                name="Campaign brief", description="A brief.", labels=["campaign brief"]
            ),
            CanonicalTypeDraft(name="Review notes", description="Notes.", labels=["review notes"]),
        ]
    )
    gateway = FakeGateway(types_script=[merged])

    corpus = compile_files(tmp_path, MARKETING_CORPUS, gateway)

    roles = {d.doc_id: d.role for d in corpus.documents}
    assert [t.name for t in corpus.deliverable_types] == ["Campaign brief", "Review notes"]
    assert roles[SPRING_REVIEW].deliverable_type == "Review notes"
    assert roles[SPRING_REVIEW].is_feedback
    assert roles[SPRING_REVIEW].feedback_for_types == ("Campaign brief",)
    assert roles[LOYALTY_BRIEF].deliverable_type == "Campaign brief"
    assert not roles[LOYALTY_BRIEF].is_feedback
    # The organisation request shows digests, not cards: one line per document.
    (request,) = gateway.of_type(OrganiseCorpus)
    assert f"{SPRING_REVIEW} | spring-launch/review.md | md |" in request.text()
    # The disclosure both briefs end with is a recurring unit of the corpus.
    (disclosure,) = [c for c in corpus.unit_clusters if c.text.startswith("Every sponsored post")]
    assert disclosure.text == HOUSE_DISCLOSURE.split("\n\n")[1].strip()
    assert disclosure.section_ids == (f"{LOYALTY_BRIEF}_sec_004", f"{SPRING_BRIEF}_sec_004")


# Facet binding.


def test_path_bound_facets_cover_curator_notes_and_content_bound_facets_are_judged(
    tmp_path: Path,
) -> None:
    gateway = FakeGateway()
    corpus = compile_files(tmp_path, BATHYMETRY_CORPUS, gateway)

    project, client = corpus.facets
    assert (project.name, project.binding, client.name, client.binding) == (
        "project",
        "path",
        "client",
        "content",
    )
    assert facets_by_doc(corpus) == {
        "p101-harbour-lidar/harbour-memo.md": {
            "project": ("p101-harbour-lidar",),
            "client": ("Northwind Marine",),
        },
        "p102-estuary-multibeam/estuary-proposal.md": {
            "project": ("p102-estuary-multibeam",),
            "client": ("Contoso Ports",),
        },
        # A curator note is bound by its folder and never judged.
        "p103-reef-sonar/AGENTS.md": {"project": ("p103-reef-sonar",)},
    }
    judged = [evidence for operation, evidence, _ in gateway.judged if operation == "bind_facets"]
    assert len(judged) == 2 and not any("AGENTS.md" in evidence for evidence in judged)


@pytest.mark.parametrize("name", ["project", "client", "stage"])
def test_facet_map_supersedes_either_binding_or_appends_without_changing_other_facets(
    tmp_path: Path, name: str
) -> None:
    original = FakeGateway()
    root = tmp_path / "docs"
    ordinary = compile_files(root, BATHYMETRY_CORPUS, original)
    path = tmp_path / "map.json"
    path.write_text(
        json.dumps(
            {
                "name": name,
                "description": "Curated groups",
                "values": {"Later": "Second group", "Early": "First group"},
                "assignments": {
                    "p102-estuary-multibeam/estuary-proposal.md": "Early",
                    "p101-harbour-lidar/harbour-memo.md": "Later",
                },
            }
        )
    )
    gateway = FakeGateway()
    corpus = compile_corpus(MappedCorpus.load(root, path), gateway, topic="t", title="T")

    names = ["project", "client"] + (["stage"] if name == "stage" else [])
    assert [f.name for f in corpus.facets] == names
    facet = corpus.facets[names.index(name)]
    assert (facet.description, facet.binding) == ("Curated groups", "content")
    assert [(v.value, v.folders, v.aliases) for v in facet.values] == [
        ("Early", (), ()),
        ("Later", (), ()),
    ]
    expected = facets_by_doc(ordinary)
    expected["p101-harbour-lidar/harbour-memo.md"][name] = ("Later",)
    expected["p102-estuary-multibeam/estuary-proposal.md"][name] = ("Early",)
    expected["p103-reef-sonar/AGENTS.md"].pop(name, None)
    assert facets_by_doc(corpus) == expected
    assert corpus.build_report == ordinary.build_report
    for request in (OrganiseCorpus, CanonicaliseFacets, CanonicaliseTypes):
        assert gateway.of_type(request) == original.of_type(request)
    questions = [ps for op, _, ps in gateway.judged if op == "bind_facets"]
    if name == "client":
        assert not questions
    else:
        assert questions == [ps for op, _, ps in original.judged if op == "bind_facets"]


def test_facet_map_checks_the_six_facet_limit_only_after_pruning() -> None:
    view = view_of(("p1/a.md", reading(["A"])), ("p2/b.md", reading(["B"])))
    facets = [PROJECT.model_copy(update={"name": f"f{i}"}) for i in range(6)]
    mapped = induction.FacetMap(
        content_facet("stage", facet_value("Early"), facet_value("Later")),
        {"p1/a.md": "Early", "p2/b.md": "Later"},
        "a" * 64,
    )
    with InductionExecutor(1) as pool:
        with pytest.raises(ArkiveError, match=r"maximum 6.*f0, f1, f2, f3, f4, f5, stage"):
            induction.bind_facets(FakeGateway(), view, facets, pool, mapped)
        facets[-1] = content_facet("empty", facet_value("Absent"))
        result = induction.bind_facets(FakeGateway(), view, facets, pool, mapped)
    assert [f.name for f in result.facets] == ["f0", "f1", "f2", "f3", "f4", "stage"]
    assert result.pruned_facets == ("empty",)


def test_path_bound_values_also_answer_to_their_folder_paths(tmp_path: Path) -> None:
    projects = FacetDraft(
        name="project",
        description="Folder.",
        values=[
            value("Harbour", "p101-harbour-lidar/", aliases=["p101"]),
            value("Estuary", "p102-estuary-multibeam"),
            # A folder path that already names another value stays that value's name only.
            value("p102-estuary-multibeam", "p103-reef-sonar", aliases=["Reef"]),
        ],
    )
    gateway = FakeGateway(organise_script=[organisation(projects)])

    corpus = compile_files(tmp_path, BATHYMETRY_CORPUS, gateway)

    (facet,) = corpus.facets
    assert [(v.value, v.folders, v.aliases) for v in facet.values] == [
        ("Harbour", ("p101-harbour-lidar",), ("p101", "p101-harbour-lidar")),
        ("Estuary", ("p102-estuary-multibeam",), ()),
        ("p102-estuary-multibeam", ("p103-reef-sonar",), ("Reef", "p103-reef-sonar")),
    ]
    assert facets_by_doc(corpus)["p103-reef-sonar/AGENTS.md"] == {
        "project": ("p102-estuary-multibeam",)
    }


class RefusingGateway(FakeGateway):
    """Refuses every binding question about Contoso Ports and affirms every other one."""

    def judge(self, operation: str, evidence: str, predicates: Sequence[str]) -> list[float | None]:
        answers = super().judge(operation, evidence, predicates)
        if operation != "bind_facets":
            return answers
        return [None if "Contoso" in p else 0.9 for p in predicates]


def test_binding_assigns_several_values_skips_refusals_and_counts_them(tmp_path: Path) -> None:
    gateway = RefusingGateway()

    corpus = compile_files(tmp_path, BATHYMETRY_CORPUS, gateway)

    assert corpus.build_report.judge_refusals["bind_facets"] == 2
    # Contoso Ports was refused everywhere, so only one client value is populated and the
    # facet is pruned along with the empty value.
    assert [f.name for f in corpus.facets] == ["project"]
    assert corpus.build_report.pruned_facet_values == ["client=Contoso Ports"]
    assert corpus.build_report.pruned_facets == ["client"]
    assert facets_by_doc(corpus)["p101-harbour-lidar/harbour-memo.md"] == {
        "project": ("p101-harbour-lidar",)
    }
    binding_questions = [p for op, _, ps in gateway.judged if op == "bind_facets" for p in ps]
    assert len(binding_questions) == 4  # two citable documents, two client values each


def test_values_no_document_holds_are_pruned_and_documents_may_hold_several(
    tmp_path: Path,
) -> None:
    audiences = FacetDraft(
        name="audience",
        description="Readers.",
        values=[value("Social"), value("Email"), value("Print")],
    )
    campaigns = FacetDraft(
        name="campaign",
        description="Folder.",
        values=[
            value("loyalty-relaunch", "loyalty-relaunch"),
            value("spring-launch", "spring-launch"),
        ],
    )

    class EveryChannel(FakeGateway):
        def judge(
            self, operation: str, evidence: str, predicates: Sequence[str]
        ) -> list[float | None]:
            answers = super().judge(operation, evidence, predicates)
            if operation == "bind_facets" and "brief" in evidence.split("\n")[0]:
                return [0.1 if '"Print"' in p else 0.9 for p in predicates]
            return answers

    roles = [
        role(LOYALTY_BRIEF, "campaign brief"),
        role(SPRING_BRIEF, "campaign brief"),
        role(SPRING_REVIEW, "review notes", "campaign brief"),
    ]
    gateway = EveryChannel(organise_script=[organisation(campaigns, audiences, roles=roles)])

    corpus = compile_files(tmp_path, MARKETING_CORPUS, gateway)

    bound = facets_by_doc(corpus)
    assert bound["spring-launch/brief.md"]["audience"] == ("Email", "Social")
    assert bound["spring-launch/review.md"]["audience"] == ("Social",)
    assert "audience" not in bound["AGENTS.md"]
    assert corpus.build_report.pruned_facet_values == ["audience=Print"]
    assert [v.value for v in corpus.facets[1].values] == ["Social", "Email"]


def test_binding_evidence_bounds_every_heading_and_the_outline() -> None:
    (doc,) = scale_corpus(documents=1, sections=400).citable

    evidence = induction.binding_evidence(doc)

    assert len(evidence) <= induction.MAX_BINDING_OUTLINE_CHARS + 2_000
    assert "more sections not listed" in evidence


# Version families.


def memo_text(extra: str = "") -> list[str]:
    body = " ".join(f"Sounding line {i} was run across the harbour approach." for i in range(80))
    return [f"# Harbour survey\n\n{body}\n\n{extra}"]


def report_roles(view: CorpusView) -> dict[str, induction.ProposedRole]:
    return {d: induction.ProposedRole("report", False, ()) for d in view.citable_order}


def families_of(
    view: CorpusView, gateway: FakeGateway | None = None
) -> Mapping[str, tuple[str, str, str | None]]:
    with InductionExecutor(1) as pool:
        return induction.version_families(
            gateway or FakeGateway(), view, report_roles(view), pool
        ).members


def test_version_families_join_drafts_and_copies_but_keep_phases_apart() -> None:
    view = view_of(
        (
            "archive/harbour-report-copy.md",
            reading(
                memo_text("Final."), title="Harbour Report v1.0", sha256="b" * 64, date="2025-04-01"
            ),
        ),
        (
            "p1/drafts/harbour-report-v0.9.md",
            reading(
                memo_text("Draft."), title="Harbour Report v0.9", sha256="a" * 64, date="2025-03-01"
            ),
        ),
        (
            "p1/harbour-report.md",
            reading(
                memo_text("Final."), title="Harbour Report v1.0", sha256="b" * 64, date="2025-04-01"
            ),
        ),
        (
            "p2/phase-1.md",
            reading(memo_text("Phase one."), title="Estuary Study Phase 1", sha256="c" * 64),
        ),
        (
            "p2/phase-2.md",
            reading(memo_text("Phase two."), title="Estuary Study Phase 2", sha256="d" * 64),
        ),
    )
    copy, draft, final, phase1, phase2 = (d.doc_id for d in view.citable)
    gateway = FakeGateway()

    families = families_of(view, gateway)

    # The two byte-identical copies join without a question; the partition keeps only the
    # drafts of one deliverable together, and every superseded member names the latest.
    assert families == {
        copy: (copy, "latest", None),
        draft: (copy, "superseded", copy),
        final: (copy, "superseded", copy),
        phase1: (phase1, "sole", None),
        phase2: (phase2, "sole", None),
    }
    # One plausible pair is enough to partition the entire mixed component. Both
    # requests see the same representatives in path order, without their copies.
    (request,) = gateway.of_type(PartitionVersions)
    assert [c.doc_id for c in request.cards] == [copy, draft, phase1, phase2]
    assert len(request.overlaps) == 6 and all(score > 0.35 for *_, score in request.overlaps)
    assert "distinct phases or stages of one engagement" in request.instructions
    assert gateway.calls == ["screen_version_components", "partition_versions"]
    assert gateway.judged == [
        ("screen_version_components", request.text(), [induction.VERSION_SCREEN_PREDICATE])
    ]


def test_version_screen_skips_only_confident_negatives_and_counts_each_refusal() -> None:
    answers = iter([0.0499, 0.05, None, None])

    class Screen(FakeGateway):
        def judge(
            self, operation: str, evidence: str, predicates: Sequence[str]
        ) -> list[float | None]:
            super().judge(operation, evidence, predicates)
            return [next(answers)]

    first = reading(["A"], title="Harbour Report v1")
    view = view_of(
        ("a.md", first),
        ("b.md", reading(["B"], title="Harbour Report v2")),
        ("c.md", first),
        ("d.md", reading(["D"], title="River Survey v1")),
        ("e.md", reading(["E"], title="River Survey v2")),
        ("f.md", reading(["F"], title="Mill Design v1")),
        ("g.md", reading(["G"], title="Mill Design v2")),
        ("h.md", reading(["H"], title="Canal Study v1")),
        ("i.md", reading(["I"], title="Canal Study v2")),
    )
    gateway = Screen()
    result = induce(view.documents, [], gateway, topic="t", max_concurrency=1)

    a, b, c, d, e, f, g, h, i = view.citable_order
    assert [[card.doc_id for card in r.cards] for r in gateway.of_type(PartitionVersions)] == [
        [d, e],
        [f, g],
        [h, i],
    ]
    assert [op for op, _, _ in gateway.judged] == ["screen_version_components"] * 4
    assert result.report.judge_refusals == {"screen_version_components": 2}
    assert result.report.dropped_version_edges == 0
    # A negative leaves the distinct representatives apart, but not identical copies.
    assert (result.roles[a].version_status, result.roles[b].version_status) == ("latest", "sole")
    assert result.roles[c].family_id == result.roles[c].superseded_by == a
    assert [result.roles[x].superseded_by for x in (d, f, h)] == [e, g, i]


def test_byte_identical_documents_are_one_family_and_every_member_names_the_latest() -> None:
    first = reading(["# Export\n\nTwo words."], title="Export")
    v1 = reading(memo_text("One."), title="Survey Report v1", date="2025-01-10")
    v2 = reading(memo_text("Two."), title="Survey Report v2", date="2025-02-10")
    view = view_of(
        ("a/report-v1.md", v1),
        ("archive/archive.md", first),
        ("b/report-v1-copy.md", v1),
        ("c/report-v2.md", v2),
        ("exports/export.md", first),
    )
    report_v1, archive, copy, report_v2, export = (d.doc_id for d in view.citable)
    gateway = FakeGateway()

    members = families_of(view, gateway)

    # Two words share no 4-gram and their names no word, yet the same bytes are one artifact.
    assert members[archive] == (archive, "latest", None)
    assert members[export] == (archive, "superseded", archive)
    # The copy of the first version names the latest version, not the version it copies.
    assert members[report_v1] == (report_v1, "superseded", report_v2)
    assert members[copy] == (report_v1, "superseded", report_v2)
    assert members[report_v2] == (report_v1, "latest", None)
    # Only the first of byte-identical documents reaches a partition request.
    (request,) = gateway.of_type(PartitionVersions)
    assert [c.doc_id for c in request.cards] == [report_v1, report_v2]


def test_a_review_is_never_a_version_candidate_of_what_it_reviews() -> None:
    quoted = memo_text("Final.")
    view = view_of(
        ("p1/report.md", reading(quoted, title="Harbour Report")),
        ("p1/review.md", reading([*quoted, "Reviewer: cite the datum."], title="Harbour Report")),
    )
    report, review = (d.doc_id for d in view.citable)
    roles = {
        report: induction.ProposedRole("report", False, ()),
        review: induction.ProposedRole("review notes", True, ("report",)),
    }

    assert induction.version_candidates(view, roles) == []


def test_version_partition_orders_by_version_and_leaves_ambiguous_families_unordered() -> None:
    undated = view_of(
        ("a/report.md", reading(memo_text("One."), title="Survey Report v1", sha256="a" * 64)),
        ("b/report.md", reading(memo_text("Two."), title="Survey Report v2", sha256="b" * 64)),
    )
    unversioned = view_of(
        ("a/report.md", reading(memo_text("One."), title="Survey Report", sha256="a" * 64)),
        (
            "b/report.md",
            reading(memo_text("Two."), title="Survey Report", sha256="b" * 64, date="2025-04"),
        ),
    )

    first, second = (d.doc_id for d in undated.citable)
    assert families_of(undated) == {
        first: (first, "superseded", second),
        second: (first, "latest", None),
    }
    # One member is undated and neither has a version token: the partition names no latest
    # member, so neither is guessed.
    one, two = (d.doc_id for d in unversioned.citable)
    assert families_of(unversioned) == {
        one: (one, "unordered", None),
        two: (one, "unordered", None),
    }


def metadata_dated(doc: DocumentReading, iso: str) -> DocumentReading:
    return doc.model_copy(update={"date": DocumentDate(iso=iso, basis="metadata")})


def test_a_newer_file_metadata_date_never_supersedes_a_version() -> None:
    final = metadata_dated(reading(memo_text("Final."), title="Survey Report"), "2025-01-10")
    draft = metadata_dated(reading(memo_text("Draft."), title="Survey Report"), "2025-06-30")
    view = view_of(("a/report-final.md", final), ("b/report-draft.md", draft))
    final_id, draft_id = (d.doc_id for d in view.citable)
    gateway = FakeGateway()

    members = families_of(view, gateway)

    # Every member has a date of one precision and one is strictly latest, but file metadata
    # proves no supersession: the family stays unordered.
    assert members == {
        final_id: (final_id, "unordered", None),
        draft_id: (final_id, "unordered", None),
    }
    (request,) = gateway.of_type(PartitionVersions)
    assert [c.date for c in request.cards] == [
        "2025-01-10 (file metadata)",
        "2025-06-30 (file metadata)",
    ]
    assert "Date: 2025-06-30 (file metadata)" in request.text()
    assert "never proves that one version supersedes another" in request.instructions
    assert induction.version_date(reading(["x"], date="2025-03")) == "2025-03 (printed)"
    printed_text = reading(["x"]).model_copy(
        update={"card": reading(["x"]).card.model_copy(update={"doc_date": "Spring 2025"})}
    )
    assert induction.version_date(printed_text) == "Spring 2025 (printed, not parsed)"
    assert induction.version_date(reading(["x"])) == "not stated"


def partition(*families: tuple[Sequence[str], str | None]) -> VersionPartitionDraft:
    return VersionPartitionDraft(
        families=[
            ProposedVersionFamily(doc_ids=list(ids), latest_doc_id=latest)
            for ids, latest in families
        ]
    )


def test_a_partition_must_place_every_document_once_and_name_a_latest_member_of_its_family() -> (
    None
):
    component = ["doc_a", "doc_b", "doc_c"]

    def rejections(draft: VersionPartitionDraft) -> tuple[str, ...]:
        checked = induction.check_partition(draft, component)
        assert checked.result is None
        return checked.rejections

    accepted = induction.check_partition(
        partition((["doc_c", "doc_a"], "doc_c"), (["doc_b"], None)), component
    ).result
    assert accepted == (
        induction.PartitionedFamily(("doc_a", "doc_c"), "doc_c"),
        induction.PartitionedFamily(("doc_b",), None),
    )
    assert rejections(partition((["doc_a", "doc_b"], None))) == (
        "no family lists the documents doc_c",
    )
    assert "'doc_b' is placed in more than one family" in rejections(
        partition((["doc_a", "doc_b"], None), (["doc_b", "doc_c"], None))
    )
    assert "'doc_x' is not a document of these cards" in rejections(
        partition((["doc_a", "doc_b", "doc_c", "doc_x"], None))
    )
    assert "latest_doc_id 'doc_c' is not a member of its family" in rejections(
        partition((["doc_a", "doc_b"], "doc_c"), (["doc_c"], None))
    )
    assert "a family lists no documents" in rejections(partition((component, None), ([], None)))


def test_an_invalid_partition_is_rerun_once_then_raises() -> None:
    view = view_of(
        ("a/report.md", reading(memo_text("One."), title="Survey Report v1")),
        ("b/report.md", reading(memo_text("Two."), title="Survey Report v2")),
    )
    first, _ = (d.doc_id for d in view.citable)
    missing = partition(([first], None))
    gateway = FakeGateway(versions_script=[missing, missing])

    with pytest.raises(RejectedOutputError, match=r"version partition of .* still rejected"):
        families_of(view, gateway)

    initial, rerun = gateway.of_type(PartitionVersions)
    assert gateway.calls == [
        "screen_version_components",
        "partition_versions",
        "partition_versions",
    ]
    assert initial.feedback is None and rerun.feedback is not None
    assert "no family lists the documents" in rerun.feedback


def test_cached_version_screen_refusal_still_requires_a_checked_partition(tmp_path: Path) -> None:
    view = view_of(
        ("a.md", reading(["Draft."], title="Field Report v1")),
        ("b.md", reading(["Final."], title="Field Report v2")),
    )
    first, last = view.citable_order
    api = ScriptedOpenAI()
    api.script("/decisions", decision_body([None]))
    api.script(
        "/responses",
        structured_body(partition(([first], None))),
        structured_body(partition(([last, first], last))),
    )
    with BuildCache(tmp_path / "cache.db") as cache, InductionExecutor(1) as pool:
        gateway = api.gateway(cache=cache)
        for _ in range(2):
            result = induction.version_families(gateway, view, report_roles(view), pool)
            assert result.members[first] == (first, "superseded", last)
            assert result.refusals == 1
            assert {row.operation: row.calls for row in gateway.meter.rows()} == {
                "screen_version_components": 1,
                "partition_versions": 2,
            }


def test_version_screen_provider_failure_stops_before_partition() -> None:
    view = view_of(
        ("a.md", reading(["Draft."], title="Field Report v1")),
        ("b.md", reading(["Final."], title="Field Report v2")),
    )
    api = ScriptedOpenAI()
    api.script("/decisions", decision_body([]))
    api.defaults["VersionPartitionDraft"] = partition((list(view.citable_order), None))
    with InductionExecutor(1) as pool, pytest.raises(ProviderError, match="0 answers for 1"):
        induction.version_families(api.gateway(), view, report_roles(view), pool)
    assert not api.requests("/responses")


def test_families_from_a_partition_keep_every_snapshot_family_invariant(tmp_path: Path) -> None:
    from arkive_rag.snapshot import TopicSnapshot, write_snapshot

    body = " ".join(f"Gauge {i} was read at the north abutment every hour." for i in range(60))
    files = {
        "a/report.md": f"# Bridge Report\n\n{body}\n\nFinal.",
        "b/report-copy.md": f"# Bridge Report\n\n{body}\n\nFinal.",
        "c/report-draft.md": f"# Bridge Report\n\n{body}\n\nDraft.",
    }
    report, copy, draft = (document_id(p) for p in files)
    outcomes = {
        None: {
            report: ("unordered", None),
            copy: ("superseded", report),
            draft: ("unordered", None),
        },
        report: {
            report: ("latest", None),
            copy: ("superseded", report),
            draft: ("superseded", report),
        },
    }
    for latest, expected in outcomes.items():
        root = tmp_path / str(latest)
        gateway = FakeGateway(versions_script=[partition(([draft, report], latest))])
        corpus = compile_files(root / "corpus", files, gateway)
        roles = {d.doc_id: d.role for d in corpus.documents}

        assert {d: (r.version_status, r.superseded_by) for d, r in roles.items()} == expected
        assert {r.family_id for r in roles.values()} == {report}
        write_snapshot(corpus, root / "t.arkive.db")
        with TopicSnapshot.open(root / "t.arkive.db") as snap:
            assert snap.document(draft).version_status == expected[draft][0]


def project_report(n: int, template: str, own: str, title: str) -> tuple[str, DocumentReading]:
    return (f"p{n:02d}/report.md", reading([f"{template}\n\n{own}"], title=title))


def test_boilerplate_shared_across_projects_proposes_no_version_pair() -> None:
    # A long house template every project report repeats, more than VERSION_COMMON_POSTING times.
    template = " ".join(f"Standard clause {i} of the house terms applies here." for i in range(60))
    projects = VERSION_COMMON_POSTING + 2

    def own(n: int) -> str:
        return " ".join(f"site{n} finding{i} recorded at bay{n}x{i} today" for i in range(30))

    view = view_of(
        *(
            project_report(n, template, own(n), f"Assessment {chr(65 + n)}")
            for n in range(projects)
        ),
        ("zz/harbour-study-v1.md", reading([f"{template}\n\n{own(99)}"], title="Harbour Study v1")),
        (
            "zz/harbour-study-v2.md",
            reading([f"{template}\n\n{own(99)} Revised."], title="Harbour Study v2"),
        ),
    )
    v1, v2 = (d.doc_id for d in view.citable[-2:])

    pairs = induction.version_candidates(view, report_roles(view))

    # Only the two versions share distinctive text; the template counts in neither part of a
    # score, so it neither proposes the project reports nor dilutes the real pair.
    assert [(a, b) for a, b, _ in pairs] == [(v1, v2)]
    assert pairs[0][2] > 0.9


def test_oversized_components_drop_their_weakest_pairs_deterministically() -> None:
    order = {f"d{n:02d}": n for n in range(20)}
    # A chain d00 - d01 - ... - d19, its link d09 - d10 the weakest.
    chain = [(f"d{n:02d}", f"d{n + 1:02d}", 0.2 if n == 9 else 0.9) for n in range(19)]

    found = induction.version_components(order, chain)

    assert found.dropped_edges == 1
    assert found.components == (
        tuple(f"d{n:02d}" for n in range(10)),
        tuple(f"d{n:02d}" for n in range(10, 20)),
    )
    assert all((a, b) != ("d09", "d10") for edges in found.edges for a, b, _ in edges)
    assert induction.version_components(order, list(reversed(chain))) == found
    # Equal scores: pairs join in path order until a component would pass the bound.
    flat = [(a, b, 0.5) for a, b, _ in chain]
    capped = induction.version_components(order, flat)
    assert [len(c) for c in capped.components] == [MAX_VERSION_COMPONENT_DOCS, 4]
    assert capped.dropped_edges == 1


def test_a_document_cut_off_by_the_component_bound_is_sole_without_a_partition_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    count = MAX_VERSION_COMPONENT_DOCS + 1
    view = view_of(
        *(
            (f"r{n:02d}/report.md", reading(memo_text(f"Ring {n}."), title=f"Ring {n}"))
            for n in range(count)
        )
    )
    ids = list(view.citable_order)
    # Equal scores join in path order, so the pair reaching the 17th document is dropped.
    chain = [(ids[n], ids[n + 1], 0.5) for n in range(count - 1)]
    monkeypatch.setattr(induction, "version_candidates", lambda view, roles: chain)
    gateway = FakeGateway()

    with InductionExecutor(1) as pool:
        found = induction.version_families(gateway, view, report_roles(view), pool)

    assert found.dropped_edges == 1
    assert induction.version_components(view.citable_order, chain).components == (
        tuple(ids[:MAX_VERSION_COMPONENT_DOCS]),
    )
    (request,) = gateway.of_type(PartitionVersions)
    assert len(request.cards) == MAX_VERSION_COMPONENT_DOCS
    assert found.members[ids[-1]] == (ids[-1], "sole", None)


def test_a_build_reports_the_version_pairs_it_dropped_to_bound_each_partition() -> None:
    def block(k: int) -> str:
        return " ".join(f"block{k} word{i} at ring{k}x{i}" for i in range(40))

    # Each report shares a block with the next, so they chain into one component of 20.
    view = view_of(
        *(
            (
                f"r{n:02d}/report.md",
                reading([f"{block(n)} {block(n + 1)}"], title=f"Ring {chr(65 + n)}"),
            )
            for n in range(20)
        )
    )
    gateway = FakeGateway()

    knowledge = induce(view.documents, [], gateway, topic="t", max_concurrency=1)

    requests = gateway.of_type(PartitionVersions)
    assert knowledge.report.dropped_version_edges >= 1
    assert sum(len(r.cards) for r in requests) == 20
    assert max(len(r.cards) for r in requests) <= MAX_VERSION_COMPONENT_DOCS
    assert max(prompt_chars(r) for r in requests) <= MAX_PROMPT_CHARS
    assert induction.INDUCTION_EFFORTS["partition_versions"] == "medium"


def test_version_candidates_keep_a_bounded_number_of_partners_per_document() -> None:
    documents = VERSION_COMMON_POSTING
    view = view_of(
        *(
            (
                f"p{n:02d}/report.md",
                reading(memo_text(f"Copy {n}."), title="Same report", sha256=f"{n:064d}"),
            )
            for n in range(documents)
        )
    )

    pairs = induction.version_candidates(view, report_roles(view))

    partners: dict[str, int] = {}
    for a, b, _ in pairs:
        partners[a] = partners.get(a, 0) + 1
        partners[b] = partners.get(b, 0) + 1
    # Every document keeps its best MAX_VERSION_PARTNERS; a pair kept by either side stays.
    assert len(pairs) <= documents * MAX_VERSION_PARTNERS
    assert all(
        a < b for a, b in ((view.citable_order[x], view.citable_order[y]) for x, y, _ in pairs)
    )
    assert min(partners.values()) >= MAX_VERSION_PARTNERS


# Feedback lessons.


def test_feedback_lessons_are_located_and_confirmed_one_request_per_section(
    tmp_path: Path,
) -> None:
    comments = "\n\n".join(f"Reviewer: State the datum used for item {i}." for i in range(30))
    files = {
        "p1/memo.md": "# Memo\n\nDeliverable: memo\n\nThe datum is LAT.",
        "p1/review.md": f"# Review\n\nDeliverable: review notes\n\n## Comments\n\n{comments}\n",
    }
    gateway = FakeGateway()

    corpus = compile_files(tmp_path, files, gateway)

    review = document_id("p1/review.md")
    assert len(corpus.feedback_lessons) == 30
    assert {
        (lesson.source_doc_id, lesson.section_id, lesson.target_types)
        for lesson in corpus.feedback_lessons
    } == {(review, sec("p1/review.md", 2), ("memo",))}
    # Thirty lessons of one section are confirmed by one decision request, not thirty.
    checks = [ps for op, _, ps in gateway.judged if op == "check_feedback_lessons"]
    assert [len(ps) for ps in checks] == [30]
    assert corpus.build_report.dropped_feedback_lessons == 0


class DoubtsLessons(FakeGateway):
    def judge(self, operation: str, evidence: str, predicates: Sequence[str]) -> list[float | None]:
        answers = super().judge(operation, evidence, predicates)
        if operation == "check_feedback_lessons":
            return [None if "jargon" in p else 0.2 for p in predicates]
        return answers


def test_unsupported_or_unlocated_feedback_lessons_are_dropped_and_counted(
    tmp_path: Path,
) -> None:
    lost = FeedbackLessonsDraft(
        lessons=[
            FeedbackLessonDraft(statement="Name the audience.", quote="not in the review at all"),
            FeedbackLessonDraft(
                statement="Cut the jargon from the opening line.",
                quote="Cut the jargon from the opening",
            ),
        ]
    )
    gateway = FakeGateway(lesson_script=[lost, lost])

    corpus = compile_files(tmp_path / "unlocated", MARKETING_CORPUS, gateway)

    _, rerun = gateway.of_type(ExtractFeedbackLessons)
    assert rerun.feedback is not None and "not in the review at all" in rerun.feedback
    assert [lesson.statement for lesson in corpus.feedback_lessons] == [
        "Cut the jargon from the opening line."
    ]
    assert corpus.build_report.discarded_unlocated_quotes == 1

    doubted = compile_files(tmp_path / "doubted", MARKETING_CORPUS, DoubtsLessons())
    assert doubted.feedback_lessons == ()
    assert doubted.build_report.dropped_feedback_lessons == 1
    assert doubted.build_report.judge_refusals["check_feedback_lessons"] == 1


def test_an_oversized_feedback_table_is_read_in_batches_that_repeat_its_header() -> None:
    header = "| Comment | Response |\n| --- | --- |"
    rows = "\n".join(
        f"| Reviewer asked for item {i} to be clarified at length. | Accepted; clarified. |"
        for i in range(900)
    )
    markdown = f"## Comments\n\n{header}\n{rows}"
    view = view_of(("p1/review.md", reading([markdown], title="Review")))
    (doc,) = view.citable

    batches = induction.feedback_batches(doc)

    assert len(markdown) > 2 * FEEDBACK_BATCH_CHARS and len(batches) >= 3
    pieces = [s.markdown for batch in batches for s in batch]
    assert pieces[0].startswith("## Comments")
    assert all(piece.startswith(header) for piece in pieces[1:])
    assert all(len(piece) <= FEEDBACK_BATCH_CHARS + len(header) + 1 for piece in pieces)
    # Every row is read once, apart from the repeated header.
    assert sum(piece.count("Accepted; clarified.") for piece in pieces) == 900


def test_markdown_pieces_keep_line_order_and_repeat_pipeless_table_headers() -> None:
    long_line = "b" * 30
    assert induction._split_markdown(f"{'a' * 10}\n{long_line}\nccccc", 20) == [
        "a" * 10,
        "b" * 20,
        "b" * 10,
        "ccccc",
    ]
    header = "Comment | Response\n--- | ---"
    rows = "\n".join(f"Row {i} | Accepted" for i in range(40))
    pieces = induction._split_markdown(f"{header}\n{rows}", 120)
    assert len(pieces) > 2 and all(len(p) <= 120 for p in pieces)
    assert all(p.startswith(header) for p in pieces)
    body = [line for p in pieces for line in p.split("\n") if line.startswith("Row")]
    assert body == rows.split("\n")
    # A row too long for any piece is cut as text; the next row still comes under the header.
    oversized = f"{header}\nRow 0 | Accepted\nRow 1 | {'x' * 200}\nRow 2 | Accepted"
    pieces = induction._split_markdown(oversized, 120)
    assert pieces[-1] == f"{header}\nRow 2 | Accepted"


def test_feedback_batches_count_each_section_label_within_the_batch_size() -> None:
    # Two hundred short comments under very long headings: their labels, not their text,
    # make up most of a batch.
    markdowns = [f"Reviewer: comment {i}." for i in range(200)]
    headings = ["Comments > " + "Long heading words " * 40 + str(i) for i in range(200)]
    view = view_of(("p1/review.md", reading(markdowns, title="Review", headings=headings)))
    (doc,) = view.citable

    batches = induction.feedback_batches(doc)

    assert len(batches) > 1
    for batch in batches:
        assert len("\n\n".join(s.render() for s in batch)) <= FEEDBACK_BATCH_CHARS
        request = ExtractFeedbackLessons("Review", ("memo",), batch, "x" * 6_000)
        assert prompt_chars(request) <= MAX_PROMPT_CHARS
    assert [s.markdown for b in batches for s in b] == markdowns


def test_lessons_with_blank_statements_or_none_located_are_rejected() -> None:
    sections = (induction.LessonSection("doc_a_sec_001", "Comments", "Reviewer: cite the datum."),)
    blank = FeedbackLessonsDraft(
        lessons=[
            FeedbackLessonDraft(statement=" ", quote="cite the datum"),
            FeedbackLessonDraft(statement="Cite the datum.", quote="cite the datum"),
        ]
    )
    lost = FeedbackLessonsDraft(
        lessons=[FeedbackLessonDraft(statement="Cite the datum.", quote="not there")]
    )

    reduced = induction.locate_lessons(blank, sections, rerun_of_unlocated=False)
    nothing = induction.locate_lessons(lost, sections, rerun_of_unlocated=False)
    empty_rerun = induction.locate_lessons(
        FeedbackLessonsDraft(lessons=[]), sections, rerun_of_unlocated=True
    )

    assert reduced.result is not None and reduced.result.lessons == (
        ("Cite the datum.", "doc_a_sec_001"),
    )
    assert reduced.rejections == ("the lesson quoting 'cite the datum' has a blank statement",)
    # Lessons proposed and none located is a broken reading, and so is an empty rerun of it.
    assert nothing.result is None
    assert (
        empty_rerun.result is None and "none of them could be located" in empty_rerun.rejections[0]
    )
    assert "accepted or resolved, not one they rejected" in induction.lesson_predicate("x")


def test_lesson_instructions_strip_project_values_but_keep_house_wide_constants() -> None:
    instructions = " ".join(ExtractFeedbackLessons.instructions.split())

    assert "Leave out every project-specific value: client, site and person names" in instructions
    assert "fees, coordinates and project dates" in instructions
    assert "Keep a house-wide constant when the reviewer establishes or enforces it" in instructions
    for constant in (
        "standard reference value or equipment setting",
        "standard period or duration",
        "standard threshold or tolerance",
    ):
        assert constant in instructions
    assert "regulatory or methodology clause and its required value" in instructions


def test_a_superseded_review_gives_no_lessons(tmp_path: Path) -> None:
    def review(version: str, date: str, comment: str) -> str:
        return (
            f"# Spring Review {version}\n\nDeliverable: review notes\nDate: {date}\n\n"
            "## Comments\n\nThe social brief was read by the whole panel this week.\n\n"
            f"Reviewer: {comment}\n"
        )

    files = {
        "p1/brief.md": "# Brief\n\nDeliverable: campaign brief\n\nA brief.",
        "p1/review-v1.md": review("v1", "2025-01-10", "Add more jargon to the opening line."),
        "p1/review-v2.md": review("v2", "2025-02-10", "Cut the jargon from the opening line."),
    }
    gateway = FakeGateway()

    corpus = compile_files(tmp_path, files, gateway)

    first = document_id("p1/review-v1.md")
    roles = {d.doc_id: d.role for d in corpus.documents}
    assert roles[first].version_status == "superseded"
    assert [lesson.statement for lesson in corpus.feedback_lessons] == [
        "Cut the jargon from the opening line."
    ]
    assert [r.doc_title for r in gateway.of_type(ExtractFeedbackLessons)] == ["Spring Review v2"]


def test_a_review_quoting_a_deliverable_does_not_make_its_text_recur() -> None:
    passage = "Survey results describe the seabed on the survey dates only and certify nothing."
    view = view_of(
        ("p1/memo.md", reading([passage], title="Memo")),
        ("p1/review.md", reading([f"The memo says: {passage}"], title="Review")),
    )
    memo, review = (d.doc_id for d in view.citable)
    roles = {
        memo: induction.ProposedRole("memo", False, ()),
        review: induction.ProposedRole("review notes", True, ("memo",)),
    }

    assert induction.unit_clusters(view, roles) == ()
    as_deliverable = {**roles, review: induction.ProposedRole("memo", False, ())}
    assert len(induction.unit_clusters(view, as_deliverable)) == 1


# Every induction request on its rerun.


def test_every_induction_request_stays_within_the_prompt_bound_on_its_rerun() -> None:
    feedback = induction.rejection_feedback([f"quote {'x' * 5_000} {n}" for n in range(200)])
    # A term with a 5,000-character kind, 300 long aliases, and an alias of 20,000 characters
    # that another document's section holds verbatim.
    huge_alias = "datum " * 3_400
    odd = TermObservation(
        term="Survey datum",
        kind="kind " * 1_000,
        aliases=(huge_alias, *(f"alias {n} " * 40 for n in range(300))),
        quote="The survey datum is defined here.",
        defines=True,
        section_ordinal=1,
    )
    (odd_cluster,) = term_clusters(
        view_of(
            ("p1/a.md", reading(["The survey datum is defined here."], [odd], title="A")),
            ("p2/b.md", reading([f"Words. {huge_alias} more words."], title="B")),
        )
    )
    notes = induction.notes_text(
        [CuratorNote(scope_path=f"n{i}/AGENTS.md", content="Intent. " * 2_000) for i in range(9)]
    ).text
    digests = [
        induction.DocumentDigest(
            f"doc_{n:010d}",
            "/".join(["folder" * 30] * 3) + f"/{n}.md",
            "pdf",
            "1 January 2025",
            "type " * 40,
            "title " * 40,
            "summary " * 60,
            (LocatedAttribute(name="client", value="client " * 30, section_ordinal=1),),
        )
        for n in range(400)
    ]
    folders = tuple(f"{'folder' * 20}/{n}" for n in range(2_000))
    labels = tuple(
        TypeLabel(f"label {n} " + "word " * 10, 3, ("title " * 20,) * 3, ("review " * 20,) * 3)
        for n in range(700)
    )
    catalog = tuple(
        induction.GuideEntry(
            f"doc_{n:010d}",
            f"{n:04d}.md",
            "title " * 40,
            None,
            "type",
            "summary " * 80,
            f"doc_{n:010d}_sec_001",
            tuple((f"doc_{n:010d}_sec_{k:03d}", "heading " * 30) for k in range(2, 8)),
        )
        for n in range(600)
    )
    facet = Facet(
        name="client",
        description="d " * 200,
        binding="content",
        values=tuple(
            FacetValue(value=f"v{n} " * 20, description="d", aliases=(), folders=())
            for n in range(300)
        ),
    )
    quotes = [
        TermObservation(
            term="Gauge datum",
            kind="concept",
            aliases=tuple(f"alias {n} " * 5 for n in range(3)),
            quote="The gauge datum is " + "long " * 200,
            defines=n % 7 == 0,
            section_ordinal=1,
        )
        for n in range(350)
    ]
    glossary_view = view_of(
        *(
            (f"p{n:03d}/memo.md", reading([f"Gauge datum note {n}."], [quotes[n]], title=f"M{n}"))
            for n in range(350)
        )
    )
    (cluster,) = term_clusters(glossary_view)
    # Facet proposals with as many values as one request lists, and a partition request of the
    # largest component, every card field and pair at its longest.
    proposed_values = induction.facet_proposals(
        [
            [
                content_facet(
                    f"facet_{n}",
                    *(facet_value(f"value {n} {k}", f"alias {k}", folders=[]) for k in range(130)),
                )
                for n in range(6)
            ]
        ]
    )
    candidate = induction.FacetCandidate(
        "client",
        "d" * 500,
        "content",
        10_000,
        (facet_value("x" * (induction.MAX_FACET_PROPOSALS_CHARS - len("1. ''"))),),
    )
    candidates = tuple(replace(candidate, name=f"item{n:036d}") for n in range(160))
    cards = tuple(
        induction.VersionCard(
            f"doc_{n:010d}",
            "folder/" * 400,
            "docx",
            10**19 - 1,
            "d" * 40 + " (printed, not parsed)",
            "type " * 400,
            (LocatedAttribute(name="client", value="c " * 500, section_ordinal=1),) * 40,
            "title " * 400,
            "summary " * 2_000,
            ("heading " * 400,) * 12,
        )
        for n in range(MAX_VERSION_COMPONENT_DOCS)
    )
    overlaps = tuple((a.doc_id, b.doc_id, 0.123456) for a, b in itertools.combinations(cards, 2))
    largest = PartitionVersions(cards, overlaps)
    assert len(largest.text()) + len(induction.VERSION_SCREEN_PREDICATE) <= MAX_PROMPT_CHARS
    requests: list[Any] = [
        OrganiseCorpus(folders, notes, induction.digest_batches(digests)[0], "batch 1 of 9"),
        CanonicaliseTypes(labels),
        CanonicaliseFacets(notes, proposed_values),
        induction.SelectFacets(notes, candidates),
        induction.GroupFacetValues(notes, candidate),
        largest,
        WriteGuide(
            "t",
            notes,
            catalog,
            (facet,) * 6,
            tuple("term " * 5 for _ in range(2_000)),
            tuple(induction.TypeSummaryLine(f"type {n}", "d " * 100, 3, 1) for n in range(400)),
        ),
        WriteGlossary((cluster,)),
        WriteGlossary((odd_cluster,)),
        ExtractFeedbackLessons(
            "Review",
            tuple(f"deliverable type {n} " + "z" * 60 for n in range(1_300)),
            (induction.LessonSection("doc_a_sec_001", "Comments", "c" * FEEDBACK_BATCH_CHARS),),
        ),
        WriteGuide(
            "topic " * 10_000,
            notes,
            catalog,
            (facet,) * 6,
            tuple("term " * 5 for _ in range(2_000)),
            tuple(induction.TypeSummaryLine(f"type {n}", "d " * 100, 3, 1) for n in range(400)),
        ),
    ]

    # A term found in 350 documents keeps a bounded number of quotes, defining ones first.
    assert len(cluster.quotes) == induction.MAX_QUOTES_PER_TERM
    # A binding question reads a bounded card and outline, and quotes bounded descriptions.
    (bound_doc,) = view_of(
        (
            "p1/memo.md",
            reading(
                [f"Part {k}." for k in range(2_000)],
                title="title " * 2_000,
                summary="summary " * 10_000,
                attributes=[LocatedAttribute(name="client", value="c " * 500, section_ordinal=1)]
                * 300,
            ),
        )
    ).citable
    wide_facet = facet.model_copy(update={"description": "d " * 10_000})
    longest = max(
        len(
            induction.binding_predicate(
                wide_facet, v.model_copy(update={"description": "v " * 9_000})
            )
        )
        for v in facet.values
    )
    assert len(induction.binding_evidence(bound_doc)) + longest <= MAX_PROMPT_CHARS
    # However long its kind, aliases or matched alias, a term renders within a bound.
    (occurrence,) = odd_cluster.occurrences
    assert len(occurrence.snippet) == induction.OCCURRENCE_CHARS
    assert len(odd_cluster.render()) < 12_000
    assert all(q.defines for q in cluster.quotes)
    assert len(feedback) <= induction.MAX_REJECTION_FEEDBACK_CHARS
    assert len(induction.facet_proposal_text(proposed_values)) > 40_000
    for request in requests:
        for rerun in (request, replace(request, feedback=feedback)):
            assert prompt_chars(rerun) <= MAX_PROMPT_CHARS, type(request).__name__


# Glossary.


def senses(corpus: CompiledCorpus, term: str) -> list[tuple[str | None, tuple[str, ...]]]:
    (entry,) = [e for e in corpus.glossary if e.term == term]
    return [(s.definition, s.citations) for s in entry.senses]


def test_glossary_keeps_defined_terms_separate_senses_and_undefined_terms(
    tmp_path: Path,
) -> None:
    corpus = compile_files(tmp_path, MARKETING_CORPUS)

    assert [e.term for e in corpus.glossary] == ["Churn", "CTA", "ICP"]
    assert senses(corpus, "Churn") == [
        (
            "Lapsed members. Churn is the share of members who stop buying within a year.",
            (f"{LOYALTY_BRIEF}_sec_002",),
        )
    ]
    # Two documents define CTA differently: two senses, each citing its own section.
    assert senses(corpus, "CTA") == [
        (
            "CTA (call to action) is the button that closes every email.",
            (f"{LOYALTY_BRIEF}_sec_003",),
        ),
        (
            "CTA (call to action) means the single step a reader should take next.",
            (f"{SPRING_BRIEF}_sec_003",),
        ),
    ]
    (cta,) = [e for e in corpus.glossary if e.term == "CTA"]
    assert cta.aliases == ("call to action",)
    # Used in two documents, defined in neither: discoverable, with no definition.
    assert senses(corpus, "ICP") == [
        (None, (f"{SPRING_BRIEF}_sec_003", f"{SPRING_REVIEW}_sec_002"))
    ]
    assert corpus.build_report.unsupported_definitions == 0


class DoubtsChurn(FakeGateway):
    def judge(self, operation: str, evidence: str, predicates: Sequence[str]) -> list[float | None]:
        answers = super().judge(operation, evidence, predicates)
        if operation == "check_definitions" and '"Churn"' in predicates[0]:
            return [0.2]
        if operation == "check_definitions" and "button" in predicates[0]:
            return [None]
        return answers


def test_definitions_the_judge_does_not_support_become_undefined_and_are_counted(
    tmp_path: Path,
) -> None:
    corpus = compile_files(tmp_path, MARKETING_CORPUS, DoubtsChurn())

    assert senses(corpus, "Churn") == [(None, (f"{LOYALTY_BRIEF}_sec_002",))]
    assert senses(corpus, "CTA")[0] == (None, (f"{LOYALTY_BRIEF}_sec_003",))
    assert senses(corpus, "CTA")[1][0] is not None
    assert corpus.build_report.unsupported_definitions == 2
    assert corpus.build_report.judge_refusals == {"check_definitions": 1}


def glossary_draft(
    term: str, citations: list[list[str]], aliases: Sequence[str] = ()
) -> GlossaryDraft:
    return GlossaryDraft(
        entries=[
            GlossaryEntryDraft(
                term=term,
                kind="acronym",
                aliases=list(aliases),
                senses=[SenseDraft(definition=None, citations=c) for c in citations],
            )
        ]
    )


def test_every_glossary_citation_must_contain_a_form_the_entry_publishes(tmp_path: Path) -> None:
    # The proposal's second section says only "LAT"; the entry publishes neither "LAT" nor an
    # alias for it.
    unpublished = glossary_draft("Lowest astronomical tide", [[f"{ESTUARY_PROPOSAL}_sec_002"]])
    gateway = FakeGateway(glossary_script=[unpublished, unpublished])

    # Still unmatched after the rerun: the citation is dropped, then the sense and the term it
    # leaves without one, though the batch holds no other term.
    dropped = compile_files(tmp_path, BATHYMETRY_CORPUS, gateway)
    first, rerun = gateway.of_type(WriteGlossary)
    assert [c.term for c in first.clusters] == ["LAT"]
    assert rerun.feedback is not None and "add the form used there as an alias" in rerun.feedback
    assert dropped.glossary == ()
    assert dropped.glossary_omissions == GlossaryOmissions(citations=1, senses=1, terms=1)
    assert dropped.build_report.unsupported_definitions == 0

    # A rerun that fixes the citation drops nothing.
    corrected = compile_files(
        tmp_path / "corrected", BATHYMETRY_CORPUS, FakeGateway(glossary_script=[unpublished])
    )
    assert [e.term for e in corrected.glossary] == ["LAT"]
    assert corrected.glossary_omissions == GlossaryOmissions(citations=0, senses=0, terms=0)

    published = glossary_draft(
        "Lowest astronomical tide", [[f"{ESTUARY_PROPOSAL}_sec_002"]], ["LAT"]
    )
    corpus = compile_files(
        tmp_path / "ok", BATHYMETRY_CORPUS, FakeGateway(glossary_script=[published])
    )
    assert [(e.term, e.aliases) for e in corpus.glossary] == [
        ("Lowest astronomical tide", ("LAT",))
    ]


def test_a_rerun_reduces_each_sense_to_its_matched_citations_and_judges_only_those(
    tmp_path: Path,
) -> None:
    loyalty = {n: f"{LOYALTY_BRIEF}_sec_00{n}" for n in (2, 3)}
    unknown = "doc_0000000000_sec_001"

    def entry(term: str, senses: list[tuple[str | None, list[str]]]) -> GlossaryEntryDraft:
        return GlossaryEntryDraft(
            term=term,
            kind="concept",
            aliases=["call to action"] if term == "CTA" else [],
            senses=[SenseDraft(definition=d, citations=c) for d, c in senses],
        )

    button = "CTA (call to action) is the button that closes every email."
    draft = GlossaryDraft(
        entries=[
            # The audience section never names "Churn" as drafted here.
            entry("Churn", [(None, [f"{SPRING_BRIEF}_sec_002"])]),
            entry(
                "CTA",
                [
                    # One matched citation kept, a repeated unmatched one dropped once.
                    (button, [loyalty[3], loyalty[2], loyalty[2]]),
                    # An unmatched and an unknown ID: the sense goes.
                    ("A second meaning.", [loyalty[2], unknown]),
                ],
            ),
            entry("ICP", [(None, [f"{SPRING_BRIEF}_sec_003"])]),
        ]
    )
    gateway = FakeGateway(glossary_script=[draft, draft])

    corpus = compile_files(tmp_path, MARKETING_CORPUS, gateway)

    rerun = gateway.of_type(WriteGlossary)[1].feedback
    assert rerun is not None
    assert f"'CTA': '{unknown}' is not a citable section ID" in rerun
    assert f"remove {loyalty[2]} from that sense without replacing it" in rerun
    assert [e.term for e in corpus.glossary] == ["CTA", "ICP"]
    assert senses(corpus, "CTA") == [(button, (loyalty[3],))]
    assert corpus.glossary_omissions == GlossaryOmissions(citations=4, senses=2, terms=1)
    assert corpus.build_report.unsupported_definitions == 0
    # The definition is judged against the kept citation alone.
    (judged,) = [e for op, e, _ in gateway.judged if op == "check_definitions"]
    assert f"=== {loyalty[3]}:" in judged
    assert f"=== {loyalty[2]}:" not in judged


def saline_crust(aliases: tuple[str, ...] = ()) -> TermObservation:
    """ "saline crust", observed with the footnote that explains it as its defining quote; the
    footnote is in section 2 and does not name the term."""
    return TermObservation(
        term="saline crust",
        kind="concept",
        aliases=aliases,
        quote="Having a high concentration of salt.",
        defines=True,
        section_ordinal=2,
    )


PAGE_IMAGE = encode_page_image(Image.new("RGB", (8, 8), "white"))


def pinned_reading(
    sections: Sequence[Sequence[tuple[str, int, int] | tuple[str, int, int, ChunkKind]]],
    terms: Sequence[TermObservation],
    *,
    paged: bool = True,
) -> DocumentReading:
    """A reading whose sections are made of pieces (prose unless a kind is given), each with
    its own page span: a PDF with a rendered page per page number its pieces reach, or, unless
    `paged`, a Markdown reading without pages."""
    doc = reading(["\n\n".join(text for text, *_ in pieces) for pieces in sections], terms)
    shaped = [[(*p, "prose")[:4] for p in pieces] for pieces in sections]
    numbers = sorted({n for pieces in shaped for _, a, b, _ in pieces for n in range(a, b + 1)})
    pages = tuple(
        RenderedPage(
            page_number=n,
            native_text="\n".join(t for ps in shaped for t, a, b, _ in ps if a <= n <= b),
            webp_bytes=PAGE_IMAGE,
            visual_summary="",
        )
        for n in numbers
    )
    return doc.model_copy(
        update={
            "format": "pdf" if paged else "md",
            "pages": pages if paged else (),
            "sections": tuple(
                section.model_copy(
                    update={
                        "page_start": min(a for _, a, _, _ in pieces),
                        "page_end": max(b for _, _, b, _ in pieces),
                        "pieces": tuple(
                            ChunkPiece(kind=kind, content=text, page_start=a, page_end=b)
                            for text, a, b, kind in pieces
                        ),
                    }
                )
                for section, pieces in zip(doc.sections, shaped, strict=True)
            ),
        }
    )


def footnoted_report(
    use: str,
    footnote: str = "\u2075",
    use_pages: tuple[int, int] = (2, 2),
    term: TermObservation | None = None,
    *,
    paged: bool = True,
) -> DocumentReading:
    """Section 1 (pages 1 to 2 at least) uses the term in a piece on `use_pages`; section 2
    (pages 2 to 3) starts with a piece on page 2 holding footnote `footnote`."""
    return pinned_reading(
        [
            [
                ("## Soils\n\nThe plain is flat.", 1, 1),
                (f"Its soils carry {use}, gravel and sand.", *use_pages),
                ("Dunes edge the plain.", 2, 2),
            ],
            [
                (
                    f"## Hydrology\n\nWater pools after rain.\n\n{footnote} Having a high"
                    " concentration of salt.",
                    2,
                    2,
                ),
                ("Floods recede by autumn.", 3, 3),
            ],
        ],
        [term or saline_crust()],
        paged=paged,
    )


def check_citations(
    view: CorpusView, term: str, *citations: str, aliases: Sequence[str] = ()
) -> Checked[induction.GlossaryBatch]:
    return induction.check_glossary(
        glossary_draft(term, [list(citations)], aliases), term_clusters(view), view
    )


def test_a_term_with_a_footnote_reference_is_cited_where_it_is_used_not_at_its_footnote() -> None:
    # The use and its footnote are in different sections, each in a prose piece on page 2.
    view = view_of(("p1/report.pdf", footnoted_report("a saline crust\u2075")))
    use, footnote = sec("p1/report.pdf", 1), sec("p1/report.pdf", 2)
    (cluster,) = term_clusters(view)
    assert [q.section_id for q in cluster.quotes] == [footnote]

    # The footnote alone, or beside the use, is no citation of the term; the rejection points
    # at the use instead of inviting an alias of the footnote's words.
    (rejection,) = check_citations(view, "saline crust", footnote).rejections
    assert f"cite where it occurs instead: {use} (excerpt:" in rejection
    assert "keep the definition null unless the cited sections establish it" in rejection
    assert "add the form used there as an alias" not in rejection
    # Beside the use in one sense, the footnote is only to be dropped; the use stays.
    assert check_citations(view, "saline crust", use, footnote).rejections == (
        f"{footnote} contains neither 'saline crust' nor an alias the entry gives; remove"
        f" {footnote} from that sense without replacing it, and keep the sense's citations that"
        f" hold the term, such as {use}; keep the definition only if those citations establish it",
    )
    # A use cited by another sense leaves the footnote's own sense without one.
    (alone,) = induction.check_glossary(
        glossary_draft("saline crust", [[use], [footnote]]), term_clusters(view), view
    ).rejections
    assert f"cite where it occurs instead: {use} (excerpt:" in alone
    assert "remove" not in alone
    used = check_citations(view, "saline crust", use)
    assert used.rejections == ()
    assert used.result is not None
    ((sense,),) = [e.senses for e in used.result.entries]
    assert (sense.definition, sense.citations) == (None, (use,))


def test_a_repair_names_the_owned_alias_an_entry_must_publish_to_cite_a_section() -> None:
    term = saline_crust(aliases=("salt crust",))
    view = view_of(("p1/report.pdf", footnoted_report("a salt crust\u2075", term=term)))
    use, footnote = sec("p1/report.pdf", 1), sec("p1/report.pdf", 2)

    (rejection,) = check_citations(view, "saline crust", footnote).rejections
    assert f"{use} after publishing the alias 'salt crust' (excerpt:" in rejection
    assert check_citations(view, "saline crust", use).rejections
    assert check_citations(view, "saline crust", use, aliases=["salt crust"]).rejections == ()


@pytest.mark.parametrize(
    ("form", "use", "footnote", "use_pages", "occurs"),
    [
        ("saline crust", "a saline crust\u2075", "\u2075", (2, 2), True),
        # The reference must end the word: a letter or digit after it joins it to the word.
        ("saline crust", "a saline crust\u2075fold", "\u2075", (2, 2), False),
        ("saline crust", "a saline crust\u20751", "\u2075", (2, 2), False),
        # A unit's power, a formula, a subscript and plain digits are not footnote references.
        ("km", "a km\u00b2 plain", "\u00b2", (2, 2), False),
        ("co2", "a rich CO\u2082\u2075 plain", "\u2075", (2, 2), False),
        ("co", "a CO\u2082 rich plain", "\u2082", (2, 2), False),
        ("pm", "a PM10 dusty plain", "10", (2, 2), False),
        # A reference whose footnote number differs.
        ("saline crust", "a saline crust\u2074", "\u2075", (2, 2), False),
        # The use is on page 1 and its footnote on page 2, though both sections span page 2.
        ("saline crust", "a saline crust\u2075", "\u2075", (1, 1), False),
        # The same number on page 3, where no footnote is.
        ("saline crust", "a saline crust\u2075", "\u2075", (3, 3), False),
        # A piece across two pages gives no page to bind the reference to.
        ("saline crust", "a saline crust\u2075", "\u2075", (2, 3), False),
        # A Japanese form after a particle ends at its reference; after a Han prefix it is
        # part of a longer compound.
        ("水位計", "毎朝の水位計\u2075", "\u2075", (2, 2), True),
        ("水位計", "毎朝水位計\u2075", "\u2075", (2, 2), False),
    ],
)
def test_only_a_superscript_with_its_footnote_on_the_same_page_ends_a_word(
    form: str, use: str, footnote: str, use_pages: tuple[int, int], occurs: bool
) -> None:
    view = view_of(("p1/report.pdf", footnoted_report(use, footnote, use_pages)))
    assert (view.term_match(sec("p1/report.pdf", 1), form) is not None) is occurs


def test_a_reading_without_rendered_pages_proves_no_footnote_reference() -> None:
    # The same text read without pages (its page 1 is no physical page) proves no reference.
    pageless = footnoted_report("a saline crust\u2075", paged=False)
    assert view_of(("p1/report.md", pageless)).term_match(sec("p1/report.md", 1), "crust") is None


def test_a_form_split_across_two_prose_pieces_on_one_page_is_no_form() -> None:
    # The section is on that one page, but its pieces are read one by one.
    split = pinned_reading(
        [[("A saline", 2, 2), ("crust\u2075 forms.", 2, 2), ("\u2075 Salt-rich.", 2, 2)]], []
    )
    view = view_of(("p1/split.pdf", split))
    assert view.term_match(sec("p1/split.pdf", 1), "crust") is not None
    assert view.term_match(sec("p1/split.pdf", 1), "saline crust") is None


def test_a_table_piece_neither_holds_a_footnote_reference_nor_supplies_a_footnote() -> None:
    # A table piece's header rows may be copied from another page.
    tabled = pinned_reading(
        [
            [
                ("Amount\u00b9 | Cost\n--- | ---\n\u00b2 Net | 5", 2, 2, "table"),
                ("The grand total\u00b9 rose.\n\n\u00b9 In dollars.", 2, 2),
                ("The unit price\u00b2 fell.", 2, 2),
            ]
        ],
        [],
    )
    view = view_of(("p1/tabled.pdf", tabled))
    assert view.term_match(sec("p1/tabled.pdf", 1), "grand total") is not None
    assert view.term_match(sec("p1/tabled.pdf", 1), "amount") is None
    assert view.term_match(sec("p1/tabled.pdf", 1), "unit price") is None


def test_a_piece_missing_from_its_section_text_proves_no_footnote_reference() -> None:
    doc = pinned_reading([[("A salt pan\u2075.\n\n\u2075 Salt-rich.", 2, 2)]], [])
    (section,) = doc.sections
    moved = doc.model_copy(
        update={"sections": (section.model_copy(update={"markdown": "Mud flats."}),)}
    )
    assert view_of(("p1/m.pdf", moved)).term_match(sec("p1/m.pdf", 1), "salt pan") is None
    assert view_of(("p1/m.pdf", doc)).term_match(sec("p1/m.pdf", 1), "salt pan") is not None


def test_a_footnote_binds_only_references_of_its_own_document_and_page() -> None:
    # The other document holds the same number on the same page, with no footnote of its own.
    view = view_of(
        ("p1/a.pdf", pinned_reading([[("The plain carries a saline crust\u2075.", 1, 1)]], [])),
        (
            "p2/b.pdf",
            pinned_reading([[("Its saline crust\u2075.\n\n\u2075 Salt-rich.", 1, 1)]], []),
        ),
    )
    assert view.term_match(sec("p1/a.pdf", 1), "saline crust") is None
    assert view.term_match(sec("p2/b.pdf", 1), "saline crust") is not None
    # Only the copy on the footnote's page is a reference.
    two_copies = pinned_reading(
        [
            [
                ("A saline crust\u2075 forms.\n\n\u2075 Salt-rich.", 4, 4),
                ("The salt pan\u2075.", 5, 5),
            ]
        ],
        [],
    )
    view = view_of(("p1/c.pdf", two_copies))
    assert view.term_match(sec("p1/c.pdf", 1), "saline crust") is not None
    assert view.term_match(sec("p1/c.pdf", 1), "salt pan") is None


@pytest.mark.parametrize(
    ("form", "text", "occurs"),
    [
        # A delimiter on one edge and a particle on the other: after the form, a particle not
        # followed by kana (or by a second particle that is not); before it, a particle after a
        # Han or katakana character.
        ("水位計", "● 水位計は毎朝確認する。", True),
        ("水位計", "毎朝、水位計を確認する。", True),
        ("水位計", "## 水位計の設置", True),
        ("水位計", "「水位計は」", True),
        ("水位計", "| 水位計で計測 |", True),
        ("ポンプ", "| ポンプでの運転 |", True),
        ("水位計", "交換後の水位計。", True),
        ("水位計", "ポンプの水位計。", True),
        # A parenthesised list whose katakana item closes with `等` (etc.); NFKC folds the
        # full-width brackets.
        ("ホース", "部品\uff08継手・ホース等\uff09を点検する。", True),
        ("ホース", "部品\uff08継手、ホース等\uff09を点検する。", True),
        # A compound: a Han or katakana neighbour, or kana that are no particle.
        ("水位計", "高水位計は毎朝確認する。", False),
        ("水位計", "● 水位計室は施錠する。", False),
        ("ポンプ", "● ハンドポンプを使う。", False),
        ("ポンプ", "● 使い捨てポンプを使う。", False),
        # Kana after a particle may continue a word that the particle's kana starts
        # (`のこぎり`, `へら`, `もり`), and a particle after kana may end a kana word
        # (`はと`, `こども`).
        ("電動", "● 電動のこぎり。", False),
        ("ゴム", "● ゴムへら。", False),
        ("見積", "● 見積もりを出す。", False),
        ("麦茶", "● はと麦茶。", False),
        ("食堂", "● こども食堂。", False),
        ("水位計", "の水位計。", False),
        # Particles on both edges give no delimiter.
        ("水位計", "毎朝の水位計は正確だ。", False),
        # `等` after a Han form edge may end a word (`不平等`, `最上等`); outside a
        # parenthesised list, or continuing a word, it is no enumeration suffix.
        ("不平", "格差・不平等。", False),
        ("最上", "評価\uff1a最上等。", False),
        ("排水管", "部品\uff08継手・排水管等\uff09", False),
        ("ホース", "継手・ホース等。", False),
        ("ホース", "部品\uff08継手・ホース等級\uff09", False),
        # Latin or digits beside the form, with no grammatical context.
        ("ポンプ", "● DCポンプを使う。", False),
        ("ポンプ", "● ポンプ2を使う。", False),
        ("pump", "● pumpを使う。", False),
        # One character, or a kana edge beside the particle.
        ("管", "● 管は細い。", False),
        ("たまねぎ", "● たまねぎを切る。", False),
        # English stays whole-word.
        ("crust", "a saline crusty plain", False),
        ("crust", "a saline crust, then", True),
    ],
)
def test_a_japanese_form_occurs_only_with_grammatical_evidence_at_both_edges(
    form: str, text: str, occurs: bool
) -> None:
    view = view_of(("p1/note.md", reading([text])))
    assert (view.term_match(sec("p1/note.md", 1), form) is not None) is occurs


def test_a_japanese_form_at_a_footnote_reference_needs_its_left_edge_inside_the_piece() -> None:
    # The prose splitter may cut a piece inside a compound (`高|水位計`), so a piece start is
    # no word edge; only the form ending at the verified reference counts.
    def cut(first: str, second: str) -> CorpusView:
        doc = pinned_reading([[(first, 2, 2), (f"{second}\n\n\u2075 補足。", 2, 2)]], [])
        (section,) = doc.sections
        whole = section.model_copy(update={"markdown": f"{first}{second}\n\n\u2075 補足。"})
        return view_of(("p1/cut.pdf", doc.model_copy(update={"sections": (whole,)})))

    fabricated = cut("測定は高", "水位計は点検記録\u2075、毎朝確認する。")
    assert fabricated.term_match(sec("p1/cut.pdf", 1), "水位計") is None
    later = cut("測定は高", "水位計は高精度の水位計\u2075。")
    match = later.term_match(sec("p1/cut.pdf", 1), "水位計")
    assert match is not None
    assert match.end() == len(match.string)


def test_a_japanese_term_is_cited_where_a_particle_closes_it_and_its_prompt_is_unchanged() -> None:
    def observed(quote: str) -> TermObservation:
        return TermObservation(
            term="水位計", kind="concept", aliases=(), quote=quote, defines=False, section_ordinal=1
        )

    view = view_of(
        ("p1/a.md", reading(["● 水位計は毎朝確認する。"], [observed("水位計は毎朝確認する")])),
        ("p2/b.md", reading(["札には「水位計は」とある。"], [observed("「水位計は」")])),
        ("p3/c.md", reading(["高水位計は施錠する。"])),
        ("p4/d.md", reading(["倉庫には予備の水位計。"])),
    )
    a, b, c, d = (sec(p, 1) for p in ("p1/a.md", "p2/b.md", "p3/c.md", "p4/d.md"))
    (cluster,) = term_clusters(view)
    # Occurrence snippets keep plain whole-word matches, so the request is unchanged.
    assert cluster.occurrences == ()

    assert check_citations(view, "水位計", a, b, d).rejections == ()
    (rejection,) = check_citations(view, "水位計", a, c).rejections
    assert rejection.startswith(f"{c} contains neither '水位計'")


LINKED = "[Salt marsh](https://example.org/wiki/Salt_marsh)"
ITEM = f"- **{LINKED} (habitat)**"


@pytest.mark.parametrize(
    ("text", "form", "occurs"),
    [
        # A compiled line that is a list item labelled in bold by a link and a qualifier.
        (f"## S\n\n{ITEM} - a wetland.\n- **Mudflat** - silt.", "salt marsh (habitat)", True),
        (ITEM, "salt marsh (habitat)", True),
        ("- **[Upper Salt Flat](http://example.org/f) (habitat)** - x", "flat (habitat)", True),
        # Whole words within the name; a form reaching past it is no evidence.
        (
            "- **[Desalt marsh](https://example.org/m) (habitat)** - x",
            "salt marsh (habitat)",
            False,
        ),
        (f"{ITEM} pages", "salt marsh (habitat) pages", False),
        (f"{ITEM}s", "salt marsh (habitat)", False),
        ("- **[Salt marsh](https://example.org/habitat) (zone)** - x", "habitat (zone)", False),
        # Other shapes of the line.
        (f"{LINKED} (habitat)", "salt marsh (habitat)", False),
        (f"- {LINKED} (habitat) - x", "salt marsh (habitat)", False),
        (f"**{LINKED} (habitat)** - x", "salt marsh (habitat)", False),
        (f"- **{LINKED} (habitat) - x", "salt marsh (habitat)", False),
        (f"- See **{LINKED} (habitat)**", "salt marsh (habitat)", False),
        (f"- **{LINKED}\n(habitat)**", "salt marsh (habitat)", False),
        ("- **![Salt marsh](https://example.org/m.png) (habitat)**", "salt marsh (habitat)", False),
        ("- **[*Salt marsh*](https://example.org/m) (habitat)**", "salt marsh (habitat)", False),
        ("- **[Salt marsh](ftp://example.org/m) (habitat)**", "salt marsh (habitat)", False),
        ("- **[Salt marsh](https://example.org/a_(b)) (habitat)**", "salt marsh (habitat)", False),
        # A section whose markup may hide a line in a title, a comment or code gives none.
        (f'[ref](https://example.org/x "title\n{ITEM} - x\n")', "salt marsh (habitat)", False),
        (f'[ref]: https://example.org/x "title\n{ITEM} - x\n"', "salt marsh (habitat)", False),
        (f"<!--\n{ITEM} - x\n-->", "salt marsh (habitat)", False),
        (f"```\n{ITEM}\n```", "salt marsh (habitat)", False),
        (f"~~~\n{ITEM}\n~~~", "salt marsh (habitat)", False),
        (f"Run `make`.\n\n{ITEM}", "salt marsh (habitat)", False),
    ],
)
def test_a_linked_name_holds_a_form_spanning_its_label_and_qualifier(
    text: str, form: str, occurs: bool
) -> None:
    # The section Markdown that compiling a Markdown source gives.
    drafts = assemble_sections([(1, parse_markdown_blocks(text))])
    view = view_of(("p1/list.md", reading([d.markdown for d in drafts])))
    found = [view.term_match(sec("p1/list.md", n), form) for n in range(1, len(drafts) + 1)]
    assert any(found) is occurs


def test_a_term_named_by_a_link_and_qualifier_is_cited_without_another_terms_alias() -> None:
    def observed(term: str, quote: str, n: int) -> TermObservation:
        return TermObservation(
            term=term, kind="concept", aliases=(), quote=quote, defines=True, section_ordinal=n
        )

    sections = [
        "A salt marsh floods twice a day.",
        f"- **{LINKED} (habitat)** - a tidal wetland that floods and drains daily.",
    ]
    terms = [
        observed("salt marsh", sections[0], 1),
        observed("Salt marsh (habitat)", "a tidal wetland that floods and drains daily", 2),
    ]
    view = view_of(("p1/habitats.md", reading(sections, terms)))
    clusters = term_clusters(view)
    plain, linked = sec("p1/habitats.md", 1), sec("p1/habitats.md", 2)

    def draft(aliases: list[str]) -> GlossaryDraft:
        return GlossaryDraft(
            entries=[
                *glossary_draft("salt marsh", [[plain]]).entries,
                *glossary_draft("Salt marsh (habitat)", [[linked]], aliases).entries,
            ]
        )

    assert induction.check_glossary(draft([]), clusters, view).rejections == ()
    # The plain term's form stays its own: the qualified entry may not publish it.
    (rejection, *_) = induction.check_glossary(draft(["Salt marsh"]), clusters, view).rejections
    assert rejection.startswith("entry 'Salt marsh (habitat)' publishes forms of other")
    # A repair names the linked section with the name as a reader sees it.
    ((site, form, excerpt),) = induction.term_sites({"salt marsh (habitat)"}, view)
    assert (site, form) == (linked, "salt marsh (habitat)")
    assert excerpt == "salt marsh (habitat) - a tidal wetland that floods and drains daily."


def test_a_citation_of_a_quote_using_another_terms_form_names_both_terms_citable_sections() -> None:
    def observed(term: str, aliases: tuple[str, ...], quote: str, n: int) -> TermObservation:
        return TermObservation(
            term=term, kind="acronym", aliases=aliases, quote=quote, defines=True, section_ordinal=n
        )

    sections = [
        "A tidal outfall channel (TOC) drains the flat.",
        "Each TOC is inspected yearly.",
        "Both TOCs silt up in winter.",
        "The two tidal outfall channels (TOCs) were dredged.",
        "One TOC feeds the two TOCs downstream.",
        "Grazing leaves bare salt in places, and marsh birds return in spring.",
        "A salt marsh floods daily.",
        "The last TOC empties at dusk.",
    ]
    terms = [
        observed("TOC", ("tidal outfall channel",), sections[0], 1),
        # The model quoted the plural for the singular term.
        observed("TOC", (), sections[2], 3),
        # Two quotes in one section that end and start with the words of another given term.
        observed("TOC", (), "Grazing leaves bare salt", 6),
        observed("TOC", (), "marsh birds return in spring", 6),
        observed("TOCs", ("tidal outfall channels",), sections[3], 4),
        observed("salt marsh", (), sections[6], 7),
    ]
    view = view_of(("p1/survey.md", reading(sections, terms)))
    clusters = term_clusters(view)
    assert [c.term for c in clusters] == ["salt marsh", "TOC", "TOCs"]
    at = [sec("p1/survey.md", n) for n in range(9)]

    def draft(toc_aliases: list[str], toc_citations: list[int]) -> GlossaryDraft:
        def entry(term: str, aliases: list[str], cited: list[int]) -> GlossaryEntryDraft:
            return GlossaryEntryDraft(
                term=term,
                kind="acronym",
                aliases=aliases,
                senses=[SenseDraft(definition=None, citations=[at[n] for n in cited])],
            )

        return GlossaryDraft(
            entries=[
                entry("salt marsh", [], [7]),
                entry("TOC", toc_aliases, toc_citations),
                entry("TOCs", ["tidal outfall channels"], [3, 4, 5]),
            ]
        )

    first = induction.check_glossary(draft(["tidal outfall channel"], [3]), clusters, view)
    (rejection,) = first.rejections
    # The legal sections come first; the plural is forbidden as an alias, not as a citation.
    assert rejection.startswith(f"{at[3]} contains neither 'TOC' nor an alias the entry gives;")
    assert f"cite where it occurs instead: {at[1]} (excerpt:" in rejection
    assert "never publish 'tocs' (the given term 'TOCs') as an alias of 'TOC'" in rejection
    assert rejection.index("cite where it occurs instead") < rejection.index("never publish")
    assert "add the form used there as an alias" not in rejection
    # Beside citations holding the term, the bad one is only to be removed: the rejection
    # names a bounded few of the sense's own good citations and still forbids the borrowing.
    (mixed,) = induction.check_glossary(
        draft(["tidal outfall channel"], [1, 2, 3, 5, 8, 1]), clusters, view
    ).rejections
    assert mixed == (
        f"{at[3]} contains neither 'TOC' nor an alias the entry gives; remove {at[3]} from that"
        f" sense without replacing it, and keep the sense's citations that hold the term, such as"
        f" {at[1]}, {at[2]}, {at[5]} and 1 more; keep the definition only if those citations"
        " establish it; never publish 'tocs' (the given term 'TOCs') as an alias of 'TOC'"
    )
    # Quotes are read one by one: no 'salt marsh' across the two quotes of section 6.
    (separate,) = induction.check_glossary(
        draft(["tidal outfall channel"], [6]), clusters, view
    ).rejections
    assert separate == (
        f"{at[6]} contains neither 'TOC' nor an alias the entry gives; cite sections where the"
        " term occurs, or add the form used there as an alias"
    )
    (separate_mixed,) = induction.check_glossary(
        draft(["tidal outfall channel"], [1, 6]), clusters, view
    ).rejections
    assert separate_mixed.startswith(f"{at[6]} contains neither 'TOC'")
    assert f"such as {at[1]}; keep the definition" in separate_mixed
    assert "never publish" not in separate_mixed
    # Taking the other term's form as an alias still leaves a term without its entry.
    borrowed = induction.check_glossary(
        draft(["tidal outfall channel", "TOCs"], [1, 3]), clusters, view
    )
    assert "no entry for the term 'TOC'" in borrowed.rejections
    assert borrowed.result is None
    # Section 5 names both terms, so both entries cite it.
    legit = draft(["tidal outfall channel"], [1, 2, 5])
    repaired = induction.check_glossary(legit, clusters, view)
    assert repaired.rejections == ()
    assert repaired.result is not None
    assert [e.term for e in repaired.result.entries] == ["salt marsh", "TOC", "TOCs"]

    # A malformed answer is rejected whole, never reduced, beside entries that pass.
    salt, toc, tocs = legit.entries

    def malformed(*entries: GlossaryEntryDraft) -> tuple[str, ...]:
        checked = induction.check_glossary(GlossaryDraft(entries=list(entries)), clusters, view)
        assert checked.result is None
        return checked.rejections

    unowned = toc.model_copy(update={"term": "culvert", "aliases": []})
    assert malformed(salt, toc, tocs, unowned) == (
        "entry 'culvert' does not name exactly one of the given terms",
    )
    assert malformed(salt, toc, tocs, toc) == (
        "term 'TOC' has two entries; give one entry with several senses",
    )
    shared = toc.model_copy(update={"term": "channels", "aliases": ["TOC", "TOCs"]})
    (spanning,) = malformed(salt, toc, tocs, shared)
    assert spanning.startswith("entry 'channels' uses forms of several given terms")
    assert malformed(salt, toc.model_copy(update={"senses": []}), tocs) == (
        "entry 'TOC' has no senses",
    )
    uncited = [SenseDraft(definition=None, citations=[])]
    assert malformed(salt, toc.model_copy(update={"senses": uncited}), tocs) == (
        "a sense of 'TOC' has no citations",
    )
    assert malformed(salt, tocs) == ("no entry for the term 'TOC'",)


def test_a_compound_alias_with_a_comma_is_shown_whole_and_kept_whole_on_repair() -> None:
    def observed(term: str, aliases: tuple[str, ...], quote: str, n: int) -> TermObservation:
        return TermObservation(
            term=term,
            kind="concept",
            aliases=aliases,
            quote=quote,
            defines=False,
            section_ordinal=n,
        )

    sections = [
        "Printed matter, catalogued as fine print, jobbing print, fills the archive.",
        "Printed matter arrives weekly.",
        "Jobbing print covers tickets and labels.",
        "Each jobbing print run is short.",
    ]
    view = view_of(
        (
            "p1/archive.md",
            reading(
                sections,
                [
                    observed("printed matter", ("fine print, jobbing print",), sections[0], 1),
                    observed("printed matter", (), sections[1], 2),
                    observed("jobbing print", (), sections[2], 3),
                    observed("jobbing print", (), sections[3], 4),
                ],
            ),
        )
    )
    clusters = term_clusters(view)
    assert [c.term for c in clusters] == ["jobbing print", "printed matter"]
    # The compound alias is one quoted value; a list without commas renders as before.
    assert clusters[1].render().splitlines()[0] == (
        'TERM: printed matter (kind: concept; aliases: ["fine print, jobbing print"])'
    )
    assert clusters[0].render().splitlines()[0] == "TERM: jobbing print (kind: concept; aliases: )"
    plain = induction.TermCluster("TOC", "acronym", ("tidal outfall channel", "TOCs"), (), ())
    assert plain.render() == "TERM: TOC (kind: acronym; aliases: tidal outfall channel, TOCs)"
    at = [sec("p1/archive.md", n) for n in range(5)]

    def draft(matter_aliases: list[str]) -> GlossaryDraft:
        return GlossaryDraft(
            entries=[
                GlossaryEntryDraft(
                    term="printed matter",
                    kind="concept",
                    aliases=matter_aliases,
                    senses=[SenseDraft(definition=None, citations=[at[1], at[2]])],
                ),
                GlossaryEntryDraft(
                    term="jobbing print",
                    kind="concept",
                    aliases=[],
                    senses=[SenseDraft(definition=None, citations=[at[3], at[4]])],
                ),
            ]
        )

    # Split at its comma, the alias hands one part to the other given term.
    split = induction.check_glossary(draft(["fine print", "jobbing print"]), clusters, view)
    assert split.result is None
    assert split.rejections == (
        "entry 'printed matter' publishes forms of other given terms: 'jobbing print' (the given"
        " term 'jobbing print'); publish only forms of 'printed matter', and publish each of its"
        " given aliases 'fine print, jobbing print' whole, never in parts",
        "no entry for the term 'printed matter'",
    )
    whole = induction.check_glossary(draft(["fine print, jobbing print"]), clusters, view)
    assert whole.rejections == ()
    assert whole.result is not None
    assert [(e.term, e.aliases) for e in whole.result.entries] == [
        ("printed matter", ("fine print, jobbing print",)),
        ("jobbing print", ()),
    ]
    # An entry under a name of its own that spans many given terms names a bounded few.
    many = [induction.TermCluster(f"term {n}", "concept", (), (), ()) for n in range(5)]
    spanned = induction.check_glossary(
        glossary_draft("something else", [[at[1]]], [f"term {n}" for n in range(5)]), many, view
    )
    assert spanned.result is None
    (spread, *missing) = spanned.rejections
    assert spread == (
        "entry 'something else' uses forms of several given terms: 'term 0' (the given term"
        " 'term 0'), 'term 1' (the given term 'term 1'), 'term 2' (the given term 'term 2') or 2"
        " more; give each given term its own entry and publish only its own forms"
    )
    assert len(missing) == 5


def test_quoted_alias_lists_keep_the_alias_bounds() -> None:
    aliases = tuple(f"variant {n}, " + "x" * 200 for n in range(14))
    shown = induction.TermCluster("t", "k", aliases, (), ()).render()
    listed = shown.removeprefix("TERM: t (kind: k; aliases: ").removesuffix(")")
    quoted, more = listed.rsplit("] and ", 1)
    values = json.loads(quoted + "]")
    assert len(listed) <= induction.MAX_TERM_ALIASES_CHARS
    assert values == [induction.one_line(a, induction.MAX_TERM_ALIAS_CHARS) for a in aliases[:4]]
    assert more == f"{14 - len(values)} more"
    # A comma the 600-character cut hides from the plain list leaves it as it was; five aliases
    # and their separators fill 595 characters, and the cut keeps 597 before its "...".
    plain = tuple(f"{n}" * 117 for n in range(5))

    def alias_list(last: str) -> str:
        rendered = induction.TermCluster("t", "k", (*plain, last), (), ()).render()
        return rendered.removeprefix("TERM: t (kind: k; aliases: ").removesuffix(")")

    for hidden in ("zz, compound", "zzzz, compound"):
        assert alias_list(hidden) == ", ".join(plain) + ", zz..."
    quoted = ", ".join(f'"{a}"' for a in plain[:4])
    assert alias_list("z, compound") == f"[{quoted}] and 2 more"


def test_glossary_drafts_without_senses_or_citations_are_rejected_and_rerun(
    tmp_path: Path,
) -> None:
    no_senses = glossary_draft("LAT", [])
    # A sense drafted without citations stays an error beside one that could be reduced.
    unknown = "doc_0000000000_sec_001"
    no_citations = glossary_draft("LAT", [[], [unknown]])
    gateway = FakeGateway(glossary_script=[no_senses, no_citations])

    with pytest.raises(RejectedOutputError, match="a sense of 'LAT' has no citations") as error:
        compile_files(tmp_path, BATHYMETRY_CORPUS, gateway)
    assert f"'LAT': '{unknown}' is not a citable section ID" in str(error.value)
    rerun = gateway.of_type(WriteGlossary)[1]
    assert rerun.feedback is not None and "entry 'LAT' has no senses" in rerun.feedback


def marketing_entry(
    term: str, citations: Sequence[Sequence[str]] | None, aliases: Sequence[str] = ()
) -> GlossaryEntryDraft:
    """An entry with one undefined sense per citation list; `None` drafts no senses."""
    return GlossaryEntryDraft(
        term=term,
        kind="concept",
        aliases=list(aliases),
        senses=[SenseDraft(definition=None, citations=list(c)) for c in citations or []],
    )


# Churn is named only in the loyalty audience; the spring audience never names it.
CHURN_HELD, CHURN_ABSENT = sec("loyalty-relaunch/brief.md", 2), sec("spring-launch/brief.md", 2)
SPRING_MESSAGING = sec("spring-launch/brief.md", 3)
CTA = marketing_entry("CTA", [[SPRING_MESSAGING]], ["call to action"])
ICP = marketing_entry("ICP", [[SPRING_MESSAGING]])
UNGROUNDED_CHURN = GlossaryDraft(entries=[marketing_entry("Churn", [[CHURN_ABSENT]]), CTA, ICP])


def test_a_rerun_may_give_no_senses_to_a_term_whose_first_citations_all_failed(
    tmp_path: Path,
) -> None:
    # The rerun reorders the entries and names the term in another case: the entry is
    # matched to its term by form.
    rerun = GlossaryDraft(entries=[ICP, marketing_entry("churn", None), CTA])
    gateway = FakeGateway(glossary_script=[UNGROUNDED_CHURN, rerun])

    corpus = compile_files(tmp_path, MARKETING_CORPUS, gateway)

    feedback = gateway.of_type(WriteGlossary)[1].feedback
    assert feedback is not None and f"{CHURN_ABSENT} contains neither 'Churn'" in feedback
    assert [e.term for e in corpus.glossary] == ["CTA", "ICP"]
    assert corpus.glossary_omissions == GlossaryOmissions(citations=0, senses=0, terms=1)


@pytest.mark.parametrize(
    ("first", "rerun", "error"),
    [
        # A grounded term may not abstain beside the ungrounded one.
        (
            UNGROUNDED_CHURN,
            [marketing_entry("Churn", [[CHURN_HELD]]), marketing_entry("CTA", None), ICP],
            "entry 'CTA' has no senses",
        ),
        # The first answer gave no senses, so nothing was ungrounded.
        (
            GlossaryDraft(entries=[marketing_entry("Churn", None), CTA, ICP]),
            [marketing_entry("Churn", None), CTA, ICP],
            "entry 'Churn' has no senses",
        ),
        # A first answer that failed the structural checks unlocks nothing.
        (
            GlossaryDraft(entries=[marketing_entry("Churn", [[CHURN_ABSENT]]), CTA]),
            [marketing_entry("Churn", None), CTA, ICP],
            "entry 'Churn' has no senses",
        ),
        (UNGROUNDED_CHURN, [CTA, ICP], "no entry for the term 'Churn'"),
        (
            UNGROUNDED_CHURN,
            [marketing_entry("Churn", None), marketing_entry("Churn", [[CHURN_HELD]]), CTA, ICP],
            "term 'Churn' has two entries",
        ),
        (
            UNGROUNDED_CHURN,
            [marketing_entry("Churn", None, ["ICP"]), CTA, ICP],
            "entry 'Churn' publishes forms of other given terms",
        ),
        (
            UNGROUNDED_CHURN,
            [marketing_entry("Churn", [[]]), CTA, ICP],
            "a sense of 'Churn' has no citations",
        ),
    ],
    ids=["other-term", "empty-first", "malformed-first", "missing", "duplicate", "shared", "blank"],
)
def test_no_other_answer_without_senses_or_citations_passes_the_rerun(
    tmp_path: Path, first: GlossaryDraft, rerun: list[GlossaryEntryDraft], error: str
) -> None:
    gateway = FakeGateway(glossary_script=[first, GlossaryDraft(entries=rerun)])

    with pytest.raises(RejectedOutputError, match=re.escape(error)):
        compile_files(tmp_path, MARKETING_CORPUS, gateway)


def test_aliases_are_stripped_one_per_folded_form_in_a_total_order() -> None:
    forms = ["Chart Datum", "chart datum", " ", "LAT", "lat ", "Lowest Tide", "lowest tide"]
    expected = ("Chart Datum", "Lowest Tide")

    # Every input order gives the same aliases: the order does not depend on set iteration.
    assert {canonical_aliases("LAT", list(p)) for p in itertools.permutations(forms)} == {expected}


def test_term_clusters_do_not_depend_on_observation_order() -> None:
    observations = [
        TermObservation(
            term=term, kind=kind, aliases=aliases, quote=quote, defines=False, section_ordinal=n
        )
        for term, kind, aliases, quote, n in (
            ("Datum", "concept", ("chart datum",), "Datum is fixed.", 1),
            ("datum", "acronym", ("Chart Datum",), "The datum moved.", 2),
        )
    ]
    sections = ("Datum is fixed.", "The datum moved.")

    views = [
        CorpusView((CorpusDocument("doc_001", "m.md", reading(sections, p)),))
        for p in itertools.permutations(observations)
    ]
    clusters = {tuple(term_clusters(view)) for view in views}

    (only,) = clusters
    (cluster,) = only
    assert (cluster.term, cluster.kind, cluster.aliases) == ("Datum", "acronym", ("Chart Datum",))
    assert [q.section_id for q in cluster.quotes] == ["doc_001_sec_001", "doc_001_sec_002"]


def test_induction_orders_documents_and_sections_by_path_not_by_document_id() -> None:
    paths = ("p1/a.md", "p2/b.md", "p3/c.md")
    ids = [document_id(p) for p in paths]
    assert sorted(ids) == ids[::-1], "the paths' IDs must sort against path order"
    term = TermObservation(
        term="LAT", kind="acronym", aliases=(), quote="LAT", defines=False, section_ordinal=1
    )
    view = view_of(*((p, reading(["LAT is the datum."], [term])) for p in paths))
    sections = [sec(p) for p in paths]

    (cluster,) = term_clusters(view)
    assert [q.section_id for q in cluster.quotes] == sections
    ((first, *_),) = [
        [d.doc_id for d in b]
        for b in induction.digest_batches(
            [
                induction.DocumentDigest(d.doc_id, d.rel_path, "md", None, "memo", "T", "S", ())
                for d in view.citable
            ]
        )
    ]
    assert first == ids[0]


def test_definitions_are_judged_over_complete_sections_in_windows() -> None:
    filler = "\n\n".join(
        " ".join(f"Line {p}.{i} was surveyed twice." for i in range(30)) for p in range(140)
    )
    view = view_of(
        (
            "p1/memo.md",
            reading([f"# Datum\n\n{filler}\n\n**LAT** means the lowest astronomical tide."]),
        )
    )
    gateway = FakeGateway()

    windows = view.evidence([sec("p1/memo.md")])
    (probability,) = induction.judge_support(
        gateway,
        "check_definitions",
        windows,
        [induction.definition_predicate("LAT", "LAT means the lowest astronomical tide.")],
    )

    assert len(filler) > 2 * EVIDENCE_WINDOW_CHARS
    assert len(windows) >= 3 and all(len(w) <= EVIDENCE_WINDOW_CHARS for w in windows)
    assert [e for _, e, _ in gateway.judged] == list(windows)
    # Only the last window holds the definition; the highest probability decides.
    assert "lowest astronomical tide" in windows[-1] and "lowest astronomical" not in windows[0]
    assert probability == 0.9


@pytest.mark.parametrize("heading_chars", [45_000, 46_000, 200_000])
def test_a_section_with_a_very_long_heading_is_judged_in_few_windows(
    tmp_path: Path, heading_chars: int
) -> None:
    files = {"p1/memo.md": f"# {'H' * heading_chars}\n\n**LAT** means lowest astronomical tide.\n"}
    gateway = FakeGateway()

    corpus = compile_files(tmp_path, files, gateway)

    (entry,) = corpus.glossary
    assert entry.senses[0].definition == "LAT means lowest astronomical tide."
    windows = [e for op, e, _ in gateway.judged if op == "check_definitions"]
    # The heading line is part of the section, so it alone sets how many windows it needs.
    assert 1 <= len(windows) <= heading_chars // 40_000 + 2
    assert all(len(w) <= EVIDENCE_WINDOW_CHARS for w in windows)
    assert "lowest astronomical tide" in windows[-1]
    # Every induction prompt still shows the heading cut to its label length.
    induction_requests = (OrganiseCorpus, CanonicaliseTypes, WriteGlossary, WriteGuide)
    assert (
        max(prompt_chars(r) for r in gateway.requests if isinstance(r, induction_requests)) < 40_000
    )


def test_a_notes_only_corpus_gets_a_guide_without_citation_tokens(tmp_path: Path) -> None:
    files = {"AGENTS.md": "# Library\n\nNothing is filed yet.", "p1/AGENTS.md": "# P1\n\nEmpty."}
    gateway = FakeGateway(guide_script=["See [doc_001:doc_001_sec_001].", "Nothing is filed yet."])

    corpus = compile_files(tmp_path, files, gateway)

    assert corpus.guide_markdown == "Nothing is filed yet."
    rerun = gateway.of_type(WriteGuide)[1]
    assert rerun.feedback is not None and "valid citations of" not in rerun.feedback
    assert "no citable sections, so the guide must contain no citation tokens" in rerun.feedback
    # Nothing to organise, so no organisation or canonicalisation request is made.
    assert gateway.of_type(OrganiseCorpus) == [] and gateway.of_type(CanonicaliseTypes) == []


class TimedGateway(FakeGateway):
    """Counts provider calls in flight; each call takes long enough for calls to overlap."""

    def __init__(self, **scripts: Any) -> None:
        super().__init__(**scripts)
        self.in_flight = self.peak = 0
        self._flight = threading.Lock()

    def _timed[R](self, call: Callable[[], R], seconds: float = 0.03) -> R:
        with self._flight:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
        try:
            time.sleep(seconds)
            return call()
        finally:
            with self._flight:
                self.in_flight -= 1

    def run[T: BaseModel](self, request: StructuredRequest[T]) -> T:
        return self._timed(lambda: super(TimedGateway, self).run(request))

    def judge(self, operation: str, evidence: str, predicates: Sequence[str]) -> list[float | None]:
        return self._timed(lambda: super(TimedGateway, self).judge(operation, evidence, predicates))


def test_one_limit_bounds_glossary_definition_and_lesson_calls_together(tmp_path: Path) -> None:
    for rel_path, text in MARKETING_CORPUS.items():
        (tmp_path / rel_path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel_path).write_text(text, encoding="utf-8")
    gateway = TimedGateway()

    corpus = compile_corpus(tmp_path, gateway, topic="t", title="T", max_concurrency=2)

    assert gateway.peak == 2
    assert [e.term for e in corpus.glossary] == ["Churn", "CTA", "ICP"]
    assert [t.name for t in corpus.deliverable_types] == ["campaign brief", "review notes"]
    with pytest.raises(ValueError, match="max_workers"):
        induce((), (), FakeGateway(), topic="t", max_concurrency=0)


def test_no_queued_induction_task_starts_after_a_task_failed() -> None:
    release_first, release_second = threading.Event(), threading.Event()
    started: list[str] = []

    def fail(name: str, gate: threading.Event) -> None:
        started.append(name)
        gate.wait()
        raise RuntimeError(name)

    with InductionExecutor(2) as pool:
        first = pool.submit(fail, "first", release_first)
        second = pool.submit(fail, "second", release_second)
        # Both workers are busy, so this task queues behind them.
        queued = pool.submit(started.append, "queued")
        release_first.set()
        # The first failure frees a worker before the coordinator looks at any result; the
        # queued task must still not start.
        wait([first])
        release_second.set()
        wait([first, second, queued])

        assert sorted(started) == ["first", "second"]
        with pytest.raises(RuntimeError, match=r"^first$"):
            pool.results([first, second, queued])
