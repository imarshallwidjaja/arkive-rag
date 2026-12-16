"""Compile a corpus directory into a `CompiledCorpus` in three passes.

1. Reading (`read_document`, per source, cached by content): render to WebP, transcribe with
   the generation model, check the transcript against the native text layer, stitch pages
   into sections and chunk pieces, and write an observation card. A reading holds no corpus
   IDs and no path.
2. Induction (`arkive_rag.induction.induce`, corpus-wide): facets, deliverable types and
   feedback roles, facet binding, version families, feedback lessons, the glossary, recurring
   text units and the topic guide.
3. Binding (`bind_document`): section and chunk IDs, breadcrumbs from the bound facets, then
   embeddings.

The request types below own every prompt, output schema and reasoning effort the reading
pass sends.
"""

from __future__ import annotations

import ctypes
import hashlib
import io
import json
import math
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
from bisect import bisect_right
from collections import Counter, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_EXCEPTION, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from functools import cache, partial
from itertools import accumulate, groupby, pairwise
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol
from xml.etree import ElementTree

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image
from pydantic import BaseModel, ValidationError

from arkive_rag.induction import (
    INDUCTION_EFFORTS,
    Checked,
    FacetMap,
    check_facets,
    generate_checked,
    induce,
)
from arkive_rag.llm import Effort, LanguageGateway
from arkive_rag.models import (
    MAX_RENDER_SIDE_PX,
    PAGED_FORMATS,
    ArkiveError,
    CardHeader,
    Chunk,
    ChunkKind,
    ChunkPiece,
    CompiledCorpus,
    CompiledDocument,
    ConversionError,
    CorpusDocument,
    CuratorNote,
    DocumentAttribute,
    DocumentDate,
    DocumentReading,
    DocumentRole,
    Facet,
    FacetDraft,
    FacetValueDraft,
    LocatedAttribute,
    MissingDependencyError,
    ObservationCard,
    ObservationDraft,
    PageBlock,
    PageExtraction,
    ReadSection,
    RenderedPage,
    RenderedSource,
    Section,
    SourceFormat,
    TermObservation,
    TranscriptionFidelityError,
    UnsafePathError,
    UnsupportedFormatError,
    document_id,
    fold_facet_label,
    fold_for_quote,
    fold_text,
    heading_context,
    iso_date,
    parse_printed_date,
)
from arkive_rag.passages import (
    ANNOTATION_PREFIX,
    abridge_tables,
    has_table_pipe,
    is_separator_row,
    render_table,
    render_table_row,
    split_table_cells,
    without_asides,
)

SUPPORTED_SUFFIXES: dict[str, SourceFormat] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".pptx": "pptx",
    ".md": "md",
    ".xlsx": "xlsx",
    ".html": "html",
    ".htm": "html",
}
CURATOR_NOTE_NAME = "AGENTS.md"
# Document listings, outlines and search hits return assigned labels in full.
MAX_MAPPED_LABEL_CHARS = 600
PROSE_CHUNK_CHARS = 1800
WHOLE_TABLE_CHARS = 2400
TABLE_PIECE_CHARS = 2000
# Hard ceiling for any chunk, well inside the embedding model's 8,192-token input limit.
MAX_CHUNK_CHARS = 6000
# How many folded characters of an annotation's anchor locate its rendered page.
ANCHOR_MATCH_CHARS = 60
# Hard ceiling for a section's Markdown, so one `read_section` result, observation batch or
# support-check window never has to carry a whole unheaded transcript or a 20-page table.
MAX_SECTION_CHARS = 32_000
# The least room beside an oversized section's heading worth starting its body in; with less,
# the body starts in the next piece.
MIN_FIRST_SLICE_CHARS = 256
# The longest info word a reopened code fence repeats (`json`, `python`); a longer one is left
# off, so reopening a cut block adds only a few characters.
FENCE_INFO_CHARS = 32
OFFICE_TIMEOUT_SECONDS = 120
PREV_CONTEXT_CHARS = 1200
# Sections are packed in order into observation batches of about this many characters; a
# larger section is a batch of its own.
OBSERVE_BATCH_CHARS = 24_000
# An observation batch shows a long table as its header, its first and its last rows, so a
# sheet of thousands of rows is observed in one request; sections keep every row.
OBSERVED_TABLE_HEAD_ROWS = 20
OBSERVED_TABLE_TAIL_ROWS = 5
# Page rendering. The page image is part of every `transcribe_page` cache key, so changing the
# scale or quality re-transcribes every page of every cached corpus.
PDF_RENDER_SCALE = 2.0
WEBP_QUALITY = 85
# Names the render path's output. It is part of every render cache key, so a change in what a
# rendered page or its metadata date holds is never answered from an older render.
# Revision 3 renders a Word file with its tracked changes accepted; revision 4 keeps a row of a
# nested table from deleting its outer row and every namespace declaration where it stood.
RENDER_CACHE_REVISION = "arkive-page-render/4"
PDF_RENDER_CACHE_REVISION = "arkive-page-render/5"
# Largest `docProps/core.xml` read for a metadata date; a real one is a few kilobytes, and a
# larger entry is refused before it is parsed.
MAX_CORE_PROPERTIES_BYTES = 1_000_000
# On a two-page document an edge line repeated on both pages is furniture only when it is at
# most this long, on pages of at least this many non-blank lines: a running header or footer
# is short and sits beside a body, while a short slide or a body line need not be furniture.
TWO_PAGE_FURNITURE_MAX_CHARS = 120
TWO_PAGE_MIN_LINES = 5
# How many non-blank lines at each edge of a page can be furniture: a running header or footer
# of up to four lines (a title, a client, a reference, a date) repeated on three or more pages.
# A two-page document confirms furniture on its two outer lines at each edge only.
EDGE_LINES = 4
TWO_PAGE_EDGE_LINES = 2
# A page count in a PDF's marked artifacts proves running pagination only when the same count,
# its number advancing with the page, stands in an artifact on at least this many pages.
RUNNING_COUNT_PAGES = 3
# An unmarked folio is a bare number alone at the foot of a page: no other character of the page
# reaches within FOLIO_CLEARANCE of its own glyph heights above it, and its glyphs lie wholly
# inside the page's visible box, in its bottom 1/FOLIO_MARGIN_PARTS, a usual bottom margin.
# Digits stand about 0.7 em tall, so lines set at 1.5 em leading leave about 1.1 digit heights
# between their glyphs, and a cell on the folio's own row leaves none.
FOLIO_CLEARANCE = 1.5
FOLIO_MARGIN_PARTS = 8

# libpdfium and pypdfium2's object tracker are not thread-safe: every pdfium call
# across all threads goes through this lock. It is reentrant so `_closing_pdf` can close a
# document from inside a block that already holds it.
_PDFIUM_LOCK = threading.RLock()

_FILENAME_ANCHOR = re.compile(r"\b[A-Za-z0-9_.-]+\.(?:tif|tiff|shp|nc|gpkg|csv)\b", re.IGNORECASE)
# An identifier fragment that ends where a following filename anchor begins, separated
# only by kerning spaces and at most one line break.
_WRAPPED_PREFIX = re.compile(r"([A-Za-z0-9_.-]+)[ \t]*\n?[ \t]*\Z")
# A narrow table cell can wrap one long filename over as many as this many lines before its
# extension, so each anchor also accepts joins with up to this many preceding fragments.
WRAPPED_FILENAME_FRAGMENTS = 6
# A leading `-` is a sign only when it does not join two tokens, as in `2016-2017`.
_SIGN = r"(?:(?<![\w-])-)?"
# A degree sign drawn as a raised `o`, alone or before a temperature or compass letter, ends a
# formatted number as `°` would, so its integer part never stands alone as a long integer.
_FORMATTED_NUMBER = re.compile(rf"{_SIGN}\b\d+(?:[.,]\d+)+(?:\b|(?=o[CFNSEW]?\b))")
_LONG_INTEGER = re.compile(rf"{_SIGN}\b\d{{3,}}\b")
_THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# A number ends where neither a word character nor punctuation joined to one follows, so
# `2033.` or `2033)` ends it while `2033.5`, `2033/12` and `2033.csv` do not.
_NUMBER_END = r"(?!\w|[^\s\w]\w)"
# Two four-digit numbers after a word, as pdfium reads a range drawn as three text objects
# when it generates a space before the hyphen (`_typographic_ranges`).
_GENERATED_RANGE = re.compile(rf"(?<=[^\W\d_] )([0-9]{{4}}) -([0-9]{{4}}){_NUMBER_END}")
# A whole unsigned three-digit number, one space and one digit that ends the number, as pdfium
# reads a four-digit number whose last digit is drawn apart (`_split_number`).
_SPLIT_NUMBER = re.compile(rf"(?<![\w+\-\u2212])(?<!\w[^\s\w])([0-9]{{3}}) ([0-9]){_NUMBER_END}")
# A bare number is a page number only on a page's first or last line; a labelled
# one ("Page 3", "3 of 12") is a page number on any edge line.
_BARE_PAGE_NUMBER = re.compile(r"\s*\d{1,4}\s*")
_PAGE_LABEL = re.compile(
    r"\s*(?:page\s+\d{1,4}(?:\s+of\s+\d{1,4})?|\d{1,4}\s+of\s+\d{1,4})\s*", re.IGNORECASE
)
_EDGE_PAGE_NUMBER = re.compile(r"(\d{1,4})\s+(.+)|(.+?)\s+(\d{1,4})")
# A labelled page counter (`page 2 of 18`) standing anywhere in a lowercased, space-normalized
# line, its numbers whole fields: the total ends the line or a space, after closing punctuation
# at most (`(Page 2 of 18).`), never a longer token (`18/25`, `2024-10-01`, `18.5`). The line
# must hold no other `page` label.
_PAGE_WORD = re.compile(r"(?<!\w)page(?!\w)")
_PAGE_COUNTER = re.compile(r"(?<![\w.,])page (\d{1,4}) of (\d{1,4})(?=[)\].,;:]*(?: |$))")
# A line that is a page count and nothing else (`2 of 18`, `Page 2 of 18`), or one led by a
# numeric issue date; `Table 2 of 3 results` is no page count. A count may wrap before its
# total, onto a line that holds the total alone.
_PAGE_COUNT_LINE = re.compile(
    r"(?:\d{1,2}/\d{1,2}/\d{4}[ \t]+)?(?:page[ \t]+)?(\d{1,4})[ \t]+of[ \t]+(\d{1,4})", re.I
)
_ISSUE_DATE = re.compile(r"\d{1,2}/\d{1,2}/\d{4}")
# An issue-dated count led on its line by text, read with the total its line wraps onto: never
# a page count alone (`_count_form`). The text must be words of letters only.
_LED_PAGE_COUNT = re.compile(
    r"(.*\S)[ \t]+(\d{1,2}/\d{1,2}/\d{4})[ \t]+(\d{1,4})[ \t]+of[ \t]+(\d{1,4})"
)
# A percentage, and a short integer followed by a unit of measure (`10 mm`, `5 kg/m3`): values
# too short to be anchors alone, but never list markers or line numbers once a unit follows.
_PERCENT = re.compile(rf"{_SIGN}(?<![\d.,])\b\d+(?:[.,]\d+)?[ \t]*%")
# Spaces may stand inside a unit (`dB (A)`, `° C`); an anchor is written without them.
_UNITS = (
    "mm|cm|km|m|µm|μm|um|nm|pm|kg|mg|g|t|ha|ml|l|ms|min|hrs?|hz|khz|mhz|ghz|db[ \t]*\\(a\\)|dba|db"
    "|°[ \t]*c|°[ \t]*f|°|kv|mv|v|ma|kw|mw|w|kwh|mwh|kpa|mpa|pa|bar|psi|kn|ft|yd|lbs?|oz|ppm|ppb"
    "|mph|kph|kb|mb|gb|tb"
)
# A whole unit, compound ones included (`kg/m3`, `m/s`, `pm/°C`), so `5 kg` never stands for
# `5 kg/m3`: a unit with an optional power, then any `/`, spaced or not, and a denominator
# with an optional power: a unit or a unit of time or count, so `5 m / all` is `5m`. A unit
# never ends inside a word (`10 M25`) or before an unspaced `/`. Every denominator follows its
# own `/`, so repetitions never overlap and a run of slashes is matched in linear time.
_DENOMINATORS = f"{_UNITS}|s|h|d|yr|k"
_UNIT = rf"(?:{_UNITS})\d?(?:[ \t]*/[ \t]*(?:{_DENOMINATORS})\d?)*"
_UNIT_NUMBER = re.compile(
    rf"({_SIGN}(?<![\d.,])\b\d{{1,2}})(?![\d.,]\d)[ \t]*({_UNIT})(?![\w/])", re.IGNORECASE
)
# A whole short value, spaces or tabs, then one pair of literal Markdown bold markers around
# text with no marker, line break or edge space (`7 **mm**`): where a transcript may set a
# unit in bold (`_bold_unit_anchors`). The value starts a line or follows a space, `(`, `[`
# or `|`, so it is never the tail of a longer number (`1/5`, `2.5`, `10^5`); only closing
# punctuation, then a space or the end, may follow the closing markers.
_BOLD_AFTER_VALUE = re.compile(
    r"(?<![^\s(\[|])(-?\d{1,2})[ \t]+\*\*([^*\s](?:[^*\n]*[^*\s])?)\*\*"
    r"(?=[.,;:!?)\]|]*(?:\s|$))"
)
# A unit's power written as a superscript (`m²`) is the same anchor as one written inline.
_SUPERSCRIPT_DIGITS = str.maketrans(
    "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079", "0123456789"
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_MARKDOWN_HEADING = re.compile(r"(#{1,6})\s+(\S.*)")
# A stripped code fence opener (CommonMark): three or more backticks and an info string with
# no backtick, or three or more tildes and any info string. "```cli``` runs it" opens an
# inline code span, not a fence.
_FENCE_OPENER = re.compile(r"(`{3,})[^`]*|(~{3,}).*")


# Provider requests.

PAGE_INSTRUCTIONS = """\
You transcribe one rendered document page into structured Markdown blocks.
The page image is the authority for layout and for the characters a reader sees.
Use the native text layer to verify numbers, units, filenames and identifiers.
Some PDFs encode font glyphs wrongly in the text layer, for example \u019f or =
in place of "ti" (ENVes\u019fgator, Sen=nel-2) or a dropped ligature (aper):
repair those from the image. Never otherwise change the author's wording,
spelling or typos.

Rules:
- Emit blocks in reading order. kind is heading, paragraph, table or callout.
- heading_level is 1-4 for headings (1 = document title or top-level section)
  and 0 for every other kind. Heading markdown is the heading text without
  leading # marks and keeps any visible section number, for example
  "3.3. Wet and Dry Years Analysis".
- Tables are GitHub Markdown tables with a header row and a | --- | separator row.
  Never summarise a table: transcribe every row and cell.
- Set continues_from_previous_page when the first block on this page continues
  a paragraph or table that the previous page ended mid-way. A continued table
  may omit or repeat its header row. Set merges_into_previous_row when the first
  continued table row is the remainder of a row cut by the page break.
- Omit running headers, running footers and page numbers.
- For every chart, map, diagram, photo or figure add a visual: label is its
  caption or a short title; transcript states what it shows, every axis label,
  legend entry, annotation and printed value.
- Copy every number, unit and filename exactly as printed. Never invent content.
"""

OBSERVE_INSTRUCTIONS = """\
You read consecutive sections of one document and record what they show. Another
step organises a whole collection from these observations, so state only what the
text supports.

- title: the document's title as printed; when none is printed, a short descriptive
  title of what the document is. Never empty. doc_date: its date as printed, or null.
- deliverable_type: a short generic name for the kind of document, for example
  "technical memorandum", "proposal", "review comments", "campaign brief" or
  "slide deck". Never a project or client name.
- summary: two to four factual sentences on its subject, methods and results.
- attributes: name/value pairs the document states about itself. Use these names
  whenever the document states them: reference, status, client, site, author,
  instruments; add other short lowercase names for what else it states about
  itself, such as audience, project, region, product or channel. Only values the
  text states, each with a quote of the document text that states it. Never take
  an attribute from a quoted block that opens with **[Visual or **[Annotation:
  those describe figures or carry comments, tracked changes and notes.
- terms: domain terms, acronyms, named methods, datasets, tools and products the
  text uses. kind is a one-word category (acronym, method, dataset, tool, product,
  concept). defines is true only when the quote states what the term means.
- quote: copy one sentence or phrase of at most 300 characters verbatim from the
  sections, as contiguous text. Never quote section headers you were not shown,
  never paraphrase, and never give section numbers instead of a quote.
"""

CONSOLIDATE_INSTRUCTIONS = """\
You receive the title, date, deliverable type and summary written for each part of one
long document. Write the document's single title, date (null if none is printed),
deliverable type (a short generic name) and a factual two-to-four sentence summary. When a
part gives a date, copy the chosen part's Date exactly as written; do not reformat it.
"""


@dataclass(frozen=True)
class PageTranscription:
    """Transcribe one rendered page. `missing_values` names anchors an earlier attempt lost;
    `after_empty_reading` says an earlier attempt returned neither blocks nor visuals."""

    operation: ClassVar[str] = "transcribe_page"
    output: ClassVar[type[PageExtraction]] = PageExtraction
    instructions: ClassVar[str] = PAGE_INSTRUCTIONS
    native_text: str
    image_webp: bytes
    prev_context: str | None
    effort: Effort
    missing_values: tuple[str, ...] = ()
    after_empty_reading: bool = False

    def text(self) -> str:
        text = f"NATIVE TEXT LAYER:\n{self.native_text or '(none: the page has no text layer)'}\n"
        if self.prev_context:
            text += f"\nEND OF PREVIOUS PAGE TRANSCRIPT:\n{self.prev_context}\n"
        if self.missing_values:
            text += (
                "\nA previous transcription dropped these values. Each appears on the page;"
                f" transcribe them exactly where they occur: {', '.join(self.missing_values)}\n"
            )
        if self.after_empty_reading:
            text += (
                "\nA previous transcription returned no blocks and no visuals. When the page"
                " shows any object, material, texture, colour or mark, add a visual that"
                " describes what is observable, even when nothing on it is lettered. Never"
                " invent text. Return nothing only when the page is truly blank.\n"
            )
        return text


@dataclass(frozen=True)
class BatchSection:
    """One section as an observation batch shows it, by document-local ordinal: `markdown` is
    what the batch shows (abridged, or one piece of a long section) and `source` the whole
    section as stored, which quotes are located in."""

    ordinal: int
    heading_path: str
    page_start: int
    page_end: int
    markdown: str
    source: str


@dataclass(frozen=True)
class ObserveSections:
    """Observe one batch of a document's sections. `feedback` names a rejected answer's flaws."""

    operation: ClassVar[str] = "observe"
    output: ClassVar[type[ObservationDraft]] = ObservationDraft
    effort: ClassVar[Effort] = "low"
    instructions: ClassVar[str] = OBSERVE_INSTRUCTIONS
    image_webp: ClassVar[None] = None
    sections: tuple[BatchSection, ...]
    feedback: str | None = None

    def text(self) -> str:
        parts = [
            f"=== Section {s.ordinal}: {s.heading_path} (pp. {s.page_start}-{s.page_end}) ===\n"
            f"{s.markdown}"
            for s in self.sections
        ]
        text = "SECTIONS:\n" + "\n\n".join(parts)
        return f"{text}\n\n{self.feedback}" if self.feedback else text


@dataclass(frozen=True)
class ConsolidateCard:
    """One title, date, deliverable type and summary from the headers of several batches."""

    operation: ClassVar[str] = "consolidate_card"
    output: ClassVar[type[CardHeader]] = CardHeader
    effort: ClassVar[Effort] = "low"
    instructions: ClassVar[str] = CONSOLIDATE_INSTRUCTIONS
    image_webp: ClassVar[None] = None
    headers: tuple[CardHeader, ...]

    def text(self) -> str:
        return "\n\n".join(
            f"PART {i}:\nTitle: {h.title}\nDate: {h.doc_date or 'none'}\n"
            f"Deliverable type: {h.deliverable_type}\nSummary: {h.summary}"
            for i, h in enumerate(self.headers, start=1)
        )


@dataclass(frozen=True)
class SourceFile:
    rel_path: str
    path: Path
    format: SourceFormat
    # The size discovery saw; it only orders the reading work, largest first.
    size_bytes: int

    @property
    def is_curator_note(self) -> bool:
        return self.path.name == CURATOR_NOTE_NAME


ReducedPreset = Literal["balanced", "economy"]


@dataclass(frozen=True)
class ReaderRouting:
    """Only these document readers depart from the primary gateway."""

    preset: ReducedPreset
    reader: LanguageGateway

    @property
    def routes(self) -> tuple[str, ...]:
        return ("textless_pdf", "md") if self.preset == "economy" else ("textless_pdf",)


class RenderCache(Protocol):
    """Rendered sources keyed by `render_cache_key`.

    `load_render` returns a complete stored rendering, or None when nothing complete and
    well-formed is stored. `store_render` keeps the first complete rendering stored under a
    key and returns it, so concurrent builds that render the same source all use one.
    """

    def load_render(self, cache_key: str) -> RenderedSource | None: ...

    def store_render(self, cache_key: str, rendered: RenderedSource) -> RenderedSource: ...


def discover_corpus(corpus_dir: Path) -> list[SourceFile]:
    """List corpus files in sorted order; reject unsupported files and symlinks before work."""
    if not corpus_dir.is_dir():
        raise ConversionError(f"corpus directory {corpus_dir} does not exist")
    root = corpus_dir.resolve()
    sources: list[SourceFile] = []
    # rglob does not descend into symlinked directories, so checking every entry
    # also covers symlinks among a file's parents.
    for path in sorted(corpus_dir.rglob("*")):
        rel = path.relative_to(corpus_dir)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise UnsafePathError(f"{rel.as_posix()}: symlinks are not allowed in a corpus")
        if not path.is_file():
            continue
        fmt = SUPPORTED_SUFFIXES.get(path.suffix.lower())
        if fmt is None:
            raise UnsupportedFormatError(
                f"{rel.as_posix()}: supported formats are {' '.join(SUPPORTED_SUFFIXES)}"
            )
        sources.append(SourceFile(rel.as_posix(), path, fmt, path.lstat().st_size))
    return sources


class _FacetMapInput(BaseModel, extra="forbid", strict=True, str_min_length=1):
    name: str
    description: str
    values: dict[str, str]
    assignments: dict[str, str]


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ArkiveError(f"facet map: duplicate JSON key {key[:160]!r}")
        result[key] = value
    return result


def _parse_facet_map(data: bytes, paths: set[str]) -> FacetMap:
    try:
        raw = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_keys)
        spec = _FacetMapInput.model_validate(raw)
    except ValidationError as exc:
        error = exc.errors(include_input=False)[0]
        field = ".".join(map(str, error["loc"])) or "root"
        raise ArkiveError(f"facet map: {field[:160]!r}: {error['msg']}") from exc
    except (ValueError, RecursionError) as exc:
        raise ArkiveError(f"facet map: expected UTF-8 JSON: {exc}") from exc

    if not spec.description.strip() or any(not d.strip() for d in spec.values.values()):
        raise ArkiveError("facet map: descriptions must not be blank")
    for label in spec.values:
        if label != label.strip():
            raise ArkiveError("facet map: value labels must not have surrounding whitespace")
        if len(label) > MAX_MAPPED_LABEL_CHARS:
            raise ArkiveError(
                f"facet map: label {label[:80]!r} exceeds {MAX_MAPPED_LABEL_CHARS} characters"
            )
    draft = FacetDraft(
        name=spec.name,
        description=spec.description,
        values=[
            FacetValueDraft(value=label, description=spec.values[label], aliases=[], folders=[])
            for label in sorted(spec.values, key=fold_facet_label)
        ],
    )
    facets, errors = check_facets([draft], frozenset())
    if errors:
        raise ArkiveError(f"facet map: {errors[0][:240]}")
    if extra := spec.assignments.keys() - paths:
        raise ArkiveError(
            f"facet map: unexpected path {min(extra)[:160]!r}; use exact corpus-relative paths"
            " and omit curator notes"
        )
    if missing := paths - spec.assignments.keys():
        raise ArkiveError(f"facet map: missing assignment for {min(missing)[:160]!r}")
    for path, label in spec.assignments.items():
        if label not in spec.values:
            raise ArkiveError(f"facet map: undeclared label {label[:80]!r} for {path[:160]!r}")
    if unused := spec.values.keys() - set(spec.assignments.values()):
        raise ArkiveError(f"facet map: unused label {min(unused)[:80]!r}")
    if len(spec.values) < 2:
        raise ArkiveError("facet map: assign at least two distinct values")
    return FacetMap(facets[0], spec.assignments, hashlib.sha256(data).hexdigest())


@dataclass(frozen=True)
class MappedCorpus:
    """Keep a validated facet map with the exact discovery it covers."""

    root: Path
    sources: list[SourceFile]
    facet_map: FacetMap

    @classmethod
    def load(cls, root: Path, path: Path, *, outputs: Sequence[Path] = ()) -> MappedCorpus:
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise UnsafePathError("facet map must be a regular file, not a symlink")
            if path.resolve().is_relative_to(root.resolve()):
                raise UnsafePathError("facet map must be outside the corpus directory")
            for output in outputs:
                with suppress(FileNotFoundError):
                    if os.path.samestat(info, output.resolve().stat()):
                        raise UnsafePathError(f"facet map overlaps build output or cache: {output}")
            sources = discover_corpus(root)
            if info.st_nlink > 1 and any(os.path.samestat(info, s.path.stat()) for s in sources):
                raise UnsafePathError("facet map must not also be a corpus file")
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as handle:
                if not os.path.samestat(info, os.fstat(fd)):
                    raise UnsafePathError("facet map changed during discovery")
                data = handle.read()
        except OSError as exc:
            raise ConversionError(f"cannot read facet map {path}: {exc}") from exc
        paths = {source.rel_path for source in sources if not source.is_curator_note}
        return cls(root, sources, _parse_facet_map(data, paths))


def assign_document_ids(sources: Sequence[SourceFile]) -> list[str]:
    """`document_id` of each source, in order. Two paths with one ID, such as the NFC and NFD
    spellings of one name, stop the build before any file is read."""
    owners: dict[str, str] = {}
    for source in sources:
        doc_id = document_id(source.rel_path)
        if doc_id in owners:
            raise ArkiveError(
                f"{owners[doc_id]!r} and {source.rel_path!r} have the same document ID {doc_id};"
                " rename one of them"
            )
        owners[doc_id] = source.rel_path
    return list(owners)


def read_source(source: SourceFile) -> bytes:
    """Read a source once; O_NOFOLLOW refuses a symlink swapped in after discovery."""
    try:
        fd = os.open(source.path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as handle:
            return handle.read()
    except OSError as exc:
        raise ConversionError(f"{source.rel_path}: cannot read: {exc}") from exc


def _decode_markdown(source: SourceFile, data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConversionError(f"{source.rel_path} is not UTF-8 text: {exc}") from exc


# Rendering.


def convert_office_to_pdf(data: bytes, suffix: str, name: str) -> bytes:
    """Convert a private copy of `data` so the file LibreOffice reads cannot change under it."""
    soffice = shutil.which("soffice")
    if soffice is None:
        raise MissingDependencyError("LibreOffice `soffice` is required for .docx and .pptx files")
    with tempfile.TemporaryDirectory(prefix="arkive-soffice-") as scratch:
        source = Path(scratch, f"source{suffix}")
        source.write_bytes(data)
        profile, out_dir = Path(scratch, "profile"), Path(scratch, "out")
        command = [
            soffice,
            "--headless",
            "--norestore",
            "--nolockcheck",
            f"-env:UserInstallation={profile.as_uri()}",
            "--convert-to",
            "pdf",
            "--outdir",
            str(out_dir),
            str(source),
        ]
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": scratch,
            "TMPDIR": scratch,
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
        }
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=OFFICE_TIMEOUT_SECONDS,
                check=False,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            raise ConversionError(f"{name}: soffice timed out") from exc
        pdf = out_dir / "source.pdf"
        if result.returncode != 0 or not pdf.is_file() or pdf.stat().st_size == 0:
            raise ConversionError(
                f"{name}: soffice exited {result.returncode}: {result.stderr.strip()}"
            )
        return pdf.read_bytes()


def _raster_scale(page: pdfium.PdfPage) -> float:
    """A single unambiguous raster covering the visible page sets its own pixel density."""
    objects = page.get_objects(max_depth=1)
    image = next(objects, None)
    if not isinstance(image, pdfium.PdfImage) or next(objects, None) is not None:
        return PDF_RENDER_SCALE
    if pdfium_c.FPDFPage_GetAnnotCount(page) != 0:
        return PDF_RENDER_SCALE
    # An object bounding box also encloses the empty corners of a skewed or tilted image.
    matrix = image.get_matrix()
    if not (matrix.b == matrix.c == 0 or matrix.a == matrix.d == 0):
        return PDF_RENDER_SCALE
    clip = pdfium_c.FPDFPageObj_GetClipPath(image)
    # PDFium returns -1 for an uninitialised (absent) clip on a valid object.
    if not clip or pdfium_c.FPDFClipPath_CountPaths(clip) > 0:
        return PDF_RENDER_SCALE
    left, bottom, right, top = image.get_bounds()
    x0, y0, x1, y1 = page.get_bbox()
    if not (left <= x0 and bottom <= y0 and right >= x1 and top >= y1):
        return PDF_RENDER_SCALE
    width, height = image.get_px_size()
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid raster dimensions {width}x{height}")
    # Use the full placement, not the crop box. PDFium applies page rotation and cropping.
    return float(max(width, height) / max(right - left, top - bottom))


def _render_page(
    document: pdfium.PdfDocument, index: int, source_format: SourceFormat | None
) -> tuple[str, Image.Image]:
    page = document[index]
    try:
        textpage = page.get_textpage()
        try:
            text = textpage.get_text_bounded()
        finally:
            textpage.close()
        size = page.get_size()
        if not all(math.isfinite(side) and side > 0 for side in size):
            raise ValueError(f"invalid page dimensions {size}")
        scale = (
            _raster_scale(page) if source_format == "pdf" and not text.strip() else PDF_RENDER_SCALE
        )
        bitmap = page.render(scale=min(scale, MAX_RENDER_SIDE_PX / max(size)))
        try:
            # copy() detaches the pixels from pdfium's buffer before it is freed.
            image = bitmap.to_pil().copy()
        finally:
            bitmap.close()
    finally:
        page.close()
    return text.replace("\r\n", "\n"), image


def encode_page_image(image: Image.Image) -> bytes:
    """WebP bytes of a rendered page, its longest side clamped to MAX_RENDER_SIDE_PX.

    pdfium can round a clamped render a pixel past the limit, so the clamp is enforced here
    too. Pillow failures (a bitmap libwebp refuses, a decompression bomb, memory) are
    ConversionError, so they name the file like every other rendering failure.
    """
    try:
        if max(image.size) > MAX_RENDER_SIDE_PX:
            ratio = MAX_RENDER_SIDE_PX / max(image.size)
            size = (max(1, round(image.width * ratio)), max(1, round(image.height * ratio)))
            image = image.resize(size, Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="WEBP", quality=WEBP_QUALITY)
    except (ValueError, OSError, MemoryError, Image.DecompressionBombError) as exc:
        raise ConversionError(f"cannot encode a {image.width}x{image.height} page: {exc}") from exc
    return buffer.getvalue()


# What a pdfium or Pillow call can raise on a damaged or hostile file; each is ConversionError.
_PDFIUM_FAILURES = (pdfium.PdfiumError, ValueError, OSError, RuntimeError, MemoryError)


def _open_pdf(pdf_bytes: bytes) -> pdfium.PdfDocument:
    """Open a PDF; the caller holds `_PDFIUM_LOCK`."""
    try:
        return pdfium.PdfDocument(pdf_bytes)
    except _PDFIUM_FAILURES as exc:
        raise ConversionError(f"cannot open PDF: {exc}") from exc


def render_pdf(
    pdf_bytes: bytes, *, source_format: SourceFormat | None = None
) -> list[tuple[str, bytes]]:
    """Render (native text, WebP) pages. Only known original PDFs use raster resolution;
    converted or unclassified PDF bytes retain the ordinary scale."""
    with _PDFIUM_LOCK:
        document = _open_pdf(pdf_bytes)
    pages: list[tuple[str, bytes]] = []
    with _closing_pdf(document):
        with _PDFIUM_LOCK:
            try:
                page_count = len(document)
            except _PDFIUM_FAILURES as exc:
                raise ConversionError(f"cannot count pages: {exc}") from exc
        for index in range(page_count):
            with _PDFIUM_LOCK:
                try:
                    text, image = _render_page(document, index, source_format)
                except _PDFIUM_FAILURES as exc:
                    raise ConversionError(f"cannot render page {index + 1}: {exc}") from exc
            pages.append((text, encode_page_image(image)))
    return pages


@contextmanager
def _closing_pdf(document: pdfium.PdfDocument) -> Iterator[None]:
    """Close `document` when the block ends. After a block that raised, a failure to close is
    suppressed so it never replaces that error; after a clean block it is ConversionError."""
    try:
        yield
    except BaseException:
        with _PDFIUM_LOCK, suppress(*_PDFIUM_FAILURES):
            document.close()
        raise
    with _PDFIUM_LOCK:
        try:
            document.close()
        except _PDFIUM_FAILURES as exc:
            raise ConversionError(f"cannot close PDF: {exc}") from exc


def _named[T](source: SourceFile, read: Callable[[bytes], T], data: bytes) -> T:
    """`read(data)`, a ConversionError naming the source."""
    try:
        return read(data)
    except ConversionError as exc:
        raise ConversionError(f"{source.rel_path}: {exc}") from exc


def office_to_pdf(source: SourceFile, data: bytes) -> bytes:
    """The PDF LibreOffice renders from a Word or PowerPoint source's bytes, its archive
    checked first; a Word file is rendered with its tracked changes accepted
    (`native_formats.accepted_revision_copy`, which checks the archive as it opens it)."""
    if source.format == "docx":
        from arkive_rag.native_formats import accepted_revision_copy

        data = _named(source, accepted_revision_copy, data)
    else:
        check_archive(source, data)
    return convert_office_to_pdf(data, source.path.suffix.lower(), source.rel_path)


def check_archive(source: SourceFile, data: bytes) -> None:
    """Refuse an Office source whose archive is unreadable or too large to inflate, before
    any member of it is parsed (`native_formats.check_office_archive`)."""
    from arkive_rag.native_formats import check_office_archive

    _named(source, check_office_archive, data)


def render_cache_key(source_format: SourceFormat, sha256: str) -> str:
    """The render cache key of a source: its format, its bytes' SHA-256 and every setting that
    shapes a rendered page."""
    parts = [
        PDF_RENDER_CACHE_REVISION if source_format == "pdf" else RENDER_CACHE_REVISION,
        source_format,
        sha256,
        PDF_RENDER_SCALE,
        WEBP_QUALITY,
        MAX_RENDER_SIDE_PX,
    ]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def render_source(
    source: SourceFile, data: bytes, sha256: str, render_cache: RenderCache | None
) -> RenderedSource:
    """Every page of a PDF, Word or PowerPoint source and its file's metadata date.

    The metadata date is read from the original bytes first, so a file whose metadata is
    corrupt fails before LibreOffice or pdfium renders anything. With a render cache, a source
    rendered before is answered from it: neither LibreOffice nor pdfium runs.
    """
    key = render_cache_key(source.format, sha256)
    if render_cache is not None and (cached := render_cache.load_render(key)) is not None:
        return cached
    # An Office file's archive is checked as its metadata date is read.
    embedded = metadata_date(source, data)
    pdf = data if source.format == "pdf" else office_to_pdf(source, data)
    try:
        pages = render_pdf(pdf, source_format=source.format)
    except ConversionError as exc:
        raise ConversionError(f"{source.rel_path}: {exc}") from exc
    if not pages:
        raise ConversionError(f"{source.rel_path}: the document has no pages")
    rendered = RenderedSource(tuple(pages), embedded)
    return rendered if render_cache is None else render_cache.store_render(key, rendered)


# Fidelity gate.


EdgePosition = Literal["top", "bottom"]


def _edge_positions(lines: Sequence[str], depth: int = EDGE_LINES) -> dict[int, set[EdgePosition]]:
    """Indexes of a page's edge lines and the edge each sits at: the first `depth` non-blank
    lines are top lines and the last `depth` bottom lines. On a page of fewer than
    `2 * depth` non-blank lines each edge takes half of them, so no line is at both edges."""
    nonblank = [i for i, line in enumerate(lines) if line.strip()]
    edge = min(depth, len(nonblank) // 2)
    edges: dict[int, set[EdgePosition]] = {i: {"top"} for i in nonblank[:edge]}
    edges |= {i: {"bottom"} for i in nonblank[len(nonblank) - edge :]}
    return edges


def _furniture_keys(line: str, page_index: int, position: EdgePosition) -> set[str]:
    """The exact line at its edge, plus the line without an edge number that tracks the page
    index (`<rest> NUL <page index - number>`)."""
    text = " ".join(line.lower().split())
    keys = {f"{position}\x00{text}"}
    if match := _EDGE_PAGE_NUMBER.fullmatch(text):
        number, rest = (match[1], match[2]) if match[1] else (match[4], match[3])
        keys.add(f"{position}\x00{rest}\x00{page_index - int(number)}")
    return keys


def _page_furniture_keys(text: str, page_index: int) -> set[str]:
    lines = text.splitlines()
    return {
        key
        for i, positions in _edge_positions(lines).items()
        for position in positions
        for key in _furniture_keys(lines[i], page_index, position)
    }


def _two_page_furniture_keys(text: str, page_index: int) -> set[str]:
    """The furniture candidates of one page of a two-page document: edge lines of at most
    TWO_PAGE_FURNITURE_MAX_CHARS that hold no part of a data filename (a fragment of one
    wrapped over lines included, `_filename_lines`), on a page of at least
    TWO_PAGE_MIN_LINES non-blank lines; a numbered line counts only when its number is the
    page number itself."""
    lines = text.splitlines()
    if sum(1 for line in lines if line.strip()) < TWO_PAGE_MIN_LINES:
        return set()
    filename_lines = _filename_lines(text)
    keys: set[str] = set()
    for i, positions in _edge_positions(lines, TWO_PAGE_EDGE_LINES).items():
        line = lines[i]
        if len(line.strip()) > TWO_PAGE_FURNITURE_MAX_CHARS or i in filename_lines:
            continue
        for position in positions:
            keys |= {
                key
                for key in _furniture_keys(line, page_index, position)
                if key.count("\x00") == 1 or key.endswith("\x00-1")
            }
    return keys


def _filename_lines(text: str) -> set[int]:
    """Indexes of the lines of `text`, as `splitlines` numbers them, that hold part of a data
    filename, every fragment of one wrapped over lines included."""
    ends = list(accumulate(len(line) for line in text.splitlines(keepends=True)))
    return {
        line
        for occurrence in _filename_occurrences(text)
        for line in range(
            bisect_right(ends, occurrence.start), bisect_right(ends, occurrence.end - 1) + 1
        )
    }


def _ranked_edge_lines(lines: Sequence[str], depth: int) -> list[tuple[int, EdgePosition, int]]:
    """The index, edge and rank from that edge of each of the first and last `depth` non-blank
    `lines`. On a page of fewer than `2 * depth` non-blank lines a line can hold a rank at both
    edges."""
    nonblank = [i for i, line in enumerate(lines) if line.strip()]
    ranked: list[tuple[int, EdgePosition, int]] = [
        (i, "bottom", rank) for rank, i in enumerate(nonblank[::-1][:depth])
    ]
    ranked += [(i, "top", rank) for rank, i in enumerate(nonblank[:depth])]
    return ranked


def _running_counter_lines(
    lines: Sequence[str], filename_lines: set[int], page_index: int, depth: int
) -> set[tuple[int, str]]:
    """The index and running-counter key of each of a page's ranked edge lines
    (`_ranked_edge_lines`) that holds one labelled page counter (`_PAGE_COUNTER`) with its
    number at most its total and is not in `filename_lines` (`_filename_lines`): `counter-<edge>
    NUL <rank from that edge> NUL <line before the number> NUL <line after it> NUL <page index -
    number>`."""
    keys: set[tuple[int, str]] = set()
    for i, position, rank in _ranked_edge_lines(lines, depth):
        line = " ".join(lines[i].lower().split())
        counter = _PAGE_COUNTER.search(line)
        if (
            counter is None
            or len(_PAGE_WORD.findall(line)) != 1
            or not 1 <= int(counter[1]) <= int(counter[2])
            or i in filename_lines
        ):
            continue
        before, after = line[: counter.start(1)], line[counter.end(1) :]
        offset = page_index - int(counter[1])
        keys.add((i, f"counter-{position}\x00{rank}\x00{before}\x00{after}\x00{offset}"))
    return keys


def find_furniture(page_texts: Sequence[str]) -> frozenset[str]:
    """Keys of top lines repeated as top lines, and bottom lines repeated as bottom lines, on
    at least three pages, among the EDGE_LINES non-blank lines at each edge, and of running
    page counters (`_running_counter_lines`) repeated with the same key on three pages. A
    counter votes only from those edge lines, halved on a short page as `_edge_positions`
    halves them, so a line in the middle of a short page never votes; `strip_furniture` then
    removes a learned counter at its rank on every page, a short page included.

    A two-page document has no third page to confirm a running header, so there a line is
    furniture only when both pages repeat it at the same edge and pass
    `_two_page_furniture_keys`.
    """
    if len(page_texts) == 2:
        first, second = (_two_page_furniture_keys(t, i) for i, t in enumerate(page_texts))
        return frozenset(first & second)
    counts: Counter[str] = Counter()
    for index, text in enumerate(page_texts):
        counts.update(_page_furniture_keys(text, index))
        lines = text.splitlines()
        depth = min(EDGE_LINES, sum(1 for line in lines if line.strip()) // 2)
        counters = _running_counter_lines(lines, _filename_lines(text), index, depth)
        counts.update({key for _, key in counters})
    return frozenset(key for key, count in counts.items() if count >= 3)


def strip_furniture(text: str, furniture: frozenset[str], page_index: int) -> str:
    """Drop furniture and page numbers from the page's edge lines only: a line in the body of
    the page stays even when it repeats an edge line."""
    lines = text.splitlines()
    edges = _edge_positions(lines)
    nonblank = [i for i, line in enumerate(lines) if line.strip()]
    outer = set(nonblank[:1] + nonblank[-1:])
    # A fragment of a filename wrapped over lines (`2026` above `-final.tif`) is never a page
    # number.
    filename_lines = _filename_lines(text)
    bounds = outer - filename_lines
    dropped = {i for i in bounds if _BARE_PAGE_NUMBER.fullmatch(lines[i])}
    dropped |= {i for i in outer | set(edges) if _PAGE_LABEL.fullmatch(lines[i])}
    dropped |= {
        i
        for i, positions in edges.items()
        if any(_furniture_keys(lines[i], page_index, p) & furniture for p in positions)
    }
    # A learned counter is removed at its own rank even on a page too short for that rank to
    # be an edge line. Its line is left blank: a filename wraps across one line break only
    # (`_WRAPPED_PREFIX`), so a body value above it never joins a filename below it.
    counters = _running_counter_lines(lines, filename_lines, page_index, EDGE_LINES)
    blanked = {i for i, key in counters if key in furniture}
    return "\n".join(
        "" if i in blanked else line for i, line in enumerate(lines) if i not in dropped
    )


def _normalize_numbers(text: str) -> str:
    return _THOUSANDS_COMMA.sub("", text.replace("\u2212", "-"))


def _long_integers(text: str) -> list[str]:
    """Every signed long integer of number-normalized text that is no part of a formatted
    number, in order."""
    return _LONG_INTEGER.findall(_FORMATTED_NUMBER.sub(" ", text))


def _number_anchors(text: str) -> set[str]:
    """Signed formatted numbers, long integers, percentages (`60%`) and short integers with a
    unit (`10mm`, `5kg/m3`) in number-normalized text. A percentage or unit anchor is written
    without any space, casefolded and with superscript digits inline, so `10 MM` and `10mm`,
    `10 µm` and `10 μm`, `10 m²` and `10 m2`, or `55 dB (A)` and `55 dB(A)` are the same
    anchor."""
    integers = _long_integers(text)
    percents = {"".join(match.split()) for match in _PERCENT.findall(text)}
    units = {
        "".join(match[0].split()).casefold()
        for match in _UNIT_NUMBER.finditer(text.translate(_SUPERSCRIPT_DIGITS))
    }
    return {*_FORMATTED_NUMBER.findall(text), *integers, *percents, *units}


def _bold_unit_anchors(markdown: str) -> set[str]:
    """Unit anchors (`_number_anchors`) of values whose whole unit one part's Markdown sets in
    bold after a space (`_BOLD_AFTER_VALUE`), read before escapes are removed so escaped
    markers are no bold. The bold text must be the whole unit `_UNIT_NUMBER` reads with the
    markers removed and the rest of the line in place, so a unit the markers cut
    (`55 **dB** (A)`, `5 **kg** / m3`) is no shorter unit. A sign standing apart from the
    value (`- 4 **mm**`) leaves the quantity unclear, so that value is no anchor."""
    text = _normalize_numbers(markdown)
    anchors: set[str] = set()
    for bold in _BOLD_AFTER_VALUE.finditer(text):
        before = bold.start()
        while before and text[before - 1].isspace() and text[before - 1] != "\n":
            before -= 1
        if text[before - 1 : before] in ("-", "+", "\u00b1"):
            continue
        line_end = text.find("\n", bold.end())
        rest = text[bold.end() : len(text) if line_end < 0 else line_end]
        value, unit = bold[1], bold[2].translate(_SUPERSCRIPT_DIGITS)
        plain = _UNIT_NUMBER.match(f"{value} {unit}{rest.translate(_SUPERSCRIPT_DIGITS)}")
        if plain and plain.end(2) == len(value) + 1 + len(unit):
            anchors.add("".join(plain[0].split()).casefold())
    return anchors


@dataclass(frozen=True)
class FilenameAnchor:
    """One filename in native body text. `name` is the lowercased filename match, which for a
    filename wrapped over lines is only its last fragment; `accepted` holds the emitted
    filenames that satisfy it; `display` is the whole filename as native text wraps it, with
    the line breaks removed, as a retry or an error names it."""

    name: str
    accepted: frozenset[str]
    display: str


@dataclass(frozen=True)
class _FilenameOccurrence:
    """One filename match in a text: its anchor, the forms an emitted copy of it offers (the
    match with and without a leading `-` or `.` run), and the characters it covers, from the
    first fragment of a filename wrapped over lines to its end."""

    anchor: FilenameAnchor
    forms: frozenset[str]
    start: int
    end: int


def _filename_occurrences(text: str) -> list[_FilenameOccurrence]:
    """Every filename in `text`, in order (see `fidelity_anchors`)."""
    occurrences: list[_FilenameOccurrence] = []
    for match in _FILENAME_ANCHOR.finditer(text):
        # `\b` starts a match after a leading `-` or `.` (`2026\n-final.tif`); the run joins
        # the filename, so a fragment before it can still continue the name.
        start = match.start()
        while start > 0 and text[start - 1] in "-.":
            start -= 1
        bare = match.group(0).lower()
        name = joined = text[start : match.start()].lower() + bare
        accepted = {bare, name}
        wrapped_start = start
        line_broken = True
        continues = name[0] in "_.-"
        for _ in range(WRAPPED_FILENAME_FRAGMENTS):
            fragment = _WRAPPED_PREFIX.search(text, 0, start)
            if fragment is None:
                break
            joined = fragment.group(1).lower() + joined
            accepted.add(joined)
            # A fragment cut from a larger number (`1,234.5`) or joined by spaces alone ends
            # the run of line-broken fragments.
            line_broken = (
                line_broken
                and "\n" in fragment.group(0)
                and text[fragment.start() - 1 : fragment.start()] != ","
            )
            if line_broken and (continues or fragment.group(1)[-1] in "_.-"):
                wrapped_start = fragment.start()
            continues = False
            start = fragment.start()
        display = "".join(text[wrapped_start : match.end()].split())
        anchor = FilenameAnchor(name, frozenset(accepted), display)
        occurrences.append(
            _FilenameOccurrence(anchor, frozenset({bare, name}), wrapped_start, match.end())
        )
    return occurrences


def _outside_filenames(text: str, occurrences: Sequence[_FilenameOccurrence]) -> str:
    """`text` with every filename occurrence blanked out."""
    outside = list(text)
    for occurrence in occurrences:
        outside[occurrence.start : occurrence.end] = " " * (occurrence.end - occurrence.start)
    return "".join(outside)


def _numbers_outside(text: str, occurrences: Sequence[_FilenameOccurrence]) -> set[str]:
    """Number anchors of `text` with every filename occurrence blanked out."""
    return _number_anchors(_normalize_numbers(_outside_filenames(text, occurrences)))


def fidelity_anchors(body_text: str) -> tuple[tuple[FilenameAnchor, ...], set[str]]:
    """Return (filenames, signed numbers) from native body text, without thousands commas.

    Each filename anchor is satisfied by itself, and by its joins with up to
    WRAPPED_FILENAME_FRAGMENTS identifier fragments directly before it. Native text can split
    a long filename mid-identifier across line breaks or kerning spaces, as a narrow table
    cell does, so the anchor holds only the tail while a faithful transcription carries the
    whole name. A tail that starts with `-` or `.` keeps it (`2026\\n-final.tif`), so the
    fragment before it still joins. Every occurrence is its own anchor, so two wrapped
    filenames that end in the same fragment each need their own transcription; occurrences
    with the same accepted forms are one anchor.

    A number inside a filename wrapped over lines, as `2026` in `dry_\\n2026\\nfinal.tif`, is
    part of the filename, so it is not a number anchor; the same number elsewhere on the page
    still is. A fragment belongs to the filename when line breaks join it to the tail and it,
    or a fragment before it, ends in `_`, `-` or `.`, or the tail starts with one: without
    that sign `Area 1204\\ngrid.tif` keeps 1204 as a value.
    """
    occurrences = _filename_occurrences(body_text)
    anchors: dict[frozenset[str], FilenameAnchor] = {}
    for occurrence in occurrences:
        anchors.setdefault(occurrence.anchor.accepted, occurrence.anchor)
    return tuple(anchors.values()), _numbers_outside(body_text, occurrences)


def _unmatched_filenames(
    required: Sequence[FilenameAnchor], emitted: Sequence[_FilenameOccurrence]
) -> list[FilenameAnchor]:
    """The required anchors left without an emitted filename by a maximum matching in which
    each emitted occurrence satisfies at most one anchor that accepts one of its forms.

    Each anchor in turn searches breadth first for an augmenting path: a free accepting
    occurrence, reached through occurrences whose owners can move to another. The search
    keeps its own queue, so a page with thousands of filenames that share a tail cannot
    exhaust the call stack."""
    accepts = [
        [j for j, occurrence in enumerate(emitted) if occurrence.forms & anchor.accepted]
        for anchor in required
    ]
    owner: list[int | None] = [None] * len(emitted)
    owned: list[int | None] = [None] * len(required)
    unmatched: list[FilenameAnchor] = []
    for i, anchor in enumerate(required):
        # reached[j] is the anchor whose search step reached occurrence j.
        reached: dict[int, int] = {}
        queue = deque([i])
        free: int | None = None
        while queue and free is None:
            current = queue.popleft()
            for j in accepts[current]:
                if j in reached:
                    continue
                reached[j] = current
                holder = owner[j]
                if holder is None:
                    free = j
                    break
                queue.append(holder)
        if free is None:
            unmatched.append(anchor)
            continue
        # Move each anchor on the path to the occurrence it reached, back to anchor i, the
        # only anchor on it that owned nothing.
        occurrence = free
        while True:
            moving, previous = reached[occurrence], owned[reached[occurrence]]
            owner[occurrence], owned[moving] = moving, occurrence
            if previous is None:
                break
            occurrence = previous
    return unmatched


def _emitted_text(parts: Sequence[Part]) -> str:
    """The text of `parts` as sections contain it, without Markdown escapes."""
    return "\n".join(part.markdown for part in parts).replace("\\", "")


def missing_anchors(
    page_number: int,
    extraction: PageExtraction,
    filenames: Sequence[FilenameAnchor],
    numbers: set[str],
) -> list[str]:
    """Anchors absent from the exact text `assemble_sections` emits for this page: each
    missing filename by its `display`, then each missing number.

    The emitted text is tokenized exactly as `fidelity_anchors` tokenizes native text, so
    a verbatim transcription has no missing anchors and a signed value never satisfies
    its unsigned counterpart. Each emitted filename occurrence satisfies one filename anchor
    at most, so a filename emitted once cannot stand in for two anchors that both accept it.
    Numbers are also read with filenames left in place, so a number that native text split
    from a line-wrapped filename still matches the rejoined filename. A value whose whole
    unit is set in Markdown bold within one part is its unit anchor (`_bold_unit_anchors`).
    """
    parts = page_parts(page_number, extraction)
    emitted = _emitted_text(parts)
    occurrences = _filename_occurrences(emitted)
    emitted_numbers = _numbers_outside(emitted, occurrences)
    emitted_numbers |= _number_anchors(_normalize_numbers(emitted))
    # A value and its unit or percent sign in two table cells are read together, as the
    # native text layer runs them together.
    emitted_numbers |= _number_anchors(_normalize_numbers(emitted.replace("|", " ")))
    for part in parts:
        emitted_numbers |= _bold_unit_anchors(part.markdown)
    missing = sorted(a.display for a in _unmatched_filenames(filenames, occurrences))
    return missing + sorted(numbers - emitted_numbers)


def _lost_filename(missing: list[str], filenames: Sequence[FilenameAnchor]) -> bool:
    return any(token == anchor.display for anchor in filenames for token in missing)


def _fidelity_ok(
    missing: list[str], filenames: Sequence[FilenameAnchor], total: int, threshold: float
) -> bool:
    if _lost_filename(missing, filenames):
        return False
    return total == 0 or (total - len(missing)) / total >= threshold


@dataclass(frozen=True)
class _StructureOwner:
    """The one structure element that holds a marked-content ID, its parent element (None
    for a top-level element) and its type, each element named by its address while the page's
    structure tree is loaded."""

    element: int
    parent: int | None
    kind: str


@dataclass(frozen=True)
class _TextStyle:
    """How a text object draws its characters: `font` is the address of pdfium's font for the
    page's font resource, which names that resource while the document is open, so two
    resources with one font name differ; `size` its font size in text space and `matrix` the
    a, b, c, d of its matrix, so text scaled or turned by the matrix differs too."""

    font: int
    size: float
    matrix: tuple[float, float, float, float]


# A text object whose font, font size or matrix pdfium cannot read, or reads as drawing no
# finite, positive size, has this style instead: it is no generated character and matches no
# style, so it proves nothing about the characters around it.
_UnreadStyle = Literal["unread"]


@dataclass(frozen=True)
class _MarkedPage:
    """A page's native text exactly as `render_pdf` reads it, and for each character the
    typed `/Artifact` marked-content instance that holds it (numbered in order of first
    appearance on the page), or None for content and for characters pdfium generates.

    `spans` holds each character's glyph box (left, bottom, right, top) in points from the
    lower left corner of the page's visible box, or None for a generated character and for
    every character that is not upright on an unrotated page. `width` and `height` are the
    visible box's size in points. `objects` names the text object that draws each character,
    or None for a character pdfium generates, and `owners` maps each text object whose
    marked-content ID exactly one element of the page's structure tree holds to that element.
    Both are empty unless the text holds a range candidate (`_GENERATED_RANGE`), the page has
    a structure tree and it draws no form (`_draws_form`). `styles` holds the style of the text
    object that draws each character (`_object_style`), or None for a character pdfium
    generates, and `origins` the origin (x, y) in page points of each digit of a split-number
    candidate (`_SPLIT_NUMBER`) whose origin pdfium reads as finite; both are empty unless the
    text holds such a candidate and the page draws no form (`_draws_form`)."""

    text: str
    scopes: tuple[int | None, ...]
    spans: tuple[tuple[float, float, float, float] | None, ...]
    width: float
    height: float
    objects: tuple[int | None, ...]
    owners: Mapping[int, _StructureOwner]
    styles: tuple[_TextStyle | _UnreadStyle | None, ...]
    origins: Mapping[int, tuple[float, float]]

    def lines(self) -> list[tuple[str, int | None]]:
        """Each line of the text, unchanged, with the instance that holds all of it: every
        character but whitespace in that one instance, and whitespace in it or generated.
        A blank line, or one that holds unmarked text or more than one instance, has None."""
        result: list[tuple[str, int | None]] = []
        start = 0
        for line in self.text.split("\n"):
            scopes = self.scopes[start : start + len(line)]
            held = {s for c, s in zip(line, scopes, strict=True) if not c.isspace()}
            spaced = {s for c, s in zip(line, scopes, strict=True) if c.isspace()} - {None}
            owner = next(iter(held)) if len(held) == 1 and spaced <= held else None
            result.append((line, owner))
            start += len(line) + 1
        return result


def _artifact_scope(textobj: Any) -> int | None:
    """The address of the first `/Artifact` mark with a `/Type` entry on a text object. A mark
    is shared by every object of its marked-content instance, so the address names that
    instance while its page is loaded. `/Type` is a PDF name, which pdfium's public API
    cannot read back, so only its presence is checked."""
    for index in range(pdfium_c.FPDFPageObj_CountMarks(textobj)):
        mark = pdfium_c.FPDFPageObj_GetMark(textobj, index)
        size = ctypes.c_ulong()
        if not mark or not pdfium_c.FPDFPageObjMark_GetName(mark, None, 0, ctypes.byref(size)):
            continue
        name = (ctypes.c_ushort * (size.value // 2 + 1))()
        pdfium_c.FPDFPageObjMark_GetName(mark, name, size.value, ctypes.byref(size))
        if bytes(name)[: size.value].decode("utf-16-le").rstrip("\x00") == "Artifact" and (
            pdfium_c.FPDFPageObjMark_GetParamValueType(mark, b"Type") == pdfium_c.FPDF_OBJECT_NAME
        ):
            address: int | None = ctypes.cast(mark, ctypes.c_void_p).value
            return address
    return None


def _structure_owners(page: pdfium.PdfPage) -> dict[int, _StructureOwner | None]:
    """For each marked-content ID the page's structure tree holds for this page, the element
    that holds it, or None when more than one element, or one element twice, holds it. pdfium
    cannot tell an ID in the page's content from one in a form's stream (`/Stm`), which is
    why a page that draws a form proves no range (`_draws_form`). A page without a
    structure tree, or whose tree reaches one element twice, has none. The caller holds
    `_PDFIUM_LOCK`."""
    tree = pdfium_c.FPDF_StructTree_GetForPage(page.raw)
    if not tree:
        return {}
    owners: dict[int, _StructureOwner | None] = {}
    seen: set[int] = set()
    try:
        stack = [
            pdfium_c.FPDF_StructTree_GetChildAtIndex(tree, k)
            for k in range(pdfium_c.FPDF_StructTree_CountChildren(tree))
        ]
        while stack:
            element = stack.pop()
            address = ctypes.cast(element, ctypes.c_void_p).value
            if address is None:
                continue
            if address in seen:
                return {}
            seen.add(address)
            size = pdfium_c.FPDF_StructElement_GetType(element, None, 0)
            name = ctypes.create_string_buffer(size)
            pdfium_c.FPDF_StructElement_GetType(element, name, size)
            owner = _StructureOwner(
                element=address,
                parent=ctypes.cast(
                    pdfium_c.FPDF_StructElement_GetParent(element), ctypes.c_void_p
                ).value,
                kind=name.raw.decode("utf-16-le").rstrip("\x00"),
            )
            # GetChildMarkedContentID answers only for a kid whose `/Pg` (its own or its
            # element's) is this page; GetMarkedContentIdAtIndex reads `/K` for any page.
            for k in range(pdfium_c.FPDF_StructElement_CountChildren(element)):
                mcid = pdfium_c.FPDF_StructElement_GetChildMarkedContentID(element, k)
                if mcid >= 0:
                    owners[mcid] = None if mcid in owners else owner
                stack.append(pdfium_c.FPDF_StructElement_GetChildAtIndex(element, k))
    finally:
        pdfium_c.FPDF_StructTree_Close(tree)
    return owners


def _draws_form(page: pdfium.PdfPage) -> bool:
    """Whether the page's content stream draws a form XObject. A form's text has the form's
    marked-content IDs, which the structure tree does not tell apart from the page's
    (`_structure_owners`). The caller holds `_PDFIUM_LOCK`."""
    return any(
        pdfium_c.FPDFPageObj_GetType(pdfium_c.FPDFPage_GetObject(page.raw, k))
        == pdfium_c.FPDF_PAGEOBJ_FORM
        for k in range(pdfium_c.FPDFPage_CountObjects(page.raw))
    )


def _marked_page(document: pdfium.PdfDocument, index: int) -> _MarkedPage | None:
    """The page's marked text, or None when its bounded text does not map onto pdfium's
    character index. Each character of the bounded text must equal the indexed one; only a
    whitespace character pdfium generated (a line break of zero size) may be missing from
    it. The caller holds `_PDFIUM_LOCK`."""
    page = document[index]
    try:
        # The visible box: the crop box, inherited or not, cut to the media box. Native text is
        # read within it.
        side, foot, edge, top = page.get_bbox()
        upright_page = page.get_rotation() == 0
        textpage = page.get_textpage()
        try:
            text = textpage.get_text_bounded()
            # Text objects and their structure owners are read only for a page whose text holds
            # a range candidate, that has a structure tree and that draws no form, so every
            # text object belongs to the page's own content stream.
            structure = _structure_owners(page) if _GENERATED_RANGE.search(text) else {}
            # Text object styles and digit origins are read only for a page whose text holds a
            # split-number candidate and that draws no form, and origins only at its digits. A
            # form's text has the form's own matrix while origins are in page space, so a page
            # that draws any form proves no split number.
            digits = {
                d
                for m in _SPLIT_NUMBER.finditer(text)
                for d in (*range(m.start(1), m.end(1)), m.start(2))
            }
            forms = (bool(structure) or bool(digits)) and _draws_form(page)
            traced = bool(structure) and not forms
            if forms:
                digits = set()
            addresses: dict[int, int] = {}
            scopes: list[int | None] = []
            spans: list[tuple[float, float, float, float] | None] = []
            objects: list[int | None] = []
            styles: list[_TextStyle | _UnreadStyle | None] = []
            object_styles: dict[int, _TextStyle | _UnreadStyle] = {}
            origins: dict[int, tuple[float, float]] = {}
            x, y = ctypes.c_double(), ctypes.c_double()
            owners: dict[int, _StructureOwner | None] = {}
            box = [ctypes.c_double() for _ in range(4)]
            for i in range(textpage.count_chars()):
                indexed = chr(pdfium_c.FPDFText_GetUnicode(textpage.raw, i))
                textobj = pdfium_c.FPDFText_GetTextObject(textpage.raw, i)
                char = text[len(scopes)] if len(scopes) < len(text) else None
                if char != indexed:
                    if textobj or not indexed.isspace():
                        return None
                    continue
                if (
                    len(scopes) in digits
                    and pdfium_c.FPDFText_GetCharOrigin(
                        textpage.raw, i, ctypes.byref(x), ctypes.byref(y)
                    )
                    and math.isfinite(x.value)
                    and math.isfinite(y.value)
                ):
                    origins[len(scopes)] = (x.value, y.value)
                address = _artifact_scope(textobj) if textobj else None
                scopes.append(None if address is None else addresses.setdefault(address, i))
                if traced:
                    drawn = ctypes.cast(textobj, ctypes.c_void_p).value if textobj else None
                    objects.append(drawn)
                    if drawn is not None and drawn not in owners:
                        mcid = pdfium_c.FPDFPageObj_GetMarkedContentID(textobj)
                        owners[drawn] = structure.get(mcid)
                if digits:
                    styles.append(_object_style(textobj, object_styles) if textobj else None)
                # GetCharAngle answers -1 on failure, which is not upright.
                angle = pdfium_c.FPDFText_GetCharAngle(textpage.raw, i) if textobj else -1.0
                placed = (
                    upright_page
                    and abs(math.remainder(angle, math.tau)) < 1e-3
                    and pdfium_c.FPDFText_GetCharBox(textpage.raw, i, *map(ctypes.byref, box))
                )
                # GetCharBox fills left, right, bottom, top.
                left, right, bottom, high = (b.value for b in box)
                spans.append(
                    (left - side, bottom - foot, right - side, high - foot) if placed else None
                )
            if len(scopes) != len(text):
                return None
        finally:
            textpage.close()
    finally:
        page.close()
    # `render_pdf` reads `\r\n` as `\n`.
    kept = [i for i, c in enumerate(text) if not (c == "\r" and text[i + 1 : i + 2] == "\n")]
    return _MarkedPage(
        "".join(text[i] for i in kept),
        tuple(scopes[i] for i in kept),
        tuple(spans[i] for i in kept),
        edge - side,
        top - foot,
        tuple(objects[i] for i in kept) if objects else (),
        {drawn: owner for drawn, owner in owners.items() if owner is not None},
        tuple(styles[i] for i in kept) if styles else (),
        {position: origins[i] for position, i in enumerate(kept) if i in origins},
    )


def _object_style(
    textobj: Any, styles: dict[int, _TextStyle | _UnreadStyle]
) -> _TextStyle | _UnreadStyle:
    """The style of a text object (`_TextStyle`), read once per object into `styles`. The
    caller holds `_PDFIUM_LOCK`."""
    drawn = ctypes.cast(textobj, ctypes.c_void_p).value
    assert drawn is not None, "a text object has an address"
    if drawn not in styles:
        font = ctypes.cast(pdfium_c.FPDFTextObj_GetFont(textobj), ctypes.c_void_p).value
        size = ctypes.c_float()
        matrix = pdfium_c.FS_MATRIX()
        read = pdfium_c.FPDFTextObj_GetFontSize(
            textobj, ctypes.byref(size)
        ) and pdfium_c.FPDFPageObj_GetMatrix(textobj, ctypes.byref(matrix))
        a, b, c, d = matrix.a, matrix.b, matrix.c, matrix.d
        valid = all(map(math.isfinite, (size.value, a, b, c, d))) and size.value > 0
        styles[drawn] = (
            _TextStyle(font, size.value, (a, b, c, d))
            if font is not None and read and valid and a * d - b * c > 0
            else "unread"
        )
    return styles[drawn]


@dataclass(frozen=True)
class _Folio:
    """A bare number alone at a page's foot: its value, its line, and its glyphs' bottom and
    height in points."""

    value: int
    line: int
    bottom: float
    height: float


def _foot_folio(page: _MarkedPage, named: Sequence[_FilenameOccurrence]) -> _Folio | None:
    """The line of `page` that is a bare number (`_BARE_PAGE_NUMBER`), outside every data
    filename in `named`, whose glyphs lie wholly inside the page's visible box and in its bottom
    1/FOLIO_MARGIN_PARTS, with every other character at least FOLIO_CLEARANCE of its glyph
    height above it; None when there is no such line or any character's place is unknown
    (`_MarkedPage.spans`). Only the folio's own glyphs must lie inside the box sideways."""
    characters = enumerate(zip(page.text, page.spans, strict=True))
    glyphs = [(i, s) for i, (c, s) in characters if not c.isspace()]
    placed = [(i, s) for i, s in glyphs if s is not None]
    if len(placed) < len(glyphs):
        return None
    start = 0
    for index, line in enumerate(page.text.split("\n")):
        end = start + len(line)
        if _BARE_PAGE_NUMBER.fullmatch(line) and not any(
            o.start < end and start < o.end for o in named
        ):
            own = [s for i, s in placed if start <= i < end]
            bottom, top = min(s[1] for s in own), max(s[3] for s in own)
            inside = all(s[0] >= 0 and s[2] <= page.width for s in own)
            clear = top + FOLIO_CLEARANCE * (top - bottom)
            if (
                inside
                and 0 <= bottom < top <= page.height / FOLIO_MARGIN_PARTS
                and all(s[1] >= clear for i, s in placed if not start <= i < end)
            ):
                return _Folio(int(line), index, bottom, top - bottom)
        start = end + 1
    return None


def _page_pagination_evidence(
    marked: _MarkedPage | None,
) -> tuple[list[tuple[str, int | None]], _Folio | None]:
    """Each line of a mapped page with the marked instance that holds it (`_MarkedPage.lines`),
    or None for an instance that holds any part of a data filename, and the page's foot folio
    (`_foot_folio`). An unmapped page has neither."""
    if marked is None:
        return [], None
    named = _filename_occurrences(marked.text)
    scopes = {scope for o in named for scope in marked.scopes[o.start : o.end]}
    lines = [(line, None if owner in scopes else owner) for line, owner in marked.lines()]
    return lines, _foot_folio(marked, named)


def _folio_lines(folios: Sequence[_Folio | None]) -> list[int | None]:
    """For each page, the line of its foot folio when both neighbouring pages hold the folios
    one before and one after it, each standing within one of its glyph heights of the same
    distance from its page's foot, and no folio exceeds the page count; otherwise None. The
    first and last pages have no such line."""
    lines: list[int | None] = [None] * len(folios)
    for index in range(1, len(folios) - 1):
        before, here, after = folios[index - 1 : index + 2]
        if (
            before is not None
            and here is not None
            and after is not None
            and (before.value, after.value) == (here.value - 1, here.value + 1)
            and after.value <= len(folios)
            and all(abs(f.bottom - here.bottom) <= here.height for f in (before, after))
        ):
            lines[index] = here.line
    return lines


@dataclass(frozen=True)
class TypographicRange:
    """Two ascending four-digit numbers the source PDF draws as one range, `left-right`, and
    the index of its hyphen in the page's native text."""

    left: str
    right: str
    hyphen: int


def _typographic_ranges(page: _MarkedPage) -> tuple[TypographicRange, ...]:
    """Each range of `page` whose native text reads `A -B` only because pdfium generated the
    space: four ASCII digits that end a text object after a letter and a space of the same
    object, a space no text object draws, a hyphen that is the only character of its text
    object, and four ASCII digits that start the next text object and end a number. A < B,
    and the structure tree holds all three objects together: one element holds the
    marked-content IDs of all three, or three `Span` elements of one parent each hold one.
    No part of it may be part of a data filename. Anything else, such as an untagged page,
    two table cells or text drawn by a form, proves no range."""
    if not page.owners:
        return ()
    sizes = Counter(page.objects)
    named = _filename_occurrences(page.text)
    ranges: list[TypographicRange] = []
    for match in _GENERATED_RANGE.finditer(page.text):
        start, space = match.start(1), match.end(1)
        hyphen, right = space + 1, space + 2
        if any(o.start < right + 4 and start - 2 < o.end for o in named):
            continue
        left_object, hyphen_object = page.objects[start - 2], page.objects[hyphen]
        right_object = page.objects[right]
        if (
            left_object is None
            or hyphen_object is None
            or right_object is None
            or page.objects[space] is not None
            or set(page.objects[start - 2 : space]) != {left_object}
            or sizes[hyphen_object] != 1
            or set(page.objects[right : right + 4]) != {right_object}
            or page.objects.index(right_object) != right
            or int(match[1]) >= int(match[2])
        ):
            continue
        owners = [page.owners.get(o) for o in (left_object, hyphen_object, right_object)]
        held = [o for o in owners if o is not None]
        elements = {o.element for o in held}
        parents = {o.parent for o in held}
        if len(held) == 3 and (
            len(elements) == 1
            or (
                len(elements) == 3
                and {o.kind for o in held} == {"Span"}
                and len(parents) == 1
                and None not in parents
            )
        ):
            ranges.append(TypographicRange(match[1], match[2], hyphen))
    return tuple(ranges)


@dataclass(frozen=True)
class SplitNumber:
    """A four-digit number the source PDF draws inside one styled phrase, which native text
    splits before its last digit: `anchor` is the three-digit number native text reads, and
    `phrase` the whole phrase with the number rejoined and its whitespace collapsed."""

    anchor: str
    phrase: str


def _holds_phrase(text: str, phrase: str) -> bool:
    """Whether `text` holds `phrase` as whole words, any run of whitespace standing for each of
    its spaces, ending where a number ends (`_NUMBER_END`) and overlapping no filename of `text`
    (`_filename_occurrences`), a fragment wrapped onto the next line included."""
    words = r"\s+".join(map(re.escape, phrase.split()))
    names = _filename_occurrences(text)
    return any(
        all(m.end() <= o.start or o.end <= m.start() for o in names)
        for m in re.finditer(rf"(?<!\w){words}{_NUMBER_END}", text)
    )


def _split_number(page: _MarkedPage, index: int, page_texts: Sequence[str]) -> SplitNumber | None:
    """The split number of page `index`, when its native text reads `ABC D` only because pdfium
    generated the space inside one styled phrase that another page prints whole.

    The page draws no form (`_MarkedPage.styles`) and holds exactly one `_SPLIT_NUMBER`
    candidate, outside every data filename, whose space no text object draws and whose four
    digits are drawn in one style (`_TextStyle`):
    one font resource at one size and matrix, upright (`_MarkedPage.spans`), with origins on
    one baseline, within a twentieth of the font's drawn height. The phrase is the run of
    characters drawn in that style around the digits, across the whitespace pdfium generates,
    so line breaks inside it; it holds a letter, and no character it meets has an unread
    style. Another page's native text holds the phrase with the number rejoined
    (`_holds_phrase`), and this page holds neither `ABC` anywhere else nor `ABCD` at all, so the
    joined number in a transcript can stand for nothing but this occurrence. Anything else,
    such as two candidates, a typed space or a raised digit, proves nothing."""
    sites = list(_SPLIT_NUMBER.finditer(page.text)) if page.styles else []
    if len(sites) != 1:
        return None
    site = sites[0]
    start, space, digit = site.start(1), site.end(1), site.start(2)
    styles = page.styles
    key = styles[start]
    drawn = (start, start + 1, start + 2, digit)
    if (
        not isinstance(key, _TextStyle)
        or styles[space] is not None
        or any(styles[i] != key or page.spans[i] is None for i in drawn)
        or any(o.start <= digit and start < o.end for o in _filename_occurrences(page.text))
    ):
        return None
    placed = [page.origins[i] for i in drawn if i in page.origins]
    height = key.size * math.hypot(key.matrix[2], key.matrix[3])
    if len(placed) < len(drawn) or any(abs(y - placed[0][1]) > height / 20 for _, y in placed):
        return None

    def extent(i: int, step: int) -> int | None:
        """The last index of the styled run from `i` in direction `step`, or None when the
        run meets a character whose style is unread."""
        end = i
        while 0 <= (i := i + step) < len(page.text):
            if styles[i] == key:
                end = i
            elif styles[i] == "unread":
                return None
            elif styles[i] is not None or not page.text[i].isspace():
                break
        return end

    first, last = extent(start, -1), extent(digit, 1)
    if first is None or last is None:
        return None
    phrase = " ".join((page.text[first:space] + page.text[digit : last + 1]).split())
    joined = site[1] + site[2]
    numbers = _long_integers(_normalize_numbers(page.text))
    if (
        not any(c.isalpha() for c in phrase)
        or numbers.count(site[1]) != 1
        or joined in numbers
        or not any(
            _holds_phrase(text, phrase) for other, text in enumerate(page_texts) if other != index
        )
    ):
        return None
    return SplitNumber(site[1], phrase)


@dataclass(frozen=True)
class NativePageEvidence:
    """What a page of the source PDF proves about its native text: the number anchors it holds
    only in the PDF's running pagination, the typographic ranges its native text reads as a
    number followed by a signed one, and the number it reads split before its last digit, if
    any."""

    pagination: frozenset[str]
    ranges: tuple[TypographicRange, ...]
    split: SplitNumber | None


# A page count's key (the page minus the printed number, the total), its issue date, the first
# two lines of the marked instance that holds it and that instance's number anchors without it.
_CountForm = tuple[tuple[int, int], str, tuple[str, ...], frozenset[str]]


def _count_form(
    lines: Sequence[tuple[str, int | None]],
    owner: int,
    key: tuple[int, int],
    date: str,
    counter: set[int],
) -> _CountForm:
    """The form of the count `key` dated `date` that instance `owner` holds among `lines` on
    the lines numbered in `counter`. The first two lines are read space-normalized."""
    own = [(k, line) for k, (line, o) in enumerate(lines) if o == owner]
    headings = tuple(" ".join(line.split()) for _, line in own[:2])
    rest = "\n".join(line for k, line in own if k not in counter)
    return key, date, headings, frozenset(fidelity_anchors(rest)[1])


# A labelled page number's key: its edge and rank from that edge, whether the number leads its
# line, the label, and the page index minus the number.
_LabelKey = tuple[EdgePosition, int, bool, str, int]


def _labelled_page_numbers(
    lines: Sequence[tuple[str, int | None]], page_index: int, page_count: int
) -> set[tuple[int, _LabelKey, bool]]:
    """Each ranked edge line of a page (`_ranked_edge_lines`, EDGE_LINES deep) that one marked
    instance wholly holds and that reads as a label of words of letters only and a page number
    from 1 to `page_count` before or after it: its index, its key, and whether it may teach that
    key, as only a line at that edge of the page's ordinary edges (`_edge_positions`) may.

    The line must hold no number anchor but its number, even as a short value
    (`fidelity_anchors` of the line with the number `1`), so a measurement such as `3 mm` or
    `120 mm` is never a page number and no other required value leaves the page."""
    texts = [line for line, _ in lines]
    edges = _edge_positions(texts)
    found: set[tuple[int, _LabelKey, bool]] = set()
    for k, position, rank in _ranked_edge_lines(texts, EDGE_LINES):
        match = _EDGE_PAGE_NUMBER.fullmatch(" ".join(texts[k].lower().split()))
        if lines[k][1] is None or match is None:
            continue
        leading = match[1] is not None
        number, label = (match[1], match[2]) if leading else (match[4], match[3])
        short = f"1 {label}" if leading else f"{label} 1"
        if (
            all(word.isalpha() for word in label.split())
            and not fidelity_anchors(short)[1]
            and 1 <= int(number) <= page_count
        ):
            key = (position, rank, leading, label, page_index - int(number))
            found.add((k, key, position in edges.get(k, set())))
    return found


def native_page_evidence(pdf_bytes: bytes, page_texts: Sequence[str]) -> list[NativePageEvidence]:
    """For each page of a PDF whose native texts are `page_texts`, its typographic ranges
    (`_typographic_ranges`), its split number (`_split_number`) and the number anchors it holds
    only inside the PDF's own running pagination: typed `/Artifact` marked-content instances
    that each hold a whole line that is a page count (`_PAGE_COUNT_LINE`, or one wrapped before
    its total onto a line of the same instance that holds the total alone) whose number
    advances with the page, the same count on at least RUNNING_COUNT_PAGES pages. An instance
    whose dated count is led on its line by text (`_LED_PAGE_COUNT`) runs too, but only in the
    form (`_count_form`: count, date, first two lines and every other number anchor) of a dated
    count line that stands alone on at least RUNNING_COUNT_PAGES pages; led counts never count
    toward those pages.

    An instance that holds any part of a data filename neither counts toward those pages nor
    proves anything. A number is such an anchor only when it is an anchor of the lines those
    instances wholly hold and of no other line, each read unchanged, so a value on a line that
    mixes them with body text, or with another instance, stays. An unmarked folio that both
    neighbouring pages corroborate (`_folio_lines`) is running pagination too, on the same
    terms, and so is a marked line that is a labelled page number (`_labelled_page_numbers`)
    whose key stands inside the ordinary edges of at least RUNNING_COUNT_PAGES pages: that line
    alone, not the rest of its instance, and on any page that holds the key at the same rank,
    a page too short for that rank to be an ordinary edge included. A page whose text differs
    from `page_texts` or cannot be mapped to its marks (`_marked_page`) has no ranges, split
    number or pagination, and corroborates no neighbour.
    """
    with _PDFIUM_LOCK:
        document = _open_pdf(pdf_bytes)
    page_lines: list[list[tuple[str, int | None]]] = []
    page_counts: list[dict[int, set[tuple[int, int]]]] = []
    page_led: list[list[tuple[int, _CountForm]]] = []
    pages_per_form: Counter[_CountForm] = Counter()
    page_labels: list[set[tuple[int, _LabelKey, bool]]] = []
    pages_per_label: Counter[_LabelKey] = Counter()
    folios: list[_Folio | None] = []
    page_ranges: list[tuple[TypographicRange, ...]] = []
    page_splits: list[SplitNumber | None] = []
    with _closing_pdf(document):
        for index, native_text in enumerate(page_texts):
            with _PDFIUM_LOCK:
                try:
                    marked = _marked_page(document, index)
                except _PDFIUM_FAILURES as exc:
                    raise ConversionError(f"cannot read page {index + 1}'s marks: {exc}") from exc
            mapped = marked if marked is not None and marked.text == native_text else None
            lines, folio = _page_pagination_evidence(mapped)
            page_ranges.append(() if mapped is None else _typographic_ranges(mapped))
            page_splits.append(None if mapped is None else _split_number(mapped, index, page_texts))
            # The page's per-character arrays go before the next page is read.
            del marked, mapped
            counts: dict[int, set[tuple[int, int]]] = {}
            forms: set[_CountForm] = set()
            led: list[tuple[int, _CountForm]] = []
            for k, ((line, owner), (after, after_owner)) in enumerate(
                pairwise([*lines, ("", None)])
            ):
                wraps = after_owner == owner and after.strip().isdigit()
                match = _PAGE_COUNT_LINE.fullmatch(line.strip())
                counter = {k}
                if match is None and wraps:
                    match = _PAGE_COUNT_LINE.fullmatch(f"{line.strip()} {after.strip()}")
                    counter.add(k + 1)
                if owner is not None and match and 1 <= int(match[1]) <= int(match[2]):
                    key = (index + 1 - int(match[1]), int(match[2]))
                    counts.setdefault(owner, set()).add(key)
                    if date := _ISSUE_DATE.match(line.strip()):
                        forms.add(_count_form(lines, owner, key, date[0], counter))
                elif owner is not None and wraps:
                    lead = _LED_PAGE_COUNT.fullmatch(f"{line.strip()} {after.strip()}")
                    if (
                        lead
                        and all(word.isalpha() for word in lead[1].split())
                        and 1 <= int(lead[3]) <= int(lead[4])
                    ):
                        key = (index + 1 - int(lead[3]), int(lead[4]))
                        led.append((owner, _count_form(lines, owner, key, lead[2], {k, k + 1})))
            page_lines.append(lines)
            page_counts.append(counts)
            pages_per_form.update(forms)
            page_led.append(led)
            labels = _labelled_page_numbers(lines, index, len(page_texts))
            page_labels.append(labels)
            pages_per_label.update({key for _, key, teaches in labels if teaches})
            folios.append(folio)
    pages_per_count = Counter(c for counts in page_counts for c in set().union(*counts.values()))
    running = {c for c, n in pages_per_count.items() if n >= RUNNING_COUNT_PAGES}
    running_forms = {f for f, n in pages_per_form.items() if n >= RUNNING_COUNT_PAGES}
    running_labels = {k for k, n in pages_per_label.items() if n >= RUNNING_COUNT_PAGES}
    evidence: list[NativePageEvidence] = []
    for lines, counts, led, labels, folio_line, ranges, split in zip(
        page_lines,
        page_counts,
        page_led,
        page_labels,
        _folio_lines(folios),
        page_ranges,
        page_splits,
        strict=True,
    ):
        proven = {scope for scope, keys in counts.items() if keys & running}
        proven |= {scope for scope, form in led if form in running_forms}
        numbered = {k for k, key, _ in labels if key in running_labels} | {folio_line}
        held = [owner in proven or k in numbered for k, (_, owner) in enumerate(lines)]
        inside = "\n".join(line if h else "" for (line, _), h in zip(lines, held, strict=True))
        outside = "\n".join("" if h else line for (line, _), h in zip(lines, held, strict=True))
        pagination = (
            fidelity_anchors(inside)[1] - fidelity_anchors(outside)[1] if any(held) else set()
        )
        evidence.append(NativePageEvidence(frozenset(pagination), ranges, split))
    return evidence


def _kept_ranges(
    missing: Sequence[str],
    native_text: str,
    emitted: str,
    ranges: Sequence[TypographicRange],
) -> set[str]:
    """The missing anchors `-B` that stand in `native_text` only as the right ends of proven
    typographic ranges `A -B` (`_typographic_ranges`), each kept in `emitted`.

    Every `-B` of the native text, read as `fidelity_anchors` reads it, must be the signed
    number at the hyphen of one proven range, so another `-B` anywhere on the page, such as a
    negative value or a minus sign, leaves `-B` missing. Every `A` and `B` the native text
    holds as whole numbers joined by one punctuation mark or symbol, across any whitespace
    and inside filenames too, must be a proven range, so a page that also prints the pair
    keeps none, even when the transcript is faithful or the mark is no dash. For each `A`,
    `emitted` must hold `A-B` with an ASCII hyphen, overlapping no filename and no part of a
    longer number, once for each proven range."""
    native = _outside_filenames(native_text, _filename_occurrences(native_text))
    signed = Counter(_long_integers(_normalize_numbers(native)))
    emitted_names = _filename_occurrences(emitted)

    def printed(left: str, right: str) -> set[int]:
        """The joining mark of every `left`, one punctuation mark or symbol and `right` in
        `native_text` as whole numbers, across any whitespace and inside filenames too."""
        pattern = rf"(?<!\d){left}\s*([^\w\s]|_)\s*{right}(?!\d)"
        return {m.start(1) for m in re.finditer(pattern, native_text)}

    def kept_pairs(left: str, right: str) -> int:
        """`left-right` in `emitted`, not led by a sign or by punctuation joined to a word,
        ending the number (`_NUMBER_END`), and overlapping no filename."""
        starts = r"(?<![\w+\-\u2212])(?<!\w[^\s\w])"
        return sum(
            all(m.end() <= o.start or o.end <= m.start() for o in emitted_names)
            for m in re.finditer(rf"{starts}{left}-{right}{_NUMBER_END}", emitted)
        )

    kept: set[str] = set()
    for token in missing:
        sites = [r for r in ranges if f"-{r.right}" == token]
        if not sites or signed[token] != len(sites):
            continue
        unsigned = list(native)
        for site in sites:
            unsigned[site.hyphen] = " "
        if token in _long_integers(_normalize_numbers("".join(unsigned))):
            continue
        right = token.removeprefix("-")
        if all(
            printed(left, right) == {site.hyphen for site in sites if site.left == left}
            and kept_pairs(left, right) >= count
            for left, count in Counter(site.left for site in sites).items()
        ):
            kept.add(token)
    return kept


def _keeps_phrase(parts: Sequence[Part], phrase: str) -> bool:
    """Whether one heading, paragraph or callout of `parts` holds `phrase` as its emitted text
    reads (`_emitted_text`, `_holds_phrase`)."""
    return any(
        _holds_phrase(_emitted_text([part]), phrase)
        for part in parts
        if part.kind in ("heading", "paragraph", "callout")
    )


@dataclass(frozen=True)
class FidelityAttempt:
    """One row of the fidelity gate: the effort a transcription runs at and the recall it needs.

    `few_anchor_threshold` applies to pages with one or two anchors.
    """

    effort: Effort
    threshold: float
    few_anchor_threshold: float


# The first attempt runs at low effort; the retry runs at high effort and names the values the
# first attempt lost. A missing filename fails either attempt.
FIDELITY_ATTEMPTS = (
    FidelityAttempt(effort="low", threshold=0.95, few_anchor_threshold=1.0),
    FidelityAttempt(effort="high", threshold=0.85, few_anchor_threshold=0.85),
)


def transcribe_with_fidelity(
    gateway: LanguageGateway,
    *,
    rel_path: str,
    page_number: int,
    native_text: str,
    body_text: str,
    webp_bytes: bytes,
    prev_context: str | None,
    native_evidence: Callable[[], NativePageEvidence] | None,
    retry_empty_reading: bool = False,
) -> PageExtraction:
    """Transcribe a page through `FIDELITY_ATTEMPTS`. With `retry_empty_reading`, a first
    attempt with neither blocks nor visuals fails, and the retry says so; an empty retry is
    returned as the page's reading. When the last attempt fails, it is
    checked once more against the source PDF's evidence for the page (`native_page_evidence`),
    read only then; a source that is not a PDF has none. The anchors that stand only in the
    PDF's running pagination leave the page's anchors, and a signed anchor that is the right
    end of a typographic range the transcript keeps (`_kept_ranges`), or the number of a split
    number whose phrase the transcript keeps (`_keeps_phrase`), counts as transcribed.
    Every request is the same either way."""
    filenames, numbers = fidelity_anchors(body_text)
    total = len(filenames) + len(numbers)
    missing: list[str] = []
    after_empty = False
    for attempt in FIDELITY_ATTEMPTS:
        extraction = gateway.run(
            PageTranscription(
                native_text=native_text,
                image_webp=webp_bytes,
                prev_context=prev_context,
                effort=attempt.effort,
                missing_values=tuple(missing),
                after_empty_reading=after_empty,
            )
        )
        missing = missing_anchors(page_number, extraction, filenames, numbers)
        threshold = attempt.threshold if total >= 3 else attempt.few_anchor_threshold
        if not _fidelity_ok(missing, filenames, total, threshold):
            continue
        empty = not (extraction.blocks or extraction.visuals)
        if retry_empty_reading and empty and not after_empty:
            after_empty = True
            continue
        return extraction
    # A lost filename fails the page whatever else is exempt, so the marks are not read.
    if native_evidence is not None and numbers and not _lost_filename(missing, filenames):
        evidence = native_evidence()
        pagination = evidence.pagination & numbers
        surviving = _surviving_parts(page_number, extraction)
        kept: set[str] = set()
        if evidence.ranges:
            kept = _kept_ranges(missing, native_text, _emitted_text(surviving), evidence.ranges)
        split = evidence.split
        if split is not None and split.anchor in missing and _keeps_phrase(surviving, split.phrase):
            kept.add(split.anchor)
        last = FIDELITY_ATTEMPTS[-1]
        body_total = total - len(pagination)
        threshold = last.threshold if body_total >= 3 else last.few_anchor_threshold
        body_missing = [token for token in missing if token not in pagination | kept]
        if _fidelity_ok(body_missing, filenames, body_total, threshold):
            return extraction
    raise TranscriptionFidelityError(
        f"{rel_path} page {page_number}: transcript is missing {', '.join(missing)}"
    )


# Section assembly.

PartKind = Literal["heading", "paragraph", "table", "callout", "visual", "annotation"]
# Parts that stand beside the text rather than in it: a transcribed continuation never joins
# one, and a split keeps each piece under its title line.
_ASIDE_KINDS = ("visual", "annotation")


@dataclass
class Part:
    """One block of a section. A table also has `row_spans`: the (first, last) page of each
    line of its Markdown, header and separator lines included, so a slice of the table
    carries the pages of its own rows; every other kind has None. A `native` part comes from
    the file's own structure (a chart's data, a comment), not from a transcription, so a
    transcribed continuation on the next page never joins it. A `continued` table is a slice
    after the first of one table cut between rows (`_table_slices`)."""

    kind: PartKind
    markdown: str
    page_start: int
    page_end: int
    row_spans: list[tuple[int, int]] | None = None
    native: bool = False
    continued: bool = False


@dataclass
class SectionDraft:
    heading_path: str
    level: int
    page_start: int
    page_end: int
    parts: list[Part] = field(default_factory=list)

    def add(self, part: Part) -> None:
        self.parts.append(part)
        self.page_end = max(self.page_end, part.page_end)

    @property
    def markdown(self) -> str:
        return "\n\n".join(part.markdown for part in self.parts)

    @property
    def continues_table(self) -> bool:
        """Whether the first table of the section continues the last table of an earlier
        piece of its section, cut between rows by `split_oversized_section`."""
        first = next((part for part in self.parts if part.kind == "table"), None)
        return first is not None and first.continued


def _table_rows(markdown: str) -> list[list[str]]:
    """Cells of every row of a normalized table (one row per line)."""
    return [split_table_cells(line) for line in markdown.strip().splitlines()]


def _render_rows(rows: list[list[str]]) -> str:
    return "\n".join(render_table_row(row) for row in rows)


def split_table_block(markdown: str) -> list[tuple[PartKind, str]]:
    """Normalize a table block; caption or footnote lines around the table stay as prose.

    The table is the first run of lines containing `|`. It counts as a table when its
    lines carry outer pipes or its second line is a separator row (GFM without pipes).
    """
    lines = [line.rstrip() for line in markdown.strip().splitlines()]
    has_pipe = [has_table_pipe(line) for line in lines]
    start = has_pipe.index(True) if True in has_pipe else len(lines)
    end = start
    while end < len(lines) and has_pipe[end]:
        end += 1
    run = lines[start:end]
    is_table = bool(run) and (
        all(line.lstrip().startswith("|") for line in run)
        or (len(run) >= 2 and is_separator_row(split_table_cells(run[1])))
    )
    if not is_table:
        return [("paragraph", markdown.strip())] if markdown.strip() else []
    parts: list[tuple[PartKind, str]] = []
    if before := "\n".join(lines[:start]).strip():
        parts.append(("paragraph", before))
    parts.append(("table", _render_rows([split_table_cells(line) for line in run])))
    if after := "\n".join(lines[end:]).strip():
        parts.append(("paragraph", after))
    return parts


def _header_count(rows: list[list[str]]) -> int:
    """How many leading rows of a table are its header: the header and separator rows, or
    none when the second row is not a separator."""
    return 2 if len(rows) >= 2 and is_separator_row(rows[1]) else 0


def _table_part(markdown: str, page: int) -> Part:
    rows = _table_rows(markdown)
    return Part("table", markdown, page, page, [(page, page)] * len(rows))


def _extend_table(
    table: Part, continuation: str, merges_into_previous_row: bool, page: int
) -> None:
    """Append a continued table's rows to `table`, dropping a repeated header. A row cut by
    the page break and merged back spans both pages; every appended row spans `page`."""
    assert table.row_spans is not None, "only a table part is extended"
    rows, cont_rows = _table_rows(table.markdown), _table_rows(continuation)
    cont_rows = cont_rows[_header_count(cont_rows) :]
    spans = table.row_spans
    last = rows[-1] if rows else None
    if (
        merges_into_previous_row
        and cont_rows
        and last is not None
        and not is_separator_row(last)
        and len(last) == len(cont_rows[0])
    ):
        rows[-1] = [" ".join(t for t in pair if t) for pair in zip(last, cont_rows[0], strict=True)]
        spans[-1] = (spans[-1][0], page)
        cont_rows = cont_rows[1:]
    rows += cont_rows
    spans += [(page, page)] * len(cont_rows)
    table.markdown = _render_rows(rows)
    table.page_end = page


def _heading_text(markdown: str) -> str:
    return markdown.strip().lstrip("#").strip()


def _heading_level(block: PageBlock) -> int:
    return block.heading_level or 2


def _block_parts(block: PageBlock, page: int) -> list[Part]:
    if block.kind == "heading":
        text = f"{'#' * _heading_level(block)} {_heading_text(block.markdown)}"
        return [Part("heading", text, page, page)]
    if block.kind == "table":
        return [
            _table_part(text, page) if kind == "table" else Part(kind, text, page, page)
            for kind, text in split_table_block(block.markdown)
        ]
    text = block.markdown.strip()
    if block.kind == "callout" and text.startswith(ANNOTATION_PREFIX):
        return [Part("annotation", text, page, page)]
    return [Part(block.kind, text, page, page)] if text else []


def _visual_part(page: int, label: str, transcript: str) -> Part:
    quoted = transcript.strip().replace("\n", "\n> ")
    text = f"> **[Visual \u2014 Page {page}: {label}]**\n> {quoted}"
    return Part("visual", text, page, page)


def page_parts(page: int, extraction: PageExtraction) -> list[Part]:
    """Every part a page contributes, in the exact form sections will contain."""
    parts = [part for block in extraction.blocks for part in _block_parts(block, page)]
    return parts + [_visual_part(page, v.label, v.transcript) for v in extraction.visuals]


def _surviving_parts(page: int, extraction: PageExtraction) -> list[Part]:
    """`page_parts` without the header rows (`_header_count`) of a table that opens the page as
    a continuation, which `assemble_sections` drops when the section it continues ends in a
    table. Whether it does depends on the pages before, so they are left out even when no
    table precedes: a range kept only there earns no credit."""
    parts = page_parts(page, extraction)
    first = extraction.blocks[0] if extraction.blocks else None
    if first is None or not first.continues_from_previous_page:
        return parts
    lead = _block_parts(first, page)
    if lead and lead[0].kind == "table":
        rows = _table_rows(parts[0].markdown)
        parts[0] = replace(parts[0], markdown=_render_rows(rows[_header_count(rows) :]))
    return parts


def assemble_sections(
    pages: Sequence[tuple[int, PageExtraction]],
    supplements: Mapping[int, Sequence[Part]] | None = None,
) -> list[SectionDraft]:
    """Stitch transcribed pages into heading-delimited sections of at most MAX_SECTION_CHARS
    (`split_oversized_section`). The `supplements` of a page (native parts: chart tables and
    annotations) follow its blocks and visuals in the section open at its end."""
    sections: list[SectionDraft] = []
    stack: dict[int, str] = {}

    def active(page: int) -> SectionDraft:
        if not sections:
            sections.append(SectionDraft("Overview", 1, page, page))
        return sections[-1]

    for page_number, extraction in pages:
        for index, block in enumerate(extraction.blocks):
            if block.kind == "heading":
                level, text = _heading_level(block), _heading_text(block.markdown)
                stack = {lvl: name for lvl, name in stack.items() if lvl < level}
                stack[level] = text
                path = " > ".join(stack[lvl] for lvl in sorted(stack))
                section = SectionDraft(path, level, page_number, page_number)
                section.parts += _block_parts(block, page_number)
                sections.append(section)
                continue
            parts = _block_parts(block, page_number)
            if not parts:
                continue
            section = active(page_number)
            previous = next(
                (p for p in reversed(section.parts) if p.kind not in _ASIDE_KINDS and not p.native),
                None,
            )
            first = parts[0]
            if (
                index == 0
                and block.continues_from_previous_page
                and previous is not None
                and first.kind == previous.kind
                and first.kind in ("table", "paragraph")
            ):
                if first.kind == "table":
                    _extend_table(
                        previous, first.markdown, block.merges_into_previous_row, page_number
                    )
                else:
                    previous.markdown = f"{previous.markdown} {first.markdown}"
                    previous.page_end = page_number
                section.page_end = max(section.page_end, page_number)
                parts = parts[1:]
            for part in parts:
                section.add(part)
        for visual in extraction.visuals:
            active(page_number).add(_visual_part(page_number, visual.label, visual.transcript))
        for part in (supplements or {}).get(page_number, ()):
            active(page_number).add(part)
    return [piece for section in sections for piece in split_oversized_section(section)]


def _markdown_blocks(text: str) -> list[tuple[str, list[str]]]:
    """Group lines into (kind, lines); a fenced code block stays one literal paragraph."""
    groups: list[tuple[str, list[str]]] = []
    fence: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if fence is not None:
            groups[-1][1].append(line)
            if _closes_fence(stripped, fence):
                fence = None
            continue
        if opening := _fence_opener(stripped):
            fence = opening[0]
            groups.append(("code", [line]))
            continue
        if not stripped:
            kind = "blank"
        elif _MARKDOWN_HEADING.fullmatch(stripped):
            kind = "heading"
        else:
            kind = {"|": "table", ">": "callout"}.get(stripped[0], "paragraph")
        if groups and groups[-1][0] == kind and kind not in ("heading", "code"):
            groups[-1][1].append(line)
        else:
            groups.append((kind, [line]))
    return groups


def parse_markdown_blocks(text: str) -> PageExtraction:
    """Deterministically split Markdown into heading, paragraph, table and callout blocks."""
    blocks: list[PageBlock] = []
    for kind, lines in _markdown_blocks(text):
        if kind == "heading":
            match = _MARKDOWN_HEADING.fullmatch(lines[0].strip())
            assert match is not None
            blocks.append(_block("heading", match[2], min(len(match[1]), 4)))
        elif kind == "code":
            blocks.append(_block("paragraph", "\n".join(lines)))
        elif kind != "blank":
            blocks.append(_block(kind, "\n".join(line.rstrip() for line in lines)))
    return PageExtraction(blocks=blocks, visuals=[])


def _block(kind: str, markdown: str, heading_level: int = 0) -> PageBlock:
    return PageBlock.model_validate(
        {
            "kind": kind,
            "heading_level": heading_level,
            "continues_from_previous_page": False,
            "merges_into_previous_row": False,
            "markdown": markdown,
        }
    )


# Chunking.


def wrap_text(text: str, limit: int, *, first_limit: int | None = None) -> list[str]:
    """Split text into pieces of at most `limit` characters at line breaks, else spaces; the
    first piece holds at most `first_limit` when it is given. Both limits must be at least 1,
    so every piece holds at least one character."""
    if limit < 1 or (first_limit is not None and first_limit < 1):
        raise ValueError(f"wrap limits must be positive: limit={limit}, first_limit={first_limit}")
    pieces: list[str] = []
    rest = text
    while len(rest) > (cap := limit if pieces or first_limit is None else first_limit):
        cut = rest.rfind("\n", 1, cap + 1)
        if cut <= 0:
            cut = rest.rfind(" ", 1, cap + 1)
        if cut <= 0:
            pieces.append(rest[:cap])
            rest = rest[cap:]
        else:
            # The line break or space at the cut is the only character dropped.
            pieces.append(rest[:cut])
            rest = rest[cut + 1 :]
    return [*pieces, rest] if rest else pieces


def _split_prose(text: str) -> list[str]:
    """Split at sentence ends; multi-line text (lists, callouts, code) splits at lines."""
    if len(text) <= PROSE_CHUNK_CHARS:
        return [text]
    if "\n" in text:
        return wrap_text(text, PROSE_CHUNK_CHARS)
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text):
        for piece in wrap_text(sentence, PROSE_CHUNK_CHARS):
            if current and len(current) + 1 + len(piece) > PROSE_CHUNK_CHARS:
                pieces.append(current)
                current = piece
            else:
                current = f"{current} {piece}".strip()
    return [*pieces, current] if current else pieces


def _wrap_cell(text: str, width: int) -> list[str]:
    """A cell's text in pieces of at most `width` characters, cut at spaces where it can be.
    A piece never ends in a backslash: the whole run of backslashes moves to the next piece,
    so an escaped pipe (`\\|`) is never cut from its backslash into a column break."""
    pieces: list[str] = []
    start = 0
    while len(text) - start > width:
        # wrap_text reads no further than one character past the cap, so each step reads only
        # that window and wrapping a long cell stays linear.
        window = text[start : start + width + 1]
        piece = wrap_text(window, width)[0]
        # wrap_text drops the space it cut at; a hard cut drops nothing.
        skip = 1 if window[len(piece)] == " " else 0
        trailing = len(piece) - len(piece.rstrip("\\"))
        if trailing == len(piece):
            # Only backslashes fit: cut after an even number of them, so each stays paired.
            piece, skip = piece[: max(1, len(piece) - len(piece) % 2)], 0
        elif trailing:
            piece, skip = piece[:-trailing], 0
        pieces.append(piece)
        start += len(piece) + skip
    return [*pieces, text[start:]]


def _wrap_row(line: str, room: int) -> list[str]:
    """A table row of at most `room` characters as itself; a longer one as consecutive rows
    with the same columns, each cell's text wrapped down them, so every piece stays a table
    row of that table. A row with too many columns for each cell to get two characters is cut
    as text: a one-character cell would cut an escaped pipe (`\\|`) from its backslash."""
    if len(line) <= room:
        return [line]
    cells = split_table_cells(line)
    overhead = len(_render_rows([[""] * len(cells)]))
    width = (room - overhead) // len(cells)
    if width < 2:
        return wrap_text(line, room)
    wrapped = [_wrap_cell(cell, width) for cell in cells]
    return [
        _render_rows([[w[i] if i < len(w) else "" for w in wrapped]])
        for i in range(max(map(len, wrapped)))
    ]


def _table_slices(table: Part, first: int, rest: int) -> list[Part]:
    """`table` cut between rows into tables of at most `first` characters, then `rest`, each
    repeating the header and separator rows and spanning the pages of its own rows.

    A row too long for a slice is wrapped cell by cell into rows of the same columns
    (`_wrap_row`). A header that would leave a row less than a quarter of `rest` is not
    repeated: its lines are cut like rows. When the header and the first row do not fit in
    `first`, the first slice is sized to `rest` instead, so the caller starts it in a new
    piece; every slice stays within `rest`.
    """
    lines = table.markdown.splitlines()
    spans = table.row_spans or [(table.page_start, table.page_end)] * len(lines)
    header_count = _header_count(_table_rows(table.markdown))
    if len("\n".join(lines[:header_count])) + 1 + rest // 4 > rest:
        header_count = 0
    header = lines[:header_count]
    base = len("\n".join(header))
    room = rest - base - 1 if header else rest
    rows = [
        (row, span)
        for line, span in zip(lines[header_count:], spans[header_count:], strict=True)
        for row in _wrap_row(line, room)
    ]
    if not rows:
        return [table]
    if base + (1 if header else 0) + len(rows[0][0]) > first:
        first = rest
    slices: list[Part] = []
    current: list[tuple[str, tuple[int, int]]] = []

    def flush() -> None:
        row_spans = [span for _, span in current]
        start, end = min(span[0] for span in row_spans), max(span[1] for span in row_spans)
        # The header lines take the pages of the slice's rows, as the slice itself does, so a
        # later cut of a slice whose rows are all on page 2 never reaches back to page 1.
        slices.append(
            Part(
                "table",
                "\n".join([*header, *(line for line, _ in current)]),
                start,
                end,
                [(start, end)] * len(header) + row_spans,
                continued=bool(slices),
            )
        )
        current.clear()

    size = base
    for row, span in rows:
        if current and size + 1 + len(row) > (rest if slices else first):
            flush()
            size = base
        size += len(row) + (1 if header or current else 0)
        current.append((row, span))
    flush()
    return slices


def _fence_opener(stripped: str) -> tuple[str, str] | None:
    """The delimiter of a stripped code fence opener line and the line that reopens its block
    after a cut (the delimiter and a short info word), or None for any other line."""
    match = _FENCE_OPENER.fullmatch(stripped)
    if match is None:
        return None
    delimiter = match[1] or match[2]
    words = stripped[len(delimiter) :].split()
    info = words[0] if words and len(words[0]) <= FENCE_INFO_CHARS else ""
    return delimiter, delimiter + info


def _closes_fence(stripped: str, delimiter: str) -> bool:
    return stripped.startswith(delimiter) and not stripped.strip(delimiter[0])


def _fence_slices(text: str, first: int, rest: int) -> list[str]:
    """Text cut at line breaks (else spaces) into pieces of at most `first` characters, then
    `rest`. A fenced code block cut in two is closed at the end of one piece and reopened at
    the start of the next with its delimiter and short info word (`_fence_opener`), so every
    piece has balanced fences and the text after the block is never read as code.

    A delimiter so long that `first` cannot hold it twice beside text gives a first piece
    sized to `rest` instead, so the caller starts it in a new piece. One so long that `rest`
    cannot either leaves the text cut as plain text, its fences unrepaired."""
    openers = [o for line in text.splitlines() if (o := _fence_opener(line.strip()))]
    # A cut block gains its reopening line and a closing delimiter, each on its own line.
    reserve = max((len(reopen) + len(delimiter) + 2 for delimiter, reopen in openers), default=0)
    if reserve >= rest:
        return wrap_text(text, rest, first_limit=first)
    pieces = wrap_text(
        text, rest - reserve, first_limit=first - reserve if first > reserve else None
    )
    if not openers:
        return pieces
    repaired: list[str] = []
    reopen: str | None = None
    for piece in pieces:
        if reopen is not None:
            piece = f"{reopen}\n{piece}"
        fence: str | None = None
        for line in piece.splitlines():
            stripped = line.strip()
            if fence is not None:
                if _closes_fence(stripped, fence):
                    fence = None
            elif opening := _fence_opener(stripped):
                fence, reopen = opening
        if fence is not None:
            piece = f"{piece}\n{fence}"
        else:
            reopen = None
        repaired.append(piece)
    return repaired


def _aside_slices(part: Part, first: int, rest: int) -> list[str]:
    """A visual transcript or annotation cut at line breaks into pieces of at most `first`
    characters, then `rest`, each opening with the aside's `> **[Visual ...]**` or
    `> **[Annotation ...]**` line and quoting every line, so each piece is read as that
    aside. A title longer than a quarter of a piece becomes the first quoted line, and each
    piece opens with `> **[Visual - Page N]**` or `> **[Annotation]**` instead."""
    title, *lines = part.markdown.splitlines()
    limit = min(first, rest)
    if len(title) > limit // 4:
        short = (
            f"> **[Visual \u2014 Page {part.page_start}]**"
            if part.kind == "visual"
            else f"{ANNOTATION_PREFIX}]**"
        )
        title, lines = short, [title, *lines]
    room = limit - len(title) - 1
    quoted = [
        f"> {piece}"
        for line in lines
        for piece in (wrap_text(line.removeprefix(">").strip(), room - 2) or [""])
    ]
    pieces: list[list[str]] = [[]]
    size = len(title)
    for line in quoted:
        if pieces[-1] and size + 1 + len(line) > (rest if len(pieces) > 1 else first):
            pieces.append([])
            size = len(title)
        pieces[-1].append(line)
        size += 1 + len(line)
    return ["\n".join([title, *piece]) for piece in pieces]


def _slices(part: Part, first: int, rest: int) -> list[Part]:
    """`part` as consecutive parts of at most `first` characters, then `rest`: a table cut
    between rows under its repeated header (`_table_slices`, whose first slice can take
    `rest`), a visual transcript under its repeated title, and other text at line breaks or
    spaces with every fenced code block kept balanced (`_fence_slices`, whose first slice
    can also take `rest`). `first` is at least
    MIN_FIRST_SLICE_CHARS."""
    if len(part.markdown) <= first:
        return [part]
    if part.kind == "table":
        return _table_slices(part, first, rest)
    texts = (
        _aside_slices(part, first, rest)
        if part.kind in _ASIDE_KINDS
        else _fence_slices(part.markdown, first, rest)
    )
    return [Part(part.kind, text, part.page_start, part.page_end) for text in texts]


def _bounded_parts(parts: Sequence[Part], first: int) -> list[Part]:
    """`parts` with each one larger than MAX_SECTION_CHARS sliced (`_slices`), the first slice
    of the first part holding at most `first` where it can. An aside (a visual transcript or
    an annotation) that follows a sliced table, as the asides of a table's pages do once the
    table runs across them, is sliced the same way and moves up to follow the slice that
    holds its page."""
    bounded: list[Part] = []
    pending: list[Part] = []
    room = first
    for part in parts:
        if part.kind in _ASIDE_KINDS and pending:
            # The slice before the first that ends on or after the visual's page.
            target = next(
                (
                    i
                    for i, s in enumerate(pending)
                    if s.kind == "table" and s.page_end >= part.page_start
                ),
                len(pending) - 1,
            )
            at = _after_asides(pending, target)
            pending[at:at] = _slices(part, MAX_SECTION_CHARS, MAX_SECTION_CHARS)
            continue
        bounded += pending
        pending = []
        sliced = _slices(part, room, MAX_SECTION_CHARS)
        room = MAX_SECTION_CHARS
        if part.kind == "table" and len(sliced) > 1:
            pending = sliced
        else:
            bounded += sliced
    return bounded + pending


def _after_asides(parts: list[Part], index: int) -> int:
    """The position after `parts[index]` and the asides that directly follow it."""
    index += 1
    while index < len(parts) and parts[index].kind in _ASIDE_KINDS:
        index += 1
    return index


def split_oversized_section(draft: SectionDraft) -> list[SectionDraft]:
    """`draft` as consecutive sections of at most MAX_SECTION_CHARS of Markdown, cut between
    parts after an oversized part is sliced (`_bounded_parts`). Every piece keeps the heading
    path and level, and only the first holds the heading line. The first slice of the part
    after the heading is sized to fit beside it, so the first piece holds the start of the
    body, unless less than MIN_FIRST_SLICE_CHARS is left beside the heading: then the body
    starts in the next piece. A heading longer than a section is cut as text over pieces."""
    if len(draft.markdown) <= MAX_SECTION_CHARS:
        return [draft]
    lead = draft.parts[0] if draft.parts and draft.parts[0].kind == "heading" else None
    body = draft.parts[1:] if lead else draft.parts
    pieces: list[SectionDraft] = []
    size = 0
    for heading in _slices(lead, MAX_SECTION_CHARS, MAX_SECTION_CHARS) if lead else []:
        pieces.append(
            SectionDraft(draft.heading_path, draft.level, heading.page_start, heading.page_end)
        )
        pieces[-1].add(heading)
        size = len(heading.markdown)
    room = MAX_SECTION_CHARS - size - 2 if pieces else MAX_SECTION_CHARS
    for part in _bounded_parts(body, room if room >= MIN_FIRST_SLICE_CHARS else MAX_SECTION_CHARS):
        if pieces and size + 2 + len(part.markdown) <= MAX_SECTION_CHARS:
            pieces[-1].add(part)
            pieces[-1].page_start = min(pieces[-1].page_start, part.page_start)
            size += 2 + len(part.markdown)
            continue
        piece = SectionDraft(draft.heading_path, draft.level, part.page_start, part.page_end)
        piece.add(part)
        pieces.append(piece)
        size = len(part.markdown)
    return pieces


def section_pieces(draft: SectionDraft, prose_kind: ChunkKind) -> tuple[ChunkPiece, ...]:
    """The chunks of one section, without IDs or breadcrumbs: packed prose, table pieces and
    one piece per visual, each with its own page span (a table piece, that of its rows)."""
    pieces: list[tuple[ChunkKind, str, int, int]] = []
    prose: list[tuple[str, int, int]] = []

    def flush() -> None:
        if prose:
            text = "\n\n".join(t for t, _, _ in prose)
            first, last = min(p[1] for p in prose), max(p[2] for p in prose)
            pieces.append((prose_kind, text, first, last))
            prose.clear()

    for part in draft.parts:
        span = (part.page_start, part.page_end)
        if part.kind == "table":
            flush()
            tables = (
                [part]
                if len(part.markdown) <= WHOLE_TABLE_CHARS
                else _table_slices(part, TABLE_PIECE_CHARS, TABLE_PIECE_CHARS)
            )
            pieces += [("table", t.markdown, t.page_start, t.page_end) for t in tables]
        elif part.kind == "visual" or part.kind == "annotation":
            flush()
            pieces.append((part.kind, part.markdown, *span))
        elif part.kind != "heading":
            for text in _split_prose(part.markdown):
                packed = "\n\n".join([*(t for t, _, _ in prose), text])
                if prose and len(packed) > PROSE_CHUNK_CHARS:
                    flush()
                prose.append((text, *span))
    flush()
    return tuple(
        ChunkPiece(kind=kind, content=piece, page_start=first, page_end=last)
        for kind, content, first, last in pieces
        for piece in wrap_text(content, MAX_CHUNK_CHARS)
    )


# Reading.


def _page_of_document(
    by_page: Callable[[], list[NativePageEvidence]], index: int
) -> Callable[[], NativePageEvidence]:
    return lambda: by_page()[index]


def _transcribe_pages(
    gateway: LanguageGateway,
    source: SourceFile,
    rendered: Sequence[tuple[str, bytes]],
    pdf: bytes | None,
) -> list[tuple[int, PageExtraction]]:
    """Transcribe each rendered page; `pdf` is the source's own bytes when it is a PDF, read
    for its native page evidence (once, for every page) only when a page fails fidelity."""
    texts = [text for text, _ in rendered]
    furniture = find_furniture(texts)
    evidence = None
    if pdf is not None:
        by_page = partial(native_page_evidence, page_texts=texts)
        evidence = cache(partial(_named, source, by_page, pdf))
    # A one-page original PDF with no text layer that reads as empty would leave the document
    # nothing to read; a blank page of a longer document is a valid reading.
    lone_textless = pdf is not None and len(rendered) == 1 and not rendered[0][0].strip()
    results: list[tuple[int, PageExtraction]] = []
    prev_context: str | None = None
    for index, (native_text, webp) in enumerate(rendered):
        number = index + 1
        extraction = transcribe_with_fidelity(
            gateway,
            rel_path=source.rel_path,
            page_number=number,
            native_text=native_text,
            body_text=strip_furniture(native_text, furniture, index),
            webp_bytes=webp,
            prev_context=prev_context,
            native_evidence=None if evidence is None else _page_of_document(evidence, index),
            retry_empty_reading=lone_textless,
        )
        results.append((number, extraction))
        # Continuation flags use the preceding page's block tail. Changes propagate to the
        # following page only if this tail changes, and stop when a later tail is unchanged.
        prev_context = "\n\n".join(b.markdown for b in extraction.blocks)[-PREV_CONTEXT_CHARS:]
    return results


def _visual_summary(extraction: PageExtraction) -> str:
    lines = [
        f"Heading: {_heading_text(b.markdown)}" for b in extraction.blocks if b.kind == "heading"
    ]
    lines += [f"Visual: {v.label}: {v.transcript}" for v in extraction.visuals]
    return "\n".join(lines)


def observation_batches(sections: Sequence[ReadSection]) -> list[tuple[BatchSection, ...]]:
    """Sections packed in order into batches of at most `OBSERVE_BATCH_CHARS` characters.

    A table of more than OBSERVED_TABLE_HEAD_ROWS + OBSERVED_TABLE_TAIL_ROWS body rows is
    shown abridged to its header, first and last rows (`abridge_tables`), across every
    consecutive section of one heading path it was split over (`ReadSection.continues_table`);
    a section of nothing but rows
    left out is not shown. A section still larger than the budget is split by `wrap_text` into
    pieces within it; every piece keeps the section's document-local ordinal and whole text, so
    a quote found in a piece is located in its section. Each piece is labelled with its
    heading path cut by `heading_context`.
    """
    batches: list[list[BatchSection]] = []
    size = 0
    for _, run in groupby(sections, key=lambda section: section.heading_path):
        group = list(run)
        shown_texts = abridge_tables(
            [section.markdown for section in group],
            [section.continues_table for section in group],
            OBSERVED_TABLE_HEAD_ROWS,
            OBSERVED_TABLE_TAIL_ROWS,
        )
        for section, shown in zip(group, shown_texts, strict=True):
            if section.markdown.strip() and not shown:
                continue
            label = heading_context(section.heading_path)
            # An empty section is one empty piece, shown as before.
            for piece in wrap_text(shown, OBSERVE_BATCH_CHARS) or [shown]:
                item = BatchSection(
                    section.ordinal,
                    label,
                    section.page_start,
                    section.page_end,
                    piece,
                    section.markdown,
                )
                if batches and size + len(piece) <= OBSERVE_BATCH_CHARS:
                    batches[-1].append(item)
                    size += len(piece)
                else:
                    batches.append([item])
                    size = len(piece)
    return [tuple(batch) for batch in batches]


def locate_quote(
    quote: str, sections: Sequence[BatchSection], *, outside_asides: bool = False
) -> int | None:
    """Ordinal of the first section whose stored text (`BatchSection.source`) contains
    `quote`, compared by `fold_for_quote`; with `outside_asides`, only text outside its visual
    transcripts and annotations counts. The whole section is searched, so an aside cut over
    two pieces stays an aside and the line an abridged table shows for its left-out rows is
    never quoted text."""
    needle = fold_for_quote(quote)
    if not needle:
        return None
    for section in sections:
        text = without_asides(section.source) if outside_asides else section.source
        if needle in fold_for_quote(text):
            return section.ordinal
    return None


# Opening quotation marks and the closing mark each pairs with.
_QUOTATION_MARKS = {
    '"': '"',
    "\u201c": "\u201d",
    "\u201e": "\u201c",
    "\u2018": "\u2019",
    "\u00ab": "\u00bb",
}


def locate_comma_closed_quotation(
    quote: str, sections: Sequence[BatchSection]
) -> tuple[str, int] | None:
    """`quote` as the source writes it when the source closes it with a comma inside its
    quotation marks, and the ordinal of the first section whose stored text contains that
    exact text: a quote copied from a list of quoted items such as `"A," "B,"` drops the
    comma. `quote` must be one quotation enclosed in one matched pair of marks, holding a word
    and neither mark, and the source must hold it with nothing changed but that comma."""
    closing = _QUOTATION_MARKS.get(quote[:1])
    if closing is None or quote[-1] != closing:
        return None
    body = quote[1:-1]
    if quote[0] in body or closing in body or not re.search(r"\w", body):
        return None
    candidate = f"{quote[:-1]},{closing}"
    for section in sections:
        if candidate in section.source:
            return candidate, section.ordinal
    return None


@dataclass(frozen=True)
class LocatedBatch:
    """One batch's observations with every quote located; `discarded` counts dropped ones."""

    draft: ObservationDraft
    attributes: tuple[LocatedAttribute, ...]
    terms: tuple[TermObservation, ...]
    discarded: int


def locate_batch(
    draft: ObservationDraft, sections: Sequence[BatchSection], *, rerun_of_unlocated: bool
) -> Checked[LocatedBatch]:
    """Locate every quote of a batch in that batch's sections: a term's anywhere in a section,
    an attribute's only outside its asides, since a comment, tracked change, speaker note or
    figure description does not state what the document says about itself. A term's quote
    found nowhere is located by `locate_comma_closed_quotation` when the source holds it
    closed with a comma, and the term keeps the source's text as its quote.

    Unlocated quotes and attributes with a blank name or value are rejections; a kept
    attribute's name and value are stripped. Keeping the located observations and discarding
    the rest is an accepted reduction, except when the batch quoted something and nothing could
    be located: that is a broken reading. With `rerun_of_unlocated` (the earlier answer quoted
    and located nothing), a rerun without any observation is that same broken reading.
    """
    if rerun_of_unlocated and not (draft.terms or draft.attributes):
        return Checked.reject(
            [
                "the earlier answer quoted the sections but none of its quotes could be located,"
                " and this answer has no observations"
            ]
        )
    attributes: list[LocatedAttribute] = []
    terms: list[TermObservation] = []
    unlocated: list[str] = []
    blank: list[str] = []
    for attribute in draft.attributes:
        name, value = attribute.name.strip(), attribute.value.strip()
        if not (name and value):
            blank.append(attribute.quote)
            continue
        ordinal = locate_quote(attribute.quote, sections, outside_asides=True)
        if ordinal is None:
            unlocated.append(attribute.quote)
            continue
        attributes.append(LocatedAttribute(name=name, value=value, section_ordinal=ordinal))
    for term in draft.terms:
        quote, ordinal = term.quote, locate_quote(term.quote, sections)
        if ordinal is None:
            recovered = locate_comma_closed_quotation(term.quote, sections)
            if recovered is None:
                unlocated.append(term.quote)
                continue
            quote, ordinal = recovered
        terms.append(
            TermObservation(
                term=term.term,
                kind=term.kind,
                aliases=tuple(term.aliases),
                quote=quote,
                defines=term.defines,
                section_ordinal=ordinal,
            )
        )
    located = LocatedBatch(draft, tuple(attributes), tuple(terms), len(unlocated) + len(blank))
    if not (unlocated or blank):
        return Checked.accept(located)
    rejections = tuple(
        [f"attribute with a blank name or value: {q!r}" for q in blank]
        + [f"quote not found verbatim in the sections: {q!r}" for q in unlocated]
    )
    if terms or attributes:
        return Checked.reduce(rejections, located)
    return Checked.reject(rejections)


def observe_document(
    gateway: LanguageGateway,
    rel_path: str,
    sections: Sequence[ReadSection],
    *,
    reader: LanguageGateway | None = None,
) -> tuple[ObservationCard, int]:
    """The observation card of a citable document, and the count of discarded observations."""
    observer = reader if reader is not None else gateway
    batches = observation_batches(sections)
    if not batches:
        raise ConversionError(f"{rel_path}: the document has no text to read")

    def observe(batch: tuple[BatchSection, ...]) -> LocatedBatch:
        nothing_located = False

        def check(draft: ObservationDraft) -> Checked[LocatedBatch]:
            nonlocal nothing_located
            checked = locate_batch(draft, batch, rerun_of_unlocated=nothing_located)
            nothing_located = checked.result is None
            return checked

        return generate_checked(
            f"{rel_path}: observations",
            lambda feedback: observer.run(ObserveSections(batch, feedback)),
            check,
        )

    located = [observe(batch) for batch in batches]
    attributes: dict[tuple[str, str], LocatedAttribute] = {}
    for batch in located:
        for attribute in batch.attributes:
            key = (fold_text(attribute.name).strip(), fold_text(attribute.value).strip())
            attributes.setdefault(key, attribute)
    headers = tuple(
        CardHeader(
            title=b.draft.title,
            doc_date=printed_date_or_none(b.draft.doc_date),
            deliverable_type=b.draft.deliverable_type,
            summary=b.draft.summary,
        )
        for b in located
    )
    header = headers[0] if len(headers) == 1 else gateway.run(ConsolidateCard(headers))
    card = ObservationCard(
        title=header.title,
        doc_date=consolidated_date(headers, header.doc_date),
        deliverable_type=header.deliverable_type,
        summary=header.summary,
        attributes=tuple(attributes.values()),
        terms=tuple(t for b in located for t in b.terms),
    )
    return card, sum(b.discarded for b in located)


def consolidated_date(parts: Sequence[CardHeader], answer: str | None) -> str | None:
    """The printed date of a document read in `parts`, given the consolidation's `answer`.

    The date is always one the parts reported as printed, as that part wrote it: the reported
    date the answer names, else the first reported. The answer names a reported date when it
    is the same text, else the same text once folded, else a different form of the same
    unambiguous date (`19th May 2025` for `19ᵗʰ May 2025`); each test runs over every reported
    date before the next, so an exact copy wins over an earlier part's other form of it. A
    placeholder such as `none` is not a reported date, and with none reported the document
    prints no date, whatever the answer.
    Consolidation can therefore neither invent a date, such as an ISO form of an ambiguous
    printed date, nor drop a printed one, which would let the metadata date stand in for it.
    """
    reported = [d for part in parts if (d := printed_date_or_none(part.doc_date)) is not None]
    if not reported:
        return None
    chosen = printed_date_or_none(answer)
    if chosen is None:
        return reported[0]
    if chosen in reported:
        return chosen
    folded = fold_text(chosen)
    if (same := next((r for r in reported if fold_text(r) == folded), None)) is not None:
        return same
    chosen_iso = parse_printed_date(chosen)
    if chosen_iso is None:
        return reported[0]
    return next((r for r in reported if parse_printed_date(r) == chosen_iso), reported[0])


def curator_note_card(text: str) -> ObservationCard:
    """A curator note's card, written without a model call."""
    """The title is the first line with text once heading marks are removed; the summary is
    the first line that is not a heading."""
    lines = [line.strip() for line in text.splitlines()]
    titles = [t for line in lines if (t := line.lstrip("#").strip())]
    prose = [line for line in lines if line and not line.startswith("#")]
    return ObservationCard(
        title=titles[0] if titles else "Curator note",
        doc_date=None,
        deliverable_type="curator note",
        summary=" ".join(prose[0].split())[:300] if prose else "",
        attributes=(),
        terms=(),
    )


# Document dates.

# A whole PDF date string, `D:YYYYMM[DD[HH[mm[SS]]]]` (the `D:` prefix is optional in
# practice); a `Z`, `+HH'mm'` or `-HH:mm` offset may follow only an hour. The calendar date is
# read once every clock field is in range (`_metadata_iso`).
_PDF_DATE = re.compile(
    r"(?:D:)?(?P<year>\d{4})(?P<month>\d{2})(?:(?P<day>\d{2})"
    r"(?:(?P<hour>\d{2})(?:(?P<minute>\d{2})(?P<second>\d{2})?)?"
    r"(?:Z(?:00'?(?:00'?)?)?|[+-](?P<tz_hour>\d{2})(?:[':]?(?P<tz_minute>\d{2}))?'?)?)?)?",
    re.ASCII,
)
# A whole W3CDTF value as `docProps/core.xml` writes it: `YYYY-MM`, or `YYYY-MM-DD` with an
# optional time and offset; the calendar date is read once every clock field is in range.
_W3C_DATE = re.compile(
    r"(?P<year>\d{4})-(?P<month>\d{2})(?:-(?P<day>\d{2})"
    r"(?:T(?P<hour>\d{2}):(?P<minute>\d{2})(?::(?P<second>\d{2})(?:\.\d+)?)?"
    r"(?:Z|[+-](?P<tz_hour>\d{2}):(?P<tz_minute>\d{2}))?)?)?",
    re.ASCII,
)
# The largest value of each clock field of a metadata timestamp.
_CLOCK_LIMITS = {"hour": 23, "minute": 59, "second": 59, "tz_hour": 23, "tz_minute": 59}
_CORE_PROPERTIES = "docProps/core.xml"
# The PDF info dictionary keys read for a metadata date, in order of preference.
_PDF_DATE_KEYS = ("CreationDate", "ModDate")
# Answers a model gives for a document date when nothing is printed, compared by `fold_text`.
_NO_DATE_ANSWERS = frozenset(
    {"none", "null", "n/a", "na", "nil", "not stated", "not given", "no date", "unknown", "undated"}
)
_DCTERMS = "{http://purl.org/dc/terms/}"


def _office_core_properties(source: SourceFile, data: bytes) -> ElementTree.Element | None:
    """The parsed `docProps/core.xml` of an Office file, or None without one. The archive is
    checked as it opens (`native_formats.open_office_archive`), so the entry's declared size
    is the size it inflates to."""
    from arkive_rag.native_formats import ARCHIVE_FAILURES, open_office_archive

    with _named(source, open_office_archive, data) as archive:
        try:
            info = archive.getinfo(_CORE_PROPERTIES)
        except KeyError:
            return None
        if info.file_size > MAX_CORE_PROPERTIES_BYTES:
            raise ConversionError(
                f"{source.rel_path}: {_CORE_PROPERTIES} is {info.file_size} bytes; the"
                f" limit is {MAX_CORE_PROPERTIES_BYTES}"
            )
        try:
            return ElementTree.fromstring(archive.read(info))
        except ARCHIVE_FAILURES as exc:
            raise ConversionError(
                f"{source.rel_path}: cannot read {_CORE_PROPERTIES}: {exc}"
            ) from exc


def metadata_date(source: SourceFile, data: bytes) -> str | None:
    """The date a file's own metadata carries, `YYYY-MM-DD` or `YYYY-MM`, read from its
    original bytes.

    PDF: the info dictionary's `CreationDate`, else `ModDate`. Word, PowerPoint and Excel:
    `dcterms:modified` in `docProps/core.xml`, else `dcterms:created`. Markdown and HTML have
    none. A
    value that is not a whole, well-formed date string with a real calendar date counts as
    absent. A file whose metadata container cannot be read (a PDF that does not open, an
    Office file that is not a zip archive, a `core.xml` that is not XML or is larger than
    MAX_CORE_PROPERTIES_BYTES) is corrupt and raises ConversionError.
    """
    if source.format in ("md", "html"):
        return None
    if source.format == "pdf":
        with _PDFIUM_LOCK:
            try:
                document = _open_pdf(data)
                with _closing_pdf(document):
                    try:
                        values = [document.get_metadata_value(k) for k in _PDF_DATE_KEYS]
                    except _PDFIUM_FAILURES as exc:
                        raise ConversionError(f"cannot read PDF metadata: {exc}") from exc
            except ConversionError as exc:
                raise ConversionError(f"{source.rel_path}: {exc}") from exc
        pattern = _PDF_DATE
    else:
        core = _office_core_properties(source, data)
        if core is None:
            return None
        values = [core.findtext(f"{_DCTERMS}{k}") or "" for k in ("modified", "created")]
        pattern = _W3C_DATE
    for value in values:
        if (match := pattern.fullmatch(value.strip())) and (iso := _metadata_iso(match)):
            return iso
    return None


def _metadata_iso(match: re.Match[str]) -> str | None:
    """The calendar date of a matched metadata timestamp, or None when its date is not real
    or a clock field (hour, minute, second, offset) is out of range."""
    fields = match.groupdict()
    if any(int(fields[k] or 0) > limit for k, limit in _CLOCK_LIMITS.items()):
        return None
    return iso_date(fields["year"], fields["month"], fields["day"])


def printed_date_or_none(value: str | None) -> str | None:
    """A model's printed-date answer with surrounding space removed, or None when it is blank
    or a placeholder such as `none` or `not stated` rather than a printed date."""
    if value is None or not value.strip():
        return None
    text = value.strip()
    return None if fold_text(text).strip(" .") in _NO_DATE_ANSWERS else text


def document_date(printed: str | None, embedded: str | None) -> DocumentDate | None:
    """A document's date from its printed date and its file's metadata date (`embedded`): the
    printed date when it has one reading, else nothing when a date is printed, else the
    metadata date.

    A printed date that is ambiguous never falls back to the metadata date, which can differ
    from the printed one by months. File system times are never read.
    """
    if printed is not None and printed.strip():
        parsed = parse_printed_date(printed)
        return None if parsed is None else DocumentDate(iso=parsed, basis="printed")
    return None if embedded is None else DocumentDate(iso=embedded, basis="metadata")


def pageless_markdown(source: SourceFile, data: bytes) -> str:
    """The Markdown text of a source of a format without pages: a Markdown file as written,
    an Excel workbook or an HTML page as `native_formats` reads it."""
    if source.format == "md":
        return _decode_markdown(source, data)
    from arkive_rag import native_formats

    if source.format == "xlsx":
        return _named(source, native_formats.xlsx_markdown, data)
    if source.format == "html":
        return _named(source, native_formats.html_markdown, data)
    raise AssertionError(f"{source.format} is a paged format")


def _page_of(anchor: str, folded_pages: Sequence[str]) -> int:
    """The number of the first page whose native text holds the start of `anchor`, compared
    by `fold_for_quote`; the last page when none does or there is no anchor."""
    needle = fold_for_quote(anchor)[:ANCHOR_MATCH_CHARS]
    if needle:
        for number, page in enumerate(folded_pages, start=1):
            if needle in page:
                return number
    return len(folded_pages)


def page_supplements(
    source: SourceFile, data: bytes, page_texts: Sequence[str]
) -> dict[int, list[Part]]:
    """What a Word or PowerPoint file's own structure adds to its rendered pages, by page.

    Word: each tracked change and comment as an annotation on the first page whose native
    text holds its anchor (its paragraph, or the text the comment marks), else the last page.
    PowerPoint: each shown slide's chart data as tables, then its speaker notes and comments
    as annotations, on the page of that slide; when the rendered pages are not one per shown
    slide, everything goes on the last page under labels that name the slide. PDF has none.
    """
    if source.format == "pdf" or not page_texts:
        return {}
    from arkive_rag import native_formats

    supplements: dict[int, list[Part]] = {}
    if source.format == "docx":
        folded = [fold_for_quote(text) for text in page_texts]
        for aside in _named(source, native_formats.docx_asides, data):
            page = _page_of(aside.anchor, folded)
            supplements.setdefault(page, []).append(
                Part("annotation", aside.markdown, page, page, native=True)
            )
        return supplements
    slides = _named(source, native_formats.pptx_supplements, data)
    one_per_slide = len(slides) == len(page_texts)
    for slide in slides:
        page = slide.number if one_per_slide else len(page_texts)
        parts: list[Part] = []
        for chart in slide.charts:
            table = _table_part(render_table(chart.headers, chart.rows), page)
            table.native = True
            parts += [Part("paragraph", chart.caption, page, page, native=True), table]
        parts += [Part("annotation", a.markdown, page, page, native=True) for a in slide.asides]
        if parts:
            supplements.setdefault(page, []).extend(parts)
    return supplements


def read_document(
    source: SourceFile,
    data: bytes,
    gateway: LanguageGateway,
    *,
    render_cache: RenderCache | None = None,
    routing: ReaderRouting | None = None,
) -> DocumentReading:
    """Read one source from `data`, the bytes read from it exactly once.

    The result depends on the bytes and the source format only: `source.rel_path` appears in
    error messages, and a file named `AGENTS.md` is read as a curator note. With a
    `render_cache`, a source rendered before skips LibreOffice and pdfium.
    """
    sha256 = hashlib.sha256(data).hexdigest()
    pages: tuple[RenderedPage, ...] = ()
    text, embedded = "", None
    rendered = None
    if source.format in PAGED_FORMATS:
        rendered = render_source(source, data, sha256, render_cache)
    route: str = source.format
    if source.format == "pdf" and rendered and not any(t.strip() for t, _ in rendered.pages):
        route = "textless_pdf"
    reader = routing.reader if routing and route in routing.routes else gateway
    if rendered is None:
        text = pageless_markdown(source, data)
        embedded = metadata_date(source, data)
        drafts = assemble_sections([(1, parse_markdown_blocks(text))])
    else:
        embedded = rendered.metadata_date
        pdf = data if source.format == "pdf" else None
        transcribed = _transcribe_pages(reader, source, rendered.pages, pdf)
        supplements = page_supplements(source, data, [native for native, _ in rendered.pages])
        drafts = assemble_sections(transcribed, supplements)
        pages = tuple(
            RenderedPage(
                page_number=number,
                native_text=native_text,
                webp_bytes=webp,
                visual_summary=_visual_summary(extraction),
            )
            for (native_text, webp), (number, extraction) in zip(
                rendered.pages, transcribed, strict=True
            )
        )
    prose_kind: ChunkKind = "guidance" if source.is_curator_note else "prose"
    sections = tuple(
        ReadSection(
            ordinal=ordinal,
            heading_path=draft.heading_path,
            level=draft.level,
            page_start=draft.page_start,
            page_end=draft.page_end,
            markdown=draft.markdown,
            continues_table=draft.continues_table,
            pieces=section_pieces(draft, prose_kind),
        )
        for ordinal, draft in enumerate(drafts, start=1)
    )
    if source.is_curator_note:
        card, discarded = curator_note_card(text), 0
    else:
        card, discarded = observe_document(gateway, source.rel_path, sections, reader=reader)
    return DocumentReading(
        sha256=sha256,
        format=source.format,
        is_curator_note=source.is_curator_note,
        sections=sections,
        pages=pages,
        card=card,
        date=document_date(card.doc_date, embedded),
        discarded_quotes=discarded,
    )


# Binding.


def breadcrumb_prefix(facets: Sequence[Facet], assignment: Mapping[str, Sequence[str]]) -> str:
    """`<facet>: v1, v2 | ...` in facet definition order, values sorted, empty facets left out."""
    return " | ".join(
        f"{facet.name}: {', '.join(sorted(assignment[facet.name]))}"
        for facet in facets
        if assignment.get(facet.name)
    )


def bind_document(
    document: CorpusDocument,
    facets: Sequence[Facet],
    assignment: Mapping[str, Sequence[str]],
    role: DocumentRole,
) -> CompiledDocument:
    """Bind one document: section and chunk IDs, breadcrumbs from its facets, and its role:
    the induced role of a citable document, or `curator_note_role` for a curator note."""
    reading, card = document.reading, document.reading.card
    prefix = breadcrumb_prefix(facets, assignment)
    sections: list[Section] = []
    chunks: list[Chunk] = []
    for read in reading.sections:
        section = Section(
            section_id=document.section_id(read.ordinal),
            ordinal=read.ordinal,
            heading_path=read.heading_path,
            level=read.level,
            page_start=read.page_start,
            page_end=read.page_end,
            markdown=read.markdown,
        )
        sections.append(section)
        crumb = (
            f"Doc: {card.title} (pp. {section.page_start}-{section.page_end})"
            f" | Section: {heading_context(section.heading_path)}"
        )
        crumb = f"[{prefix} | {crumb}]" if prefix else f"[{crumb}]"
        for piece in read.pieces:
            ordinal = len(chunks) + 1
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}_chk_{ordinal:04d}",
                    section_id=section.section_id,
                    ordinal=ordinal,
                    kind=piece.kind,
                    page_start=piece.page_start,
                    page_end=piece.page_end,
                    breadcrumb=crumb,
                    content=piece.content,
                )
            )
    return CompiledDocument(
        doc_id=document.doc_id,
        rel_path=document.rel_path,
        sha256=reading.sha256,
        format=reading.format,
        title=card.title,
        doc_date=(
            card.doc_date
            if card.doc_date and card.doc_date.strip()
            else (reading.date.iso if reading.date else None)
        ),
        date=reading.date,
        summary=card.summary,
        facets={
            f.name: tuple(sorted(assignment[f.name])) for f in facets if assignment.get(f.name)
        },
        sections=tuple(sections),
        chunks=tuple(chunks),
        pages=reading.pages,
        is_curator_note=reading.is_curator_note,
        role=role,
        attributes=tuple(
            DocumentAttribute(
                name=a.name, value=a.value, section_id=document.section_id(a.section_ordinal)
            )
            for a in card.attributes
        ),
    )


def curator_note_role(document: CorpusDocument) -> DocumentRole:
    """A curator note's role: its card's type, no feedback, and a version family of its own."""
    return DocumentRole(
        deliverable_type=document.reading.card.deliverable_type,
        is_feedback=False,
        feedback_for_types=(),
        family_id=document.doc_id,
        version_status="sole",
        superseded_by=None,
    )


def _effort_settings() -> dict[str, str]:
    retry = FIDELITY_ATTEMPTS[1].effort
    return {
        PageTranscription.operation: f"{FIDELITY_ATTEMPTS[0].effort} ({retry} on fidelity retry)",
        ObserveSections.operation: ObserveSections.effort,
        ConsolidateCard.operation: ConsolidateCard.effort,
        **INDUCTION_EFFORTS,
    }


def compile_corpus(
    corpus_dir: Path | MappedCorpus,
    gateway: LanguageGateway,
    *,
    topic: str,
    title: str,
    max_concurrency: int = 4,
    render_cache: RenderCache | None = None,
    routing: ReaderRouting | None = None,
) -> CompiledCorpus:
    facet_map = None
    if isinstance(corpus_dir, MappedCorpus):
        sources, facet_map = corpus_dir.sources, corpus_dir.facet_map
        corpus_dir = corpus_dir.root
    else:
        sources = discover_corpus(corpus_dir)
    doc_ids = assign_document_ids(sources)
    # Set by the first failed read: a read that a worker starts after it does no work, so
    # reads already handed to workers stop at once rather than when cancellation reaches them.
    failed = threading.Event()
    with ThreadPoolExecutor(max_workers=max_concurrency) as pool:

        def read(source: SourceFile) -> tuple[str | None, DocumentReading] | None:
            """The reading and, for a curator note only, its text: no other bytes outlive it.
            None when another read has already failed."""
            if failed.is_set():
                return None
            try:
                data = read_source(source)
                note = _decode_markdown(source, data) if source.is_curator_note else None
                return note, read_document(
                    source, data, gateway, render_cache=render_cache, routing=routing
                )
            except BaseException:
                failed.set()
                raise

        # Rendered documents first, largest first, so a long PDF starts at once instead of
        # holding the build up at the end; results are gathered in path order.
        schedule = sorted(
            range(len(sources)),
            key=lambda i: (sources[i].format not in PAGED_FORMATS, -sources[i].size_bytes, i),
        )
        futures: dict[int, Future[tuple[str | None, DocumentReading] | None]] = {
            i: pool.submit(read, sources[i]) for i in schedule
        }
        try:
            # Wait for every read or the first failure, so a failed read cancels the queued
            # ones at once instead of after the reads before it in path order finish.
            wait(futures.values(), return_when=FIRST_EXCEPTION)
            for i in schedule:
                if futures[i].done() and futures[i].exception() is not None:
                    futures[i].result()
            outcomes = [futures[i].result() for i in range(len(sources))]
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    # A read returns None only after another read failed, and that failure was raised above.
    results = [outcome for outcome in outcomes if outcome is not None]
    assert len(results) == len(sources), "a read skipped without a failed read"
    notes = tuple(
        CuratorNote(scope_path=source.rel_path, content=note)
        for source, (note, _) in zip(sources, results, strict=True)
        if note is not None
    )
    documents = tuple(
        CorpusDocument(doc_id, source.rel_path, reading)
        for doc_id, source, (_, reading) in zip(doc_ids, sources, results, strict=True)
    )
    knowledge = induce(
        documents, notes, gateway, topic=topic, max_concurrency=max_concurrency, facet_map=facet_map
    )
    compiled = tuple(
        bind_document(
            d,
            knowledge.facets,
            knowledge.assignments[d.doc_id],
            knowledge.roles[d.doc_id] if d.is_citable else curator_note_role(d),
        )
        for d in documents
    )
    chunks = [chunk for doc in compiled for chunk in doc.chunks]
    embeddings = gateway.embed_texts([f"{c.breadcrumb}\n{c.content}" for c in chunks])
    settings: dict[str, Any] = {
        **gateway.describe(),
        "routing": routing.preset if routing else "quality",
        "reader_model_overrides": (
            dict.fromkeys(routing.routes, routing.reader.describe()["model"]) if routing else {}
        ),
        "efforts": _effort_settings(),
        "rendering": {
            "pdf_render_scale": PDF_RENDER_SCALE,
            "single_raster_pdf": "embedded_resolution",
            "webp_quality": WEBP_QUALITY,
            "max_render_side_px": MAX_RENDER_SIDE_PX,
        },
    }
    if facet_map:
        settings["facet_map"] = {"name": facet_map.facet.name, "sha256": facet_map.sha256}
    return CompiledCorpus(
        corpus_dir=corpus_dir,
        topic=topic,
        title=title,
        embedding_model=gateway.embedding_model,
        embedding_dimensions=gateway.embedding_dimensions,
        curator_notes=notes,
        guide_markdown=knowledge.guide_markdown,
        facets=knowledge.facets,
        glossary=knowledge.glossary,
        glossary_omissions=knowledge.glossary_omissions,
        deliverable_types=knowledge.deliverable_types,
        feedback_lessons=knowledge.feedback_lessons,
        unit_clusters=knowledge.unit_clusters,
        build_settings=settings,
        build_report=knowledge.report,
        documents=compiled,
        embeddings=embeddings,
    )
