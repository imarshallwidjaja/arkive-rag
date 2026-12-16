# Appendix A: Build reference

This appendix gives the exact steps, limits and caching rules of `arkive-rag build`. [Building and serving a snapshot](../how-it-works.md) is the plain-language summary. Maintainers will find the authoritative specification, with the code that implements each step, in the architecture reference under [Reading](../architecture.md#reading), [Induction](../architecture.md#induction) and [Snapshot file](../architecture.md#snapshot-file).

The build turns a folder of PDF (`.pdf`), Word (`.docx`), PowerPoint (`.pptx`), Excel (`.xlsx`), HTML (`.html`, `.htm`) and Markdown (`.md`) files into one read-only SQLite file, the snapshot (`*.arkive.db`). It assumes no folder hierarchy, vocabulary or heading convention: a flat folder of Word and PDF files goes through the same steps as a 126-file archive spread over many clients. The build runs in three passes:

1. **Reading** each document on its own.
2. **Organising** the whole collection: filters, document types, versions, lessons, glossary and guide. The architecture reference calls this pass induction.
3. **Storing** the result: final IDs, search vectors and the snapshot file.

![The three build passes: reading each file, organising the collection, and storing the snapshot](../assets/build-pipeline.svg)

[Open the interactive diagram](../assets/build-pipeline.html)

The diagram shows the default `quality` route without the [transcription fallback to OpenCode Go](#transcription-fallback-to-opencode-go). [Model routing and service tier](#model-routing-and-service-tier) lists the steps a routing preset changes.

## Reading each document

Reading runs on several files at once (four by default, set with `--max-concurrency`). The result for a file depends only on its bytes and format, so cached results stay valid when other files are added, moved or removed.

### Allowed files, document IDs and dates

The build walks the folder in sorted path order and hashes each file's bytes. Before any model call, it stops on a symbolic link or on any file whose extension is not in the list above, including legacy `.doc`, `.ppt` and `.xls` files. Files and folders whose names start with `.` are skipped.

- **Document IDs.** Each document's ID is derived from its path inside the folder, as `doc_` and ten hexadecimal digits. For example, `q102-oskary-quarry/q102-technical-memorandum.pdf` in `coastal-survey-projects` becomes `doc_cc01ac49e1`. Adding or moving another file never changes an existing document's ID. Sections and chunks get IDs built on the document ID, such as `doc_cc01ac49e1_sec_001`.
- **Document dates.** A date printed in the document wins. When a document prints no date, Arkive uses the creation or modification date stored in the PDF or Office file, and records that the date came from file metadata. In the flat `acoustic-consultancy-files` collection, which has no printed dates and no folders, `corvane-depot-night-noise-report.pdf` gets the metadata date 2025-06-30.
- **`AGENTS.md` notes.** Every `AGENTS.md` file in the folder is a curator note. It is read directly without a model call, guides how the collection is organised, and is returned with the collection guide and in drafting packets. The generated guide, glossary and reviewer lessons never cite a note.

### Word, PowerPoint and PDF files

Word and PowerPoint files are converted to PDF in an isolated, headless LibreOffice. Checkboxes, floating text boxes, embedded charts and slide layouts then go through the same page steps as native PDFs.

Before LibreOffice or any parser sees a Word, PowerPoint or Excel file, Arkive unpacks the file's archive in 64 KiB steps and refuses it when:

- it is not a readable zip archive;
- it declares more than 5,000 entries;
- an entry is encrypted, or its unpacked size or checksum differs from what the archive declares;
- it would unpack to more than 100,000,000 bytes.

A Word file is converted from a copy with its tracked changes accepted: deleted text is removed and inserted text kept. Without this step, LibreOffice draws a deletion and its replacement as one run of text. The original file still supplies the document's hash and metadata date.

Arkive then adds content from the file's own structure to the page that holds the marked text, as quoted `[Annotation — ...]` blocks:

- each Word tracked insertion and deletion, with author and date, and each Word comment;
- each shown PowerPoint slide's speaker notes and comments.

A PowerPoint slide's native chart becomes a table under a `Chart: <title>` line. Hidden slides are skipped, as LibreOffice skips them. Annotations are stored as their own search chunks. A fact the document states about itself never counts when its quote appears only in an annotation or a chart description.

Each PDF page is rendered at twice its size as a WebP image, with its longest side capped at 4,096 pixels, and its text layer is extracted. A page of an original PDF that has no text layer and holds one raster image covering the whole page is rendered at that image's own resolution instead, within the same 4,096-pixel cap. Pages with text, several images or drawn content, pages whose layout Arkive cannot classify, and every page of a converted Word or PowerPoint file render at twice their size. This rule looks at each page on its own and does not depend on the routing preset.

With `--cache`, rendered pages and metadata dates are stored under the hash of the source file and the rendering rules. When the cache holds a file's pages for the current rules, a rebuild renders none of them and opens neither LibreOffice nor the PDF renderer. A change to the rendering rules makes the affected files render again.

### Excel workbooks and HTML pages

Excel and HTML files have no pages. Arkive reads them from memory with Docling's spreadsheet and HTML readers. The build installs only those two Docling readers, so no machine-learning framework such as PyTorch is installed, and serving never loads Docling.

- **Workbooks.** Each worksheet becomes a top-level heading, and each block of data a `Range A2:D5` line followed by a table. A header merged over several rows is flattened into one row (`Group — Column (Unit)`). A formula saved without a computed value shows the formula itself (`=B4+C4`). Cell notes and threaded comments, with their replies, follow the sheet's tables as annotations. A workbook with more than 250,000 populated cells is refused, so it is never silently cut short.
- **HTML pages.** Arkive fetches no image, remote or local, and does not render the page. Text before the first heading stays body text. Headings, paragraphs, lists, code blocks and tables follow in document order. Images and their alt text are left out.

Their text is split into sections the same way as a Markdown file, and each section counts as page 1. They have no page images to view.

### Page transcription and checks

For each rendered page, the model that the [routing preset](#model-routing-and-service-tier) selects, at low reasoning effort, receives the page image, the page's text layer, and the last 1,200 characters transcribed from the previous page. It returns headings, paragraphs, tables and lists, plus separate descriptions of charts, maps and diagrams. The request asks the model to transcribe values that exist only inside a chart image into that description. When OpenAI refuses a page, the build stops with an error, unless the [transcription fallback to OpenCode Go](#transcription-fallback-to-opencode-go) is turned on.

Two checks guard each page:

1. **Numbers and filenames survive.** Arkive collects numbers, measurements and data filenames from the page's text layer and checks that the transcript keeps them. When the transcript misses any filename, or misses more than a small share of the numbers, Arkive transcribes the page once more at high effort, with the same model, and names the missing values in the request. A page with no text layer has no numbers or filenames to check. When a PDF is a single page with no text layer and the first transcript finds nothing on it, Arkive also transcribes it once more at high effort and asks the model to describe whatever the page shows, such as an unlettered cover, without inventing text. If that retry also finds nothing, the build stops because the document has no text to read. Blank pages of longer documents are kept as they are. [Reading](../architecture.md#reading) gives the exact thresholds. If the retry still misses a filename or too many numbers, the build stops with an error that names the file, page and missing values. When a retry changes the end of a page's transcript, the next page is transcribed again, and this stops at the first page whose ending is unchanged.
2. **Sections and tables join across pages.** Arkive builds sections from the headings, each with its heading path and page range. A paragraph or table that continues across a page break is joined to its first part. A table row cut in the middle of a cell is rejoined cell by cell, and each row remembers the pages it came from.

A section longer than 32,000 characters is split into consecutive sections with the same heading path, cut between paragraphs, tables and other blocks. A single block too large for one section is sliced: a table on row boundaries with its header rows repeated, a chart description or annotation at line breaks with its title repeated on each slice, and a code block closed at the end of one slice and reopened at the start of the next. Each section is then cut into search chunks of up to 6,000 characters, of five kinds: prose, table, chart description, annotation and curator note. The section itself stays whole for reading.

### Document records

The model that the routing preset selects, at low effort, reads each document's sections, in batches for a long document, and records:

- its title, printed date, proposed document type and summary;
- the facts it states about itself, such as its reference, client, site, status, author and instruments;
- the terms it uses.

Every fact and term must come with a quote. Arkive looks for each quote in the document's sections, ignoring differences in case, dashes, whitespace and Markdown formatting. A quote it cannot find gets one retry that names it. If it is still missing, the item is dropped and counted in the build report. Each fact whose quote is found is stored with the section that holds the quote. A quote found only in an annotation or chart description does not count.

## Organising the collection

This pass runs once over the whole collection, using the model's record of each document, the folder paths and the `AGENTS.md` notes. Every prompt in this pass stays within 90,000 characters (about 30,000 tokens), so a large archive never overflows the model's context window.

1. **Filters and document types.** Document digests go to the model in batches of up to 44,000 characters. A collection that fits one batch is sent in path order. When it needs several batches, Arkive spreads each top-level folder's documents across them by their position within that folder, instead of filling batches in path order. Files at the top of the collection count as one folder. Each batch still lists its documents in path order. The model proposes up to 6 filters suited to the collection and gives each document a type. A filter either follows the folder structure, such as one folder per project, or comes from what the documents say. A review is marked as feedback on the types it reviews and keeps its own type. Arkive maps each proposed type label to one canonical type and merges equivalent filters and values, keeping at most 6 filters. The number of types is not capped.

   Type lists over 60,000 characters and filter proposals over 54,000 characters take extra requests in batches of up to 160 items. Independent batches run in parallel under `--max-concurrency`. For large filter lists, the model selects the filters and groups their numbered values.

   Before batching values and again when combining the answers, Arkive joins matching names and links each alias to any value with that name. It ignores differences in case and dash style. A shared abbreviation alone leaves the values separate. Arkive drops aliases that still refer to several values. Each group keeps all its folders. Folder paths that differ only in case give one alias when they belong to the same value and no other value claims that spelling.
2. **Assigning filter values.** Values of a folder-based filter come from folder names. For a text-based filter, `gpt-6-luna` decides each document's value from its record and outline. A [curated filter map](#curated-filter-map) assigns one filter's values from a file instead. Values no document uses, and filters with fewer than two used values, are removed and listed in the build report.
3. **Version groups.** Arkive pairs documents that share many identical four-word sequences, or whose titles and filenames overlap within one type. Text shared by more than 12 documents is ignored, because it is boilerplate. Pairs join documents into groups of at most 16. A weaker pair that would make a group larger is dropped and counted in the build report. Byte-identical copies are grouped without a model call. Only these candidate groups are screened. For each one, `gpt-6-luna` first estimates whether any pair of its documents could be versions of one deliverable. When the probability is below 0.05, each document stays on its own, together with any byte-identical copies, and no further request is made. Otherwise, or when the screen is refused, one `gpt-6.1-sol` request splits the documents into sets of versions of one deliverable. It names a latest version only when one clearly replaces the others, and a file's saved date never proves that. The latest version is marked `latest` and the others `superseded`. When the order is unclear, every version is marked `unordered`.
4. **Reviewer lessons.** For each feedback document, `gpt-6.1-sol` extracts lessons for future work, each with a quote. Arkive finds each quote in a section, and `gpt-6-luna` confirms the section's lessons in one request. Unconfirmed lessons are dropped and counted in the build report.
5. **Glossary.** The terms each document uses become glossary entries with cited meanings. `gpt-6-luna` checks each proposed definition against its cited evidence, and an unsupported definition is left empty. An empty definition means only that the cited evidence did not establish one. The collection may still define the term elsewhere.
6. **Standard wording.** Without a model call, Arkive compares the paragraphs, list items and table header rows of every document, and groups those that appear in more than one document. It keeps a sample of the matching text from each document that holds it.
7. **Collection guide.** `gpt-6.1-sol` writes a 4,000 to 8,000 character overview of the collection from its documents, filters, types, glossary and notes. The hard limit is 16,000 characters. When the list of documents shown to the model is too long even with short entries, it takes one document from each top-level folder in turn until the list is full, shows them in path order and counts the rest. Arkive checks that every citation in the guide points to a real section of the document it names.

### Curated filter map

`arkive-rag build --facet-map PATH` adds one filter whose values a curator assigns file by file, so no model decides them. Use it for a property the team knows but the documents and folder names do not state reliably. The map is one UTF-8 JSON object with exactly four keys:

- `name`: the filter name, in snake_case.
- `description`: what the filter records.
- `values`: each value label mapped to its description.
- `assignments`: the path of every file the build reads, relative to the folder and written with `/`, mapped to one label.

This map adds a `survey_sensor` filter to the tracked fictional `coastal-survey-projects` collection. It lists all eight files and leaves out the curator note `q103-fennick-canal/AGENTS.md`:

```json
{
  "name": "survey_sensor",
  "description": "Main survey sensor of the job the document belongs to.",
  "values": {
    "Multibeam echosounder": "Sonavex R4 multibeam echosounder on a survey boat, for channel and canal bathymetry.",
    "Airborne laser scanner": "Lumora HX laser scanner flown from a light aircraft over a quarry pit."
  },
  "assignments": {
    "q101-brenlow-estuary/q101-proposal.md": "Multibeam echosounder",
    "q101-brenlow-estuary/q101-review-feedback.md": "Multibeam echosounder",
    "q101-brenlow-estuary/q101-technical-memorandum.md": "Multibeam echosounder",
    "q102-oskary-quarry/q102-proposal.md": "Airborne laser scanner",
    "q102-oskary-quarry/q102-review-feedback.md": "Airborne laser scanner",
    "q102-oskary-quarry/q102-technical-memorandum.pdf": "Airborne laser scanner",
    "q103-fennick-canal/q103-proposal.md": "Multibeam echosounder",
    "q103-fennick-canal/q103-technical-memorandum.md": "Multibeam echosounder"
  }
}
```

Save it outside the collection, for example as `/tmp/arkive-examples/coastal-survey-sensor.json`, and pass it to the build:

```sh
uv run --locked arkive-rag build evals/example_corpora/coastal-survey-projects \
  -o /tmp/arkive-examples/coastal-survey-projects.arkive.db \
  --cache /tmp/arkive-examples/coastal-survey-projects.cache.db \
  --facet-map /tmp/arkive-examples/coastal-survey-sensor.json \
  --max-cost 2

uv run --locked arkive-rag grep /tmp/arkive-examples/coastal-survey-projects.arkive.db \
  "RTK" --filter "survey_sensor=Airborne laser scanner"
```

The build checks the map before it opens the cache, reads any document or makes any paid call. It stops with an error when the map breaks any of these rules:

- The map must be a regular file, not a symbolic link. It must sit outside the collection folder, must not be the snapshot, the cache or a file SQLite keeps beside the cache, and must not be a hard link to a collection file.
- The JSON holds no duplicate key at any level, no key besides the four above, and only strings inside them.
- The name, the filter description, every label and every value description are non-blank. A label has no leading or trailing spaces and is at most 600 characters long. Two labels may not become the same when case and dash style are ignored.
- Every path is exact: no folders, wildcards or other spellings. The map lists every file the build reads except `AGENTS.md` notes, each once, and no other path.
- Each file gets exactly one label, and every label is a key of `values`. Every value is assigned to at least one file, and the map has at least two values. A value has no aliases.

When the organising pass proposes a filter with the map's name, folder-based or text-based, the map's filter replaces it whole. Otherwise the map's filter is added, even though the model never proposed it. No model judges the map's assignments, so its values bring no `gpt-6-luna` calls. Arkive judges every other text-based filter as before. The limit of six filters is checked after unused values and filters are removed: if the collection still has more than six, the build stops with an error. That check comes after the paid organising calls.

The map's filter is stored as a text-based filter with per-document values and no folders. Curator notes get no value from it. The guide request shows the model the filter's name, its description and its value labels, each cut to the guide's length limits, and marks the filter as assigned by the curator. The value descriptions are stored in the snapshot but are not part of the guide request. Each chunk's breadcrumb carries the filter name and its document's label, so both are part of the text sent for embedding. Arkive sends no map file to any model.

The snapshot's build settings record `facet_map`: the filter name and the SHA-256 of the map file's bytes. `arkive-rag inspect` prints them. A map changes no document ID, collection fingerprint, ranking method or snapshot schema (`7.0`), and a build without `--facet-map` behaves as before. The filter name and labels in each breadcrumb take part in keyword and meaning-based scoring, so search results can come back in a different order.

**Keeping the map current.** A file that is added, removed, renamed or moved stops the build until the map lists exactly the files present. A file edited in place keeps its path, so its entry and label stay valid. This command prints, in sorted order, the paths that need an entry:

```sh
(cd evals/example_corpora/coastal-survey-projects &&
  find . -path '*/.*' -prune -o -type f ! -name AGENTS.md -print | sed 's|^\./||' | LC_ALL=C sort)
```

A changed map, or a first map for a cached collection, changes no reading request. The build still reads and hashes every file, and with `--cache` it reuses the stored page renders, transcriptions and document records. It can change other requests: the yes/no requests that judge each document's other text-based filters, the guide request and the chunk embeddings. Those requests miss the cache and are paid again.

## Storing the snapshot

Each section and chunk gets its final ID. Each chunk also gets a breadcrumb line that names its filter values, document title, pages and heading path. `text-embedding-3-large` computes a 1,536-dimension vector for each chunk from its breadcrumb and text, and each vector is normalised to unit length.

Arkive writes the snapshot to a temporary file next to the output, readable only by its owner. It builds the keyword search index, which weights chunk text above breadcrumbs, and runs SQLite's integrity checks. It then renames the temporary file over the output in one step, so a failed build leaves any earlier snapshot untouched. Replacing an existing snapshot keeps that file's permissions. A snapshot in an earlier format (the current format is schema `7.0`) cannot be opened, so rebuild it from its folder.

### Snapshot contents

A snapshot holds:

- the collection's metadata and guide, and the `AGENTS.md` notes word for word;
- one record per source file, with its filter values, type, date and version group;
- the facts each document states about itself, each linked to its section;
- every table in every section, stored row by row with a keyword index;
- the glossary, the reviewer lessons and the groups of standard wording;
- every section, every rendered page, and every chunk with its vector and keyword index.

[Snapshot file](../architecture.md#snapshot-file) in the architecture reference lists every table and column.

### Model calls during a build

| Step | Model | Calls |
| --- | --- | --- |
| Page transcription | Set by the routing preset, low effort (high on a retry) | One per rendered page. |
| Recording each document | Set by the routing preset, low effort | One per batch of a document's sections. |
| Merging a long document's record | `gpt-6.1-sol`, low effort | One per document whose sections took more than one batch. |
| Filters, type merging, version groups, glossary, guide | `gpt-6.1-sol`, medium effort | Filters once per batch of digests; filter merging and type merging once per collection, or several batched requests for long lists; the guide once per collection; one per version group that screening does not rule out; the glossary once per batch of terms. |
| Reviewer lessons | `gpt-6.1-sol`, low effort | One per batch of a feedback document's sections. |
| Text-based filter values, version-group screening and support checks | `gpt-6-luna`, through OpenAI's Decisions API | One per document for text-based filters other than a [curated map's](#curated-filter-map), one per candidate version group, one per glossary definition, and one per section that holds reviewer lessons. |
| Chunk vectors | `text-embedding-3-large` | In batches over the whole collection. |

The counts are the baseline. Reruns after rejected output, high-effort transcription retries, and support checks split into several requests for size add calls. With the [transcription fallback](#transcription-fallback-to-opencode-go) turned on, each transcription request that OpenAI refuses adds one OpenCode Go call.

With `--cache`, every model response is stored under a hash of its request. A generation request's hash covers the step, model, reasoning effort, instructions, text, output schema and any page image, and a page's text includes the end of the previous page's transcript. The service tier is not part of it, so a stored response is reused under either tier and under any routing preset that sends the same request to the same model. A Decisions request's hash covers the step, model, evidence and questions, and an embedding request's hash covers the model, dimensions and texts.

A rebuild makes no paid calls only when the cache already holds a response for every request it makes. Anything that changes a request causes a miss: a new or edited file, a different routing preset, a changed [curated filter map](#curated-filter-map), or an Arkive version that renders pages differently or words a request differently. A miss can change later requests too: a changed transcript can change the next page's request, the document's records and the organising pass. Adding a file reads only that file, and the organising pass is requested again because the collection changed. Requests whose inputs are still identical are answered from the cache.

`build` prints the paid calls, tokens and estimated cost, with the cost of each step, then the build report. The report counts what the checks removed or could not confirm:

- facts and terms dropped because their quote was not found (`discarded_unlocated_quotes`);
- definitions and lessons the support checks did not confirm (`unsupported_definitions`, `dropped_feedback_lessons`);
- yes/no questions the model refused, per step, including version-group screens (`judge_refusals`);
- removed filter values and filters (`pruned_facet_values`, `pruned_facets`);
- `AGENTS.md` notes too long for a prompt to show in full (`truncated_curator_notes`);
- version pairs dropped to keep groups small (`dropped_version_edges`).

After the build report, `build` prints a `glossary omissions` line. It counts the glossary citations whose section still did not contain the term after one retry, and the meanings and terms left with no citation. The term count includes a term whose first citations all failed and that the retry gave no meanings. Arkive drops those from the glossary. The counts appear only in this output: the snapshot does not store them, so `inspect` cannot show them later.

## Model routing and service tier

`arkive-rag build` has two independent settings that change which model reads a document and how OpenAI bills generation calls. No other command accepts them.

| Setting | Option | Environment variable | Values | Default |
| --- | --- | --- | --- | --- |
| Routing preset | `--routing` | `ARKIVE_ROUTING` | `quality`, `balanced`, `economy` | `quality` |
| Service tier | `--service-tier` | `ARKIVE_SERVICE_TIER` | `standard`, `flex` | `standard` |

For each setting, the command-line option wins. Without it, Arkive uses the variable from the shell environment, then the same variable in a `.env` file in the working directory, then the default.

### Routing presets

A preset selects a model only for page transcription and the per-document records. The choice depends on the source file:

| Source file | `quality` | `balanced` | `economy` |
| --- | --- | --- | --- |
| Original PDF with no text layer on any page | `gpt-6.1-sol` | `gpt-6.1-terra` | `gpt-6.1-terra` |
| Markdown file (records only, since Markdown has no pages) | `gpt-6.1-sol` | `gpt-6.1-sol` | `gpt-6.1-terra` |
| Any other file, including a PDF with text on at least one page and every Word, PowerPoint, Excel and HTML file | `gpt-6.1-sol` | `gpt-6.1-sol` | `gpt-6.1-sol` |

A PDF counts as having no text only when no page of the whole file has a text layer with a non-whitespace character. One page with text, even a short stamp or an OCR layer, routes the whole file as ordinary. This test is separate from the image-only rendering rule, which looks at each page.

A preset changes nothing else. Reasoning efforts, the transcription checks and their retries, and the models of all other steps stay the same, and `AGENTS.md` notes are still read without a model call.

The snapshot's build settings record the routing preset, the service tier, the model each routed file type uses instead of `gpt-6.1-sol`, each step's reasoning effort and the rendering settings, and `arkive-rag inspect` prints them. The preset changes no stored format, so snapshots built before presets existed still open and serve.

### Service tier

`standard`, the default, asks for OpenAI's Standard tier on every generation call. `flex` asks for the Flex tier on generation calls instead: page transcription, document records, and the organising steps that ask a model to write an answer. Flex costs half the Standard price per token and can respond more slowly. A Flex attempt may take up to 900 seconds and all attempts of one call share a 1,800-second deadline, against 180 and 600 seconds at Standard. Decisions API calls (text-based filter values and the yes/no checks) and search vectors always use Standard.

When OpenAI cannot serve a Flex call, Arkive retries it a bounded number of times and then stops the build with an error. It never resends a call at Standard by itself. To finish such a build at Standard, rerun it with `--service-tier standard`, the same `--cache` and the same routing preset. The rerun reuses every stored response whose request is unchanged.

### Cost estimate and spending limit

The estimate prices each response at the tier OpenAI reports for it. When that differs from the tier Arkive asked for, the response is charged at the served tier and the build stops with an error. A tier Arkive has no price for also stops the build: its tokens are still counted, but the estimate leaves them out and the usage line says that pricing is incomplete. The estimate also counts tokens written to OpenAI's prompt cache. `build` prints the estimate of each step, model and tier. `--max-cost` stops new paid calls once the estimate reaches the limit. The estimate starts at zero for each run, so after an interrupted build the limit covers only the spend of the rerun.

## Transcription fallback to OpenCode Go

`arkive-rag build --allow-go-transcription-fallback` lets a page transcription request that OpenAI refuses finish on a second provider, [OpenCode Go](https://opencode.ai/docs/go). The flag is the only way to turn it on: it is off by default under every routing preset and service tier, no environment variable or `.env` setting enables it, and no other command accepts it.

With the flag set, a transcription request goes to OpenCode Go only after OpenAI refuses it explicitly, in one of two ways:

- the response is incomplete because OpenAI's content filter stopped it (`incomplete`, reason `content_filter`);
- the response completes with an explicit refusal.

Arkive then sends the same request to `deepseek-v4.1-flash` on OpenCode Go's paid API, through its chat completions endpoint, with thinking turned off. The request carries the transcription instructions, the page image as WebP, the page's text layer when it has one, and the end of the previous page's transcript. A retry request that names missing numbers or filenames also carries those values.

The fallback works per refused request, not per page. An OpenCode Go transcript goes through the same checks as any other. A high-effort retry starts at OpenAI again, so a page whose retry is also refused makes a second OpenCode Go call.

Every other failure is handled exactly as it is without the flag and never goes to OpenCode Go: exhausted retries, timeouts, rate limits and quota errors, an unexpected service tier, output that fails to parse or validate, and an empty transcript. Document records, the organising pass, the yes/no checks and search vectors never use OpenCode Go. Each OpenCode Go request is a single attempt with a 300-second timeout and at most 8,192 output tokens. Arkive does not retry it, follow redirects, or use proxy settings from the environment. When the OpenCode Go call itself fails, the build stops with that error.

**Setup.** The flag needs `OPENCODE_GO_API_KEY`, an OpenCode Go API key that is separate from `OPENAI_API_KEY`. Arkive reads it from the environment, or from a `.env` file in the working directory when the environment does not set it, like `OPENAI_API_KEY`. Prefer injecting it at run time, for example from a secret manager. The build checks the key before it reads the folder or makes any call, and stops when it is missing, empty, or still an unresolved placeholder, such as a value that starts with `op://`, `$` or `{`. After surrounding whitespace is trimmed, the key must be printable ASCII with no whitespace inside it. The OpenCode Console manages the Go subscription, the workspace privacy settings, usage limits and any balance. The [OpenCode Go documentation](https://opencode.ai/docs/go) describes them.

**Cost.** OpenCode Go calls count toward the same `--max-cost` estimate as OpenAI calls. Arkive does not price them from its own price table. It adds the list cost that OpenCode Go reports with each response (`usage.opencode.list_cost`), whether the Go plan's included usage covers the call or the call draws on the Console balance. A call whose usage is valid is counted even when its answer is refused or invalid. A response with missing or inconsistent usage stops the build and is not counted. `--service-tier` applies only to OpenAI calls, and a fallback never changes the tier of any OpenAI call.

**Cache.** With `--cache`, OpenCode Go answers are stored as entries separate from OpenAI answers. A rebuild reuses a stored OpenCode Go answer only with the flag set and the key resolved, and then reuses it under either service tier. A rebuild without the flag ignores those entries, sends the page to OpenAI again, and can pay for another refusal.

`build` prints a line with the number of OpenCode Go answers used and how many came from the cache. The snapshot's build settings record `go_transcription_fallback`: whether it was enabled, the model, and the number of answers used, including cached ones. Snapshots stay at schema `7.0`. [Data boundaries, security, and cost](../security-privacy-and-cost.md#data-sent-to-openai-by-situation) describes what this sends off the machine.

## Worked example

The file `archive/m2409-northbray-askern-viaduct/m2409-installation-and-baseline-report.docx`, in the 126-file fictional `structural-monitoring-consultancy` collection, shows what the three passes produce. The figures come from a metered first build of the collection made before routing presets, the Flex tier and the later changes to rendering, organising and cost metering. Every generating call then used `gpt-6.1-sol`. They have not been measured again since.

1. **Identity and rendering.** The document's ID is `doc_4957546a24`. LibreOffice converts the Word file to PDF, and all 52 pages are rendered.
2. **Transcription and sections.** Transcription and joining produce 86 sections, `doc_4957546a24_sec_001` to `doc_4957546a24_sec_086`, keeping the document-control tables and the instrument schedules that run over several pages.
3. **Organisation.** Across the collection, the build creates 28 document types, 30 confirmed reviewer lessons and a 10,395-character cited guide. For this document it records:
   - type: `Installation and baseline report`
   - date: `14 October 2024`
   - version status: `sole` (the document has no other versions)
   - filter values: `issue_status: issued`, `job_cohort: archive`, `project: M2409 Askern Viaduct`, `sensing_technology: fibre_bragg_grating`
   - 17 confirmed facts, including `reference: MI-IR-2409`, `status: Issue 1, final` and `instruments: Prisma FI-4 interrogator, serial PF4-1876`
   - 61 stored tables

   Filter names come from the organising pass, so another build of the same collection can name them differently. [Appendix C](evaluation-benchmarks.md#version-groups-and-filter-coverage) compares three builds.

   In the same folder, the calibration sheet `prisma-fi-4-calibration-pf4-1876.md` (`doc_a971f575a6`) is byte-for-byte identical to a copy in the `m2505-halverton-greyscar-spillway` folder (`doc_fed78f012b`). The build groups them as versions of one document and marks `doc_a971f575a6` as superseded by `doc_fed78f012b`.
4. **A stored chunk.** The first chunk of the report, a table on page 1, is indexed and embedded as:

```text
[job_cohort: archive | sensing_technology: fibre_bragg_grating | issue_status: issued | project: M2409 Askern Viaduct | Doc: Askern Viaduct: fibre Bragg grating installation and baseline report (pp. 1-1) | Section: Askern Viaduct: fibre Bragg grating installation and baseline report]
| Item | Detail |
| --- | --- |
| Our ref | MI-IR-2409 |
| Client | Northbray Rail Infrastructure |
| Client contact | Mr Jarrow Keld |
| Author | Maren Lisk |
...
```

5. **A linked reviewer lesson.** From the unlabelled QA register `active/m2505-halverton-greyscar-spillway/qa-disposition-register.docx`, the build extracts and confirms seven lessons for `Installation and baseline report`, including: *"Apply strain-free reference grating temperature compensation before reporting wavelength shifts as strain, and state this step in the method."*

Rebuilding the same collection with `--cache` and no changes made 0 paid calls ($0.0000). On the previous version, adding a 127th file, `a00-new-intake/a00-scoping-note.md`, at the start of the folder tree left all 126 existing document IDs unchanged.
