# Data boundaries, security, and cost

Arkive sends document content to OpenAI only while it builds a snapshot. An opt-in build option also sends pages that OpenAI refuses to transcribe to OpenCode Go. After the build, the snapshot is a local file that the server reads without any generative AI calls. The build and evaluation commands, which make paid calls, accept a spending limit.

![A private vault: documents and the snapshot stay with the team, and only build requests and optional query embeddings go out to OpenAI](assets/privacy-vault-concept.png)

## Data sent to OpenAI, by situation

![Data and trust boundaries between the team folder, the build, OpenAI, the snapshot, and AI assistants](assets/data-and-trust-boundaries.svg)

[Open the interactive diagram](assets/data-and-trust-boundaries.html)

| Situation | Sent to OpenAI | Stays local |
| --- | --- | --- |
| **First build** | Page images and page text, to transcribe them. Document sections, including the text of Excel and HTML files, to summarise them. Folder names, `AGENTS.md` notes and document summaries, to organise the collection. Text passages, to compute embeddings (numeric vectors used for meaning-based search). | Source files, rendered pages, and the finished snapshot. |
| **Rebuild of an unchanged folder with a build cache** | Nothing, when the cache already holds an answer for every request. A different routing preset, a changed curated filter map, or an Arkive version that renders pages or words its requests differently, sends the affected content again. | Everything else. |
| **Serving with an API key** | The text of each search query, and the first 8,000 characters of the project facts given for a draft, to compute embeddings. No document content is sent. | The snapshot and every tool result. |
| **Serving without an API key** | Nothing. Every tool except meaning-based search works. | Everything. |

The diagram and table show a build without the transcription fallback. With `arkive-rag build --allow-go-transcription-fallback`, a page transcription request that OpenAI explicitly refuses goes to the DeepSeek model `deepseek-v4.1-flash` on [OpenCode Go](https://opencode.ai/docs/go), a paid model service. That request carries the transcription instructions, the page image, any text layer on the page, the end of the previous page's transcript and, on a retry, the numbers or filenames that the earlier transcript missed. OpenCode Go's terms and your Go workspace's privacy settings govern that data. Builds without the option send nothing to OpenCode Go, and no other step sends it anything. [Transcription fallback to OpenCode Go](appendices/build-and-parsing.md#transcription-fallback-to-opencode-go) in Appendix A gives the exact rules.

A build with a [curated filter map](appendices/build-and-parsing.md#curated-filter-map) (`--facet-map`) sends the map's filter name, its description and its value labels to OpenAI in the request that writes the collection guide. The filter name and each document's label are also part of the text sent for embeddings. Arkive does not send the map file itself.

The AI assistant that calls Arkive is a separate program. It sends the tool results it receives to whatever model it uses, under that assistant's own data terms.

When you attach a public GitHub skill, Arkive requests the repository ref, tree and selected files from GitHub at startup. Any assistant with access to the MCP server can read every attached file, including supporting files that the instructions do not mention.

## Safeguards

- **Read-only serving.** The server opens each snapshot read-only and checks its structure and citations on startup. No tool can change a snapshot.
- **Owner-only files.** Arkive creates a new snapshot or build cache so that only the user who built it can read it. Replacing an existing snapshot keeps that file's permissions.
- **No symbolic links.** The build stops if the folder contains a symbolic link, before any model call.
- **Size limits on Office files.** Word, PowerPoint and Excel files are compressed archives. Before opening one, Arkive unpacks it in small steps and refuses it if it has too many entries, an encrypted or damaged entry, or would expand past a fixed size. A small crafted file therefore cannot expand into an unbounded amount of data. Arkive also refuses a workbook with more populated cells than a fixed limit, so a large workbook is never silently cut short. Appendix A gives the [archive limits](appendices/build-and-parsing.md#word-powerpoint-and-pdf-files) and the [workbook cell limit](appendices/build-and-parsing.md#excel-workbooks-and-html-pages).
- **No fetches from HTML.** Arkive reads an HTML page from its saved bytes only, and fetches none of its images from the network or from disk.
- **Outputs kept out of the source folder.** The build refuses to write a snapshot or cache inside the folder it reads.
- **Local-only HTTP by default.** When served over HTTP (`--transport streamable-http`), the server listens only on this machine (`127.0.0.1`). The HTTP mode has no built-in authentication, so serving to other hosts requires the explicit `--allow-nonlocal` option. For access from other machines, use the separate token-protected remote server described in [Serving a snapshot remotely](remote-serving.md).
- **One token for remote access.** The remote server's bearer token is its only access control. Anyone who holds it can read the whole snapshot and, when the service has an OpenAI key, make embedding calls billed to that key. To revoke access, change the token and redeploy.
- **Private data outside Git.** Keep client documents and snapshots in a private store outside this repository. `.gitignore` includes rules for snapshots (`*.arkive.db` and `*.arkive.db.*`) and local evaluation packs (`*.eval.local.json`). It does not automatically exclude client documents.

## Cost and spending limits

Arkive uses four fixed OpenAI models:

- `gpt-6.1-sol` reads pages and describes each document by default. It also proposes filters and document types, splits groups of similar documents that pass a first screening into versions of one deliverable, extracts reviewer lessons, and writes the glossary and guide. Version decisions use this larger model because a wrong latest version would hide the issued document from later answers.
- `gpt-6.1-terra` is a cheaper model. A lower-cost routing preset uses it to read PDFs that have no text layer on any page, and optionally to describe Markdown files.
- `gpt-6-luna` answers yes/no checks, such as whether a quote supports a reviewer lesson. It also rules out groups of similar documents that are clearly not versions of one deliverable, so the larger model sees only the groups that might be.
- `text-embedding-3-large` computes the vectors for meaning-based search.

[Appendix B](appendices/mcp-tools-and-drafting.md#models-prices-and-cost-growth) lists the price per million tokens of each model.

**Routing presets.** `arkive-rag build --routing` chooses which model reads each file. The default, `quality`, uses `gpt-6.1-sol` for every file. `balanced` uses `gpt-6.1-terra` for a PDF only when no page of the whole file has a text layer. A single page with text, even a short stamp or an OCR layer, keeps the file on `gpt-6.1-sol`. `economy` also describes Markdown files with `gpt-6.1-terra`. No preset changes the model of any other step. Arkive checks a transcript's numbers and filenames against the page's own text, so pages without text go unchecked under every preset.

**Flex tier.** `arkive-rag build --service-tier flex` asks OpenAI for its Flex tier on the calls that generate text, which halves their price but can be slower. Yes/no checks and embeddings stay at the Standard price. `standard` is the default. If OpenAI cannot serve a Flex call after a few retries, the build stops with an error and does not resend the call at Standard. To finish at Standard, rerun with `--service-tier standard`, the same `--cache` and the same routing preset. The rerun reuses every stored answer whose request is unchanged.

You can also set both choices with the `ARKIVE_ROUTING` and `ARKIVE_SERVICE_TIER` variables, in your shell or in a `.env` file in the working directory. A command-line option wins over both. [Model routing and service tier](appendices/build-and-parsing.md#model-routing-and-service-tier) in Appendix A gives the exact rules.

**Transcription fallback.** Only the `--allow-go-transcription-fallback` flag turns it on. It needs a separate `OPENCODE_GO_API_KEY` from the environment or the working directory's `.env`, preferably injected by a secret manager. Each refused transcription request then costs one more call, to OpenCode Go, and a refused retry of the same page costs another. The spending limit below counts each call at the list cost OpenCode Go reports for it, whether your Go plan's included usage covers it or it draws on your Console balance. A fallback never changes the OpenAI service tier of any call.

**Spending limit.** `arkive-rag build` and the evaluation runner accept `--max-cost <USD>`. Once the estimated spend reaches the limit, no new paid call starts. Calls already in progress can finish and take the total past the limit. The estimate leaves out OpenAI's surcharge for very long prompts. Each build prints its calls, tokens and estimated cost, with the cost of each step. The estimate uses the tier OpenAI reports for each call and counts prompt-cache writes. A call served at a different tier than requested is charged at the served tier, and the build then stops with an error. A call served at a tier Arkive has no price for also stops the build; its tokens are counted but left out of the estimate, and the usage line says that pricing is incomplete. The estimate starts at zero for each run, so the limit applies to each run separately.

**Measured build costs.** These come from metered builds of the fictional collections tracked in this repository. They were measured before routing presets, the Flex tier and the later changes to rendering, organising and cost metering, when every generating call used `gpt-6.1-sol` at the Standard price. They have not been repeated since:

| Build | Paid calls | Cost |
| --- | --- | --- |
| First build of the 126-file `structural-monitoring-consultancy` archive (110 rendered pages, including a 52-page Word report) | 490 | $4.67 |
| Rebuild of the same archive with no changes, using the build cache | 0 | $0.00 |
| First build of a 9-file collection (`creator-campaigns`, `coastal-survey-projects` or `acoustic-consultancy-files`) | 31 to 42 | $0.18 to $0.37 |

Reading pages and describing each document make up most of the cost of the large archive, so build cost grows mainly with the number of rendered pages and the amount of document text. Adding one file to a cached build reads only that file and repeats the collection-wide pass, as long as the cache holds the earlier requests. On the previous version, adding a 127th Markdown file this way cost $0.28. A changed curated filter map reuses every cached page reading and document record, but can repeat the per-document filter checks, the guide and the embeddings.

**Serving costs.** The local server costs nothing to run beyond the optional query embeddings. The remote server also runs on a paid host, which bills the service, the snapshot's storage and any volume; [Serving a snapshot remotely](remote-serving.md#data-sent-off-the-server-and-cost) describes those costs. Neither server has a spending limit on query embeddings.

**Effect on the assistant's own model bill.** The server's effect on the assistant's bill comes from keeping results small. On the 126-file archive:

- A question about a current value used about 5,000 input tokens with Arkive, about half of what the raw-file tools used.
- A question about four projects' interrogators and alarm levels used 40,600 input tokens with Arkive against 90,200 with raw-file tools.
- Across all seven questions in that test set, Arkive and the raw-file tools used about the same total input tokens, so the savings depend on the question.
- Long drafting costs more. To match the house wording of a 52-page report, the assistant read many sections and used more input tokens than with raw-file tools.

[Test results and known limits](results-and-limits.md) gives the details.
