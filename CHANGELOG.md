# Changelog

Notable changes to `relore`, using [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions follow the milestone/patch policy in [AGENTS.md](AGENTS.md#one-version-both-ends).
The client and daemon must run the same version.

## [Unreleased]

### Added

- CLI help and the agent guidance route readers by the input they have, including a
  traceback-first search path that joins the issue-number workflow (#49).

## [0.3.21] - 2026-12-23

### Added

- A weekly `authority` CronJob in the chart (`authority.enabled`, default on): runs
  `relored authority` over every polled repository so people who gained write access since
  the last manual run stop being indexed as `reported`. Only threads whose tier moved are
  re-derived.
- `search` hits say how a thread ended: state, merged or not, closing reason and review
  decision, in text and `--json`. A search with `--before` omits them (#76).
- `status` records a full `relored derive` run by itself (#62).

### Fixed

- `inflight` recognizes fix claims written as a full issue URL, a Markdown link or
  `owner/name#N`. Run `relored derive` once to pick them up in threads already indexed (#77).
- A read, write or pool timeout is reported as a slow response, not as a daemon that cannot
  be reached (#44).
- A busy daemon failed its health check and was restarted. The chart probes a new
  `/healthz`, which does no database work, instead of `/metrics`, which took about a
  second to count every row of a full index. The chart needs an image that has the
  endpoint.
- `/metrics` no longer queries the database: `relore_threads`, `relore_documents`,
  `relore_raw_objects` and `relore_pass_high_water_seconds` are gone. `relore status`
  still reports them.
- `copies` keeps indentation inside a body when grouping, in both the default and
  `--exact` modes: only the definition's own indentation is removed, so a `return` inside
  an `if` no longer groups with one after it (#106). A function lifted into a class still
  groups with its original, and the content of a multi-line string is kept as written, so
  a lift no longer strips spaces inside a triple-quoted literal, and `--exact` no longer
  drops whitespace before the first newline inside one.
- `symbol Class.method` answers "not defined" when no such class defines the method, rather
  than returning the first same-named method of another class (#59). A qualifier that
  matches more than one class is reported (`definitions_matching`, "N definitions match
  this qualifier") rather than served as the only answer, and a miscased qualifier's 404
  suggests the definition it may mean.
- `thread N --comment ID` honours the cutoff: under `before` (or a pinned daemon) a comment
  written at or after it answers `absent`, as the page does, instead of being served whole.
- A null entry in a pull request's commit, file or review list from GitHub no longer aborts
  deriving that thread; the entry is skipped (#120). When the changed-file page held one,
  `thread` keeps the count and the surviving paths but no longer names a path-order cut
  point, since the missing path may sort before it (`files_page_gap` in `--json`). When the
  review list held one, the review line says the status is from partial reviews rather than
  "nobody has approved or blocked it" or an unqualified decision (`reviews_missing` in
  `--json` and `brief`). `search` hits and `inflight` claims carry the same count and
  qualify the verdict they show (`open, approved — from partial reviews: 1 review entry
  missing`); a historical search still omits current review outcomes.
- `why` reads review comments and review bodies of its own repository only. A PR number
  matched across repositories, so `trl#N`'s blame could quote `transformers#N`'s review.

## [0.3.20] - 2026-11-22

### Added

- A coverage leg on every expanded search: threads ranked by the IDF of the six rarest
  query terms they hold anywhere, with plain words prefix-matched (`qwen` finds `Qwen3`).
  Fused with the page at the thread level, filled breadth first, listed under `legs`
  (#79).
- A semantic leg for prose queries (three or more plain words), off unless
  `RELORE_EMBED_MODEL` is set; Postgres only. `relored embed --repo` fills the vector
  tier, every poll pass embeds what it rewrote (newest first, bounded), and `status`
  reports how much of the index is embedded. New `[embed]` extra (fastembed, ONNX on CPU);
  the image carries `BAAI/bge-small-en-v1.5` (#79).

### Fixed

- `sort=newest` is applied after fusion, so an expanded page keeps the order asked for.

## [0.3.19] - 2026-10-26

### Added

- `--author` on `search` (`authors` on `POST /api/v1/search`): only documents a login
  wrote, case-insensitive, combined with every other filter (#110).

## [0.3.18] - 2026-10-12

### Added

- `relore brief N` (`GET /api/v1/brief/{n}`): one page of context before reading an issue
  or PR — the opener's record and tier, who replied and whether with write access, what
  it closes and what else claims the same issues, earlier threads on its files (quoting a
  review comment anchored to the file), threads carrying its error, and threads with every
  word of its title. Every section states what it left out (#107).
- `--before` and `--exclude` on `search`, `thread`, `inflight` and `why`, and a
  daemon-wide pin: answer as of a past instant, withholding named threads (#94).
  `relored export-corpus` writes the matching pre-cutoff corpus for §10's baselines (#95).

### Fixed

- On Windows, `grep --path` globs match and `grep`/`copies`/`symbol` report
  repository-relative paths; the clone's native backslashes defeated both (#105).
- Expansion no longer replaces an explicit `--symbol` / `--file` / `--error` / `--test`
  filter with a derived term from the query text. Same-kind values are ORed, so the
  derived evidence stays on the text and filters-only legs instead of widening or
  dropping the caller's scope (#75). A kind the caller already scoped still counts toward
  ranking, so a skipped derived term keeps its signal-overlap weight.
- The poll no longer stalls on a pull request that `/issues` lists but `/pulls` answers
  404 for (huggingface/trl#7121). The thread is indexed from `/issues`, and reviews or
  review comments GitHub stops serving are kept rather than pruned. The stall held the
  checkpoint, so every pass re-read the window behind it and spent the token's hourly
  budget.
- A thread that fails on every pass still holds the poll's checkpoint, but no longer
  makes each pass re-fetch the window behind it: a thread already held at the listing's
  `updated_at` is skipped. Threads with new review comments are still fetched. The poll
  summary reports the skipped threads as `current`.

## [0.3.17] - 2026-09-18

First PyPI release. Earlier versions were distributed from Git and deployed as
container images.

### Added

- Lightweight `relore` client for searching issue and pull-request history, reading
  threads, finding work in progress, and tracing code decisions with `why`.
- `relored` service for ingestion, indexing, and ranked retrieval, with Postgres
  support and SQLite for development.
- Code navigation over local checkouts and daemon-managed clones, including
  definitions, references, symbols, grep, and duplicate implementations.
- Author trust filters, source attribution, and an untrusted-content envelope for
  retrieved discussions.
- PyPI release workflow: release branches run checks and validate distributions;
  version tags publish through GitHub OIDC trusted publishing.
- Package metadata, `make build-release`, and a release guide.

### Improved

- Moved the README quick start into the CLI guide; the README links to deployment
  and usage instructions.
