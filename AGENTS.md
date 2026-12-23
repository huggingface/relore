# AGENTS.md: working in `relore`

`relore` indexes a repository's issue and pull-request history into Postgres and serves it
to coding agents and people. `relored` is the daemon (ingest, API, web page); `relore` is
the client.

Code and tests cite `section N` / `§N` of a design document kept outside this repository.
Without it, the tests and docstrings are the contract. How things work for users is in
[`docs/`](docs/).

## Commands

```bash
make install    # .venv (Python 3.10+) + editable install with all extras
make format     # ruff format + ruff check --fix
make check      # lint + tests; run before you commit

docker run -d --name relore-pg -e POSTGRES_PASSWORD=test -e POSTGRES_DB=relore_test \
  -p 55432:5432 pgvector/pgvector:pg16
RELORE_TEST_POSTGRES_URL=postgresql://postgres:test@127.0.0.1:55432/relore_test make test
```

Without Postgres, half of the store and search tests skip. CI fails if they do, so run them
before changing anything in `store/` or `search/`. Ruff is the only linter; ignore type
checker output. Unset `RELORE_REPO` and `RELORE_API` when you run the tests.

To run a local index, see [`docs/operations.md`](docs/operations.md). Set `RELORE_API` for
the client: its default is the production daemon.

## Layout

| Path | Holds |
| --- | --- |
| `relore/github/` | REST and GraphQL clients, bulk walks, per-thread fetch |
| `relore/ingest/` | normalize, chunk, extract, index, and the poll/backfill/sample/sweep passes |
| `relore/store/` | schema, migrations, repository; `dialect.py` |
| `relore/search/` | query vocabulary and caps, a backend per dialect, expansion, ranking |
| `relore/api/` | routes, response scrub, tokens, web page |
| `relore/code/` | definitions, references and repo map; used by both binaries |
| `relore/security/` | untrusted-content envelope, secret redaction |
| `relore/render.py` | dicts to text, for the CLI and the page |
| `relore/guidance.py` | the text that describes the verbs, for `--help` and the page |
| `relore/bench/`, `benchmarks/` | the search benchmark and its frozen example sets |

Conventions of one particular project belong in an extension, not in core.

## The four invariants

Each has a test. If you have to weaken the test, you are breaking the property.

1. **The client cannot reach the index.** `relore.cli`, `relore.code` and `relore.render`
   import no database driver, web server, GitHub client or ML package, not even through a
   parent package's `__init__`. A verb whose extra is missing prints an install hint, never
   an `ImportError`. → `tests/unit/test_module_boundary.py`
2. **No source code in the database, and no API response returns any.** Code verbs read a
   git checkout and answer with locations.
3. **No agent conclusion becomes evidence.** There is no write verb, and the API's database
   connection is read-only. `POST /api/v1/label` only appends to a file that nothing
   retrieves. Machine-authored documents are excluded from results unless
   `trust=machine` is asked for.
4. **Retrieved text is untrusted.** Secrets are redacted at ingest. Responses are scrubbed
   first and enveloped last: the other order strips our own markers. Every line of somebody
   else's text is prefixed with `>`, so an unmarked line is always ours. A new field that
   carries such text must be quoted when rendered.

## One version, both ends

`__version__` in `relore/__init__.py` is the compatibility contract. The daemon answers 426
to a client of any other version.

- **A pull request does not bump it.** Say what clients will see in the description.
- **The bump and the deploy are one operation**, done at release. A bump on `main` that is
  not deployed locks out every fresh install.
- The bump also updates the `relore status` samples in `docs/cli.md` and
  `docs/how-search-works.md`; a test checks.

See [`docs/release.md`](docs/release.md).

## Rules for output

- **Say what is missing.** A verb that filters or truncates reports `returned` and `total`
  and names what it left out, in text and in `--json`. A cut list must never read as "not
  in there".
- **Empty is exit 0, not an error.** But a daemon that is down, a missing extra or an
  unindexed repository must never look like an empty result.
- **Caps are the contract**: `search` 10 hits, `thread` 10 comments. Clients may ask for
  less. Give a way to reach the rest (`--outline`, `--after`, `--comment`) rather than
  raising a cap.
- **Show a date next to an age** in `--json`, so callers can cite it.
- Every output line costs the caller tokens. Do not repeat per row what the page says once.

## Traps

**Storage**
- Only `store/dialect.py` and the migrations may branch on the dialect. Search has one
  backend class per dialect.
  → `tests/unit/test_no_dialect_leak.py`
- SQLite is for tests and laptops. Never tune ranking or run the benchmark on it: it scores
  with a different engine.
- Set timestamps in Python as aware UTC. Integer keys need the SQLite variant.
- A new derived column stays null until `relored derive` runs, so the deploy alone does not
  ship it. List it in `repository.DERIVED_COLUMNS`, or reconciling reports "unchanged".
- `trust` depends on `relored authority`. Until it runs on a new repository, maintainers
  read as `reported` and the `authoritative` tier is empty.

**GitHub API**
- `page=N` fails past about page 100: follow `Link: rel="next"`, with `params=None`.
- `/issues/comments` stops at 30,000 items: chain on the last `created_at`.
- `/pulls/comments` times out at `per_page=100`: use 50.
- Reviews have no repository-wide endpoint: batch them over GraphQL. Its lists can hold
  null entries.
- Retry dropped connections as well as 5xx.

**Ingest**
- The high-water mark moves only past committed threads and stops at the first failure.
  `sample` keeps its own marks and must never move the shared `threads` mark.
- `since` on a bulk walk filters comments, not threads, so it leaves holes in old threads.
  Use `sample` for a time window.
- A thread fetch prunes staged comments that are gone upstream, but only for the object
  types it re-read.
- Extract signals from `documents`, never `raw_objects`, which is not redacted, and in the
  same transaction.
- Normalize an error the same way when storing it and when querying it
  (`extract.error_query_form`).

**Search**
- Filters AND, scoring ORs. Inside one thread `--focus` orders comments; it never empties
  the page.
- Apply the per-thread cap in SQL, before the limit.
- Recall alone hides wasted slots: read the actual results too. Measurements and what was
  already tried are in [`docs/ranking.md`](docs/ranking.md).

**Serving**
- The health probe (`/healthz`) and `/metrics` do no database work.

## Not doing

An agent write path, a code table, LLM-written summaries, an MCP server, or an index
committed into the indexed repository. Each was decided against for a reason; open an issue
with new evidence first.

## Tests

- Name the failure, not the function.
- Re-indexing an unchanged fixture must write nothing. Keep that assertion.
- Integration tests use `tests/fixtures/fake_github.py`, which runs the real client. Do not
  mock the client.
- Frozen benchmark sets take no new labels; start a new file.
- Docs are tested: `test_prose_surfaces.py` checks that every page names every verb and
  that examples of repository verbs carry `--repo`.

## Writing

Keep commit messages, docs and comments short. Commit messages say what changed, without a
`Co-Authored-By` trailer. Put the reasoning in a docstring next to the code. Add an entry
under `[Unreleased]` in `CHANGELOG.md` for anything users will notice.
