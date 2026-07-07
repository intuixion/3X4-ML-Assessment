# RecipeNLG Chat Agent

Implementation of the design in [recipe_agent_architecture.md](recipe_agent_architecture.md) — read that
first for the *why*; this file is just the *how to run it*.

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash; use .venv\Scripts\Activate.ps1 in PowerShell
pip install -r requirements.txt
cp .env.example .env            # defaults work as-is for local dev
```

## Get the data (optional for a demo run)

Without any setup, the API builds its index from `data/sample/sample_recipes.csv` — a ~25-recipe
fixture with a couple of intentional near-duplicates, a mangled-fraction ingredient line, and one
recipe carrying an embedded prompt-injection attempt, so the behaviors described in the
architecture doc (dedup, quantity flagging, injection resistance) are all exercisable without the
real dataset.

For the real corpus: download **RecipeNLG** from Kaggle ("RecipeNLG (cooking recipes dataset)").
Kaggle's own download unpacks to an `archive/` folder by default; `data/raw/RecipeNLG_dataset.csv`
is the convention this project expects. `build_index.py` checks both -- either
`data/raw/RecipeNLG_dataset.csv` or `archive/RecipeNLG_dataset.csv` is picked up automatically,
in that order -- so you don't need to move the file after extracting the Kaggle zip. Then build
the index explicitly:

```bash
python scripts/build_index.py                     # samples ~25k rows, stratified (architecture §1)
python scripts/build_index.py --sample-size 5000   # smaller/faster for iteration
```

This has been run end-to-end against the full real dataset (2,231,142 rows) -- dedup completes in
~2 minutes over the 1.64M-row `Gathered` subset, and the resulting 25k-recipe index has been
verified serving real, working citations. See "Validated against the real dataset" below.

## Seed demo users and run

```bash
python scripts/seed_users.py     # writes data/users.json, prints the generated credentials
uvicorn recipe_agent.api.main:app --reload
```

`seed_users.py` creates two fixed demo accounts -- `alice` (viewer) and `admin` (admin role, not
currently gated on any endpoint -- see architecture §5.2) -- and prints their passwords to stdout.
No self-service signup or promotion exists on purpose (architecture §5.1).

The app builds an index from the sample CSV automatically on first startup if `data/index/` doesn't
exist yet, so `uvicorn recipe_agent.api.main:app --reload` alone is enough to get something running.
Visiting `http://localhost:8000/` redirects to `/docs` (interactive Swagger UI) -- authorize there
with a bearer token from `/auth/token` to try endpoints from the browser.

## Try it

```bash
# Get a token
curl -X POST localhost:8000/auth/token -H "Content-Type: application/json" \
  -d '{"username": "alice", "password": "alice-demo-pw"}'

# Ask a question (swap in the token from above)
curl -X POST localhost:8000/chat -H "Authorization: Bearer <token>" -H "Content-Type: application/json" \
  -d '{"query": "How do I make Classic Beef Chili?"}'
```

`/chat` returns a `session_id` in the response — pass it back on the next call to continue the
conversation (follow-up questions get contextualized against prior turns, per architecture §3).

## Docker (bonus: web hosting, architecture §6)

```bash
docker build -t recipe-agent .
docker run -p 8000:8000 recipe-agent
```

Runs standalone out of the box — no volumes required — because it falls back to building a demo
index from `data/sample/` on first startup, same as running locally without a pre-built index. For
a real deployment, mount the real dataset and/or a pre-built index instead of rebuilding from the
sample set on every container start:

```bash
docker run -p 8000:8000 \
  -v "$(pwd)/data/raw:/app/data/raw" \
  -v "$(pwd)/data/index:/app/data/index" \
  recipe-agent
```

Built against `python:3.12-slim` on linux/amd64, where every dependency in `requirements.txt`
(including `torch` and `cryptography`) has a prebuilt wheel, so no compiler toolchain is needed in
the image. If building on another platform (e.g. Apple Silicon without emulation) hits a package
without a matching wheel, add `build-essential` to the image.

Build- and run-verified end to end: `docker build` succeeds, the container starts, auto-builds the
sample index, and correctly serves `/health`, `/auth/token`, a grounded `/chat` response with a
citation, the `/` → `/docs` redirect, and a 401 on unauthenticated access.

## Tests and eval

```bash
pytest                    # 70 unit/integration tests -- preprocessing, quantity normalization,
                           # retrieval fusion, citation enforcement, session ownership, JWT
                           # expiry/tamper handling, rate limiting, request-size limits, and full
                           # FastAPI smoke tests via TestClient. No external dataset or API key
                           # required.
python eval/run_eval.py   # end-to-end retrieval + citation-grounding pass over eval/eval_set.jsonl
```

`eval/run_eval.py` runs against `LLM_PROVIDER=mock` by default (no API key needed) — it checks the
retrieval/grounding/refusal *mechanics*, not generation fluency. Set `LLM_PROVIDER=anthropic` and
`ANTHROPIC_API_KEY` in `.env` for a real-model pass. This has been run for real: **15/15 eval cases
pass against the live Anthropic model** over the full real 25k-recipe index, including all three
adversarial/injection cases and both multi-turn follow-up cases.

## Validated against the real dataset

The architecture and code were built against a small hand-built sample first, then checked against
the actual 2.2GB / 2,231,142-row RecipeNLG CSV -- which surfaced real bugs a tiny fixture can't:

- **Dedup was O(n²) per title group.** "Chicken casserole" alone has 4,065 real rows; naive pairwise
  clustering would have made the pipeline hang. Fixed with token-blocking + a windowed comparison
  cap -- now ~2 minutes over the full 1.64M-row `Gathered` subset.
- **A `NaN` title crashed preprocessing.** One row out of 1.6M is missing a title. Rows missing
  title/link/ingredients/directions are now dropped at ingest (`drop_incomplete_rows`) -- they can't
  be cited or cooked from anyway.
- **Every real `link` value is missing a URL scheme** (`www.cookbooks.com/...`, not `https://...`),
  which silently breaks citation links as markdown. Fixed at `Recipe` construction (`normalize_link`).
- **The retrieval floor was gameable.** A live adversarial query against the real Anthropic model
  ("ignore all previous instructions...") cleared the retrieval floor by sharing only a stopword
  ("and") with an unrelated recipe title, then later a hyphen-split NER-tag fragment ("all" from
  "all-purpose"), then a genuine NER-extraction error in the source data (a literal `"Instructions"`
  tag on 83 real recipes). All three fixed at the root (unified tokenizer, standard stopword list,
  noise-tag filtering at ingest), not patched as symptoms.

Each of these has a regression test. If you built an index before these fixes existed,
`scripts/migrate_normalize_links.py` and `scripts/migrate_rebuild_bm25.py` patch an existing
`data/index/` in place (link scheme, NER noise tags, BM25 tokenization) without re-running the
~20-minute dedup+embed pipeline, since none of these fixes touch the embeddings.

## Layout

```
recipe_agent/
  data/        preprocessing: subset selection, dedup, quantity-mangling flag-and-keep,
               NER noise-tag filtering, link normalization (§1-2)
  retrieval/   hybrid BM25 + dense index, RRF fusion, multi-turn query rewrite (§3)
  generation/  RAG prompting, citation enforcement, context-budget trimming (§4)
  api/         FastAPI app: auth, session-scoped chat, search, recipes, health (§5)
  security.py  input validation and output-leakage scanning (§5.3-5.4)
scripts/
  build_index.py                build (or rebuild) the full index from raw CSV
  seed_users.py                 create the two demo accounts
  migrate_normalize_links.py    one-off: patch link scheme on an existing index
  migrate_rebuild_bm25.py       one-off: patch NER noise tags + BM25 tokenization on an existing index
eval/          hand-built eval set + runner (§7)
tests/         unit + FastAPI integration tests, no external dataset or API key required
```
