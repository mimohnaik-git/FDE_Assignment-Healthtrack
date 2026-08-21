# HealthTrack — 30-Day Readmission Risk Pipeline

FDE Masterclass, Assignment 1. Profiles a hospital discharge export, gates it on data quality,
trains a readmission-risk classifier, generates intervention notes for High-risk patients via the
Claude API, and automates the daily alert workflow through n8n.

![HealthTrack readmission risk alert architecture](healthtrack_architecture_diagram.svg)

## Required deliverables (project root)

| File | Part | What it does |
|---|---|---|
| `healthtrack_profiling.ipynb` | A | `ydata-profiling` audit of the raw export; quantifies the 3 known data issues in an "Audit Findings" cell. |
| `healthtrack_profile.html` | A | Rendered profiling report. |
| `healthtrack_gx.ipynb` | B | Great Expectations checkpoint — 5 data-quality rules with clinical rationale comments. |
| `healthtrack_gx_report.html` | B | Rendered Data Docs validation report. |
| `healthtrack_model.ipynb` | C+D | Trains a `GradientBoostingClassifier`, scores every patient, and generates a Claude-written intervention note for every High-risk patient using the exact 7-variable `PromptTemplate` the spec calls for. |
| `healthtrack_alerts_today.csv` | D | Output: today's High-risk patients + intervention notes (7 columns, per spec). |
| `healthtrack_n8n_workflow.json` | E | Daily 07:30 workflow: fetch → data-quality gate → branch → Slack digest + per-patient URGENT loop, or Claude-summarized failure alert. |
| `healthtrack_handoff.docx` | F | One-page, jargon-free stakeholder handoff (verified to fit exactly one printed page). |
| `healthtrack_architecture_diagram.svg` | — | End-to-end architecture: ML pipeline → daily alert workflow → care team, referenced above. |
| `requirements.txt` | — | Pinned dependencies for everything above. |

`bonus_extensions/` contains an optional RAG-grounded variant and an MCP server — **not** required
deliverables. See `bonus_extensions/README_BONUS.md` for what's there and why it's kept separate.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Copy `healthtrack_raw.csv` and `healthtrack_clean.csv` into the project root (the source datasets
provided with the assignment; not committed to this repo — see `.gitignore`).

## Running the notebooks

```bash
jupyter nbconvert --to notebook --execute --inplace healthtrack_profiling.ipynb
jupyter nbconvert --to notebook --execute --inplace healthtrack_gx.ipynb
jupyter nbconvert --to notebook --execute --inplace healthtrack_model.ipynb
```

`healthtrack_model.ipynb` runs completely offline by default (no credentials needed) — it uses a
rule-based fallback note generator so the notebook always completes. To get live, Claude-written
notes, configure **one** of these three enterprise access channels before launching Jupyter (first
one found wins):

```bash
# 1. Direct Anthropic API
export ANTHROPIC_API_KEY=sk-ant-...

# 2. Claude via AWS Bedrock
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
export AWS_REGION=us-east-1                      # optional, defaults to us-east-1
export CLAUDE_BEDROCK_MODEL_ID=global.anthropic.claude-sonnet-5   # optional override

# 3. Claude via Google Vertex AI
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
export GCP_PROJECT_ID=your-gcp-project
export GCP_REGION=us-east5                       # optional, defaults to us-east5
export CLAUDE_VERTEX_MODEL=claude-sonnet-5   # optional override
```

**Why three channels, not just one API key:** HealthTrack is a hospital. A real deployment would
almost certainly run through whichever channel its HIPAA Business Associate Agreement (BAA)
covers — direct Anthropic, AWS Bedrock, or Google Vertex AI are all officially supported, BAA-
eligible ways to run Claude, so "any enterprise key" means supporting whichever one the client
actually has, not assuming a specific vendor relationship. All three are genuinely **the Claude
API** the assignment specifies — just reached through different procurement paths. If none are
configured, the notebook prompts for a direct key at runtime, or falls back to an offline note
generator so it still completes.

This was backtested with all three channels using mocked calls (see the "Backtest notes" section
below) since no live credentials were available in the build environment.

## n8n workflow — design notes

The workflow expects to fetch a discharge feed that **already carries this morning's risk_tier /
alert_priority / intervention_note** — i.e., the output of `healthtrack_model.ipynb` (or the MCP
server's `get_daily_alerts` tool in `bonus_extensions/`), run on a schedule shortly before this
workflow fires. The Code node's only job is the Part B data-quality gate plus a tally for the
Slack digest — it does not re-score patients. An earlier draft of this workflow embedded a
second, shadow scoring model directly in the Code node; that was scope creep beyond what Node 3's
spec asks for, and bad practice besides (two copies of "the model" that can silently drift apart).
It's been removed — the model lives in exactly one place.

The Code node's CSV parser is quote-aware (handles the commas embedded inside
`intervention_note`) — a naive `split(",")` silently corrupts every column after the first comma
inside a quoted field. This was caught by actually executing the node's JavaScript in Node.js
against a synthetic feed, not just eyeballing it (see "Backtest notes").

`Loop Over Items` is used before the per-patient Slack call specifically because n8n's own docs
name "avoiding rate limiting" as a canonical use case for that node — batching the URGENT-patient
Slack calls one at a time avoids hitting Slack's API rate limit, and the loop-back wiring (output 0
= done, output 1 = loop, verified against n8n's own documented example) was confirmed correct.

## Notes on the classifier

- `GradientBoostingClassifier(n_estimators=100, random_state=42)` on the 230-row cleaned dataset,
  80/20 stratified split.
- Optimizing for **recall** is the right call clinically: a missed High-risk patient costs a real
  readmission and a CMS penalty; a false alarm just costs a coordinator a phone call.
- Risk tiers: High ≥ 0.65, Medium 0.40–0.64, Low < 0.40. `alert_priority` is `URGENT` when High
  risk and ≥2 prior admissions in the last 12 months, else `STANDARD`.

## Backtest notes

Everything above was re-executed end to end from a clean directory before packaging, twice — once
after the initial build, and again after a full architecture-currency audit:
- All 4 notebooks (3 core + 1 bonus) run with 0 errors on every pass.
- The 3-channel Claude resolver's priority order (Anthropic → Bedrock → Vertex → offline) was
  unit-tested directly, and each of the three LangChain classes was confirmed to instantiate with
  the correct model ID / region — no live network calls were made since no real credentials were
  available in the build environment.
- The retry-then-fallback path was tested with a deliberately failing mock LLM call: 3 attempts,
  then a graceful, clearly-labeled offline note.
- All 3 JavaScript nodes in the n8n workflow (`Data Quality Gate`, `Build Claude Request`) were
  extracted and run directly in Node.js against synthetic feeds — including one with injected data
  issues to confirm the `BLOCKED` path, and one clean to confirm the `OK` path. This caught and
  fixed the CSV quoting bug mentioned above.
- **Currency audit:** found and fixed a hallucinated/stale Claude model string
  (`claude-sonnet-4-6`) used across the notebook, n8n workflow, and MCP server. Verified via search
  that Claude's 5-series models use `claude-sonnet-5` with no dated snapshot suffix (unlike older
  Claude 3.x IDs), confirmed the correct Bedrock (`global.anthropic.claude-sonnet-5`) and Vertex
  (`claude-sonnet-5`) equivalents from multiple independent sources, and re-ran the resolver tests
  above against the corrected strings. Also found and fixed two stale n8n node versions
  (`scheduleTrigger` → v1.2, `if` → v2.2 with the current `conditions.options.version: 3` field)
  against n8n's own current docs/examples, and migrated the bonus MCP server off a pinned,
  soon-to-be-legacy `mcp<2.0` dependency onto the current `mcp` 2.0 SDK's native API.

## License / data note

`healthtrack_raw.csv` and `healthtrack_clean.csv` contain synthetic patient data generated for
this coursework and are intentionally excluded from version control — see `.gitignore`. Add your
own copies locally before running anything.
