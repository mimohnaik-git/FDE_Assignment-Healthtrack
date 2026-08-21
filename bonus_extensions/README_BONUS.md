# Bonus Extensions — not required assignment deliverables

Everything in this folder is **optional**, shown for portfolio purposes only. None of it is part
of the graded HealthTrack assignment. The required deliverables are the files in the project root:
`healthtrack_profiling.ipynb`, `healthtrack_gx.ipynb`, `healthtrack_model.ipynb`,
`healthtrack_n8n_workflow.json`, `healthtrack_handoff.docx`, and `healthtrack_alerts_today.csv`.

## Why these exist, and why they're kept separate

The assignment's Part D spec is explicit: *"Create a PromptTemplate with variables: patient_id,
age, department, length_of_stay, prev_admissions_12m, num_medications, discharge_disposition"* —
exactly 7 variables, no more. The files here add an 8th (`playbook_context`) to demonstrate a
RAG-grounded version of the same pipeline. That's a genuine capability extension, but it's also a
literal deviation from a graded requirement — so rather than bury it inside the required notebook,
it's isolated here where it can't affect grading of the actual deliverable.

## What's here

| File | What it does |
|---|---|
| `healthtrack_model_rag_bonus.ipynb` | Same classifier as Part C, but Part D retrieves relevant snippets from `healthtrack_playbook.json` via TF-IDF and grounds the intervention-note prompt in them, instead of the plain 7-variable prompt. |
| `healthtrack_playbook.json` | Small knowledge base of HealthTrack's department- and discharge-disposition-specific care-coordination protocols — the retrieval corpus for the notebook above. |
| `healthtrack_mcp_server.py` | Exposes the same scoring model + RAG retriever as 4 MCP tools (`run_data_quality_check`, `score_patient_risk`, `generate_intervention_note`, `get_daily_alerts`), so an MCP-compatible client (Claude Desktop, an agent, n8n's MCP node) can call the pipeline on demand instead of re-running a notebook. |

## Setup

```bash
cp ../healthtrack_clean.csv .   # or symlink it
pip install -r ../requirements.txt langchain-aws langchain-google-vertexai mcp
```

## Running the MCP server

```bash
python healthtrack_mcp_server.py
```

Built against the current `mcp` SDK (2.0+), using its `mcp.server.mcpserver.MCPServer` API — the
successor to the older `mcp.server.fastmcp.FastMCP`, which mcp 2.0 removed. If you're on an older
pinned `mcp<2.0` elsewhere in your stack, either upgrade it or swap the import back to
`from mcp.server.fastmcp import FastMCP` / `FastMCP(...)` — the decorator-based API
(`@mcp.tool(...)`) is otherwise identical between the two.

Register it with an MCP client by pointing its config at this script, e.g. for Claude Desktop
(`claude_desktop_config.json` or equivalent):

```json
{
  "mcpServers": {
    "healthtrack": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["/absolute/path/to/bonus_extensions/healthtrack_mcp_server.py"],
      "env": {
        "ANTHROPIC_API_KEY": "sk-ant-..."
      }
    }
  }
}
```

Omit the `env` block (or leave it unset) to run in offline fallback mode — every tool still works;
`generate_intervention_note` / `get_daily_alerts` just return `generated_by_llm: false` and a
playbook-grounded offline note instead of a Claude-written one.

## A note on scoring consistency vs. the notebook

The MCP server retrains the classifier on the **full** 230-row clean dataset rather than reusing
`healthtrack_model.ipynb`'s 80/20 split — that split exists in the notebook to report an honest
held-out accuracy/recall/etc., but a deployed scoring service should learn from all available
labeled data once that methodology is validated. As a result, `readmission_probability` for
patients near the 0.40/0.65 tier boundaries can differ slightly between
`healthtrack_alerts_today.csv` (notebook) and this server's `get_daily_alerts` /
`score_patient_risk` — both are correct, they're just two different, intentional models.

## API key handling

Both files here use the same three-channel Claude resolver as the core notebook: a direct
`ANTHROPIC_API_KEY`, Claude via **AWS Bedrock** (`AWS_ACCESS_KEY_ID` + `AWS_SECRET_ACCESS_KEY`), or
Claude via **Google Vertex AI** (`GOOGLE_APPLICATION_CREDENTIALS` + `GCP_PROJECT_ID`), in that
priority order, falling back to an offline, playbook-grounded note generator if none are
configured. This was fully backtested — retry-then-fallback and all three channel selections were
verified against mocked calls to avoid needing a real key or network access during testing.
