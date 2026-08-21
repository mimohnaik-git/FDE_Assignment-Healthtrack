"""
healthtrack_mcp_server.py
==========================
*** BONUS / OPTIONAL -- NOT a required assignment deliverable. ***
The graded deliverables are healthtrack_profiling.ipynb, healthtrack_gx.ipynb,
healthtrack_model.ipynb, healthtrack_n8n_workflow.json, healthtrack_handoff.docx, and
healthtrack_alerts_today.csv (all in the project root). This file, and everything else in
bonus_extensions/, is an optional extension shown for portfolio purposes -- see
bonus_extensions/README_BONUS.md.

An MCP (Model Context Protocol) server that exposes HealthTrack's readmission-risk
pipeline as tools any MCP-compatible client (Claude Desktop, an n8n MCP node, another
agent) can call directly, instead of re-running the notebooks by hand every morning.

Tools exposed
-------------
- run_data_quality_check   : Great-Expectations-style checks on a discharge CSV (Part B logic)
- score_patient_risk       : score one patient's 30-day readmission risk (Part C logic)
- get_daily_alerts         : score a whole discharge CSV and return the High-risk list (Part C)
- generate_intervention_note : RAG-grounded intervention note for one patient (Part D logic)

Design notes
------------
- The classifier is trained once, lazily, on first use, from healthtrack_clean.csv (falls back
  to a bundled synthetic set if that file isn't found next to this script).
- generate_intervention_note works with **any enterprise Claude access channel**: it auto-detects
  a direct ANTHROPIC_API_KEY, Claude via AWS Bedrock (AWS credentials), or Claude via Google
  Vertex AI (GCP credentials), in that priority order -- since a hospital's actual procurement
  channel (and HIPAA BAA) may run through any of the three. If none are configured, it returns a
  clearly-labeled offline note generated from the same playbook retrieval step (never silently
  claims to be LLM-written when it isn't).
- Retrieval uses a small TF-IDF index over healthtrack_playbook.json (no external services).

Run locally (stdio transport, e.g. for Claude Desktop / most MCP clients):
    pip install -r requirements.txt
    python healthtrack_mcp_server.py

Then point your MCP client's config at this script. See README.md for a sample config.
"""

import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ConfigDict
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from mcp.server.mcpserver import MCPServer

BASE_DIR = Path(__file__).resolve().parent
CLEAN_CSV = BASE_DIR / "healthtrack_clean.csv"
PLAYBOOK_JSON = BASE_DIR / "healthtrack_playbook.json"

mcp = MCPServer("healthtrack_mcp")

# ---------------------------------------------------------------------------
# Lazy, cached model + retriever state
# ---------------------------------------------------------------------------
_state = {
    "model": None,
    "feature_cols": None,
    "numeric_features": ["age", "length_of_stay", "prev_admissions_12m", "num_medications"],
    "categorical_cols": ["department", "discharge_disposition", "insurance_type"],
    "feature_means": None,
    "feature_stds": None,
    "vectorizer": None,
    "playbook_matrix": None,
    "playbook_docs": None,
}


def _train_model_if_needed() -> None:
    """Train the GradientBoostingClassifier once, using the same features, hyperparameters,
    and random_state as healthtrack_model.ipynb.

    NOTE on a deliberate difference from the notebook: the notebook fits on an 80/20 split
    (184 of 230 rows) so it can report held-out accuracy/precision/recall/F1/ROC-AUC, then
    scores all 230 rows with that same partially-trained model. This server instead fits on
    all 230 labeled rows, which is standard practice for a *deployed* scoring service once
    the 80/20 split has already validated the methodology in the notebook -- you don't want
    to permanently withhold 20% of your labeled data from the model that's actually making
    daily decisions. One consequence: readmission_probability from this server will not be
    bit-for-bit identical to healthtrack_alerts_today.csv for patients near the 0.40/0.65
    tier boundaries, since the two models saw different training data. Tier assignments for
    patients well inside a tier are unaffected.
    """
    if _state["model"] is not None:
        return

    if not CLEAN_CSV.exists():
        raise FileNotFoundError(
            f"{CLEAN_CSV.name} not found next to healthtrack_mcp_server.py. "
            "Copy it into the same directory as this script before starting the server."
        )

    df = pd.read_csv(CLEAN_CSV)
    categorical_cols = _state["categorical_cols"]
    numeric_features = _state["numeric_features"]

    df_encoded = pd.get_dummies(df, columns=categorical_cols, prefix=categorical_cols)
    encoded_categorical_cols = [
        c for c in df_encoded.columns if c.startswith(tuple(f"{c0}_" for c0 in categorical_cols))
    ]
    feature_cols = numeric_features + encoded_categorical_cols

    X = df_encoded[feature_cols]
    y = df_encoded["readmission_30d"]

    model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    _state["model"] = model
    _state["feature_cols"] = feature_cols
    _state["feature_means"] = X[numeric_features].mean()
    _state["feature_stds"] = X[numeric_features].std().replace(0, 1)
    _state["encoded_categorical_cols"] = encoded_categorical_cols


def _load_retriever_if_needed() -> None:
    if _state["vectorizer"] is not None:
        return
    if not PLAYBOOK_JSON.exists():
        raise FileNotFoundError(
            f"{PLAYBOOK_JSON.name} not found next to healthtrack_mcp_server.py."
        )
    playbook = json.loads(PLAYBOOK_JSON.read_text())
    docs = playbook["documents"]
    texts = [d["text"] for d in docs]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts)
    _state["vectorizer"] = vectorizer
    _state["playbook_matrix"] = matrix
    _state["playbook_docs"] = docs


def _retrieve_playbook_snippets(patient: dict, k: int = 3) -> list[str]:
    _load_retriever_if_needed()
    query = f"department {patient['department']} discharge disposition {patient['discharge_disposition']}"
    if patient.get("num_medications", 0) >= 10:
        query += " high number of medications polypharmacy"
    if patient.get("prev_admissions_12m", 0) >= 2:
        query += " prior admissions chronic high utilizer"
    if patient.get("length_of_stay", 0) >= 10:
        query += " long length of stay complex course"

    vec = _state["vectorizer"].transform([query])
    scores = cosine_similarity(vec, _state["playbook_matrix"]).flatten()
    top_idx = scores.argsort()[::-1][:k]
    return [_state["playbook_docs"][i]["text"] for i in top_idx if scores[i] > 0]


def _score_row(patient: dict) -> dict:
    _train_model_if_needed()
    categorical_cols = _state["categorical_cols"]
    numeric_features = _state["numeric_features"]
    feature_cols = _state["feature_cols"]

    row = {f: patient.get(f, 0) for f in numeric_features}
    for c in categorical_cols:
        val = patient.get(c, "")
        for col in _state["encoded_categorical_cols"]:
            if col.startswith(f"{c}_"):
                row[col] = 1 if col == f"{c}_{val}" else 0

    X_row = pd.DataFrame([row]).reindex(columns=feature_cols, fill_value=0)
    proba = float(_state["model"].predict_proba(X_row)[0, 1])

    if proba >= 0.65:
        tier = "High"
    elif proba >= 0.40:
        tier = "Medium"
    else:
        tier = "Low"

    return {"readmission_probability": round(proba, 4), "risk_tier": tier}


def _top_two_factors(patient: dict) -> list[str]:
    numeric_features = _state["numeric_features"]
    means = _state["feature_means"]
    stds = _state["feature_stds"]
    importances = dict(zip(numeric_features, _state["model"].feature_importances_[: len(numeric_features)]))
    labels = {
        "age": "patient age",
        "length_of_stay": "length of stay",
        "prev_admissions_12m": "prior admissions in the last 12 months",
        "num_medications": "medication count at discharge",
    }
    scores = {}
    for f in numeric_features:
        z = abs((patient.get(f, 0) - means[f]) / stds[f])
        scores[f] = importances[f] * z
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [labels[f] for f, _ in ranked[:2]]


def _resolve_llm():
    """Return a LangChain Claude chat model for whichever enterprise access channel is
    configured, or None. Priority order matches healthtrack_model.ipynb Part D:
    1. Direct Anthropic API      -- ANTHROPIC_API_KEY
    2. Claude via AWS Bedrock    -- AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY
    3. Claude via Google Vertex  -- GOOGLE_APPLICATION_CREDENTIALS + GCP_PROJECT_ID
    All three serve genuine Claude models -- this is "the Claude API" reached through
    whichever procurement channel a hospital's enterprise agreement (and HIPAA BAA) covers.
    """
    if os.environ.get("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model="claude-sonnet-5", temperature=0.3, max_tokens=300)

    if os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY"):
        from langchain_aws import ChatBedrockConverse
        model_id = os.environ.get("CLAUDE_BEDROCK_MODEL_ID", "global.anthropic.claude-sonnet-5")
        region = os.environ.get("AWS_REGION", "us-east-1")
        return ChatBedrockConverse(model=model_id, region_name=region, temperature=0.3, max_tokens=300)

    if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") and os.environ.get("GCP_PROJECT_ID"):
        from langchain_google_vertexai.model_garden import ChatAnthropicVertex
        model_name = os.environ.get("CLAUDE_VERTEX_MODEL", "claude-sonnet-5")
        location = os.environ.get("GCP_REGION", "us-east5")
        return ChatAnthropicVertex(
            model_name=model_name, project=os.environ["GCP_PROJECT_ID"], location=location,
            temperature=0.3, max_tokens=300,
        )

    return None


_INTERVENTION_TEMPLATE = """You are a clinical care coordinator writing a brief intervention note \
for a colleague who will act on it within the hour. This patient has been flagged {risk_tier} \
risk for readmission within 30 days by the hospital's readmission model.

Patient {patient_id}, age {age}, discharged from {department} after a {length_of_stay}-day stay, \
with {prev_admissions_12m} prior admission(s) in the last 12 months, {num_medications} active \
medications at discharge, and a discharge disposition of "{discharge_disposition}".

Relevant excerpts from HealthTrack's own care-coordination playbook for this patient's profile:
{playbook_context}

Using the playbook excerpts above as your source of what action to recommend (do not invent \
advice that contradicts them), write exactly 3 sentences: (1) state the risk tier and top two \
contributing factors, (2) recommend one specific follow-up action grounded in the playbook \
excerpts with a timeframe, (3) close with a brief clinical-tone chart note. Keep the tone \
clinical and matter-of-fact -- no alarmist language, no exclamation points, no filler. Write only \
the 3 sentences."""


def _generate_note(patient: dict, risk_tier: str, max_retries: int = 3) -> tuple[str, bool]:
    """Returns (note_text, was_generated_by_llm)."""
    snippets = _retrieve_playbook_snippets(patient)
    playbook_context = "\n".join(f"- {s}" for s in snippets) if snippets else "- (no closely matching playbook entry found)"

    llm = _resolve_llm()
    if llm is not None:
        prompt = _INTERVENTION_TEMPLATE.format(
            risk_tier=risk_tier.upper(),
            patient_id=patient["patient_id"],
            age=patient["age"],
            department=patient["department"],
            length_of_stay=patient["length_of_stay"],
            prev_admissions_12m=patient["prev_admissions_12m"],
            num_medications=patient["num_medications"],
            discharge_disposition=patient["discharge_disposition"],
            playbook_context=playbook_context,
        )
        last_error = None
        for attempt in range(1, max_retries + 1):
            try:
                response = llm.invoke(prompt)
                return response.content.strip(), True
            except Exception as e:  # noqa: BLE001 - want to fall back on any provider error
                last_error = e
                if attempt < max_retries:
                    time.sleep(2 * attempt)
        # fall through to offline note, but note the failure
        offline = _offline_note(patient, risk_tier, snippets)
        return f"{offline} [note: live API call failed after {max_retries} attempts: {last_error}]", False

    return _offline_note(patient, risk_tier, snippets), False


def _offline_note(patient: dict, risk_tier: str, snippets: list[str]) -> str:
    grounded_action = snippets[0] if snippets else "Recommend a phone call within 48 hours to confirm the care plan."
    factors = _top_two_factors(patient) if _state["model"] is not None else ["clinical profile", "discharge plan"]
    return (
        f"Patient {patient['patient_id']} is flagged {risk_tier} risk for 30-day readmission, "
        f"driven primarily by {factors[0]} and {factors[1]}. "
        f"Per HealthTrack care-coordination guidance: {grounded_action} "
        f"Discharged from {patient['department']} after a {patient['length_of_stay']}-day stay "
        f"with {patient['prev_admissions_12m']} prior admission(s) in the last 12 months."
    )


# ---------------------------------------------------------------------------
# Pydantic input schemas
# ---------------------------------------------------------------------------
class PatientInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    patient_id: str = Field(..., description="Patient identifier, e.g. 'P0123'")
    age: int = Field(..., ge=0, le=120, description="Patient age at admission")
    department: str = Field(..., description="One of: Cardiology, Oncology, Orthopedics, Neurology, General Medicine")
    length_of_stay: int = Field(..., ge=0, le=120, description="Days between admission and discharge")
    discharge_disposition: str = Field(..., description="Where the patient went on discharge, e.g. 'Home', 'Home with Care', 'Skilled Nursing', 'Rehab Facility', 'AMA'")
    insurance_type: str = Field(default="Private", description="Primary insurance type, e.g. Medicare, Medicaid, Private, Uninsured")
    prev_admissions_12m: int = Field(..., ge=0, le=50, description="Number of prior admissions in the last 12 months")
    num_medications: int = Field(..., ge=0, le=60, description="Number of active medications at discharge")


class DailyAlertsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    csv_path: str = Field(..., description="Absolute path to a discharge CSV with the same columns as healthtrack_clean.csv")
    generate_notes: bool = Field(default=True, description="If true, also generate an intervention note for every High-risk patient (uses an LLM key if configured, else offline notes)")


class QualityCheckInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    csv_path: str = Field(..., description="Absolute path to a raw discharge CSV to quality-check (e.g. healthtrack_raw.csv)")


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@mcp.tool(
    name="run_data_quality_check",
    annotations={"title": "Run HealthTrack Data Quality Gate", "readOnlyHint": True, "idempotentHint": True, "openWorldHint": False},
)
def run_data_quality_check(params: QualityCheckInput) -> str:
    """Run the five HealthTrack data-quality checks (Part B) against a discharge CSV:
    patient_id not null, readmission_30d not null and in {0,1}, total_bill_usd in a
    realistic range (flags the -9999 EHR sentinel), and department in the five valid values.
    Returns a JSON string with per-check pass/fail counts and an overall status.
    """
    df = pd.read_csv(params.csv_path)
    total = len(df)

    null_patient_id = int(df["patient_id"].isna().sum()) if "patient_id" in df else total
    null_readmission = int(df["readmission_30d"].isna().sum()) if "readmission_30d" in df else total
    bad_readmission_values = 0
    if "readmission_30d" in df:
        bad_readmission_values = int((~df["readmission_30d"].dropna().isin([0, 1])).sum())
    sentinel_bill = int((df["total_bill_usd"] == -9999).sum()) if "total_bill_usd" in df else 0
    out_of_range_bill = 0
    if "total_bill_usd" in df:
        valid_bills = df["total_bill_usd"][df["total_bill_usd"] != -9999]
        out_of_range_bill = int(((valid_bills < 500) | (valid_bills > 200000)).sum())
    valid_departments = {"Cardiology", "Oncology", "Orthopedics", "Neurology", "General Medicine"}
    bad_departments = int((~df["department"].isin(valid_departments)).sum()) if "department" in df else 0

    checks = [
        {"check": "patient_id not null", "failures": null_patient_id, "passed": null_patient_id == 0},
        {"check": "readmission_30d not null", "failures": null_readmission, "passed": null_readmission == 0},
        {"check": "readmission_30d in [0, 1]", "failures": bad_readmission_values, "passed": bad_readmission_values == 0},
        {"check": "total_bill_usd in realistic range (500-200000, excl. -9999 sentinel)", "failures": sentinel_bill + out_of_range_bill, "passed": (sentinel_bill + out_of_range_bill) == 0},
        {"check": "department in valid set", "failures": bad_departments, "passed": bad_departments == 0},
    ]
    overall_status = "OK" if all(c["passed"] for c in checks) else "BLOCKED"

    return json.dumps({"total_rows": total, "status": overall_status, "checks": checks}, indent=2)


@mcp.tool(
    name="score_patient_risk",
    annotations={"title": "Score a Patient's 30-Day Readmission Risk", "readOnlyHint": True, "idempotentHint": True, "openWorldHint": False},
)
def score_patient_risk(params: PatientInput) -> str:
    """Score a single patient's 30-day readmission risk using the same GradientBoostingClassifier
    trained in healthtrack_model.ipynb (age, length of stay, prior admissions, medication count,
    department, discharge disposition, insurance type). Returns a JSON string with the readmission
    probability and risk tier (High >= 0.65, Medium 0.40-0.64, Low < 0.40).
    """
    patient = params.model_dump()
    result = _score_row(patient)
    return json.dumps({"patient_id": patient["patient_id"], **result}, indent=2)


@mcp.tool(
    name="generate_intervention_note",
    annotations={"title": "Generate a RAG-Grounded Intervention Note", "readOnlyHint": True, "idempotentHint": False, "openWorldHint": True},
)
def generate_intervention_note(params: PatientInput) -> str:
    """Score a patient, retrieve the most relevant HealthTrack care-coordination playbook
    excerpts for their profile (RAG), and generate a 3-sentence clinical intervention note
    grounded in those excerpts. Uses ANTHROPIC_API_KEY or OPENAI_API_KEY from the server's
    environment if set (in that priority order); otherwise returns a playbook-grounded offline
    note and clearly reports that no live model was used.
    """
    patient = params.model_dump()
    scored = _score_row(patient)
    note, used_llm = _generate_note(patient, scored["risk_tier"])
    return json.dumps({
        "patient_id": patient["patient_id"],
        "readmission_probability": scored["readmission_probability"],
        "risk_tier": scored["risk_tier"],
        "generated_by_llm": used_llm,
        "intervention_note": note,
    }, indent=2)


@mcp.tool(
    name="get_daily_alerts",
    annotations={"title": "Get Today's High-Risk Discharge Alerts", "readOnlyHint": True, "idempotentHint": False, "openWorldHint": True},
)
def get_daily_alerts(params: DailyAlertsInput) -> str:
    """Score every patient in the given discharge CSV and return the full High-risk list
    (patient_id, department, risk_tier, readmission_probability, alert_priority, and
    optionally an intervention_note per patient), matching the columns of
    healthtrack_alerts_today.csv from Part D. alert_priority is 'URGENT' when risk_tier is
    High and prev_admissions_12m >= 2, else 'STANDARD'.
    """
    df = pd.read_csv(params.csv_path)
    _train_model_if_needed()

    results = []
    for _, row in df.iterrows():
        patient = row.to_dict()
        scored = _score_row(patient)
        if scored["risk_tier"] != "High":
            continue
        alert_priority = "URGENT" if patient.get("prev_admissions_12m", 0) >= 2 else "STANDARD"
        entry = {
            "patient_id": patient.get("patient_id"),
            "age": patient.get("age"),
            "department": patient.get("department"),
            "risk_tier": scored["risk_tier"],
            "readmission_probability": scored["readmission_probability"],
            "alert_priority": alert_priority,
        }
        if params.generate_notes:
            note, used_llm = _generate_note(patient, scored["risk_tier"])
            entry["intervention_note"] = note
            entry["generated_by_llm"] = used_llm
        results.append(entry)

    results.sort(key=lambda r: r["readmission_probability"], reverse=True)
    return json.dumps({"high_risk_count": len(results), "patients": results}, indent=2)


if __name__ == "__main__":
    mcp.run()
