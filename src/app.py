"""Diabetes risk API with an LLM chat interface (Nebius by default).

Run:  python src/app.py     -> API docs at /docs, chat UI at /ui
The risk number always comes from the trained model; the LLM only extracts the
values a user typed and explains the result.
"""
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm import call_tool, complete
from preprocess import FEATURES, clean_data
import logging

logger = logging.getLogger("diabetes-app")

load_dotenv()

MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.joblib")
MIN_FIELDS = 3        # minimum measurements needed for an estimate
MAX_BATCH = 1000

DISCLAIMER = (
    "This is an educational risk estimate from a statistical model trained on a small "
    "research dataset (768 people). It is not a diagnosis or medical advice. Please talk "
    "to a doctor or other qualified health professional about your health."
)

OUT_OF_SCOPE_MESSAGE = (
    "I can only estimate diabetes risk from personal measurements, and I can't answer other "
    "medical questions. If you'd like an estimate, tell me a few details such as your age, "
    "BMI, 2-hour glucose, or blood pressure."
)

LLM_ERROR_HELP = (
    "The language model request failed. Check LLM_PROVIDER in .env, your API key, and your "
    "connection (or, if you use Ollama, that it is running)."
)

FIELD_HELP = {
    "Pregnancies": "number of pregnancies",
    "Glucose": "2-hour plasma glucose from an oral glucose tolerance test, mg/dL (not a fasting reading)",
    "BloodPressure": "diastolic blood pressure, mm Hg",
    "SkinThickness": "triceps skinfold thickness, mm",
    "Insulin": "2-hour serum insulin, mu U/ml",
    "BMI": "body mass index, kg/m^2",
    "DiabetesPedigreeFunction": "diabetes pedigree (family history) score, typically 0.08 to 2.5",
    "Age": "age in years",
}

VALID_RANGES = {
    "Pregnancies": (0, 20), "Glucose": (40, 400), "BloodPressure": (30, 150),
    "SkinThickness": (5, 100), "Insulin": (10, 900), "BMI": (10, 70),
    "DiabetesPedigreeFunction": (0.05, 3.0), "Age": (18, 100),
}

# API field names -> the column names the model was trained on
API_TO_FEATURE = {
    "number_of_times_pregnant": "Pregnancies",
    "plasma_glucose_concentration": "Glucose",
    "diastolic_blood_pressure": "BloodPressure",
    "triceps_skin_fold_thickness": "SkinThickness",
    "serum_insulin": "Insulin",
    "body_mass_index": "BMI",
    "diabetes_pedigree_function": "DiabetesPedigreeFunction",
    "age_years": "Age",
}

app = FastAPI(
    title="Diabetes Prediction API",
    description="Diabetes risk prediction with a trained model and an LLM chat interface",
    version="2.0.0",
)


# ---------------------------------------------------------------- model

@lru_cache(maxsize=1)
def load_model(path=MODEL_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `python src/train.py` first.")
    return joblib.load(path)


def get_model():
    try:
        return load_model()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


def risk_level(prob):
    # Illustrative cutoffs for wording only, not clinical thresholds
    return "Low" if prob < 0.3 else "Medium" if prob < 0.7 else "High"


def run_model(rows):
    """rows: list of {feature name: value}. Missing features become NaN and are imputed
    by the pipeline; impossible zeros are handled exactly as in training."""
    model = get_model()
    df = pd.DataFrame([{f: r.get(f, float("nan")) for f in FEATURES} for r in rows], columns=FEATURES)
    df = clean_data(df)
    return model.predict(df), model.predict_proba(df)[:, 1]


# ---------------------------------------------------------------- schemas

class PredictionInput(BaseModel):
    # Send null or omit a field that was not measured. Do not send 0 for "unknown".
    number_of_times_pregnant: Optional[float] = Field(None, ge=0, le=20)
    plasma_glucose_concentration: Optional[float] = Field(None, ge=40, le=400)
    diastolic_blood_pressure: Optional[float] = Field(None, ge=30, le=150)
    triceps_skin_fold_thickness: Optional[float] = Field(None, ge=5, le=100)
    serum_insulin: Optional[float] = Field(None, ge=10, le=900)
    body_mass_index: Optional[float] = Field(None, ge=10, le=70)
    diabetes_pedigree_function: Optional[float] = Field(None, ge=0.05, le=3.0)
    age_years: Optional[float] = Field(None, ge=18, le=100)

    model_config = ConfigDict(json_schema_extra={"example": {
        "number_of_times_pregnant": 2.0,
        "plasma_glucose_concentration": 120.0,
        "diastolic_blood_pressure": 70.0,
        "triceps_skin_fold_thickness": 25.0,
        "serum_insulin": 80.0,
        "body_mass_index": 25.5,
        "diabetes_pedigree_function": 0.5,
        "age_years": 30.0,
    }})

    @model_validator(mode="after")
    def enough_fields(self):
        if sum(v is not None for v in self.model_dump().values()) < MIN_FIELDS:
            raise ValueError(f"Provide at least {MIN_FIELDS} measurements")
        return self

    def to_features(self):
        return {API_TO_FEATURE[k]: v for k, v in self.model_dump().items() if v is not None}


class PredictionOutput(BaseModel):
    prediction: int          # 0 or 1
    probability: float       # probability of diabetes (class 1)
    risk_level: str          # "Low", "Medium" or "High"


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatInput(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    history: List[ChatTurn] = []


class ChatOutput(BaseModel):
    status: str                                   # "ok", "need_more" or "out_of_scope"
    values: Dict[str, float]
    missing: List[str]
    problems: List[str]
    clarifications: List[str] = []
    message: Optional[str] = None                 # guidance when status is not "ok"
    probability: Optional[float] = None
    risk_level: Optional[str] = None
    explanation: Optional[str] = None
    disclaimer: str = DISCLAIMER


# ---------------------------------------------------------------- LLM helpers

TOOL = {
    "name": "record_patient_data",
    "description": "Record the measurements the user explicitly stated. Omit anything not stated.",
    "input_schema": {
        "type": "object",
        "properties": {
            **{n: {"type": "number", "description": d} for n, d in FIELD_HELP.items()},
            "in_scope": {
                "type": "boolean",
                "description": "true if the user wants a diabetes risk estimate from measurements; "
                               "false for anything else (general medical questions, other diseases, "
                               "unrelated topics).",
            },
            "unclear": {
                "type": "array", "items": {"type": "string"},
                "description": "Short notes on values the user mentioned that are ambiguous, "
                               "approximate or in the wrong units, for example "
                               "'sugar 148: unclear if fasting or 2-hour glucose'. Do not guess.",
            },
        },
    },
}

EXTRACT_SYSTEM = (
    "You extract medical measurements from a user's messages for a diabetes risk model. "
    "Call record_patient_data with only values the user explicitly states. Never guess, infer "
    "or estimate a value. If a value is ambiguous, approximate, or in different units than the "
    "field description, do not record it; add a note to 'unclear' instead. Set in_scope to "
    "false if the message is not a request for a diabetes risk estimate. If the user corrects "
    "a value later, use the latest one."
)

EXPLAIN_SYSTEM = (
    "You explain the result of a statistical diabetes risk model in plain, kind language. "
    "Use only the numbers provided. Do not diagnose, do not recommend medication or treatment, "
    "and do not invent causes. Mention that values not provided were replaced with typical "
    "values from the training data, which makes the estimate less certain, and that the "
    "glucose value in this model comes from a 2-hour oral glucose tolerance test. Encourage "
    "speaking with a clinician. Keep it to 4-6 sentences."
)


def extract_features(text):
    return call_tool(EXTRACT_SYSTEM, text, TOOL)


def validate_values(values):
    """Keep only known, numeric, plausible values. Returns (clean_values, problems)."""
    clean, problems = {}, []
    for name, value in values.items():
        if name not in FEATURES or value is None:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            problems.append(f"{name}: '{value}' is not a number")
            continue
        low, high = VALID_RANGES[name]
        if not low <= value <= high:
            problems.append(f"{name}={value:g} is outside the plausible range {low}-{high}, so it was ignored")
            continue
        clean[name] = value
    return clean, problems


def explain(prob, used, missing, problems):
    prompt = (
        f"Model-estimated probability of diabetes: {prob:.0%} ({risk_level(prob)} risk band).\n"
        f"Values provided: {used}\n"
        f"Values not provided: {missing or 'none'}\n"
        f"Ignored as implausible: {problems or 'none'}"
    )
    return complete(EXPLAIN_SYSTEM, prompt)


def needs_more_message(values, problems, clarifications):
    wanted = "\n".join(f"- {n}: {d}" for n, d in FIELD_HELP.items())
    got = ", ".join(values) or "nothing yet"
    msg = (f"I need at least {MIN_FIELDS} measurements to give an estimate (so far: {got}). "
           f"Tell me any of these:\n{wanted}")
    if clarifications:
        msg += "\n\nI wasn't sure about:\n" + "\n".join(f"- {c}" for c in clarifications)
    if problems:
        msg += "\n\nIgnored: " + "; ".join(problems)
    return msg


def analyze_message(text):
    raw = dict(extract_features(text))
    in_scope = raw.pop("in_scope", True)
    if isinstance(in_scope, str):                       # small models sometimes return "false"
        in_scope = in_scope.strip().lower() != "false"
    unclear = raw.pop("unclear", None) or []
    if isinstance(unclear, str):
        unclear = [unclear]
    unclear = [str(u) for u in unclear if u]

    values, problems = validate_values(raw)
    missing = [f for f in FEATURES if f not in values]
    base = {"values": values, "missing": missing, "problems": problems,
            "clarifications": unclear, "message": None}

    if in_scope is False and not values:
        return {**base, "status": "out_of_scope", "message": OUT_OF_SCOPE_MESSAGE}
    if len(values) < MIN_FIELDS:
        return {**base, "status": "need_more",
                "message": needs_more_message(values, problems, unclear)}

    _, probs = run_model([values])
    prob = float(probs[0])
    return {**base, "status": "ok", "probability": prob, "risk_level": risk_level(prob),
            "explanation": explain(prob, values, missing, problems)}


# ---------------------------------------------------------------- endpoints
# Plain `def` (not `async def`): the model and LLM calls are blocking, so FastAPI
# runs them in a worker thread instead of freezing the event loop.

@app.get("/")
def root():
    return {
        "message": "Diabetes Prediction API is running!",
        "status": "healthy",
        "model_loaded": Path(MODEL_PATH).exists(),
        "chat_ui": "/ui",
    }


@app.get("/health")
def health_check():
    get_model()   # raises 503 if the model file is missing
    return {"status": "healthy", "model": "loaded"}


@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    """Predict diabetes risk from structured measurements."""
    preds, probs = run_model([input_data.to_features()])
    p = float(probs[0])
    return PredictionOutput(prediction=int(preds[0]), probability=p, risk_level=risk_level(p))


@app.post("/predict-batch", response_model=List[PredictionOutput])
def predict_batch(items: List[PredictionInput]):
    """Predict for several people at once."""
    if not items:
        return []
    if len(items) > MAX_BATCH:
        raise HTTPException(status_code=413, detail=f"At most {MAX_BATCH} records per request")
    preds, probs = run_model([i.to_features() for i in items])
    return [
        PredictionOutput(prediction=int(pr), probability=float(p), risk_level=risk_level(float(p)))
        for pr, p in zip(preds, probs)
    ]


@app.post("/chat", response_model=ChatOutput)
def chat(body: ChatInput):
    """Free-text interface: the LLM extracts values, the model predicts, the LLM explains."""
    text = "\n".join([t.content for t in body.history if t.role == "user"] + [body.message])
    try:
        return analyze_message(text)
    except HTTPException:
        raise
    except RuntimeError as e:          # for example a missing API key
        raise HTTPException(status_code=503, detail=str(e))
    except Exception:
        raise HTTPException(status_code=502, detail=LLM_ERROR_HELP)
    except Exception:
        logger.exception("Chat request failed")
        raise HTTPException(status_code=502, detail=LLM_ERROR_HELP)


@app.get("/model-info")
def model_info():
    model = get_model()
    final = model.steps[-1][1] if hasattr(model, "steps") else model
    return {
        "model_type": type(final).__name__,
        "feature_names": FEATURES,
        "n_features": len(FEATURES),
        "classes": [0, 1],
        "class_labels": ["No Diabetes", "Diabetes"],
        "min_fields_required": MIN_FIELDS,
    }


# ---------------------------------------------------------------- chat page (Gradio at /ui)

def _text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return ""


def respond(message, history):
    user_texts = [_text_of(h["content"]) for h in (history or []) if h.get("role") == "user"]
    text = "\n".join(user_texts + [_text_of(message)])
    try:
        r = analyze_message(text)
    except HTTPException as e:
        return str(e.detail)
    except RuntimeError as e:          # for example a missing API key
        return str(e)
    except Exception:
        return LLM_ERROR_HELP
    except Exception:
        logger.exception("Chat request failed")
        return LLM_ERROR_HELP

    if r["status"] != "ok":
        return r["message"]

    used = "\n".join(f"- {k}: {v:g}" for k, v in r["values"].items())
    filled = ("\n\nNot provided (typical training values used): " + ", ".join(r["missing"])) if r["missing"] else ""
    unsure = ("\n\nNot used, because unclear:\n" + "\n".join(f"- {c}" for c in r["clarifications"])) if r["clarifications"] else ""
    return (f"**Estimated probability: {r['probability']:.0%}** ({r['risk_level']} risk band)\n\n"
            f"{r['explanation']}\n\nValues used:\n{used}{filled}{unsure}\n\n_{DISCLAIMER}_")

def input_guide():
    rows = "\n".join(
        f"| **{name}** | {FIELD_HELP[name]} | {VALID_RANGES[name][0]} to {VALID_RANGES[name][1]} |"
        for name in FEATURES
    )
    return (
        "### What to tell me\n"
        f"Describe yourself in your own words and include **at least {MIN_FIELDS}** of these "
        "measurements. The more you give, the better the estimate. Anything you leave out is "
        "filled in with typical values from the training data.\n\n"
        "| Measurement | What it is | Accepted range |\n|---|---|---|\n"
        f"{rows}\n\n"
        "**Tips**\n"
        "- Give numbers with their meaning, for example *\"2-hour glucose 148\"* or *\"BMI 32.5\"*.\n"
        "- Glucose here means the 2-hour reading from an oral glucose tolerance test, not a "
        "fasting or home-meter reading.\n"
        "- Don't enter 0 for something you don't know. Leave it out.\n"
        "- You can add details over several messages, and correct a value later.\n"
        "- I can only estimate diabetes risk, not answer other medical questions."
    )


def mount_ui(fastapi_app):
    try:
        import gradio as gr
    except ImportError:
        return fastapi_app   # the API still works without Gradio
    demo = gr.ChatInterface(
        fn=respond, type="messages", title="Diabetes Risk Estimator",
        description=input_guide() + "\n\n_" + DISCLAIMER + "_",
        examples=["I'm 45, BMI 32.5, 2-hour glucose 148 mg/dL, blood pressure 72, 3 pregnancies"],
    )
    return gr.mount_gradio_app(fastapi_app, demo, path="/ui")


app = mount_ui(app)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))