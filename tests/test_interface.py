import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module
import llm as llm_module

client = TestClient(app_module.app)


# ---------- helpers and fixtures ----------

class FakeLLMClient:
    """Mimics the OpenAI-compatible client used for Nebius and Ollama."""

    def __init__(self, tool_args=None, content=None):
        self.calls = []
        self._tool_args, self._content = tool_args, content
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        tool_calls = None
        if self._tool_args is not None:
            call = SimpleNamespace(function=SimpleNamespace(arguments=json.dumps(self._tool_args)))
            tool_calls = [call]
        message = SimpleNamespace(tool_calls=tool_calls, content=self._content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def use_llm(monkeypatch, **kwargs):
    fake = FakeLLMClient(**kwargs)
    monkeypatch.setenv("LLM_PROVIDER", "nebius")
    monkeypatch.setattr(llm_module, "get_client", lambda: fake)
    return fake


def fake_extract(monkeypatch, result):
    monkeypatch.setattr(app_module, "extract_features", lambda text: dict(result))


def chat(message="hello", history=None):
    return client.post("/chat", json={"message": message, "history": history or []})


@pytest.fixture(autouse=True)
def stub_explanation(monkeypatch):
    monkeypatch.setattr(app_module, "explain", lambda *a, **k: "Explanation.")


@pytest.fixture
def stub_model(monkeypatch):
    monkeypatch.setattr(
        app_module, "run_model",
        lambda rows: (np.ones(len(rows), dtype=int), np.full(len(rows), 0.62)),
    )


@pytest.fixture
def real_model(monkeypatch, trained):
    monkeypatch.setattr(app_module, "get_model", lambda: trained.model)


# ---------- input parsing: the LLM boundary ----------

def test_extraction_returns_feature_values_from_a_tool_call(monkeypatch):
    sample = "I'm 45, BMI of 28, 2-hour glucose 120"
    fake = use_llm(monkeypatch, tool_args={"Age": 45, "BMI": 28, "Glucose": 120})

    values, problems = app_module.validate_values(app_module.extract_features(sample))

    assert values == {"Age": 45.0, "BMI": 28.0, "Glucose": 120.0}
    assert problems == []
    call = fake.calls[0]
    assert call["messages"][-1]["content"] == sample
    assert call["tools"][0]["function"]["name"] == "record_patient_data"


def test_extraction_falls_back_to_json_text(monkeypatch):
    use_llm(monkeypatch, content='Here you go: {"Age": 50, "BMI": 31}')
    assert app_module.extract_features("I'm 50 with BMI 31") == {"Age": 50, "BMI": 31}


def test_extraction_without_a_tool_call_returns_nothing(monkeypatch):
    use_llm(monkeypatch, content="I cannot help with that.")
    assert app_module.extract_features("hello") == {}


@pytest.mark.parametrize("raw, expected, n_problems", [
    ({"Age": "45", "BMI": 28.5}, {"Age": 45.0, "BMI": 28.5}, 0),   # numeric strings accepted
    ({"Age": 45, "Height": 180}, {"Age": 45.0}, 0),                # unknown fields dropped
    ({"Age": 45, "BMI": None}, {"Age": 45.0}, 0),                  # nulls dropped
    ({"Age": 45, "Glucose": 5}, {"Age": 45.0}, 1),                 # implausible value
    ({"Age": 45, "BMI": "heavy"}, {"Age": 45.0}, 1),               # not a number
    ({"Age": 17, "BMI": 500}, {}, 2),                              # out of range
])
def test_validate_values_keeps_only_plausible_numeric_features(raw, expected, n_problems):
    values, problems = app_module.validate_values(raw)
    assert values == expected
    assert len(problems) == n_problems


# ---------- incomplete, ambiguous, invalid and out-of-scope input ----------

def test_complete_input_returns_a_prediction(monkeypatch, stub_model):
    fake_extract(monkeypatch, {"Age": 45, "BMI": 28, "Glucose": 120})
    body = chat().json()
    assert body["status"] == "ok"
    assert body["probability"] == pytest.approx(0.62)
    assert body["risk_level"] == "Medium"
    assert body["explanation"] == "Explanation."


def test_incomplete_input_asks_for_more_instead_of_predicting(monkeypatch, stub_model):
    fake_extract(monkeypatch, {"Age": 45, "BMI": 28})
    body = chat().json()
    assert body["status"] == "need_more"
    assert "at least 3" in body["message"]
    assert body["probability"] is None


def test_no_values_at_all_asks_for_more(monkeypatch, stub_model):
    fake_extract(monkeypatch, {})
    assert chat("hello").json()["status"] == "need_more"


def test_ambiguous_value_triggers_a_clarifying_question(monkeypatch, stub_model):
    fake_extract(monkeypatch, {"Age": 45, "BMI": 30, "unclear": ["sugar 148: fasting or 2-hour?"]})
    body = chat().json()
    assert body["status"] == "need_more"
    assert body["clarifications"] == ["sugar 148: fasting or 2-hour?"]
    assert "fasting or 2-hour" in body["message"]


def test_out_of_scope_question_is_declined(monkeypatch, stub_model):
    fake_extract(monkeypatch, {"in_scope": False})
    body = chat("What is the capital of France?").json()
    assert body["status"] == "out_of_scope"
    assert "diabetes risk" in body["message"]
    assert body["probability"] is None


def test_out_of_scope_flag_returned_as_text_is_handled(monkeypatch, stub_model):
    fake_extract(monkeypatch, {"in_scope": "false"})
    assert chat().json()["status"] == "out_of_scope"


def test_implausible_value_is_ignored_and_reported(monkeypatch, stub_model):
    fake_extract(monkeypatch, {"Age": 45, "BMI": 30, "BloodPressure": 72, "Glucose": 5})
    body = chat().json()
    assert body["status"] == "ok"
    assert "Glucose" not in body["values"]
    assert any("Glucose" in p for p in body["problems"])


def test_earlier_user_messages_are_combined_with_the_new_one(monkeypatch, stub_model):
    seen = []
    monkeypatch.setattr(app_module, "extract_features",
                        lambda text: seen.append(text) or {"Age": 45, "BMI": 30, "Glucose": 120})
    history = [{"role": "user", "content": "I am 45"}, {"role": "assistant", "content": "ok"}]
    assert chat("BMI 30", history).status_code == 200
    assert seen == ["I am 45\nBMI 30"]


def test_missing_api_key_gives_a_clear_error(monkeypatch):
    def boom(text):
        raise RuntimeError("NEBIUS_API_KEY is not set. Add it to your .env file.")
    monkeypatch.setattr(app_module, "extract_features", boom)
    response = chat()
    assert response.status_code == 503
    assert "NEBIUS_API_KEY" in response.json()["detail"]


def test_llm_failure_returns_502(monkeypatch):
    def boom(text):
        raise ValueError("network down")
    monkeypatch.setattr(app_module, "extract_features", boom)
    assert chat().status_code == 502


def test_empty_message_is_rejected():
    assert client.post("/chat", json={"message": ""}).status_code == 422


# ---------- the structured API ----------

def test_predict_accepts_valid_input(stub_model):
    r = client.post("/predict", json={"plasma_glucose_concentration": 148,
                                      "body_mass_index": 32.5, "age_years": 45})
    assert r.status_code == 200
    assert r.json() == {"prediction": 1, "probability": 0.62, "risk_level": "Medium"}


def test_predict_rejects_too_few_measurements():
    assert client.post("/predict", json={"age_years": 45}).status_code == 422


def test_predict_rejects_out_of_range_value():
    r = client.post("/predict", json={"plasma_glucose_concentration": 5000,
                                      "body_mass_index": 32.5, "age_years": 45})
    assert r.status_code == 422


def test_predict_with_the_real_model_returns_valid_output(real_model):
    r = client.post("/predict", json={"plasma_glucose_concentration": 148,
                                      "body_mass_index": 32.5, "age_years": 45})
    body = r.json()
    assert r.status_code == 200
    assert 0.0 <= body["probability"] <= 1.0
    assert body["risk_level"] in {"Low", "Medium", "High"}


def test_higher_glucose_gives_higher_risk_with_the_real_model(real_model):
    def prob(glucose):
        r = client.post("/predict", json={"plasma_glucose_concentration": glucose,
                                          "body_mass_index": 30, "age_years": 45})
        return r.json()["probability"]
    assert prob(190) > prob(90)


def test_predict_batch_returns_one_result_per_record(real_model):
    records = [
        {"plasma_glucose_concentration": 90, "body_mass_index": 22, "age_years": 25},
        {"plasma_glucose_concentration": 180, "body_mass_index": 38, "age_years": 55},
    ]
    r = client.post("/predict-batch", json=records)
    assert r.status_code == 200
    assert len(r.json()) == 2


def test_health_and_model_info_with_a_loaded_model(real_model):
    assert client.get("/health").status_code == 200
    info = client.get("/model-info").json()
    assert info["model_type"] == "LogisticRegression"
    assert info["n_features"] == 8


def test_health_returns_503_when_the_model_file_is_missing(monkeypatch):
    def missing():
        raise FileNotFoundError("Model not found. Run `python src/train.py` first.")
    monkeypatch.setattr(app_module, "load_model", missing)
    assert client.get("/health").status_code == 503


# ---------- the chat page function ----------

def test_respond_includes_prediction_explanation_and_disclaimer(monkeypatch, stub_model):
    fake_extract(monkeypatch, {"Age": 45, "BMI": 28, "Glucose": 120})
    text = app_module.respond("I'm 45, BMI 28, glucose 120", [])
    assert "62%" in text
    assert "Explanation." in text
    assert app_module.DISCLAIMER in text


def test_respond_asks_for_missing_information(monkeypatch, stub_model):
    fake_extract(monkeypatch, {"Age": 45})
    assert "at least 3" in app_module.respond("I'm 45", [])


def test_respond_handles_llm_failures_without_crashing(monkeypatch):
    def fail(text):
        raise ValueError("boom")
    monkeypatch.setattr(app_module, "extract_features", fail)
    assert app_module.respond("hello", []) == app_module.LLM_ERROR_HELP


@pytest.mark.parametrize("prob, band", [
    (0.05, "Low"), (0.3, "Medium"), (0.69, "Medium"), (0.7, "High"), (0.95, "High"),
])
def test_risk_bands(prob, band):
    assert app_module.risk_level(prob) == band


# ---------- optional: the real LLM (skipped unless enabled) ----------

@pytest.mark.skipif(not os.environ.get("RUN_LIVE_LLM_TESTS"),
                    reason="set RUN_LIVE_LLM_TESTS=1 (and your API key) to call the real LLM")
def test_live_llm_extracts_values_from_natural_language():
    raw = app_module.extract_features("I'm 45, BMI of 28, 2-hour glucose 120")
    values, _ = app_module.validate_values(raw)
    assert values.get("Age") == 45
    assert values.get("BMI") == 28
    assert values.get("Glucose") == 120
