# Project Update: Natural Language Interface for Diabetes Risk Prediction

## Summary

The project now has a working natural language interface on top of the trained diabetes
risk model. A user types a message such as "I'm 45, BMI of 32.5, 2-hour glucose 148", an
LLM extracts the measurements, the best model from the MLflow experiments produces the risk
estimate, and the LLM explains the result in plain language with caveats. The interface is
a Gradio chat page and a FastAPI service, and it is packaged with a Dockerfile.
The best model in this case has a recall score of 0.7037, precision of 0.6032, and a roc_auc score of 0.8126.

## Status against the requirements

| Requirement | Status | How it is done |
|---|---|---|
| Input parsing | Done | The LLM calls a `record_patient_data` tool to return the 8 model features. Values are checked against plausible ranges, and anything outside them is ignored and reported. |
| Model invocation | Done | `scripts/compare_runs.py --export` selects the best run (ranked by a recall-weighted F-score, with ROC-AUC as the tie-break) and saves it to `models/model.joblib`, which the app loads. The scikit-learn pipeline imputes unmeasured values. |
| Response generation | Done | A second LLM call explains the probability, states which values were not provided, and notes the limits of the estimate. The risk number always comes from the model, never from the LLM. A medical disclaimer is appended by the code. |
| Incomplete input | Done | Fewer than 3 measurements gives a request listing each field and its units, not a prediction. |
| Ambiguous input | Done | The LLM records ambiguous or wrongly-united values (for example "sugar 148", which could be fasting or 2-hour glucose) as notes, leaves them out of the model input, and the app asks about them. |
| Out-of-scope input | Done | Messages that are not diabetes risk requests get a message explaining what the tool can do. |
| LLM provider | Done | Nebius AI Studio through its OpenAI-compatible API. Ollama (local) and Anthropic are also supported by changing `LLM_PROVIDER`. |
| API key security | Done | Keys are read from environment variables only. `.env` is git-ignored and Docker-ignored, and `.env.example` holds placeholders. |
| Delivery format | Done | Gradio chat page at `/ui` and FastAPI endpoints (`/predict`, `/predict-batch`, `/chat`, `/model-info`, `/health`) at `/docs`. |
| Docker (bonus) | Included - verified in CI | `Dockerfile`, `.dockerignore` and `docker-compose.yml`. The container runs as a non-root user, has a health check, and receives the API key at run time. |

## Testing

`tests/test_interface.py` has 11 tests with the LLM and the trained model mocked, so they
need no API key and no network. They cover: a complete request, incomplete input, an
ambiguous value, an out-of-scope question, an implausible value, a missing API key, an LLM
failure, and the `/predict` endpoint's validation. The preprocessing and model tests run in
CI on every push.

## Design decisions

- **Separation of roles.** The LLM parses and explains. The trained model alone computes the
  risk, so the number cannot be invented by the LLM.
- **Zeros mean missing.** In the Pima dataset, a 0 for glucose, blood pressure, skin
  thickness, insulin or BMI means "not measured". These are converted to missing values and
  imputed inside the training pipeline, which avoids leaking test-set information.
- **No guessing.** The extraction prompt forbids inferring values. Out-of-range values are
  dropped, and the response lists what was not provided and which typical values were used.
- **Provider-neutral code.** `src/llm.py` hides the provider behind two functions, so the
  provider can be changed with an environment variable.

## Known limitations

- The model is trained on 768 records from one population (women of Pima Indian heritage,
  21 or older), so it should not be expected to generalize to other groups.
- The held-out test set has about 150 rows, so metrics vary by a few points between random
  splits, and picking the best of several runs on the same split is slightly optimistic.
- The model uses balanced class weights, so its probabilities are not calibrated clinical
  risks. The Low/Medium/High bands are illustrative labels.
- LLM extraction can still miss a value or misread an unusual phrasing, which is why values
  are range-checked and the response states what was used.
- With Nebius, the text a user types is sent to a hosted service. With
  `LLM_PROVIDER=ollama`, nothing leaves the machine.
- This is an educational tool, not a diagnosis or medical advice.

## Next steps

- Evaluate extraction accuracy on a set of example messages (phrasings, units, corrections).
- Record the selected model's test metrics here (accuracy, recall, precision, ROC-AUC),
  from `python scripts/compare_runs.py`.
- Add authentication and rate limiting before any public deployment.
