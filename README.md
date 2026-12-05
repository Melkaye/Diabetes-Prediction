# Diabetes Risk Estimator: an ML Model with a Natural Language Interface

## Project description

**What it does.** The application estimates a person's risk of diabetes from medical and
demographic measurements. Users describe themselves in plain English ("I'm 45, BMI 32.5,
2-hour glucose 148, blood pressure 72"). A language model (LLM) extracts the measurements,
a trained scikit-learn model computes the risk probability, and the LLM explains the result
in plain language with its caveats. It is available as a chat page and as a REST API.

**Who it is for.** People who want to understand how a statistical risk model responds to
their own numbers without filling in a form, and students or practitioners who want a worked
example of an end-to-end ML project with MLOps practices (experiment tracking, data
versioning, automated tests, a performance gate, and a container image).

**The problem it solves.** Risk models usually need structured input that non-technical users
cannot easily supply. This project lets them type naturally, while keeping the numbers
trustworthy: the risk estimate always comes from the trained model, never from the LLM. The
LLM only parses the input and explains the output, and it asks for clarification instead of
guessing when the input is incomplete, ambiguous, or off-topic.

> **Disclaimer:** this is an educational project. The estimates come from a statistical model
> trained on a small research dataset and are not a diagnosis or medical advice.

## Architecture overview

```
user message
     |
     v
LLM: input parsing (tool calling)  -->  record_patient_data(Age, BMI, Glucose, ...)
     |
     v
validation: plausible ranges, unclear values, in-scope check, at least 3 measurements
     |                                   \
     | enough valid input                 \--> reply asking for the missing or unclear information
     v
trained ML model (scikit-learn pipeline: median imputation -> scaling -> classifier)
     |
     v  probability of diabetes
LLM: response generation  -->  explanation, values used, values not provided, disclaimer
```

- **ML side.** `src/train.py` builds a scikit-learn pipeline (imputation, scaling, classifier)
  from hyperparameters in `configs/config.yaml`, evaluates it on a held-out split, logs
  parameters, metrics and the model to MLflow, and fails with a non-zero exit code if a
  metric falls below the minimum in the config. `scripts/compare_runs.py` ranks the logged
  runs and exports the best one to `models/model.joblib`, which the application loads.
- **LLM side.** `src/llm.py` hides the provider behind two functions (structured extraction
  by tool calling, and plain text generation). The provider (Nebius AI Studio by default,
  or a local Ollama model) is chosen by environment variables, so no provider is hardcoded.
- **How they meet.** `src/app.py` (FastAPI plus a Gradio chat page) connects the two. The LLM
  never computes a risk: it hands validated numbers to the model, receives a probability,
  and wraps it in an explanation. Values the user did not give are imputed by the pipeline
  with typical training values, and the response says so.

### Dataset

[Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
(National Institute of Diabetes and Digestive and Kidney Diseases): 768 women of Pima Indian
heritage aged 21 or older, 8 numeric features, and a binary target `Outcome`
(268 positive, 500 negative).

In this file a **0 means "not measured"** for `Glucose`, `BloodPressure`, `SkinThickness`,
`Insulin` and `BMI`. `src/preprocess.py` converts those zeros to missing values, and the
pipeline imputes them with the training median, fitted on the training split only so that
nothing leaks from the test set.

## Setup

Requires Python 3.12 (newer versions may lack prebuilt wheels for some dependencies).

```bash
git clone https://github.com/Melkaye/Diabetes-Prediction.git
cd Diabetes-Prediction

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 1. Get the data

Data files are not stored in Git. The file `data/diabetes.csv.dvc` is a DVC pointer that
records which exact version of the data the project uses.

1. Download `diabetes.csv` from the
   [Kaggle dataset page](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
   (a free account is required) and save it as `data/diabetes.csv`.
2. Check it: `head -1 data/diabetes.csv` should show the 9 column names, and
   `wc -l data/diabetes.csv` should print 769.
3. If you have access to the project's DVC remote, `dvc pull` fetches it instead, and
   `dvc status` confirms the local file matches the pointer.

### 2. Configure the LLM and API keys

Copy the template and edit `.env`. API keys are read only from environment variables, and
`.env` is excluded from Git and from the Docker image.

```bash
cp .env.example .env
```

Option A, Nebius AI Studio (default):

```
LLM_PROVIDER=nebius
LLM_MODEL=meta-llama/Llama-3.3-70B-Instruct
NEBIUS_API_KEY=your-key-here
```

Create the key in the API keys section of Nebius AI Studio. Choose a model that supports
function calling and copy its exact ID from the Nebius console.

Option B, a free local model with Ollama (no key needed; the text you type stays on your
computer):

```bash
ollama pull llama3.1
```

```
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1
OLLAMA_BASE_URL=http://localhost:11434/v1
```

### 3. Train the model

```bash
python src/train.py
```

This writes `models/model.joblib`, which the application loads (models are not committed to
Git, so every checkout trains its own).

## Configuration

Hyperparameters and settings are read from `configs/config.yaml`, not hardcoded in the
training script.

| Section | Keys | Meaning |
|---|---|---|
| `data` | `path`, `target`, `test_size`, `random_state` | Dataset location and split |
| `mlflow` | `experiment`, `tracking_uri` | Experiment name and tracking store |
| `model` | `type`, `output_path` | Which model to train and where to save it |
| `model.<type>` | for example `C`, `n_estimators`, `max_depth` | Hyperparameters for `logistic_regression`, `random_forest` or `gradient_boosting` |
| `thresholds` | `accuracy`, `recall`, `roc_auc` | Minimum test metrics; training exits with code 1 if one is not met |

To change a hyperparameter, edit the YAML and rerun `python src/train.py`. To train another
model type without editing the file: `python src/train.py --model-type random_forest`.

## Usage

Run everything from the project root with the virtual environment active.

```bash
python src/train.py                       # train, log to MLflow, save the model
python scripts/compare_runs.py --export   # optional: select the best logged run as the served model
python src/app.py                         # start the application
```

Then open:
The chat page lists the accepted measurements, their units and their valid ranges above the
message box, so you can see what to enter before you type.

- **Chat interface:** http://localhost:8000/ui (type your message in the box at the bottom)
- **Interactive API docs:** http://localhost:8000/docs

If you use Ollama, start the Ollama app first.

### Talking to the application

| You type | What happens |
|---|---|
| `I'm 45, BMI of 32.5, 2-hour glucose 148, blood pressure 72` | A probability with a risk band, an explanation, the values used, and the disclaimer |
| `I'm 45 with a BMI of 28` | Only 2 measurements: it asks for more and lists what it needs |
| `My sugar is 148, I'm 50, BMI 30` | "Sugar" is ambiguous (fasting or 2-hour glucose), so it asks instead of guessing |
| `What causes cancer?` | It explains that it only estimates diabetes risk |
| `Glucose 5, age 45, BMI 30, blood pressure 72` | The implausible glucose is ignored and reported |

At least 3 measurements are needed for an estimate. Earlier messages in the same chat are
combined with the new one, so you can supply details over several turns.

### API

```bash
curl -s -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"message": "I am 45, BMI 32.5, 2-hour glucose 148, blood pressure 72"}'

curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"plasma_glucose_concentration": 148, "body_mass_index": 32.5, "age_years": 45}'
```

| Endpoint | Method | Description |
|---|---|---|
| `/chat` | POST | Free text: extract values, predict, explain |
| `/predict`, `/predict-batch` | POST | Structured measurements, no LLM |
| `/health`, `/model-info`, `/` | GET | Status and model details |

Leave a field out (or send `null`) for anything not measured. Do not send `0` for an unknown value.

### Experiment tracking

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://127.0.0.1:5000 and use the Runs tab to compare runs.

### Tests

```bash
python -m pytest tests/ -v
```

The suite covers preprocessing (missing values, label encoding, scaling, inputs not modified),
the model (prediction type and shape, minimum performance, reproducibility, config-driven
hyperparameters), and the interface (parsing, incomplete, ambiguous, invalid and out-of-scope
input, API validation). The LLM is mocked, so the tests need no API key. Without the real
data file, the tests use a generated synthetic dataset in the same format.

### Docker

Train first: the image copies the locally trained `models/model.joblib`, which is not stored
in Git.

```bash
python src/train.py
docker build -t diabetes-app .
docker run --rm -p 7860:7860 --env-file .env diabetes-app
```

Open http://localhost:7860/ui. The API key is passed at run time and is never baked into
the image. With Ollama on your computer, add
`-e OLLAMA_BASE_URL=http://host.docker.internal:11434/v1`.


## Troubleshooting

| Problem | Fix |
|---|---|
| `Address already in use` on port 8000 | An earlier copy of the app is still running. Stop it with `kill $(lsof -ti :8000)`, or start on another port with `PORT=8001 python src/app.py` |
| `/chat` returns 502 "The language model request failed" | The full error is printed in the terminal where the app runs. Check that Ollama is running (`open -a Ollama`) or that `NEBIUS_API_KEY` is set, that `LLM_MODEL` matches `ollama list` (or the Nebius console), and restart the app after any `.env` change |
| `/chat` returns 503 "API key is not set" | Add the key to `.env`, or switch to `LLM_PROVIDER=ollama` |
| `Model not found ... Run python src/train.py first` | Train the model first, and run from the project root |
| `ModuleNotFoundError` | Activate `.venv` and run `python -m pip install -r requirements.txt` |
| `Failed to build pillow pydantic-core` | You are not on Python 3.12; recreate `.venv` with `python3.12` |


## Results summary

The best model is chosen from the MLflow runs by `scripts/compare_runs.py`, ranked by a
recall-weighted F-score (recall counts twice as much as precision, because missing a true
case costs more than a false alarm in a screening setting), with ROC-AUC as the tie-break.

Best run per model type on the held-out test split (about 154 rows):

<!-- paste the table printed by the command below -->

Generate the table from your own runs:

```bash
python - <<'EOF'
import sys; sys.path.insert(0, "src")
import mlflow
from train import load_config

cfg = load_config()
mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
exp = mlflow.get_experiment_by_name(cfg["mlflow"]["experiment"])
runs = mlflow.search_runs([exp.experiment_id], filter_string="attributes.status = 'FINISHED'")
best = runs.sort_values("metrics.roc_auc", ascending=False).groupby("params.model_type").head(1)
cols = ["metrics.accuracy", "metrics.precision", "metrics.recall", "metrics.f1_score",
        "metrics.roc_auc", "metrics.cv_roc_auc_mean"]
print("| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC |")
print("|---|---|---|---|---|---|---|")
for _, r in best.iterrows():
    print(f"| {r['params.model_type']} | " + " | ".join(f"{r[c]:.3f}" for c in cols) + " |")
EOF
```

**Findings**

- **Impossible zeros.** Zeros in five columns are missing values, not measurements. Verify the
  counts with `python -c "import pandas as pd; df = pd.read_csv('data/diabetes.csv'); print((df[['Glucose','BloodPressure','SkinThickness','Insulin','BMI']] == 0).sum())"`.
  `Insulin` and `SkinThickness` have the most, so treating zeros as real values would have
  distorted both the scaling and the model.
- **Class imbalance.** 35% of the records are positive (268 of 768). Models are trained with
  balanced class weights, which raises recall at the cost of precision, so accuracy alone
  would be misleading.
- **Small data, noisy comparison.** With about 150 test rows, differences of a point or two
  between models are within noise, and choosing the best of several runs on one split is
  slightly optimistic. Cross-validated ROC-AUC (`cv_roc_auc_mean` in the table) is a steadier
  guide than any single test split.

**Limitations.** The data covers one population, so the model should not be expected to
generalize to other groups. Probabilities are not calibrated clinical risks, and the Low,
Medium and High bands are illustrative labels.

## Version control

| What | Where it lives |
|---|---|
| Code, configs, tests, docs | Git |
| `data/diabetes.csv` | DVC (the pointer file `data/diabetes.csv.dvc` is in Git; the CSV is ignored) |
| `models/` (trained model) | Not committed; created by `python src/train.py` |
| `.env` (API keys) | Not committed; `.env.example` has placeholders |
| `mlflow.db`, `mlartifacts/`, `reports/` | Not committed |

## Project structure

```
.
├── README.md
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── pytest.ini
├── .env.example               # template for settings (never commit the real .env)
├── configs/
│   └── config.yaml            # data, model hyperparameters, MLflow and threshold settings
├── src/
│   ├── preprocess.py          # data loading, cleaning, label encoding, preprocessing pipeline
│   ├── train.py               # model training with MLflow integration and a performance gate
│   ├── evaluate.py            # metrics and threshold checks
│   ├── llm.py                 # LLM provider helpers (Nebius, Ollama or Anthropic)
│   └── app.py                 # FastAPI service and Gradio chat interface
├── scripts/
│   └── compare_runs.py        # rank MLflow runs, select and export the best model
├── tests/
│   ├── conftest.py            # shared fixtures (real data, or a synthetic fallback)
│   ├── test_preprocess.py
│   ├── test_model.py
│   └── test_interface.py
├── notebooks/
│   └── exploration.ipynb      # EDA (optional)
└── data/
    ├── .gitkeep
    └── diabetes.csv.dvc       # DVC pointer; the CSV itself is not in Git
```

## Reflection

**What I learned.**

- A model is only as trustworthy as its data handling. The zeros-as-missing issue in this
  dataset would have silently hurt the model if I had trusted the column values.
- Keeping the LLM away from the number matters. Using the LLM only for parsing and
  explaining, and the trained model for the estimate, makes the output auditable, and range
  checks on extracted values catch most LLM mistakes before they reach the model.
- Mocking the LLM makes the application logic testable without an API key, and it separates
  "does my code handle a tool call correctly" from "does the model read this sentence
  correctly", which only a live check can answer.
- Reproducibility is mostly small habits: hyperparameters in YAML, pinned versions, fixed
  seeds, data versioned by pointer file, and secrets kept in environment variables.

**What was challenging.**

- Environment problems took real time: a Python version without prebuilt packages, a
  deprecation in MLflow's `log_model` signature, and MLflow's skops serialization refusing
  to log a scikit-learn model until its trusted types were declared.
- Getting extraction right: ambiguous phrases such as "my sugar is 148" need a clarifying
  question, not a guess, and small LLMs sometimes return a boolean or a list as text.
- Satisfying "no data or models in Git" while keeping tests that run on a fresh clone, which
  led to a synthetic fallback dataset for the tests.
- Container tooling on a managed computer: Docker Desktop's engine would not start without
  administrator rights, so it needed workarounds. (Edit this line to match what happened
  when you built the image.)

**What I would improve with more time.**

- Evaluate the extraction step on a labeled set of example messages, with accuracy per
  field, instead of only spot checks.
- Use cross-validation, or a separate validation split, for model selection and keep the
  test set for a single final measurement, and calibrate the probabilities.
- Compare more models and tune hyperparameters systematically, and add subgroup analysis.
- Add authentication, rate limiting and a privacy review before any public deployment,
  since the messages contain health information.
- Build and smoke-test the Docker image in CI, which needs a model artifact available to the
  pipeline (for example through a shared DVC remote).

## Acknowledgements

Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C., & Johannes, R.S. (1988). Using
the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proceedings of the
Symposium on Computer Applications and Medical Care*, 261-265. IEEE Computer Society Press.

## License

Add a license (for example MIT), or remove this section. Check the dataset's own license on its
Kaggle page before redistributing the data.
