# Diabetes Risk Prediction: ML Model with an LLM Interface

An end-to-end machine learning project that estimates diabetes risk from medical and
demographic data (glucose, BMI, age and more) using the Pima Indians Diabetes dataset.
A trained scikit-learn model produces the risk estimate, and a language model provides a
plain-English chat interface: it extracts measurements from free text and explains the
result. The project uses MLOps practices: experiment tracking (MLflow), data versioning
(DVC), automated tests, a performance gate, and Docker.

> **Disclaimer:** this is an educational project. The estimates come from a statistical
> model trained on a small research dataset (768 people) and are not a diagnosis or
> medical advice.

## How it works

```
user text ──> LLM extracts values ──> validation ──> trained ML model ──> risk probability
                (tool calling)         (ranges)        (scikit-learn)             │
                                                                                  v
                                            LLM writes a plain-language explanation
```

The risk number always comes from the trained model. The language model only extracts
the values a user typed and explains the result.

## Dataset

[Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
(National Institute of Diabetes and Digestive and Kidney Diseases): 768 rows, 8 numeric
features, and a binary target `Outcome` (1 = diabetes). All patients are women of Pima
Indian heritage aged 21 or older.

| Feature | Meaning |
|---|---|
| `Pregnancies` | Number of pregnancies |
| `Glucose` | 2-hour plasma glucose from an oral glucose tolerance test (mg/dL) |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skinfold thickness (mm) |
| `Insulin` | 2-hour serum insulin (mu U/ml) |
| `BMI` | Body mass index (kg/m^2) |
| `DiabetesPedigreeFunction` | Family-history score |
| `Age` | Age in years |

**Data quality note:** in this file, a value of `0` in `Glucose`, `BloodPressure`,
`SkinThickness`, `Insulin` and `BMI` is physiologically impossible and means "not
measured". `preprocess.py` converts these zeros to missing values, and the model pipeline
imputes them with the training median. The imputation is fitted on training data only, to
avoid leaking information from the test set.

**Limitations:** the dataset is small and covers one population, so the model should not
be expected to generalize to other groups. Metrics from a roughly 150-row test set vary by
a few points between random splits.

## Project structure

```
.
├── README.md
├── requirements.txt
├── Dockerfile
├── pytest.ini
├── .env.example               # template for settings (never commit the real .env)
├── configs/
│   └── config.yaml            # data, model, MLflow and threshold settings
├── src/
│   ├── preprocess.py          # data loading, cleaning and the preprocessing pipeline
│   ├── train.py               # model training with MLflow integration
│   ├── evaluate.py            # metrics and performance-threshold checks
│   ├── llm.py                 # LLM provider helpers (local Ollama by default)
│   └── app.py                 # FastAPI service and chat interface
├── tests/
│   ├── test_preprocess.py
│   ├── test_model.py
│   └── test_interface.py
├── notebooks/
│   └── exploration.ipynb      # EDA and experimentation (optional)
├── models/                    # trained model, created by train.py (not committed)
└── data/
    └── .gitkeep               # diabetes.csv is tracked with DVC, not committed to Git
```

## Setup

Requires Python 3.12.

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

cp .env.example .env
```

### Get the data

Download `diabetes.csv` from the
[Kaggle dataset page](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
(a free account is required) and place it at `data/diabetes.csv`. Check that it has a
header row and 768 data rows:

```bash
head -1 data/diabetes.csv
wc -l data/diabetes.csv       # 769 lines including the header
```

If you have access to the project's DVC remote, run `dvc pull` instead.

### Configure the language model

The chat interface uses a free local model served by [Ollama](https://ollama.com), so no
API key is needed and the health data you type never leaves your machine.

1. Install Ollama from https://ollama.com/download and open the app.
2. Pull a model that supports tool calling:
   ```bash
   ollama pull llama3.1
   ollama list
   ```
3. Check that `.env` contains:
   ```
   LLM_PROVIDER=ollama
   LLM_MODEL=llama3.1
   OLLAMA_BASE_URL=http://localhost:11434/v1
   MODEL_PATH=models/model.joblib
   ```

To use the Anthropic API instead, set `LLM_PROVIDER=anthropic`, `LLM_MODEL` to a model
name, and `ANTHROPIC_API_KEY` in `.env`. Never commit `.env`.

## Usage

Run everything from the project root with the virtual environment active.

```bash
python src/train.py      # train, log to MLflow, save models/model.joblib
python src/app.py        # start the API and chat interface
```

`preprocess.py`, `evaluate.py` and `llm.py` are helper modules that the two scripts
import, so you do not run them directly.

Then open:

- Chat interface: http://localhost:8000/ui
- Interactive API docs: http://localhost:8000/docs

Ollama must be running for the chat interface. The `/predict` endpoints work without it.

### Training

```bash
python src/train.py                                  # model type from configs/config.yaml
python src/train.py --model-type random_forest       # logistic_regression | random_forest | gradient_boosting
```

Each run:

1. loads and validates the data, and converts impossible zeros to missing values;
2. splits the data 80/20 with a stratified split;
3. builds a pipeline (median imputation, scaling, classifier) and estimates 5-fold
   cross-validated ROC-AUC on the training split;
4. evaluates on the held-out test split;
5. logs parameters, metrics and the model to MLflow, and saves `models/model.joblib`;
6. exits with code 1 if any metric is below the minimum in the `thresholds` section of
   `configs/config.yaml`.

Each training run overwrites `models/model.joblib`, so finish with the model you want to
serve.

### Experiment tracking

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://127.0.0.1:5000 and use the **Runs** tab to compare parameters and metrics
across runs.

### API

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Status and whether the model file was found |
| `/health` | GET | Returns 503 if the model is not loaded |
| `/predict` | POST | Risk from structured measurements |
| `/predict-batch` | POST | Risk for a list of records |
| `/chat` | POST | Free-text message: extract values, predict, explain |
| `/model-info` | GET | Model type and feature names |

Provide at least 3 measurements. Omit a field, or send `null`, for anything that was not
measured. Do not send `0` for an unknown value.

```bash
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "plasma_glucose_concentration": 148,
  "body_mass_index": 32.5,
  "age_years": 45
}'
```

```bash
curl -s -X POST localhost:8000/chat -H "Content-Type: application/json" -d '{
  "message": "I am 45, BMI 32.5, 2-hour glucose 148 mg/dL, blood pressure 72"
}'
```

The first `/chat` call can take up to a minute while Ollama loads the model.

The risk bands (Low below 0.3, Medium below 0.7, High otherwise) are illustrative labels
for wording only. The model is trained with balanced class weights, so its probabilities
are not calibrated clinical risks.

## Configuration

All settings are in `configs/config.yaml`.

| Section | Key | Meaning |
|---|---|---|
| `data` | `path`, `target`, `test_size`, `random_state` | Dataset location and split |
| `mlflow` | `experiment`, `tracking_uri` | Experiment name and tracking store |
| `model` | `type`, `output_path`, per-model hyperparameters | Model choice and settings |
| `thresholds` | `accuracy`, `recall`, `roc_auc` | Minimum test metrics; training exits 1 if one is not met |

## Testing

```bash
python -m pytest tests/ -v
```

The test suite covers preprocessing, the model, and the chat interface. The interface
tests mock the language model, so they run without Ollama or an API key.

## Docker

Train the model first, because the image copies `models/`:

```bash
python src/train.py
docker build -t diabetes-app .
docker run -p 7860:7860 \
  -e LLM_PROVIDER=ollama \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434/v1 \
  diabetes-app
```

Open http://localhost:7860/ui. Inside a container, `localhost` refers to the container, so
the app reaches Ollama on your computer through `host.docker.internal`. Secrets are passed
at run time with `-e` and are never baked into the image.

## Data versioning

`data/diabetes.csv` is tracked with DVC. Git stores only a small `.dvc` pointer file.

```bash
dvc add data/diabetes.csv
git add data/diabetes.csv.dvc data/.gitignore
dvc push                     # upload to the DVC remote
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `Model not found ... Run python src/train.py first` | Train the model, and run from the project root |
| `/chat` returns 502 or "could not reach the language model" | Start the Ollama app (`open -a Ollama`) and check `ollama list` |
| Extraction returns nothing useful | Use a model with tool support; try rewording the message |
| `ModuleNotFoundError` | Activate `.venv` and run `python -m pip install -r requirements.txt` |
| `Failed to build pillow pydantic-core` | You are not on Python 3.12; recreate `.venv` with `python3.12` |
| `No module named 'preprocess'` in pytest | Run from the project root with `pytest.ini` (`pythonpath = src`) present |
| `Address already in use` | Another process uses the port; stop it or set `PORT=8001` |

## Privacy

The app does not store or log what users type. Keep it that way when you modify it,
because the messages contain health information. With the default Ollama setup, nothing is
sent to an outside service.

## Acknowledgements

Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C., & Johannes, R.S. (1988). Using
the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proceedings of the
Symposium on Computer Applications and Medical Care*, 261-265. IEEE Computer Society Press.

## License

Add a license (for example MIT), or remove this section. Check the dataset's own license on
its Kaggle page before redistributing the data.
