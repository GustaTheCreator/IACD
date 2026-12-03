# Heart Disease Prediction Pipeline

Coursework project (IACD): patient records are streamed through Kafka, scored by a scikit-learn model behind a FastAPI service, stored in InfluxDB and shown in Grafana. Everything runs with Docker Compose. Code comments and logs are in Portuguese.

## Architecture

```
producer ──> Kafka: heart-disease-input ──┬──> consumer ───────────> API ──> InfluxDB ──> Grafana
                                          └──> analytics consumer ─> API ──┬─> InfluxDB
                                                                           └─> Kafka: heart-disease-analytics
```

| Compose service | Role |
|---|---|
| `kafka-producer` | Sends one record every 5 s: every third is one of 8 real UCI rows, the others are random values |
| `kafka-consumer` | Scores each record through the API and stores the result |
| `spark-streaming` | Aggregates batches (10 records or 30 s). It is a plain `kafka-python` consumer and does not use Spark |
| `spark-master`, `spark-worker` | A standalone Spark cluster. No job is submitted to it |
| `heart-disease-api` | FastAPI service that loads the model from `models/` |
| `zookeeper`, `kafka`, `kafka-ui` | Message broker and its web UI |
| `influxdb`, `grafana` | Time series storage and dashboards |

## Run

Requires Docker with Compose.

```bash
docker compose up -d --build
docker compose logs -f kafka-consumer
docker compose down        # add -v to also delete the stored data
```

| Interface | URL | Login |
|---|---|---|
| Grafana (folder "Heart Disease") | http://localhost:3000 | `admin` / `admin` |
| API docs | http://localhost:8000/docs | |
| Kafka UI | http://localhost:8080 | |
| Spark master UI | http://localhost:8081 | |
| InfluxDB | http://localhost:8086 | `admin` / `adminpassword` |

Ports 2181, 7077, 9092 and 9101 are also published. The passwords and the InfluxDB token in the repository are demo values for local use only.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/model/info` | Model type and feature names |
| POST | `/predict` | Score one patient |
| POST | `/predict/batch` | Score a list (`{"patients": [...]}`) |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"age":67,"sex":1,"cp":4,"trestbps":160,"chol":286,"fbs":0,"restecg":2,"thalach":108,"exang":1,"oldpeak":1.5,"slope":2,"ca":3,"thal":3}'
```

### Input features

Values use the coding of the UCI dataset.

| Feature | Meaning |
|---|---|
| `age` | Age in years |
| `sex` | 1 male, 0 female |
| `cp` | Chest pain type: 1 typical angina, 2 atypical angina, 3 non-anginal, 4 asymptomatic |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar above 120 mg/dl (1 yes, 0 no) |
| `restecg` | Resting ECG: 0 normal, 1 ST-T abnormality, 2 left ventricular hypertrophy |
| `thalach` | Maximum heart rate |
| `exang` | Exercise induced angina (1 yes, 0 no) |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of the peak ST segment: 1 up, 2 flat, 3 down |
| `ca` | Major vessels coloured by fluoroscopy (0-3) |
| `thal` | 3 normal, 6 fixed defect, 7 reversible defect |

## Model

Data: [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease), 303 patients, 297 after dropping rows with missing values. The target is "no disease" against any degree of disease. Features are standardised, with an 80/20 stratified split (seed 42, 60 test patients).

| Model | Accuracy | ROC AUC |
|---|---|---|
| Logistic regression (saved) | 0.833 | 0.950 |
| Random forest, 100 trees, depth 10 | 0.867 | 0.942 |

The training script keeps the model with the highest ROC AUC. With 60 test patients the difference between the two is not meaningful. This is a course exercise, not a medical tool.

## Development

```bash
pip install -r requirements.txt
python src/test_pipeline.py                  # checks without running services
python src/machine_learning/example_usage.py # use the predictor directly
python -m src.machine_learning.train         # retrain (downloads the dataset)
```

The files in `models/` were saved with scikit-learn 1.7.2, which `requirements.txt` pins.

## Layout

```
src/api/               FastAPI service
src/kafka/             producer and consumer
src/spark/             analytics consumer
src/machine_learning/  training, predictor, exploration notebook (ml.ipynb)
src/grafana/           provisioned data source and dashboards
src/utils/             InfluxDB connection helper
src/config.py          environment based configuration
models/                saved model, scaler and feature names
```
