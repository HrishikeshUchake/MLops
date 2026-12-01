# MNIST Classifier with PyTorch, MLflow & FastAPI

## Overview

Trains a 2-hidden-layer MLP (`784 -> 128 -> 64 -> 10`, ReLU, dropout 0.2) on MNIST using PyTorch and Adam (`lr=1e-3`, batch size 64, 10 epochs), and serves the trained weights (`model.pt`) via FastAPI and Docker.

Tracked in MLflow (`experiment="mnist-mlops"`) (W&B banned both my accounts for no reason and hasn't replied my customer support email but I have prior experience and certifications in MLflow):
- Hyperparameters: `learning_rate`, `epochs`, `batch_size`, `hidden_layers`, `dropout_rate`
- Step metrics: `train/loss`, `train/grad_norm`, `train/param_norm`, `train/lr`
- Epoch metrics: `train/epoch_loss`, `val/loss`, `val/accuracy`, `val/precision`, `val/recall`
- Artifacts: `sample_predictions.png`, `model.pt`, and self-contained `mlflow_report.html`

Verified local run (10 epochs): `val/accuracy = 0.9779`, `val/precision = 0.9779`, `val/recall = 0.9777`, `val/loss = 0.0751`. Trained weights are saved to `model.pt` via `torch.save(model.state_dict(), "model.pt")`.

Serving (`app.py`):
- `GET /health` — liveness check (`{"status": "ok"}`)
- `POST /predict/` — accepts an uploaded image (<= 5 MB), resizes to 28x28 grayscale with MNIST normalization, and returns `{"prediction": int, "confidence": float}`

CI/CD (`.github/workflows/deploy.yml`): runs `pytest`, builds and pushes the Docker image to GHCR on pushes to `main`, and optionally triggers `secrets.DEPLOY_HOOK_URL`.

## Running Locally

```bash
pip install -r requirements.txt
python3 train.py
pytest
python3 app.py
```

Test inference against the running server:

```bash
curl -X POST http://127.0.0.1:8000/predict/ -F "file=@digit.png"
```

To inspect runs, charts, and artifacts in the interactive MLflow UI:

```bash
mlflow ui
```

## Building and Running with Docker

```bash
docker build -t mnist-fastapi .
docker run -p 8000:8000 mnist-fastapi
```

Verify the container:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict/ -F "file=@digit.png"
```

## MLflow Report (Replacing W&B Report)

- Static HTML report (open directly in any browser): [mlflow_report.html](./mlflow_report.html)
- Interactive MLflow UI run (after running `mlflow ui`): http://127.0.0.1:5000/#/experiments/1/runs/0ce7f47eadaf4299a6716baf02df0d30
- Run ID: `0ce7f47eadaf4299a6716baf02df0d30`
