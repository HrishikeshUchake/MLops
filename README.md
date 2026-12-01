# MNIST Classifier with PyTorch & MLflow

## Overview

Trains a 2-hidden-layer MLP (`784 -> 128 -> 64 -> 10`, ReLU, dropout 0.2) on MNIST using PyTorch and Adam (`lr=1e-3`, batch size 64, 10 epochs).

Tracked in MLflow (`experiment="mnist-mlops"`) (W&B banned both my accounts for no reason and hasn't replied my customer support email but I have prior experience and certifications in MLflow):
- Hyperparameters: `learning_rate`, `epochs`, `batch_size`, `hidden_layers`, `dropout_rate`
- Step metrics: `train/loss`, `train/grad_norm`, `train/param_norm`, `train/lr`
- Epoch metrics: `train/epoch_loss`, `val/loss`, `val/accuracy`, `val/precision`, `val/recall`
- Artifacts: `sample_predictions.png`, `model.pt`, and self-contained `mlflow_report.html`

Verified local run (10 epochs): `val/accuracy = 0.9779`, `val/precision = 0.9779`, `val/recall = 0.9777`, `val/loss = 0.0751`. Trained weights are saved to `model.pt` via `torch.save(model.state_dict(), "model.pt")`.

## Running Locally

```bash
pip install -r requirements.txt
python3 train.py
```

To inspect runs, charts, and artifacts in the interactive MLflow UI:

```bash
mlflow ui
```

## MLflow Report (Replacing W&B Report)

- Static HTML report (open directly in any browser): [mlflow_report.html](./mlflow_report.html)
- Interactive MLflow UI run (after running `mlflow ui`): http://127.0.0.1:5000/#/experiments/1/runs/0ce7f47eadaf4299a6716baf02df0d30
- Run ID: `0ce7f47eadaf4299a6716baf02df0d30`

