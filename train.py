import base64
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from mlflow.tracking import MlflowClient
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms


class LogisticRegression(nn.Module):
    """MLP classifier over flattened MNIST images."""

    def __init__(self, input_dim, output_dim, hidden_layers=(128, 64), dropout_rate=0.2):
        super().__init__()
        layers = []
        prev = input_dim
        for width in hidden_layers:
            layers += [nn.Linear(prev, width), nn.ReLU(), nn.Dropout(dropout_rate)]
            prev = width
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1))


CONFIG = {
    "learning_rate": 1e-3,
    "epochs": 10,
    "batch_size": 64,
    "hidden_layers": [128, 64],
    "dropout_rate": 0.2,
}


def macro_precision_recall(preds, targets, num_classes=10):
    cm = torch.bincount(
        targets * num_classes + preds, minlength=num_classes * num_classes
    ).reshape(num_classes, num_classes).float()
    tp = cm.diag()
    precision = (tp / cm.sum(dim=0).clamp(min=1)).mean().item()
    recall = (tp / cm.sum(dim=1).clamp(min=1)).mean().item()
    return precision, recall


def _fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def log_predictions(model, data, target, num_samples=10):
    """Render sample test predictions, log to MLflow, and return base64 PNG."""
    model.eval()
    device = next(model.parameters()).device
    imgs, labels = data[:num_samples], target[:num_samples]
    with torch.no_grad():
        preds = model(imgs.to(device)).argmax(dim=1).cpu()

    cols = min(5, num_samples)
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 2.4))
    axes = list(axes.flat) if hasattr(axes, "flat") else [axes]
    for ax, img, pred, label in zip(axes, imgs, preds, labels):
        unnorm = (img.squeeze(0) * 0.3081 + 0.1307).clamp(0, 1).numpy()
        ax.imshow(unnorm, cmap="gray")
        ax.set_title(
            f"Pred: {int(pred)} | True: {int(label)}",
            color="green" if pred == label else "red",
            fontsize=9,
        )
        ax.axis("off")
    for ax in axes[len(imgs):]:
        ax.axis("off")
    fig.tight_layout()
    mlflow.log_figure(fig, "sample_predictions.png")
    return _fig_to_b64(fig)

def train():
    mlflow.set_experiment("mnist-mlops")
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=CONFIG["batch_size"], shuffle=False)

    model = LogisticRegression(
        input_dim=28 * 28,
        output_dim=10,
        hidden_layers=CONFIG["hidden_layers"],
        dropout_rate=CONFIG["dropout_rate"],
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])

    with mlflow.start_run(run_name="mnist-mlp") as run:
        mlflow.log_params(CONFIG)
        global_step = 0

        for epoch in range(CONFIG["epochs"]):
            model.train()
            running_loss = 0.0
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                loss = criterion(model(data), target)
                loss.backward()
                grad_norm = sum(
                    p.grad.detach().norm(2).item() ** 2 for p in model.parameters() if p.grad is not None
                ) ** 0.5
                optimizer.step()
                running_loss += loss.item()
                if batch_idx % 100 == 0:
                    param_norm = sum(p.detach().norm(2).item() ** 2 for p in model.parameters()) ** 0.5
                    mlflow.log_metrics(
                        {
                            "train/loss": loss.item(),
                            "train/grad_norm": grad_norm,
                            "train/param_norm": param_norm,
                            "train/lr": optimizer.param_groups[0]["lr"],
                        },
                        step=global_step,
                    )
                global_step += 1

            model.eval()
            val_loss = 0.0
            all_preds, all_targets = [], []
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(device), target.to(device)
                    logits = model(data)
                    val_loss += criterion(logits, target).item()
                    all_preds.append(logits.argmax(dim=1).cpu())
                    all_targets.append(target.cpu())

            preds = torch.cat(all_preds)
            targets = torch.cat(all_targets)
            accuracy = (preds == targets).float().mean().item()
            precision, recall = macro_precision_recall(preds, targets)
            val_loss /= len(test_loader)
            train_loss = running_loss / len(train_loader)

            mlflow.log_metrics(
                {
                    "train/epoch_loss": train_loss,
                    "val/loss": val_loss,
                    "val/accuracy": accuracy,
                    "val/precision": precision,
                    "val/recall": recall,
                },
                step=epoch + 1,
            )
            print(
                f"Epoch {epoch + 1:02d}/{CONFIG['epochs']} | "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"acc={accuracy:.4f} prec={precision:.4f} rec={recall:.4f}"
            )

        sample_data, sample_target = next(iter(test_loader))
        pred_b64 = log_predictions(model, sample_data, sample_target)

        model.cpu()
        torch.save(model.state_dict(), "model.pt")
        mlflow.log_artifact("model.pt")

        print(f"MLflow run ID: {run.info.run_id}")
        print(f"MLflow UI URL: {run_url}")
        print("HTML report:   mlflow_report.html")


if __name__ == "__main__":
    train()
