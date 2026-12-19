
from pathlib import Path
import sys
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
if "--data" in sys.argv[:-1]:   # e.g. --data dataset_upper
    DATA_DIR = ROOT / "data" / sys.argv[sys.argv.index("--data") + 1]
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEED = 42
ARCH = "mlp"            # --arch cnn : experiment 2 (1D CNN over time)
if "--arch" in sys.argv[:-1]:
    ARCH = sys.argv[sys.argv.index("--arch") + 1]
if "--seed" in sys.argv[:-1]:
    SEED = int(sys.argv[sys.argv.index("--seed") + 1])


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=4):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


class ActionCNN1D(nn.Module):
    """Experiment 2: convolution along the time axis.
    input (B, 30, F) -> treat F joint values as channels, slide a 5-frame filter over time,
    then average over time, so the model looks at how the joints MOVE over a few frames."""
    def __init__(self, in_features=99, num_classes=4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):                      # x: (B, T, F)
        h = self.conv(x.transpose(1, 2))       # (B, 64, 1)
        return self.fc(h.squeeze(-1))


def build_model(arch, seq_len, n_feat, num_classes):
    if arch == "cnn":
        return ActionCNN1D(in_features=n_feat, num_classes=num_classes)
    return ActionMLP(input_size=seq_len * n_feat, num_classes=num_classes)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device, "| seed:", SEED)

    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create MLP model (number of classes comes from labels.json)
    model = build_model(ARCH, X_train.shape[1], X_train.shape[2], len(labels)).to(device)
    print("Model:", ARCH, "| params:", sum(p.numel() for p in model.parameters()))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0
    prefix = f"best_{ARCH}" if DATA_DIR.name == "dataset" else f"best_{ARCH}_{DATA_DIR.name.replace('dataset_', '')}"
    save_path = MODEL_DIR / (f"{prefix}.pth" if SEED == 42 else f"{prefix}_seed{SEED}.pth")

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                save_path
            )

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}  -> {save_path.name}")


if __name__ == "__main__":
    main()
