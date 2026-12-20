

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from torch.utils.data import WeightedRandomSampler


ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 0.0005
PATIENCE = 15


class ActionMLP(nn.Module):

    def __init__(self, num_classes=3):

        super().__init__()

        self.network = nn.Sequential(

            nn.Conv1d(
                198, 128,
                kernel_size=5,
                padding=2
            ),

            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Conv1d(
                128, 64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),

            nn.Flatten(),

            nn.Linear(64, 64),
            nn.ReLU(),

            nn.Dropout(0.4),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        x = x.transpose(1, 2)

        return self.network(x)


def main():

    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")

    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )

    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    # 클래스별 샘플 수 확인
    class_counts = np.bincount(
        y_train,
        minlength=3
    )

    print("\nClass counts:", class_counts)

    # 적은 클래스가 더 자주 학습되도록 설정
    sample_weights = np.array(
        [1.0 / class_counts[label] for label in y_train],
        dtype=np.float64
    )

    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights),
        num_samples=len(y_train),
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = ActionMLP(num_classes=3).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.001
    )

    best_val_loss = float("inf")
    best_val_acc = 0.0
    patience_count = 0

    for epoch in range(EPOCHS):

        model.train()

        train_loss = 0
        train_correct = 0

        for X, y in train_loader:

            X = X.to(device)
            y = y.to(device)

            # 학습 데이터에만 작은 노이즈 추가
            X = X + torch.randn_like(X) * 0.005

            optimizer.zero_grad()

            logits = model(X)

            loss = criterion(logits, y)

            loss.backward()

            optimizer.step()

            train_loss += loss.item() * len(y)

            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        model.eval()

        val_loss = 0
        val_correct = 0

        with torch.no_grad():

            for X, y in val_loader:

                X = X.to(device)
                y = y.to(device)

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
            f"Epoch {epoch + 1:03d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_val_acc = val_acc

            patience_count = 0

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_mlp.pth"
            )

        else:

            patience_count += 1

        if patience_count >= PATIENCE:

            print("\nEarly stopping!")
            break

    print("\n===== TRAINING COMPLETE =====")
    print("Best validation loss:", best_val_loss)
    print("Best validation accuracy:", best_val_acc)


if __name__ == "__main__":
    main()
