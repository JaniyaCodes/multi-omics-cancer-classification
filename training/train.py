import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.fusion_model import LateFusionModel
from training.dataset import MultiOmicsDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_count = 0

    for xr, xm, xc, y in loader:
        xr = xr.to(device)
        xm = xm.to(device)
        xc = xc.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits = model(xr, xm, xc)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_count += bs

    return total_loss / max(total_count, 1)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    with torch.no_grad():
        for xr, xm, xc, y in loader:
            xr = xr.to(device)
            xm = xm.to(device)
            xc = xc.to(device)
            y = y.to(device)

            logits = model(xr, xm, xc)
            loss = criterion(logits, y)
            preds = logits.argmax(dim=1)

            bs = y.size(0)
            total_loss += loss.item() * bs
            total_correct += (preds == y).sum().item()
            total_count += bs

    avg_loss = total_loss / max(total_count, 1)
    accuracy = total_correct / max(total_count, 1)
    return avg_loss, accuracy


def main() -> None:
    data_dir = Path("datasets/processed")
    output_dir = Path("experiments")
    output_dir.mkdir(parents=True, exist_ok=True)

    batch_size = 64
    eval_batch_size = 256
    epochs = 20
    lr = 0.001
    seed = 42

    set_seed(seed)

    train_ds = MultiOmicsDataset(data_dir=data_dir, split="train")
    test_ds = MultiOmicsDataset(data_dir=data_dir, split="test")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False)

    # sets output size of final layer
    num_classes = int(train_ds.y.max().item()) + 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LateFusionModel(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, test_loader, criterion, device)
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} | loss={val_loss:.4f} | acc={val_acc:.4f}"
        )

    checkpoint_path = output_dir / "model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_classes": num_classes,
        },
        checkpoint_path,
    )
    print(f"Saved model: {checkpoint_path}")


if __name__ == "__main__":
    main()
