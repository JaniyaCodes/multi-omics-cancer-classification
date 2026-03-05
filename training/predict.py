from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.fusion_model import LateFusionModel
from training.dataset import MultiOmicsDataset

"""
This file runs nn using saved weights trained in train.py. Meant to just run nn instead of train
for this too work, you will need "experiments/model.pt", which train will create after running
"""


def main() -> None:
    data_dir = Path("datasets/processed")
    checkpoint_path = Path("experiments/model.pt")
    batch_size = 256
    preview_n = 10

    # need checkpoint "experiments/model.pt" to use this file
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    num_classes = int(ckpt["num_classes"])
    use_rna = bool(ckpt.get("use_rna", True))
    use_meth = bool(ckpt.get("use_meth", True))
    use_cnv = bool(ckpt.get("use_cnv", True))

    model = LateFusionModel(
        num_classes=num_classes,
        use_rna=use_rna,
        use_meth=use_meth,
        use_cnv=use_cnv,
    )
    model.load_state_dict(ckpt["model_state_dict"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    ds = MultiOmicsDataset(data_dir=data_dir, split="test")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    label_classes = np.load(data_dir / "label_classes.npy", allow_pickle=True)

    y_true_all: list[np.ndarray] = []
    y_pred_all: list[np.ndarray] = []

    with torch.no_grad():
        for xr, xm, xc, y in loader:
            xr = xr.to(device)
            xm = xm.to(device)
            xc = xc.to(device)
            y = y.to(device)

            logits = model(xr, xm, xc)
            preds = logits.argmax(dim=1)

            y_true_all.append(y.cpu().numpy())
            y_pred_all.append(preds.cpu().numpy())

    y_true = np.concatenate(y_true_all) if y_true_all else np.array([], dtype=np.int64)
    y_pred = np.concatenate(y_pred_all) if y_pred_all else np.array([], dtype=np.int64)

    accuracy = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    print(f"Test samples: {len(y_true)}")
    print(f"Test accuracy: {accuracy:.4f}")
    print("")
    print(f"First {min(preview_n, len(y_true))} predictions:")

    for i in range(min(preview_n, len(y_true))):
        true_id = int(y_true[i])
        pred_id = int(y_pred[i])
        true_name = (
            str(label_classes[true_id])
            if true_id < len(label_classes)
            else str(true_id)
        )
        pred_name = (
            str(label_classes[pred_id])
            if pred_id < len(label_classes)
            else str(pred_id)
        )
        print(f"{i:03d} true={true_name} ({true_id}) | pred={pred_name} ({pred_id})")


if __name__ == "__main__":
    main()
