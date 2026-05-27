import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from utils import ensure_dir, load_config, set_seed


class SegTileDataset(Dataset):
    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        x = np.load(row["image"]).astype(np.float32)
        y = np.load(row["mask"]).astype(np.int64)

        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = torch.from_numpy(x)
        y = torch.from_numpy(y)
        return x, y


def compute_miou(pred, target, num_classes, ignore_index=255):
    ious = []
    for cls in range(num_classes):
        valid = target != ignore_index
        p = (pred == cls) & valid
        t = (target == cls) & valid
        inter = torch.logical_and(p, t).sum().item()
        union = torch.logical_or(p, t).sum().item()
        if union == 0:
            continue
        ious.append(inter / union)
    if len(ious) == 0:
        return 0.0
    return float(np.mean(ious))


def run_epoch(model, loader, optimizer, device, num_classes, ignore_index=255, train=True):
    model.train(train)
    total_loss = 0.0
    total_miou = 0.0
    n = 0

    for x, y in tqdm(loader, leave=False):
        x = x.to(device)
        y = y.to(device)

        out = model(pixel_values=x)
        logits = out.logits
        logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)

        loss = F.cross_entropy(logits, y, ignore_index=ignore_index)

        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            pred = torch.argmax(logits, dim=1)
            miou = compute_miou(pred, y, num_classes, ignore_index)

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_miou += miou * bs
        n += bs

    return total_loss / max(1, n), total_miou / max(1, n)


def main(config_path: str):
    cfg = load_config(config_path)
    set_seed(cfg["project"]["seed"])

    manifest_dir = cfg["paths"]["manifest_dir"]
    model_dir = cfg["paths"]["model_dir"]
    ensure_dir(model_dir)

    train_cfg = cfg["train"]
    batch_size = train_cfg["batch_size"]
    num_workers = train_cfg["num_workers"]
    epochs = train_cfg["epochs"]
    lr = train_cfg["lr"]
    wd = train_cfg["weight_decay"]
    save_name = train_cfg["save_name"]

    num_classes = len(cfg["labels"]["classes"])
    ignore_index = cfg["labels"]["ignore_index"]

    train_ds = SegTileDataset(os.path.join(manifest_dir, "train.csv"))
    val_ds = SegTileDataset(os.path.join(manifest_dir, "val.csv"))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    first_x, _ = train_ds[0]
    num_channels = int(first_x.shape[0])

    config = SegformerConfig(
        num_labels=num_classes,
        num_channels=num_channels,
        id2label={int(k): v for k, v in cfg["labels"]["classes"].items()},
        label2id={v: int(k) for k, v in cfg["labels"]["classes"].items()},
    )
    model = SegformerForSemanticSegmentation(config)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    best_val = -1.0
    best_path = os.path.join(model_dir, save_name)

    for epoch in range(1, epochs + 1):
        tr_loss, tr_miou = run_epoch(model, train_loader, optimizer, device, num_classes, ignore_index, train=True)
        va_loss, va_miou = run_epoch(model, val_loader, optimizer, device, num_classes, ignore_index, train=False)

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={tr_loss:.4f} train_mIoU={tr_miou:.4f} | "
            f"val_loss={va_loss:.4f} val_mIoU={va_miou:.4f}"
        )

        if va_miou > best_val:
            best_val = va_miou
            torch.save({"model_state": model.state_dict(), "config": config.to_dict()}, best_path)
            print(f"Saved best model -> {best_path}")

    print(f"Training selesai. Best val mIoU={best_val:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
