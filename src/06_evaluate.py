import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from utils import load_config, write_json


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
        return torch.from_numpy(x), torch.from_numpy(y)


def compute_confusion(pred, target, num_classes, ignore_index=255):
    mask = target != ignore_index
    pred = pred[mask]
    target = target[mask]
    conf = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for t, p in zip(target.view(-1), pred.view(-1)):
        conf[t.long(), p.long()] += 1
    return conf


def metrics_from_conf(conf):
    num_classes = conf.shape[0]
    ious = []
    rows = []
    for c in range(num_classes):
        tp = conf[c, c].item()
        fp = conf[:, c].sum().item() - tp
        fn = conf[c, :].sum().item() - tp
        denom = tp + fp + fn
        iou = (tp / denom) if denom > 0 else 0.0
        ious.append(iou)
        rows.append({"class_id": c, "iou": iou, "tp": tp, "fp": fp, "fn": fn})
    return rows, float(np.mean(ious))


def main(config_path: str):
    cfg = load_config(config_path)
    manifest_dir = cfg["paths"]["manifest_dir"]
    model_path = os.path.join(cfg["paths"]["model_dir"], cfg["train"]["save_name"])
    report_dir = cfg["paths"]["output_report_dir"]
    os.makedirs(report_dir, exist_ok=True)

    num_classes = len(cfg["labels"]["classes"])
    ignore_index = cfg["labels"]["ignore_index"]

    ckpt = torch.load(model_path, map_location="cpu")
    config = SegformerConfig.from_dict(ckpt["config"])
    model = SegformerForSemanticSegmentation(config)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    test_ds = SegTileDataset(os.path.join(manifest_dir, "test.csv"))
    test_loader = DataLoader(test_ds, batch_size=2, shuffle=False)

    conf_total = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(pixel_values=x).logits
            logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
            pred = torch.argmax(logits, dim=1)
            conf_total += compute_confusion(pred.cpu(), y.cpu(), num_classes, ignore_index)

    cls_rows, miou = metrics_from_conf(conf_total)
    out = {
        "miou": miou,
        "per_class": cls_rows,
        "confusion_matrix": conf_total.tolist(),
    }

    out_path = os.path.join(report_dir, "evaluation_test.json")
    write_json(out_path, out)
    print(f"Saved: {out_path}")
    print(f"mIoU(test)={miou:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
