import argparse
import glob
import os

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from utils import ensure_dir, load_config


def to_uint8(x):
    x = x - np.nanmin(x)
    x = x / (np.nanmax(x) + 1e-8)
    return (x * 255).astype(np.uint8)


def main(config_path: str):
    cfg = load_config(config_path)
    tiles_dir = cfg["paths"]["tiles_dir"]
    model_path = os.path.join(cfg["paths"]["model_dir"], cfg["train"]["save_name"])
    out_dir = os.path.join(cfg["paths"]["output_map_dir"], "xai_panels")
    ensure_dir(out_dir)

    target_class = cfg["xai"]["target_class"]
    max_samples = cfg["xai"]["max_samples"]
    class_names = {int(k): v for k, v in cfg["labels"]["classes"].items()}

    ckpt = torch.load(model_path, map_location="cpu")
    model = SegformerForSemanticSegmentation(SegformerConfig.from_dict(ckpt["config"]))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    img_paths = sorted(glob.glob(os.path.join(tiles_dir, "images", "*.npy")))[:max_samples]

    for img_path in img_paths:
        x = np.load(img_path).astype(np.float32)
        x = np.nan_to_num(x)
        x_t = torch.from_numpy(x)[None, ...].to(device)
        x_t.requires_grad_(True)

        out = model(pixel_values=x_t)
        logits = out.logits
        logits = F.interpolate(logits, size=(x.shape[1], x.shape[2]), mode="bilinear", align_corners=False)
        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(probs, dim=1).detach().cpu().numpy()[0].astype(np.uint8)

        score = probs[:, target_class, :, :].mean()
        model.zero_grad(set_to_none=True)
        score.backward()

        grad = x_t.grad.detach().cpu().numpy()[0]
        sal = np.mean(np.abs(grad), axis=0)

        rgb = np.stack([x[2], x[1], x[0]], axis=-1)
        rgb = np.clip(rgb, 0, 0.3) / 0.3
        rgb = np.clip(rgb, 0.0, 1.0)

        heat_u8 = to_uint8(sal)
        heat_color = cm.get_cmap("jet")(heat_u8 / 255.0)[..., :3]
        overlay = np.clip((0.6 * rgb) + (0.4 * heat_color), 0.0, 1.0)

        # warna kelas untuk prediksi
        palette = np.array(
            [
                [0, 0, 0],        # background
                [34, 139, 34],    # hutan_produksi
                [220, 20, 60],    # area_terbangun
            ],
            dtype=np.uint8,
        )
        pred_color = palette[np.clip(pred, 0, palette.shape[0] - 1)]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(rgb)
        axes[0].set_title("RGB")
        axes[0].axis("off")

        axes[1].imshow(pred_color)
        axes[1].set_title("Prediksi Kelas")
        axes[1].axis("off")

        axes[2].imshow(overlay)
        axes[2].set_title(f"XAI (target={class_names.get(target_class, target_class)})")
        axes[2].axis("off")

        name = os.path.basename(img_path).replace(".npy", "")
        out_path = os.path.join(out_dir, f"panel_{name}.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"Saved XAI panels: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
