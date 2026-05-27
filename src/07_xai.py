import argparse
import glob
import os

import matplotlib.cm as cm
import matplotlib.image as mpimg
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
    out_dir = os.path.join(cfg["paths"]["output_map_dir"], "xai")
    ensure_dir(out_dir)

    target_class = cfg["xai"]["target_class"]
    max_samples = cfg["xai"]["max_samples"]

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

        score = probs[:, target_class, :, :].mean()
        model.zero_grad(set_to_none=True)
        score.backward()

        grad = x_t.grad.detach().cpu().numpy()[0]
        sal = np.mean(np.abs(grad), axis=0)

        rgb = np.stack([x[2], x[1], x[0]], axis=-1)
        rgb = np.clip(rgb, 0, 0.3) / 0.3
        rgb_f = np.clip(rgb, 0.0, 1.0)

        heat_u8 = to_uint8(sal)
        heat_color = cm.get_cmap("jet")(heat_u8 / 255.0)[..., :3]
        overlay = (0.6 * rgb_f) + (0.4 * heat_color)
        overlay = np.clip(overlay, 0.0, 1.0)

        name = os.path.basename(img_path).replace(".npy", "")
        out_path = os.path.join(out_dir, f"xai_{name}.png")
        mpimg.imsave(out_path, overlay)

    print(f"Saved XAI maps: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
