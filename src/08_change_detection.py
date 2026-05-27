import argparse
import os

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from rasterio.windows import Window
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from utils import ensure_dir, load_config, write_json


def predict_tile(model, arr, device="cpu"):
    x = torch.from_numpy(arr.astype(np.float32))[None, ...].to(device)
    with torch.no_grad():
        logits = model(pixel_values=x).logits
        logits = F.interpolate(logits, size=(arr.shape[1], arr.shape[2]), mode="bilinear", align_corners=False)
    pred = torch.argmax(logits, dim=1).cpu().numpy()[0].astype(np.uint8)
    return pred


def iter_windows(height, width, tile_size):
    for row_off in range(0, height, tile_size):
        h = min(tile_size, height - row_off)
        for col_off in range(0, width, tile_size):
            w = min(tile_size, width - col_off)
            yield Window(col_off=col_off, row_off=row_off, width=w, height=h)


def predict_raster_tiled(model, in_path, out_path, device="cpu", tile_size=512):
    with rasterio.open(in_path) as src:
        meta = src.meta.copy()
        meta.update(count=1, dtype="uint8")

        with rasterio.open(out_path, "w", **meta) as dst:
            for win in iter_windows(src.height, src.width, tile_size):
                arr = src.read(window=win).astype(np.float32)
                pred = predict_tile(model, arr, device=device)
                dst.write(pred, 1, window=win)

        return src.transform


def compute_change_area_ha(pred1_path, pred2_path, cls_from, cls_to, pixel_area_m2, tile_size=1024):
    changed_pixels = 0
    with rasterio.open(pred1_path) as s1, rasterio.open(pred2_path) as s2:
        for win in iter_windows(s1.height, s1.width, tile_size):
            p1 = s1.read(1, window=win)
            p2 = s2.read(1, window=win)
            chg = np.logical_and(p1 == cls_from, p2 == cls_to)
            changed_pixels += int(np.sum(chg))
    return float(changed_pixels * pixel_area_m2 / 10000.0)


def utm_epsg_from_bounds(bounds):
    lon = (bounds.left + bounds.right) / 2.0
    lat = (bounds.top + bounds.bottom) / 2.0
    zone = int((lon + 180) / 6) + 1
    if lat >= 0:
        return 32600 + zone
    return 32700 + zone


def compute_area_ha_from_change_raster(change_path):
    with rasterio.open(change_path) as src:
        if src.crs is None:
            raise ValueError("CRS raster perubahan tidak terdefinisi.")

        if src.crs.is_projected:
            pixel_area_m2 = abs(src.transform.a * src.transform.e)
            changed = 0
            for _, win in src.block_windows(1):
                arr = src.read(1, window=win)
                changed += int(np.sum(arr == 1))
            return float(changed * pixel_area_m2 / 10000.0)

        epsg = utm_epsg_from_bounds(src.bounds)
        dst_crs = f"EPSG:{epsg}"
        with WarpedVRT(src, crs=dst_crs, resampling=Resampling.nearest) as vrt:
            pixel_area_m2 = abs(vrt.transform.a * vrt.transform.e)
            changed = 0
            for _, win in vrt.block_windows(1):
                arr = vrt.read(1, window=win)
                changed += int(np.sum(arr == 1))
            return float(changed * pixel_area_m2 / 10000.0)


def main(config_path: str):
    cfg = load_config(config_path)

    feat_dir = cfg["paths"]["feature_dir"]
    out_map_dir = cfg["paths"]["output_map_dir"]
    out_rep_dir = cfg["paths"]["output_report_dir"]
    ensure_dir(out_map_dir)
    ensure_dir(out_rep_dir)

    year_from = cfg["change_detection"]["from_year"]
    year_to = cfg["change_detection"]["to_year"]
    cls_from = cfg["change_detection"]["class_from"]
    cls_to = cfg["change_detection"]["class_to"]
    infer_tile_size = cfg.get("change_detection", {}).get("infer_tile_size", 512)

    model_path = os.path.join(cfg["paths"]["model_dir"], cfg["train"]["save_name"])
    ckpt = torch.load(model_path, map_location="cpu")
    model = SegformerForSemanticSegmentation(SegformerConfig.from_dict(ckpt["config"]))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    f1 = os.path.join(feat_dir, f"S2_IKN_{year_from}_feat.tif")
    f2 = os.path.join(feat_dir, f"S2_IKN_{year_to}_feat.tif")

    pred1_path = os.path.join(out_map_dir, f"pred_{year_from}.tif")
    pred2_path = os.path.join(out_map_dir, f"pred_{year_to}.tif")
    chg_path = os.path.join(out_map_dir, f"change_{year_from}_{year_to}_{cls_from}to{cls_to}.tif")

    tr = predict_raster_tiled(model, f1, pred1_path, device=device, tile_size=infer_tile_size)
    predict_raster_tiled(model, f2, pred2_path, device=device, tile_size=infer_tile_size)

    with rasterio.open(pred1_path) as s1, rasterio.open(pred2_path) as s2:
        meta_pred = s1.meta.copy()
        meta_pred.update(count=1, dtype="uint8")
        with rasterio.open(chg_path, "w", **meta_pred) as dst:
            for win in iter_windows(s1.height, s1.width, max(infer_tile_size, 1024)):
                p1 = s1.read(1, window=win)
                p2 = s2.read(1, window=win)
                change = np.logical_and(p1 == cls_from, p2 == cls_to).astype(np.uint8)
                dst.write(change, 1, window=win)

    area_ha = compute_area_ha_from_change_raster(chg_path)

    report = {
        "from_year": year_from,
        "to_year": year_to,
        "class_from": cls_from,
        "class_to": cls_to,
        "converted_area_ha": area_ha,
    }
    report_path = os.path.join(out_rep_dir, "change_report.json")
    write_json(report_path, report)

    print(f"Saved: {pred1_path}")
    print(f"Saved: {pred2_path}")
    print(f"Saved: {chg_path}")
    print(f"Converted area (ha): {area_ha:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
