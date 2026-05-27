import argparse
import os

import numpy as np
import rasterio
from tqdm import tqdm

from utils import ensure_dir, load_config


def tile_bounds(height, width, tile_size, stride):
    for r0 in range(0, max(1, height - tile_size + 1), stride):
        for c0 in range(0, max(1, width - tile_size + 1), stride):
            r1 = r0 + tile_size
            c1 = c0 + tile_size
            if r1 <= height and c1 <= width:
                yield r0, r1, c0, c1


def main(config_path: str):
    cfg = load_config(config_path)
    feat_dir = cfg["paths"]["feature_dir"]
    label_dir = cfg["paths"]["label_raster_dir"]
    tiles_dir = cfg["paths"]["tiles_dir"]
    years = cfg["data"]["years"]

    tile_size = cfg["tiling"]["tile_size"]
    stride = cfg["tiling"]["stride"]
    min_valid_ratio = cfg["tiling"]["min_valid_ratio"]
    max_ignore_ratio = cfg["tiling"].get("max_ignore_ratio", 0.7)
    ignore_index = cfg["labels"]["ignore_index"]

    img_tile_dir = os.path.join(tiles_dir, "images")
    mask_tile_dir = os.path.join(tiles_dir, "masks")
    ensure_dir(img_tile_dir)
    ensure_dir(mask_tile_dir)

    for year in years:
        feat_path = os.path.join(feat_dir, f"S2_IKN_{year}_feat.tif")
        mask_path = os.path.join(label_dir, f"mask_{year}.tif")

        if not os.path.exists(feat_path):
            print(f"Skip {year}: feature tif tidak ada")
            continue
        if not os.path.exists(mask_path):
            print(f"Skip {year}: mask tidak ada -> {mask_path}")
            continue

        with rasterio.open(feat_path) as src_img:
            img = src_img.read().astype(np.float32)
            img_meta = src_img.meta.copy()

        with rasterio.open(mask_path) as src_mask:
            mask = src_mask.read(1).astype(np.uint8)

        _, h, w = img.shape
        count = 0

        for r0, r1, c0, c1 in tqdm(list(tile_bounds(h, w, tile_size, stride)), desc=f"Tiling {year}"):
            img_tile = img[:, r0:r1, c0:c1]
            mask_tile = mask[r0:r1, c0:c1]

            valid_ratio = float(np.mean(np.isfinite(img_tile)))
            if valid_ratio < min_valid_ratio:
                continue
            ignore_ratio = float(np.mean(mask_tile == ignore_index))
            if ignore_ratio > max_ignore_ratio:
                continue

            tile_id = f"{year}_{r0}_{c0}"
            out_img = os.path.join(img_tile_dir, f"{tile_id}.npy")
            out_msk = os.path.join(mask_tile_dir, f"{tile_id}.npy")

            np.save(out_img, img_tile)
            np.save(out_msk, mask_tile)
            count += 1

        print(f"{year}: {count} tiles disimpan")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
