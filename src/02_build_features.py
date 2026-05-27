import argparse
import os

import numpy as np
import rasterio

from utils import ensure_dir, load_config


def compute_ndvi(nir, red, eps=1e-6):
    return (nir - red) / (nir + red + eps)


def compute_ndbi(swir1, nir, eps=1e-6):
    return (swir1 - nir) / (swir1 + nir + eps)


def main(config_path: str):
    cfg = load_config(config_path)
    in_dir = cfg["paths"]["raw_s2_dir"]
    out_dir = cfg["paths"]["feature_dir"]
    years = cfg["data"]["years"]
    eps = cfg["features"]["eps"]

    ensure_dir(out_dir)

    for year in years:
        in_path = os.path.join(in_dir, f"S2_IKN_{year}.tif")
        if not os.path.exists(in_path):
            print(f"Skip {year}: raw tidak ditemukan")
            continue

        with rasterio.open(in_path) as src:
            arr = src.read().astype(np.float32)
            meta = src.meta.copy()

        # band order: B2,B3,B4,B8,B11,B12
        b4 = arr[2]
        b8 = arr[3]
        b11 = arr[4]

        ndvi = compute_ndvi(b8, b4, eps)
        ndbi = compute_ndbi(b11, b8, eps)

        out = np.concatenate([arr, ndvi[None, ...], ndbi[None, ...]], axis=0)
        meta.update(count=out.shape[0], dtype="float32")

        out_path = os.path.join(out_dir, f"S2_IKN_{year}_feat.tif")
        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(out.astype(np.float32))

        print(f"Saved: {out_path} | bands={out.shape[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
