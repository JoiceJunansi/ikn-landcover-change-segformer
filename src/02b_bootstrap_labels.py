import argparse
import os

import numpy as np
import rasterio

from utils import ensure_dir, load_config


def main(config_path: str):
    cfg = load_config(config_path)
    feat_dir = cfg["paths"]["feature_dir"]
    out_dir = cfg["paths"]["label_raster_dir"]
    years = cfg["data"]["years"]

    ensure_dir(out_dir)

    # Threshold awal (bootstrap, bisa disesuaikan)
    ndvi_tree_thr = 0.45
    ndbi_built_thr = 0.12
    ndvi_built_max = 0.35

    for year in years:
        feat_path = os.path.join(feat_dir, f"S2_IKN_{year}_feat.tif")
        if not os.path.exists(feat_path):
            print(f"Skip {year}: feature tif tidak ada")
            continue

        with rasterio.open(feat_path) as src:
            arr = src.read().astype(np.float32)
            meta = src.meta.copy()
            src_nodata = src.nodata

        # Band index pada _feat.tif:
        # 0:B2, 1:B3, 2:B4, 3:B8, 4:B11, 5:B12, 6:NDVI, 7:NDBI
        ndvi = arr[6]
        ndbi = arr[7]

        # Kelas: 0 background, 1 hutan_produksi, 2 area_terbangun
        mask = np.zeros(ndvi.shape, dtype=np.uint8)

        tree_mask = (ndvi >= ndvi_tree_thr) & (ndbi < ndbi_built_thr)
        built_mask = (ndbi >= ndbi_built_thr) & (ndvi <= ndvi_built_max)

        mask[tree_mask] = 1
        mask[built_mask] = 2

        # area invalid -> 255 (ignore)
        # 1) non-finite
        invalid = ~np.isfinite(ndvi) | ~np.isfinite(ndbi)
        # 2) nodata dari raster sumber (jika ada)
        if src_nodata is not None:
            nodata_mask = np.all(np.isclose(arr[:6], src_nodata, atol=1e-7), axis=0)
            invalid = invalid | nodata_mask
        # 3) lubang hitam hasil cloud masking (seluruh band spektral ~0)
        black_hole = np.all(np.abs(arr[:6]) <= 1e-7, axis=0)
        invalid = invalid | black_hole
        mask[invalid] = 255

        out_path = os.path.join(out_dir, f"mask_{year}.tif")
        meta.update(count=1, dtype="uint8", nodata=255)

        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(mask, 1)

        uniq, cnt = np.unique(mask, return_counts=True)
        stat = {int(k): int(v) for k, v in zip(uniq, cnt)}
        print(f"Saved: {out_path} | class_count={stat}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
