import argparse
import os
import tempfile

import ee
import geopandas as gpd
import requests
import rasterio
import numpy as np
import matplotlib.pyplot as plt
from rasterio.merge import merge
from shapely.geometry import box

from utils import load_config, ensure_dir


def mask_s2_sr(image):
    qa = image.select("QA60")
    cloud_bit = 1 << 10
    cirrus_bit = 1 << 11
    mask_qa = qa.bitwiseAnd(cloud_bit).eq(0).And(qa.bitwiseAnd(cirrus_bit).eq(0))

    scl = image.select("SCL")
    mask_scl = (
        scl.neq(3)
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )

    return image.updateMask(mask_qa).updateMask(mask_scl).divide(10000)


def download_ee_tif(image, region, scale, out_tif):
    url = image.getDownloadURL(
        {
            "scale": scale,
            "region": region,
            "format": "GEO_TIFF",
            "filePerBand": False,
        }
    )
    response = requests.get(url, timeout=600)
    response.raise_for_status()
    with open(out_tif, "wb") as f:
        f.write(response.content)


def build_grid_tiles(roi_geom, step_deg=0.08):
    minx, miny, maxx, maxy = roi_geom.bounds
    tiles = []
    x = minx
    while x < maxx:
        y = miny
        while y < maxy:
            tile = box(x, y, min(x + step_deg, maxx), min(y + step_deg, maxy))
            inter = roi_geom.intersection(tile)
            if not inter.is_empty:
                tiles.append(inter)
            y += step_deg
        x += step_deg
    return tiles


def download_tiled_and_mosaic(image, roi_geom, scale, out_tif, tile_deg=0.08):
    tiles = build_grid_tiles(roi_geom, step_deg=tile_deg)
    if len(tiles) == 0:
        raise ValueError("ROI tidak memiliki area valid untuk ditile.")

    tile_files = []
    with tempfile.TemporaryDirectory() as td:
        for i, geom in enumerate(tiles, start=1):
            region_geojson = geom.__geo_interface__
            region_ee = ee.Geometry(region_geojson)
            out_tile = os.path.join(td, f"tile_{i:04d}.tif")

            try:
                download_ee_tif(image.clip(region_ee), region_geojson, scale, out_tile)
                tile_files.append(out_tile)
                print(f"  tile {i}/{len(tiles)} ok")
            except Exception as exc:
                print(f"  tile {i}/{len(tiles)} gagal: {exc}")

        if len(tile_files) == 0:
            raise RuntimeError("Semua tile gagal diunduh.")

        srcs = [rasterio.open(p) for p in tile_files]
        try:
            mosaic, out_transform = merge(srcs)
            out_meta = srcs[0].meta.copy()
            out_meta.update(
                {
                    "height": mosaic.shape[1],
                    "width": mosaic.shape[2],
                    "transform": out_transform,
                    "count": mosaic.shape[0],
                }
            )
            with rasterio.open(out_tif, "w", **out_meta) as dst:
                dst.write(mosaic)
        finally:
            for src in srcs:
                src.close()


def main(config_path: str):
    cfg = load_config(config_path)
    ee_project = cfg["ee"]["project_id"]
    roi_path = cfg["paths"]["roi_geojson"]
    out_dir = cfg["paths"]["raw_s2_dir"]
    years = cfg["data"]["years"]
    cloud_pct_max = cfg["data"]["cloud_pct_max"]
    scale = cfg["data"]["scale"]
    bands = cfg["data"]["bands"]
    tile_deg = cfg.get("ee_download", {}).get("tile_deg", 0.08)

    ensure_dir(out_dir)

    try:
        ee.Initialize(project=ee_project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=ee_project)

    gdf = gpd.read_file(roi_path).to_crs(epsg=4326)
    roi_shape = gdf.geometry.union_all()
    roi_geojson = roi_shape.__geo_interface__
    roi_ee = ee.Geometry(roi_geojson)

    for year in years:
        start_date = f"{year}-01-01"
        end_date = f"{year}-12-31"

        s2 = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(roi_ee)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", cloud_pct_max))
            .map(mask_s2_sr)
        )

        n_img = s2.size().getInfo()
        print(f"{year}: {n_img} citra setelah filtering")
        if n_img == 0:
            continue

        comp = s2.median().select(bands).clip(roi_ee)
        out_tif = os.path.join(out_dir, f"S2_IKN_{year}.tif")
        download_tiled_and_mosaic(comp, roi_shape, scale, out_tif, tile_deg=tile_deg)
        print(f"Saved: {out_tif}")

        preview_path = os.path.join(out_dir, f"preview_rgb_{year}.png")
        with rasterio.open(out_tif) as src:
            rgb = src.read([3, 2, 1]).astype(np.float32)
            rgb = np.clip(rgb, 0, 0.3) / 0.3
            rgb = np.transpose(rgb, (1, 2, 0))

        plt.figure(figsize=(8, 8))
        plt.imshow(rgb)
        plt.title(f"Sentinel-2 RGB Komposit {year}")
        plt.axis("off")
        plt.savefig(preview_path, dpi=150, bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
