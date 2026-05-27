---
---
---

# IKN Semantic Segmentation Pipeline (Python)

Pipeline ini disusun untuk monitoring konversi lahan IKN 2022-2026 menggunakan Sentinel-2, SegFormer, XAI, dan change detection.

## Struktur Tahapan

1.  `src/01_acquire_s2.py`\
    Download komposit Sentinel-2 tahunan (cloud masking + clipping ROI).
2.  `src/02_build_features.py`\
    Tambah fitur spektral NDVI dan NDBI.
3.  `src/03_tile_dataset.py`\
    Tiling data fitur dan mask menjadi patch 512x512.
4.  `src/04_split_manifest.py`\
    Buat manifest train/val/test (CSV).
5.  `src/05_train_segformer.py`\
    Training SegFormer.
6.  `src/06_evaluate.py`\
    Evaluasi mIoU dan confusion matrix.
7.  `src/07_xai.py`\
    Generate saliency heatmap (XAI).
8.  `src/08_change_detection.py`\
    Prediksi 2022 vs 2026 dan hitung luas konversi (hektar).

## Setup

``` bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Konfigurasi Wajib

Edit file `configs/config.yaml`:

-   `ee.project_id`: isi GCP project id Earth Engine Anda.
-   `paths.roi_geojson`: path ROI KIPP IKN.
-   `paths.label_raster_dir`: isi raster mask per tahun dengan format `mask_<year>.tif`.

## Jalankan Berurutan

``` bash
python src/01_acquire_s2.py --config configs/config.yaml
python src/02_build_features.py --config configs/config.yaml
python src/03_tile_dataset.py --config configs/config.yaml
python src/04_split_manifest.py --config configs/config.yaml
python src/05_train_segformer.py --config configs/config.yaml
python src/06_evaluate.py --config configs/config.yaml
python src/07_xai.py --config configs/config.yaml
python src/08_change_detection.py --config configs/config.yaml
```

## Output Utama

-   Data mentah: `01_data/raw_sentinel2/*.tif`
-   Data fitur: `02_data/features/*_feat.tif`
-   Patch dataset: `03_data/tiles/images/*.npy` dan `03_data/tiles/masks/*.npy`
-   Model: `05_models/segformer_ikn_best.pt`
-   Evaluasi: `06_outputs/reports/evaluation_test.json`
-   XAI map: `06_outputs/maps/xai/*.png`
-   Change map: `06_outputs/maps/change_*.tif`
-   Laporan luas konversi: `06_outputs/reports/change_report.json`
