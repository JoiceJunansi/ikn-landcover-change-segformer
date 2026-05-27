# Dokumen Pipeline Penelitian IKN

## Tujuan

Membangun pipeline otomatis untuk:

1. Segmentasi kelas `hutan_produksi` dan `area_terbangun`.
2. Menjelaskan keputusan model dengan XAI.
3. Menghitung luas konversi lahan 2022-2026 (hektar).

## Definisi Data

- Sumber citra: Sentinel-2 L2A (`COPERNICUS/S2_SR_HARMONIZED`) via Earth Engine.
- Satuan spasial: 10 meter.
- ROI: batas KIPP IKN (GeoJSON).
- Label: raster kelas (`mask_<year>.tif`), nilai kelas:
  - 0: background
  - 1: hutan_produksi
  - 2: area_terbangun
  - 255: ignore (opsional)

## Rangkaian Tahapan

1. Akuisisi data tahunan 2022-2026, cloud masking, dan clipping ROI.
2. Feature engineering NDVI dan NDBI.
3. Tiling 512x512 piksel.
4. Split train/val/test berbasis tahun.
5. Training SegFormer.
6. Evaluasi mIoU dan confusion matrix.
7. XAI saliency overlay.
8. Change detection (1 -> 2) dan estimasi hektar.

## Rumus Penting

- NDVI = (B8 - B4) / (B8 + B4 + eps)
- NDBI = (B11 - B8) / (B11 + B8 + eps)
- Luas (ha) = jumlah piksel berubah x luas piksel (m2) / 10000

## Kriteria Keberhasilan

- `evaluation_test.json` berisi nilai mIoU.
- `change_report.json` berisi `converted_area_ha`.
- Peta XAI dan peta perubahan dapat divisualisasikan di GIS.

## Catatan Implementasi

- Earth Engine wajib memakai parameter `project=` saat inisialisasi.
- Mask harus sudah coregistered dengan citra fitur agar tiling presisi.
- Jika data train tidak seimbang, lakukan class weighting atau oversampling di tahap training.
