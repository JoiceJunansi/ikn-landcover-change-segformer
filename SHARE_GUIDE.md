# Share Guide (Script Only)

Folder ini sudah dibersihkan untuk dibagikan ke orang lain: hanya script, konfigurasi, dan panduan.

## Isi paket
- `src/` : seluruh script pipeline
- `configs/config.yaml` : konfigurasi proyek
- `docs/PIPELINE.md` : dokumentasi metode
- `README.md` : langkah run
- `requirements.txt` : dependencies Python
- `data/roi/roi_kipp.geojson` : contoh ROI

## Tidak disertakan
- Data hasil unduhan Sentinel-2
- Feature raster NDVI/NDBI
- Tile `.npy`
- Model `.pt`
- Output evaluasi/XAI/change map
- Label raster `.tif`

## Cara pakai untuk penerima
1. Buat virtual environment dan install dependensi
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Isi `configs/config.yaml`:
   - `ee.project_id`
   - path ROI
3. Siapkan label di `data/labels/mask_<year>.tif` (atau jalankan bootstrap label jika perlu).
4. Jalankan pipeline sesuai urutan di `README.md`.

## Opsional: buat zip untuk dibagikan
```bash
zip -r project_ikn_share.zip project_ikn_share
```
