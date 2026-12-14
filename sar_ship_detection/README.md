# Prototype deteksi kapal pada citra SAR (Sentinel-1) dengan deep learning

Detektor kapal YOLO26 yang dilatih pada **SARDet-100K** + **OSSDD**, lalu diuji pada scene **Sentinel-1**
terbaru di perairan Indonesia (Natuna, Selat Malaka, Selat Singapura/Batam, Teluk Jakarta, Laut Arafura).
Semua jalan di cloud gratis (Kaggle / Colab), tanpa mengunduh data ke laptop.

Alasan pemilihan dataset dan model ada di [docs/survei_referensi.md](docs/survei_referensi.md).

## Alur kerja

```
SARDet-100K (Kaggle) ─┐
                      ├─► 01_training_yolo_sardet100k.ipynb ─► sar_ship_best.pt
OSSDD (Hugging Face) ─┘                                              │
                                                                     ▼
Sentinel-1 GRD (Planetary Computer, baca potongan AOI) ─► 02_uji_sentinel1_indonesia.ipynb
                                                         ─► GeoJSON / CSV / PNG / peta HTML per wilayah
```

## Cara menjalankan (Kaggle, disarankan)

1. Buat akun Kaggle, verifikasi nomor HP (syarat GPU + internet).
2. **Notebook 01**: *File → Import Notebook →* tempel URL GitHub
   `notebooks/01_training_yolo_sardet100k.ipynb`. *Add Input* → `greatbird/sardet-100k`.
   *Settings*: Accelerator **GPU T4 x2** atau **P100**, Internet **On**. Jalankan semua sel.
   Mulai dengan `FRACTION = 0.1` dan `OSSDD_MAX_SHARDS = 5` untuk uji cepat.
3. Setelah selesai, klik **Save Version** agar `sar_ship_best.pt` tersimpan sebagai output.
4. **Notebook 02**: import `notebooks/02_uji_sentinel1_indonesia.ipynb`, *Add Input* → output notebook 01.
   Atur `START`/`END` (rentang tanggal) lalu jalankan. Hasil ada di `hasil_indonesia.zip`.

Google Colab juga bisa: buka notebook lewat *File → Open notebook → GitHub*. Dataset SARDet-100K
diunduh ke disk VM Colab lewat `kagglehub`, bobot disimpan ke Google Drive.

> Sebelum PR ini di-merge, ubah `BRANCH = "main"` di sel setup menjadi `"claude/project-thread-luq6l9"`.

## Isi folder

| Path | Fungsi |
|---|---|
| `sarship/data.py` | Konversi COCO (SARDet-100K, HRSID) dan VOC (LS-SSDD, SSDD, MSAR) ke YOLO, gambar di-symlink |
| `sarship/ossdd.py` | Unduh OSSDD per shard dari Hugging Face, konversi, hapus shard (hemat disk) |
| `sarship/s1.py` | Cari scene Sentinel-1 GRD dan baca potongan AOI dari COG (pakai GCP untuk lon/lat) |
| `sarship/gee.py` | Alternatif sumber data: Google Earth Engine |
| `sarship/detect.py` | Deteksi bertile (sliding window) untuk citra besar + NMS |
| `sarship/cfar.py` | Baseline CA-CFAR |
| `sarship/gfw.py` | Validasi dengan Global Fishing Watch API (deteksi SAR GFW + AIS) |
| `notebooks/03_validasi_gfw.ipynb` | Bandingkan hasil notebook 02 dengan GFW; token disimpan di Kaggle Secrets |
| `sarship/geo.py` | Pixel → lon/lat, buang daratan, ekspor GeoJSON/CSV, quicklook |
| `configs/aoi_indonesia.json` | Kotak wilayah uji (silakan tambah) |
| `tests/` | Uji dengan data sintetis: `pytest -q sar_ship_detection/tests` |

## Batasan yang perlu diketahui

* Kapal kecil (< ±20 m) sulit dideteksi di Sentinel-1 IW 10 m oleh metode apa pun.
* Land mask 1 km cukup kasar; deteksi di pelabuhan dan pulau kecil bisa lolos. Atur `COAST_BUFFER`.
* Planetary Computer tidak selalu punya scene untuk setiap AOI dan tanggal (Sentinel-1 tidak memotret laut lepas setiap hari). Perlebar rentang tanggal atau pakai GEE.
* Lisensi data latih non-komersial (SARDet-100K CC BY-NC, OSSDD CC BY-NC-SA).
