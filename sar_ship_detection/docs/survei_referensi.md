# Survei referensi: deteksi kapal pada citra SAR (status Desember 2026)

Ringkasan untuk memilih dataset dan model prototype. Fokus: pembaruan setelah xView3-SAR (2022) dan kecocokan dengan
uji coba akhir di perairan Indonesia memakai **Sentinel-1 IW GRD (10 m/piksel)**.

## 1. Kesimpulan singkat

| Komponen | Pilihan prototype | Alasan |
|---|---|---|
| Model | **Ultralytics YOLO26** (rilis Jan 2026), varian `s` | Paling mudah dilatih di GPU gratis (T4), arsitektur end-to-end tanpa NMS, ada perbaikan khusus objek kecil (ProgLoss + STAL). Fallback: YOLO11. |
| Data latih 1 | **SARDet-100K** (NeurIPS 2024) | Gabungan 10 dataset SAR (SSDD, HRSID, SAR-Ship-Dataset, AIR-SARShip, dll.), format COCO, **tersedia di Kaggle tanpa registrasi**. Banyak variasi sensor. |
| Data latih 2 | **OSSDD** (2026) | Patch **Sentinel-1 GRD** (VV+VH) dengan 55.759 kapal, di Hugging Face tanpa registrasi. Domainnya sama dengan citra uji. |
| Data uji | **Sentinel-1 GRD dari Microsoft Planetary Computer** | COG, gratis, tanpa akun, bisa dibaca per potongan AOI (hemat storage). Alternatif: Google Earth Engine. |
| Pembanding | **CA-CFAR** klasik | Baseline tanpa deep learning, untuk sanity check. |
| Compute | **Kaggle Notebook** (±30 jam GPU/minggu) atau Google Colab | Storage dan GPU di cloud, laptop tidak dipakai untuk data. |

## 2. Dataset

| Dataset | Tahun | Sensor / resolusi | Isi | Anotasi | Akses | Cocok untuk S1 Indonesia? |
|---|---|---|---|---|---|---|
| SSDD | 2017 (rev. 2021) | RadarSat-2, TerraSAR-X, Sentinel-1; 1–15 m | 1.160 citra, 2.456 kapal | HBB, RBB, poligon | GitHub | Benchmark klasik; kecil. Sudah termasuk dalam SARDet-100K |
| SAR-Ship-Dataset | 2019 | Gaofen-3 + Sentinel-1 | 43.819 chip 256×256 | HBB | GitHub | Ya, sebagian Sentinel-1. Termasuk SARDet-100K |
| HRSID | 2020 | Sentinel-1B, TerraSAR-X; 0,5–3 m | 5.604 citra, 16.951 kapal | COCO (HBB + mask) | Google Drive | Sedang (resolusi lebih tinggi). Termasuk SARDet-100K |
| LS-SSDD-v1.0 | 2020 | **Sentinel-1 IW** | 15 scene besar → 9.000 sub-citra 800×800, kapal kecil, label dibantu AIS | VOC | Registrasi radars.ac.cn | **Sangat cocok** (opsional di notebook) |
| xView3-SAR | 2022 | **Sentinel-1 IW GRD 10 m**, VV+VH + batimetri + angin | ±1.000 scene besar, label kapal/fishing/panjang | CSV titik + kotak | Registrasi iuu.xview.us, ukuran TB | **Paling cocok**, tetapi terlalu besar untuk storage terbatas |
| MSAR-1.0 | 2022 | HISEA-1, Gaofen-3 | 28.449 chip, 39.858 kapal (+pesawat, tangki, jembatan) | VOC | Registrasi radars.ac.cn | Sedang. Termasuk SARDet-100K |
| RSDD-SAR | 2022 | Gaofen-3, TerraSAR-X | 7.000 chip, 10.263 kapal | Rotated box | Baidu (kode `rsdd`) | Sedang; untuk deteksi berorientasi |
| **SARDet-100K** | **2024** (NeurIPS) | Multi-sensor (10 dataset) | 116.598 citra, 245.653 objek, 6 kelas (ship, aircraft, car, tank, bridge, harbor) | COCO | **Kaggle** `greatbird/sardet-100k`, CC BY-NC 4.0 | Ya, sebagai pretraining umum |
| RSAR | 2025 (CVPR) | = SARDet-100K | Versi rotated-box SARDet-100K | RBB | GitHub | Bila ingin oriented detection |
| NASTaR | 2025 | NovaSAR | Klasifikasi tipe kapal | Chip + label kelas | arXiv 2512.18503 | Untuk tahap klasifikasi, bukan deteksi |
| **OSSDD** | **2026** | **Sentinel-1 GRD**, VV+VH float32 | 15.197 patch, 55.759 kapal | HBB, RBB, mask | **Hugging Face**, CC BY-NC-SA 4.0, ±72 GB | **Sangat cocok**, tanpa registrasi |

Daftar dataset kapal lain (termasuk optik) dikurasi di repo
[jasonmanesis/Satellite-Imagery-Datasets-Containing-Ships](https://github.com/jasonmanesis/Satellite-Imagery-Datasets-Containing-Ships).

**Catatan penting:** banyak dataset populer (HRSID, SSDD, MSAR, RSDD) beresolusi lebih tinggi dari Sentinel-1 IW.
Di Sentinel-1 10 m, kapal nelayan kecil hanya 1–5 piksel. Karena itu prototype menggabungkan SARDet-100K
(variasi luas) dengan OSSDD (domain Sentinel-1), dan menyediakan opsi `UPSCALE=2` saat inferensi.

## 3. Model dan metode (2023–2026)

| Kelompok | Contoh | Status kode | Catatan |
|---|---|---|---|
| YOLO umum | **YOLO26** (2026), YOLO11 (2024), YOLOv8 | Ultralytics, pip | Dipakai di prototype. Mudah: training, evaluasi, ekspor ONNX/TensorRT |
| YOLO khusus SAR | CPN-YOLO (2026; denoising + PPA attention + loss NWD), varian lain di *Remote Sensing* / *Sensors* 2025 | Umumnya tanpa kode | Ide yang bisa diadopsi: loss NWD untuk kapal kecil, modul denoising speckle |
| Pretraining SAR | **MSFA** (SARDet-100K, NeurIPS 2024): Faster R-CNN R50 51,1 mAP; DenoDet 55,4 mAP | MMDetection; bobot di Kaggle Models | Untuk eksperimen riset/komparasi; lebih berat disiapkan |
| Foundation model SAR | SARATR-X (2024–2025), SARATR-X-v2 (2026), SAR-JEPA | Sebagian bobot rilis | Studi 2025 ("On the Status of Foundation Models for SAR"): bobot DINOv2/v3 citra natural tidak langsung cocok untuk SAR; untuk deteksi masih riset terbuka |
| Pemenang xView3 | Solusi juara 1 (CircleNet-style, full scene S1) | GitHub `BloodAxe/xView3-The-First-Place-Solution` | Referensi inferensi scene besar Sentinel-1 + estimasi panjang kapal |
| Klasik | CA-CFAR / OS-CFAR | Implementasi sendiri (`sarship/cfar.py`) | Baseline; kuat di laut lepas, lemah dekat pantai |

## 4. Kenapa bukan langsung xView3?

xView3 tetap rujukan utama untuk Sentinel-1 (dan sudah Anda miliki papernya), tetapi data latihnya berukuran terabyte dan perlu
registrasi. Dengan storage terbatas, OSSDD + SARDet-100K memberi domain Sentinel-1 dan variasi sensor tanpa unduhan besar ke laptop.
Bila nanti ada akses penyimpanan cloud lebih besar, menambah beberapa scene xView3 (atau LS-SSDD) adalah peningkatan paling berdampak.

## 5. Validasi hasil di Indonesia

* Cocokkan dengan AIS / layer deteksi SAR di peta Global Fishing Watch pada tanggal yang sama.
* Waspadai false positive: anjungan migas (diam di banyak tanggal), pulau kecil, ambiguitas azimuth, ombak tinggi.
* Bandingkan YOLO vs CFAR, dan VV vs VH.

## Sumber

* xView3-SAR, NeurIPS 2022: https://arxiv.org/abs/2206.00897
* SARDet-100K / MSFA: https://github.com/zcablii/SARDet_100K , https://arxiv.org/abs/2403.06534
* OSSDD: https://arxiv.org/abs/2608.01963 , https://huggingface.co/datasets/sylviaHoch/OpenSARShip-Ship-Detection-Dataset
* LS-SSDD-v1.0: https://github.com/TianwenZhang0825/LS-SSDD-v1.0-OPEN
* HRSID: https://github.com/guxinyi-hitsz/HRSID
* RSDD-SAR: https://github.com/makabakasu/RSDD-SAR-OPEN
* MSAR: https://radars.ac.cn/web/data/getData?dataType=MSAR_en&pageType=en
* NASTaR: https://arxiv.org/abs/2512.18503
* CPN-YOLO (Denoising-Enhanced YOLO for SAR ship detection): https://arxiv.org/abs/2602.23820
* YOLO26: https://docs.ultralytics.com , https://arxiv.org/abs/2509.25164
* Foundation model SAR: SARATR-X https://arxiv.org/abs/2405.09365 , SARATR-X-v2 https://arxiv.org/abs/2607.23238 , status https://arxiv.org/abs/2509.21722
* Juara xView3: https://github.com/BloodAxe/xView3-The-First-Place-Solution
* Sentinel-1 GRD di Planetary Computer: https://planetarycomputer.microsoft.com/dataset/sentinel-1-grd
