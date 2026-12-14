"""sarship: prototype deteksi kapal pada citra SAR (Sentinel-1) dengan deep learning.

Modul:
- data    : konversi dataset (COCO / Pascal-VOC) ke format YOLO, khusus kelas kapal
- s1      : cari & baca potongan Sentinel-1 GRD langsung dari cloud (tanpa unduh scene penuh)
- detect  : deteksi bertile (sliding window) untuk citra besar + gabung NMS
- cfar    : baseline klasik CA-CFAR (pembanding tanpa deep learning)
- geo     : ubah piksel -> lon/lat, saring daratan, ekspor GeoJSON/CSV
"""

__version__ = "0.1.0"
