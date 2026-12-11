"""Alternatif sumber data: Google Earth Engine (COPERNICUS/S1_GRD).

Kelebihan: sudah terkalibrasi (sigma0 dB) dan ter-geocode. Kekurangan: perlu akun GEE + Cloud project
(gratis untuk riset/non-komersial). Dipakai bila Planetary Computer tidak punya scene untuk AOI/tanggal.

Data diambil per tile lewat ee.data.computePixels (batas ~48 MB per request), lalu disusun ulang.
"""

from __future__ import annotations

import numpy as np

from .s1 import SARWindow

DEG_PER_10M = 10.0 / 111_320.0


class AffineXY:
    """Adapter supaya grid lon/lat biasa bisa dipakai seperti GCPTransformer (.xy / .rowcol)."""

    def __init__(self, lon0: float, lat0: float, dlon: float, dlat: float):
        self.lon0, self.lat0, self.dlon, self.dlat = lon0, lat0, dlon, dlat

    def xy(self, rows, cols, offset="center"):
        o = 0.5 if offset == "center" else 0.0
        rows, cols = np.asarray(rows, float), np.asarray(cols, float)
        return self.lon0 + (cols + o) * self.dlon, self.lat0 - (rows + o) * self.dlat

    def rowcol(self, xs, ys):
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        return (np.floor((self.lat0 - ys) / self.dlat).astype(int),
                np.floor((xs - self.lon0) / self.dlon).astype(int))


def search_scenes(bbox, start: str, end: str, pol: str = "VV"):
    """List (system:index, tanggal, orbit) Sentinel-1 IW yang memotong bbox."""
    import ee
    col = (ee.ImageCollection("COPERNICUS/S1_GRD")
           .filterBounds(ee.Geometry.Rectangle(list(bbox)))
           .filterDate(start, end)
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", pol)))
    info = col.aggregate_array("system:index").getInfo()
    times = col.aggregate_array("system:time_start").getInfo()
    orbit = col.aggregate_array("orbitProperties_pass").getInfo()
    return sorted(zip(info, times, orbit), key=lambda t: t[1], reverse=True)


def read_window(image_id: str, bbox, pol: str = "VV", tile: int = 2048, pixel_deg: float = DEG_PER_10M) -> SARWindow:
    """Ambil sigma0 (dB) untuk bbox pada grid ~10 m, kembalikan sebagai AMPLITUDO (agar sama dengan s1.read_window)."""
    import ee
    img = ee.Image(f"COPERNICUS/S1_GRD/{image_id}").select(pol)
    x0, y0, x1, y1 = bbox
    W = int(np.ceil((x1 - x0) / pixel_deg)); H = int(np.ceil((y1 - y0) / pixel_deg))
    out = np.zeros((H, W), np.float32)
    for r in range(0, H, tile):
        for c in range(0, W, tile):
            h, w = min(tile, H - r), min(tile, W - c)
            req = {
                "expression": img.unmask(-99),
                "fileFormat": "NUMPY_NDARRAY",
                "grid": {
                    "dimensions": {"width": w, "height": h},
                    "affineTransform": {"scaleX": pixel_deg, "shearX": 0, "translateX": x0 + c * pixel_deg,
                                        "shearY": 0, "scaleY": -pixel_deg, "translateY": y1 - r * pixel_deg},
                    "crsCode": "EPSG:4326",
                },
            }
            arr = ee.data.computePixels(req)
            db = arr[pol].astype(np.float32) if arr.dtype.names else arr.astype(np.float32)
            out[r:r + h, c:c + w] = np.where(db <= -98, 0, 10 ** (db / 20.0))
    tr = AffineXY(x0, y1, pixel_deg, pixel_deg)
    return SARWindow(out, 0, 0, tr, dict(id=image_id, pol=pol, source="GEE", shape=out.shape))
