"""Akses Sentinel-1 GRD langsung dari cloud (Microsoft Planetary Computer), tanpa akun.

Scene Sentinel-1 IW GRD disimpan sebagai Cloud-Optimized GeoTIFF (COG), sehingga kita bisa
membaca HANYA potongan (window) yang menutupi area of interest (AOI), bukan unduh ~1 GB per scene.

GRD masih dalam geometri radar (belum ter-geocode); posisi geografis diberikan lewat
Ground Control Points (GCP). Kita memakai GCPTransformer dari rasterio untuk konversi
lon/lat <-> baris/kolom.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-1-grd"


@dataclass
class SARWindow:
    """Potongan citra SAR + info untuk konversi piksel -> lon/lat."""
    data: np.ndarray            # (H, W) amplitudo DN (uint16) atau float
    row_off: int
    col_off: int
    transformer: object         # rasterio GCPTransformer (atau objek dengan .xy(rows, cols))
    meta: dict = field(default_factory=dict)

    def pix_to_lonlat(self, rows, cols):
        rows = np.asarray(rows, dtype=float) + self.row_off
        cols = np.asarray(cols, dtype=float) + self.col_off
        xs, ys = self.transformer.xy(rows, cols, offset="center")
        return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def _client():
    import planetary_computer as pc
    import pystac_client
    return pystac_client.Client.open(STAC_URL, modifier=pc.sign_inplace)


def search_scenes(bbox, start: str, end: str, pol: str = "vv", max_items: int = 50,
                  min_overlap: float = 0.0):
    """Cari scene Sentinel-1 IW GRD yang memotong bbox (lon_min, lat_min, lon_max, lat_max).

    Mengembalikan list (item, overlap_fraction) diurutkan: overlap terbesar, lalu terbaru.
    """
    from shapely.geometry import box, shape

    cat = _client()
    search = cat.search(
        collections=[COLLECTION], bbox=list(bbox), datetime=f"{start}/{end}",
        query={"sar:instrument_mode": {"eq": "IW"}}, max_items=max_items,
    )
    aoi = box(*bbox)
    out = []
    for it in search.items():
        if pol not in it.assets:
            continue
        ov = shape(it.geometry).intersection(aoi).area / aoi.area
        if ov >= min_overlap:
            out.append((it, ov))
    out.sort(key=lambda t: (round(t[1], 2), t[0].datetime), reverse=True)
    return out


def read_window(item, bbox, pol: str = "vv", max_pixels: int = 120_000_000) -> SARWindow:
    """Baca potongan scene yang menutupi bbox, langsung dari COG (HTTP range request)."""
    import planetary_computer as pc
    import rasterio
    from rasterio.transform import GCPTransformer
    from rasterio.windows import Window

    href = pc.sign(item.assets[pol].href)
    with rasterio.open(href) as src:
        gcps, _ = src.gcps
        tr = GCPTransformer(gcps)
        r0, r1, c0, c1 = bbox_to_pixel_bounds(tr, bbox, src.height, src.width)
        if r1 <= r0 or c1 <= c0:
            raise ValueError("AOI tidak berada di dalam scene ini")
        if (r1 - r0) * (c1 - c0) > max_pixels:
            raise ValueError(f"Window terlalu besar ({r1 - r0}x{c1 - c0}); perkecil AOI")
        arr = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
    meta = dict(
        id=item.id, datetime=str(item.datetime), pol=pol,
        orbit=item.properties.get("sat:orbit_state"),
        platform=item.properties.get("platform"),
        shape=arr.shape,
    )
    return SARWindow(arr, r0, c0, tr, meta)


def bbox_to_pixel_bounds(transformer, bbox, height: int, width: int):
    """Ubah bbox lon/lat ke batas piksel (r0, r1, c0, c1) yang dipotong ke ukuran raster."""
    x0, y0, x1, y1 = bbox
    # sampel di tepi bbox (bukan hanya sudut), karena GRD tidak linear terhadap lon/lat
    t = np.linspace(0, 1, 11)
    xs = np.concatenate([x0 + (x1 - x0) * t, np.full_like(t, x1), x1 - (x1 - x0) * t, np.full_like(t, x0)])
    ys = np.concatenate([np.full_like(t, y0), y0 + (y1 - y0) * t, np.full_like(t, y1), y1 - (y1 - y0) * t])
    rows, cols = transformer.rowcol(xs, ys)
    rows, cols = np.asarray(rows), np.asarray(cols)
    r0, r1 = int(max(0, rows.min())), int(min(height, rows.max() + 1))
    c0, c1 = int(max(0, cols.min())), int(min(width, cols.max() + 1))
    return r0, r1, c0, c1


def to_uint8(arr: np.ndarray, method: str = "linear", p_low: float = 1.0, p_high: float = 99.8) -> np.ndarray:
    """Normalisasi amplitudo SAR ke 8-bit, agar mirip gambar latih (JPG 8-bit).

    method="linear": amplitudo dipotong di persentil p_high -> laut gelap, kapal terang
                     (paling mirip SSDD/HRSID/SAR-Ship-Dataset). Default.
    method="db"    : skala desibel, kontras laut lebih tinggi; coba jika kapal kecil tidak muncul.
    Piksel 0 (nodata di tepi scene) tetap 0.
    """
    a = arr.astype(np.float32)
    valid = a > 0
    if not valid.any():
        return np.zeros(a.shape, np.uint8)
    if method == "db":
        a = np.where(valid, 20.0 * np.log10(np.maximum(a, 1e-3)), 0)
        lo, hi = np.percentile(a[valid], [p_low, p_high])
    else:
        lo, hi = 0.0, float(np.percentile(a[valid], p_high))
    out = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    out[~valid] = 0
    return out.astype(np.uint8)
