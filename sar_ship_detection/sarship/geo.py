"""Georeferensi hasil deteksi, saring daratan, ekspor GeoJSON/CSV, dan quicklook."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def land_mask_lonlat(lon, lat, coast_buffer_deg: float = 0.0) -> np.ndarray:
    """True jika titik di darat (atau dalam jarak buffer dari darat).

    Memakai paket `global-land-mask` (GLOBE 1 km, offline, ~MB). Resolusinya kasar,
    jadi buffer ~0.005-0.01 derajat (0.5-1 km) membantu membuang deteksi di pelabuhan/pantai.
    """
    from global_land_mask import globe

    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    land = globe.is_land(lat, lon)
    if coast_buffer_deg > 0:
        d = coast_buffer_deg
        for dx, dy in [(d, 0), (-d, 0), (0, d), (0, -d), (d, d), (-d, -d), (d, -d), (-d, d)]:
            land |= globe.is_land(np.clip(lat + dy, -90, 90), np.clip(lon + dx, -180, 180))
    return land


def land_mask_raster(win, step: int = 32, coast_buffer_deg: float = 0.0) -> np.ndarray:
    """Masker daratan (H, W) untuk sebuah SARWindow, dihitung kasar per `step` piksel."""
    H, W = win.data.shape
    rr = np.arange(0, H, step) + step // 2
    cc = np.arange(0, W, step) + step // 2
    R, C = np.meshgrid(np.minimum(rr, H - 1), np.minimum(cc, W - 1), indexing="ij")
    lon, lat = win.pix_to_lonlat(R.ravel(), C.ravel())
    m = land_mask_lonlat(lon, lat, coast_buffer_deg).reshape(R.shape)
    return np.kron(m, np.ones((step, step), bool))[:H, :W]


def georef(dets: np.ndarray, win, pixel_m: float = 10.0) -> list[dict]:
    """Ubah deteksi piksel -> daftar dict (lon, lat, skor, perkiraan panjang)."""
    if len(dets) == 0:
        return []
    cx = (dets[:, 0] + dets[:, 2]) / 2
    cy = (dets[:, 1] + dets[:, 3]) / 2
    lon, lat = win.pix_to_lonlat(cy, cx)
    out = []
    for i in range(len(dets)):
        w = float(dets[i, 2] - dets[i, 0]); h = float(dets[i, 3] - dets[i, 1])
        out.append(dict(
            lon=float(lon[i]), lat=float(lat[i]), score=float(dets[i, 4]),
            x1=float(dets[i, 0]), y1=float(dets[i, 1]), x2=float(dets[i, 2]), y2=float(dets[i, 3]),
            # perkiraan kasar: diagonal kotak x ukuran piksel (GRD IW ~10 m/piksel)
            approx_len_m=round(float(np.hypot(w, h)) * pixel_m, 1),
        ))
    return out


def filter_land(records: list[dict], coast_buffer_deg: float = 0.005) -> list[dict]:
    if not records:
        return records
    lon = np.array([r["lon"] for r in records]); lat = np.array([r["lat"] for r in records])
    land = land_mask_lonlat(lon, lat, coast_buffer_deg)
    return [r for r, l in zip(records, land) if not l]


def to_geojson(records: list[dict], path: str | Path, props: dict | None = None) -> Path:
    feats = [{
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
        "properties": {**(props or {}), **{k: v for k, v in r.items() if k not in ("lon", "lat")}},
    } for r in records]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return path


def to_csv(records: list[dict], path: str | Path, props: dict | None = None) -> Path:
    import csv
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{**(props or {}), **r} for r in records]
    with open(path, "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    return path


def quicklook(img_u8: np.ndarray, dets: np.ndarray, path: str | Path, title: str = "",
              max_side: int = 3000, color=(255, 60, 60), dets2: np.ndarray | None = None):
    """Simpan PNG dengan kotak deteksi (merah = YOLO, kuning = CFAR jika dets2 diberikan)."""
    import cv2
    s = min(1.0, max_side / max(img_u8.shape))
    vis = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB)
    if s < 1:
        vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    pad = 3
    for d, c in ((dets2, (255, 220, 0)), (dets, color)):
        if d is None:
            continue
        for x1, y1, x2, y2, *_ in d:
            cv2.rectangle(vis, (int(x1 * s) - pad, int(y1 * s) - pad), (int(x2 * s) + pad, int(y2 * s) + pad), c, 2)
    if title:
        cv2.putText(vis, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    return path
