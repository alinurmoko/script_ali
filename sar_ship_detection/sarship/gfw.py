"""Validasi hasil deteksi dengan data Global Fishing Watch (GFW) API v3 (4Wings report).

Dua data acuan:
- public-global-sar-presence  : deteksi kapal SAR milik GFW (juga dari Sentinel-1), sudah dicocokkan dengan AIS
                                (filter matched='true' / 'false').
- public-global-presence      : posisi kapal ber-AIS per jam, grid 0,01 derajat (~1,1 km).

Token API TIDAK ditulis di kode. Simpan di Kaggle (Add-ons -> Secrets, nama GFW_TOKEN) atau Colab (kunci di panel kiri,
nama GFW_TOKEN). Fungsi `get_token()` membacanya dari sana. API GFW hanya untuk penggunaan non-komersial.
"""

from __future__ import annotations

import io
import json
import os
import time
import zipfile
from datetime import datetime, timedelta

import numpy as np

URL = "https://gateway.api.globalfishingwatch.org/v3/4wings/report"
SAR = "public-global-sar-presence:latest"
AIS = "public-global-presence:latest"


def get_token(name: str = "GFW_TOKEN") -> str:
    """Ambil token dari Kaggle Secrets / Colab Secrets / variabel lingkungan / input tersembunyi."""
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        pass
    try:
        from google.colab import userdata
        return userdata.get(name)
    except Exception:
        pass
    if os.environ.get(name):
        return os.environ[name]
    import getpass
    return getpass.getpass(f"Tempel {name} (tidak akan ditampilkan): ")


def bbox_geojson(bbox) -> dict:
    x0, y0, x1, y1 = bbox
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


def _parse(resp_bytes: bytes) -> list[dict]:
    """Respons bisa JSON langsung atau zip berisi JSON. Kembalikan list record (lat, lon, date, ...)."""
    if resp_bytes[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(resp_bytes)) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".json"))
            data = json.loads(zf.read(name))
    else:
        data = json.loads(resp_bytes)
    if isinstance(data, list):  # beberapa format zip berisi list record langsung
        return data
    out = []
    for entry in data.get("entries", []):
        for v in entry.values():
            if isinstance(v, list):
                out.extend(v)
    return out


def report(token: str, dataset: str, bbox, start: str, end: str, filters: str | None = None,
           group_by: str | None = None, temporal: str = "HOURLY", retries: int = 4) -> list[dict]:
    """Panggil 4Wings report untuk satu kotak wilayah. start/end: 'YYYY-MM-DD' (end eksklusif)."""
    import requests
    params = {
        "spatial-resolution": "HIGH", "temporal-resolution": temporal, "format": "JSON",
        "datasets[0]": dataset, "date-range": f"{start},{end}",
    }
    if filters:
        params["filters[0]"] = filters
    if group_by:
        params["group-by"] = group_by
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    body = {"geojson": bbox_geojson(bbox)}
    for i in range(retries):
        r = requests.post(URL, params=params, headers=headers, json=body, timeout=120)
        if r.status_code == 200:
            return _parse(r.content)
        if r.status_code in (400, 422) and group_by is None:
            params["group-by"] = group_by = "VESSEL_ID"   # sebagian dataset mewajibkan group-by
            continue
        if r.status_code in (202, 429, 500, 502, 503, 504):
            time.sleep(5 * (i + 1))
            continue
        raise RuntimeError(f"GFW API {r.status_code}: {r.text[:300]}")
    raise RuntimeError("GFW API tidak merespons setelah beberapa kali coba")


def day_window(scene_time: str, hours: int = 1):
    """Rentang tanggal (hari) yang menutupi waktu scene +/- hours, dan objek datetime scene (UTC)."""
    t = datetime.fromisoformat(scene_time.replace("Z", "")[:19])
    a, b = t - timedelta(hours=hours), t + timedelta(hours=hours)
    return a.strftime("%Y-%m-%d"), (b + timedelta(days=1)).strftime("%Y-%m-%d"), t


def filter_hours(records: list[dict], t: datetime, hours: int = 1) -> list[dict]:
    """Ambil record AIS/SAR yang jamnya berada dalam +/- hours dari waktu scene."""
    out = []
    for r in records:
        d = str(r.get("date", ""))
        try:
            rt = datetime.fromisoformat(d.replace("Z", "")[:16].replace(" ", "T"))
        except ValueError:
            continue
        if len(d) <= 10:  # resolusi harian: cocokkan tanggal saja
            if rt.date() == t.date():
                out.append(r)
        elif abs((rt - t).total_seconds()) <= hours * 3600 + 3599:
            out.append(r)
    return out


def match(a: list[dict], b: list[dict], radius_m: float = 1000.0) -> np.ndarray:
    """Untuk tiap titik a, jarak (m) ke titik b terdekat. Tanpa b -> inf."""
    if not a:
        return np.zeros(0)
    if not b:
        return np.full(len(a), np.inf)
    A = np.array([[float(r["lat"]), float(r["lon"])] for r in a])
    B = np.array([[float(r["lat"]), float(r["lon"])] for r in b])
    dy = (A[:, None, 0] - B[None, :, 0]) * 111_320
    dx = (A[:, None, 1] - B[None, :, 1]) * 111_320 * np.cos(np.radians(A[:, None, 0]))
    return np.hypot(dx, dy).min(axis=1)


def evaluate(yolo: list[dict], gfw_sar: list[dict], ais: list[dict], radius_m: float = 1000.0) -> dict:
    """Bandingkan deteksi YOLO dengan deteksi SAR GFW (acuan) dan AIS.

    - presisi_vs_gfw  : porsi deteksi YOLO yang juga dideteksi GFW
    - recall_vs_gfw   : porsi deteksi GFW yang ditemukan YOLO
    - yolo_ada_ais    : deteksi YOLO yang punya kapal ber-AIS di dekatnya
    - kandidat_dark   : deteksi YOLO yang cocok dengan GFW tetapi tidak ada AIS
    """
    d_y2g = match(yolo, gfw_sar)
    d_g2y = match(gfw_sar, yolo)
    d_y2a = match(yolo, ais)
    on_gfw = d_y2g <= radius_m
    on_ais = d_y2a <= radius_m
    n = len(yolo)
    return dict(
        deteksi_yolo=n, deteksi_gfw=len(gfw_sar), titik_ais=len(ais),
        cocok_gfw=int(on_gfw.sum()),
        presisi_vs_gfw=round(float(on_gfw.mean()), 3) if n else None,
        recall_vs_gfw=round(float((d_g2y <= radius_m).mean()), 3) if gfw_sar else None,
        yolo_ada_ais=int(on_ais.sum()),
        kandidat_dark=int((on_gfw & ~on_ais).sum()),
        _flags=dict(on_gfw=on_gfw, on_ais=on_ais),
    )
