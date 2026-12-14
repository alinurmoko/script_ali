"""Uji cepat dengan data sintetis (tanpa internet/GPU). Jalankan: pytest -q sar_ship_detection/tests"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sarship import cfar, data, detect, geo, s1  # noqa: E402


def _speckle(h, w, seed=0):
    rng = np.random.default_rng(seed)
    # amplitudo laut ~ Rayleigh; tambahkan "kapal" terang
    return rng.rayleigh(30, (h, w)).astype(np.float32)


def test_coco_to_yolo(tmp_path):
    from PIL import Image
    root = tmp_path / "SARDet_100K"
    (root / "JPEGImages" / "train").mkdir(parents=True)
    (root / "Annotations").mkdir()
    for i in range(3):
        Image.fromarray(np.zeros((100, 200), np.uint8)).save(root / "JPEGImages" / "train" / f"im{i}.jpg")
    coco = {
        "images": [{"id": i, "file_name": f"im{i}.jpg", "width": 200, "height": 100} for i in range(3)],
        "categories": [{"id": 0, "name": "ship"}, {"id": 1, "name": "aircraft"}],
        "annotations": [
            {"id": 1, "image_id": 0, "category_id": 0, "bbox": [10, 10, 20, 10]},
            {"id": 2, "image_id": 0, "category_id": 1, "bbox": [50, 50, 20, 10]},
            {"id": 3, "image_id": 1, "category_id": 1, "bbox": [50, 50, 20, 10]},
            {"id": 4, "image_id": 2, "category_id": 0, "bbox": [190, 90, 30, 30]},  # terpotong tepi
        ],
    }
    (root / "Annotations" / "train.json").write_text(json.dumps(coco))
    out = tmp_path / "yolo"
    st = data.coco_to_yolo(root, out, splits=["train"], negative_ratio=0.0)
    assert st["train"] == dict(pos_images=2, neg_images=0, boxes=2, missing=0)
    lbl = (out / "labels/train/0_im0.txt").read_text().split()
    assert lbl[0] == "0"
    np.testing.assert_allclose([float(v) for v in lbl[1:]], [0.1, 0.15, 0.1, 0.1], atol=1e-6)
    assert (out / "images/train/0_im0.jpg").is_symlink()
    y = data.write_data_yaml(out)
    assert "ship" in y.read_text()


def test_voc_to_yolo(tmp_path):
    from PIL import Image
    (tmp_path / "JPEGImages").mkdir(); (tmp_path / "Annotations").mkdir()
    Image.fromarray(np.zeros((800, 800), np.uint8)).save(tmp_path / "JPEGImages/a_1_1.jpg")
    (tmp_path / "Annotations/a_1_1.xml").write_text(
        "<annotation><size><width>800</width><height>800</height></size>"
        "<object><name>ship</name><bndbox><xmin>100</xmin><ymin>100</ymin><xmax>120</xmax><ymax>110</ymax></bndbox></object>"
        "</annotation>")
    st = data.voc_to_yolo(tmp_path / "JPEGImages", tmp_path / "Annotations", tmp_path / "out", "train", prefix="lsssdd_")
    assert st == dict(images=1, boxes=1)
    assert (tmp_path / "out/labels/train/lsssdd_a_1_1.txt").read_text().startswith("0 0.1375")


def test_cfar_finds_targets():
    a = _speckle(300, 300)
    targets = [(50, 60), (150, 200), (250, 100)]
    for y, x in targets:
        a[y:y + 4, x:x + 8] = 600
    d = cfar.ca_cfar(a, guard=6, background=20, pfa=1e-7, min_pixels=4)
    assert len(d) == 3
    centers = sorted(((y1 + y2) / 2, (x1 + x2) / 2) for x1, y1, x2, y2, _ in d)
    for (cy, cx), (ty, tx) in zip(centers, sorted(targets)):
        assert abs(cy - (ty + 2)) < 2 and abs(cx - (tx + 4)) < 2


class _FakeModel:
    """Meniru Ultralytics: mendeteksi blok piksel sangat terang di tiap tile."""

    def predict(self, tiles, **kw):
        import torch
        from scipy import ndimage as ndi
        res = []
        for t in tiles:
            lab, n = ndi.label(t[:, :, 0] > 250)
            boxes = [[s[1].start, s[0].start, s[1].stop, s[0].stop] for s in ndi.find_objects(lab)]
            xyxy = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
            res.append(SimpleNamespace(boxes=_Boxes(xyxy)))
        return res


class _Boxes:
    def __init__(self, xyxy):
        import torch
        self.xyxy = xyxy
        self.conf = torch.ones(len(xyxy))

    def __len__(self):
        return len(self.xyxy)


@pytest.mark.parametrize("upscale", [1.0, 2.0])
def test_detect_tiled_merges_overlaps(upscale):
    img = np.full((1500, 1300), 20, np.uint8)
    ships = [(100, 100), (600, 590), (1000, 1250), (1480, 10)]  # salah satu tepat di area overlap tile
    for y, x in ships:
        img[y:y + 10, x:x + 30] = 255
    d = detect.detect_tiled(_FakeModel(), img, tile=640, overlap=128, upscale=upscale, verbose=False)
    assert len(d) == len(ships)


def test_to_uint8_and_nodata():
    a = _speckle(50, 50)
    a[:, :5] = 0
    u = s1.to_uint8(a)
    assert u.dtype == np.uint8 and (u[:, :5] == 0).all() and u.max() == 255
    assert s1.to_uint8(a, method="db").max() == 255


def _make_gcp_tiff(path, h=400, w=500):
    import rasterio
    from rasterio.control import GroundControlPoint as GCP
    from rasterio.crs import CRS
    # geometri radar: baris ~ arah lintang (terbalik), kolom ~ bujur, sedikit miring
    lon0, lat0, d = 108.0, 4.0, 0.001
    gcps = []
    for r in np.linspace(0, h, 5):
        for c in np.linspace(0, w, 5):
            gcps.append(GCP(row=r, col=c, x=lon0 + c * d + r * 0.0001, y=lat0 - r * d))
    arr = (_speckle(h, w) * 10).astype(np.uint16)
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=1, dtype="uint16",
                       gcps=gcps, crs=CRS.from_epsg(4326)) as dst:
        dst.gcps = (gcps, CRS.from_epsg(4326))
        dst.write(arr, 1)
    return lon0, lat0, d


def test_read_window_and_georef(tmp_path, monkeypatch):
    pytest.importorskip("planetary_computer")
    import planetary_computer as pc
    tif = tmp_path / "s1.tif"
    lon0, lat0, d = _make_gcp_tiff(tif)
    monkeypatch.setattr(pc, "sign", lambda href: href)
    item = SimpleNamespace(id="S1_TEST", datetime="2026-01-01", properties={},
                           assets={"vv": SimpleNamespace(href=str(tif))})
    bbox = (lon0 + 0.1, lat0 - 0.3, lon0 + 0.3, lat0 - 0.1)
    win = s1.read_window(item, bbox)
    # window harus mencakup kira-kira baris 100..300 dan kolom ~70..300
    assert 90 <= win.row_off <= 110 and win.data.shape[0] >= 190
    # pusat window -> lon/lat harus di dalam bbox
    lon, lat = win.pix_to_lonlat([win.data.shape[0] / 2], [win.data.shape[1] / 2])
    assert bbox[0] < lon[0] < bbox[2] and bbox[1] < lat[0] < bbox[3]
    recs = geo.georef(np.array([[10, 10, 20, 14, 0.9]], np.float32), win)
    assert recs[0]["approx_len_m"] > 0
    gj = geo.to_geojson(recs, tmp_path / "o.geojson", {"aoi": "x"})
    assert json.loads(gj.read_text())["features"][0]["properties"]["aoi"] == "x"


def test_land_filter():
    recs = [dict(lon=109.0, lat=4.6), dict(lon=113.9, lat=-0.5)]  # laut Natuna, darat Kalimantan
    kept = geo.filter_land(recs, coast_buffer_deg=0.0)
    assert kept == [recs[0]]


def test_gee_affine_roundtrip():
    from sarship.gee import AffineXY
    t = AffineXY(108.0, 5.0, 1e-4, 1e-4)
    lon, lat = t.xy([10], [20])
    r, c = t.rowcol(lon, lat)
    assert (r[0], c[0]) == (10, 20)


def test_ossdd_shard(tmp_path):
    import io, tarfile
    from rasterio.io import MemoryFile
    from sarship import ossdd
    amp = _speckle(100, 120)
    amp[20:25, 30:45] = 3000
    with MemoryFile() as mf:
        with mf.open(driver="GTiff", height=100, width=120, count=1, dtype="float32") as ds:
            ds.write(amp, 1)
        tif = mf.read()
    aabb = "1\n0 || 30 || 20 || 44 || 24 || 37 || 22\n"
    tar = tmp_path / "train-000000.tar"
    with tarfile.open(tar, "w") as tf:
        for name, b in [("s001.vv.tif", tif), ("s001.aabb.txt", aabb.encode())]:
            ti = tarfile.TarInfo(name); ti.size = len(b); tf.addfile(ti, io.BytesIO(b))
    st = ossdd.convert_shard(tar, tmp_path / "out", "train")
    assert st == dict(images=1, boxes=1)
    v = [float(x) for x in (tmp_path / "out/labels/train/ossdd_s001.txt").read_text().split()]
    np.testing.assert_allclose(v[1:], [37.5 / 120, 22.5 / 100, 15 / 120, 5 / 100], atol=1e-6)


def test_gfw_parse_match_evaluate():
    import io, zipfile
    from datetime import datetime
    from sarship import gfw
    payload = {"entries": [{"public-global-sar-presence:v3.0": [
        {"date": "2026-12-07 23:00", "lat": 2.50, "lon": 100.70, "detections": 1},
        {"date": "2026-12-07 23:00", "lat": 2.60, "lon": 100.80, "detections": 1}]}]}
    raw = json.dumps(payload).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("report.json", raw)
    assert len(gfw._parse(raw)) == 2 and len(gfw._parse(buf.getvalue())) == 2
    s, e, t = gfw.day_window("2026-12-07T23:03:48")
    assert (s, e) == ("2026-12-07", "2026-12-09")
    ais = [{"date": "2026-12-07 23:00", "lat": 2.5001, "lon": 100.7001},
           {"date": "2026-12-07 10:00", "lat": 2.60, "lon": 100.80}]
    ais_t = gfw.filter_hours(ais, t)
    assert len(ais_t) == 1
    yolo = [dict(lat=2.5003, lon=100.7002), dict(lat=2.6002, lon=100.8001), dict(lat=2.9, lon=100.9)]
    ev = gfw.evaluate(yolo, gfw._parse(raw), ais_t)
    assert ev["cocok_gfw"] == 2 and ev["presisi_vs_gfw"] == round(2 / 3, 3) and ev["recall_vs_gfw"] == 1.0
    assert ev["yolo_ada_ais"] == 1 and ev["kandidat_dark"] == 1
