"""OSSDD (Open Sentinel-1 Ship Detection Dataset, 2026) -> YOLO.

OSSDD: 15.197 patch Sentinel-1 GRD (VV + VH, float32 amplitudo), 55.759 kapal, di Hugging Face
(`sylviaHoch/OpenSARShip-Ship-Detection-Dataset`, ±72 GB, CC BY-NC-SA 4.0).
Ini data latih yang paling cocok dengan citra uji (Sentinel-1 IW GRD), tetapi besar.

Supaya hemat storage, kita unduh SATU shard WebDataset (.tar) per langkah, konversi ke PNG 8-bit
memakai normalisasi yang SAMA dengan inferensi (`s1.to_uint8`), lalu shard dihapus.
"""

from __future__ import annotations

import io
import re
import tarfile
from pathlib import Path

import numpy as np

from .s1 import to_uint8

REPO_ID = "sylviaHoch/OpenSARShip-Ship-Detection-Dataset"
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def parse_aabb(text: str) -> list[tuple[float, float, float, float]]:
    """Format: baris 1 = jumlah kotak; berikutnya 'Index || Min-x || Min-y || Max-x || Max-y || Cx || Cy'."""
    boxes = []
    for line in text.strip().splitlines()[1:]:
        v = [float(x) for x in _NUM.findall(line)]
        if len(v) >= 5:
            boxes.append((v[1], v[2], v[3], v[4]))
    return boxes


def _read_tif(b: bytes) -> np.ndarray:
    from rasterio.io import MemoryFile
    with MemoryFile(b) as mf, mf.open() as ds:
        return ds.read(1)


def list_shards(split: str, repo_id: str = REPO_ID) -> list[str]:
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(repo_id, repo_type="dataset")
    return sorted(f for f in files if f.startswith(f"webdataset/{split}/") and f.endswith(".tar"))


def convert_shard(tar_path: str | Path, out: str | Path, split: str, pol: str = "vv",
                  method: str = "linear", prefix: str = "ossdd_") -> dict[str, int]:
    """Konversi satu shard .tar ke images/<split>/*.png + labels/<split>/*.txt."""
    import cv2
    out = Path(out)
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    samples: dict[str, dict[str, bytes]] = {}
    with tarfile.open(tar_path) as tf:
        for m in tf:
            if not m.isfile():
                continue
            key, _, ext = m.name.partition(".")
            samples.setdefault(key, {})[ext] = tf.extractfile(m).read()
    n_img = n_box = 0
    for key, s in samples.items():
        if f"{pol}.tif" not in s or "aabb.txt" not in s:
            continue
        amp = _read_tif(s[f"{pol}.tif"]).astype(np.float32)
        amp = np.nan_to_num(amp, nan=0.0)
        img = to_uint8(amp, method=method)
        H, W = img.shape
        stem = prefix + Path(key).name
        cv2.imwrite(str(out / "images" / split / f"{stem}.png"), img)
        lines = []
        for x1, y1, x2, y2 in parse_aabb(s["aabb.txt"].decode("utf-8", "ignore")):
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2 + 1), min(H, y2 + 1)
            bw, bh = x2 - x1, y2 - y1
            if bw > 1 and bh > 1:
                lines.append(f"0 {(x1 + bw / 2) / W:.6f} {(y1 + bh / 2) / H:.6f} {bw / W:.6f} {bh / H:.6f}")
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_img += 1
        n_box += len(lines)
    return dict(images=n_img, boxes=n_box)


def download_and_convert(out: str | Path, split: str = "train", out_split: str | None = None,
                         max_shards: int | None = None, pol: str = "vv", repo_id: str = REPO_ID,
                         cache_dir: str | Path = "/tmp/ossdd_cache") -> dict[str, int]:
    """Unduh shard satu per satu dari Hugging Face, konversi, lalu hapus shard (hemat disk)."""
    import shutil
    from huggingface_hub import hf_hub_download

    shards = list_shards(split, repo_id)[:max_shards]
    tot = dict(images=0, boxes=0, shards=0)
    for sh in shards:
        p = hf_hub_download(repo_id, sh, repo_type="dataset", cache_dir=str(cache_dir))
        st = convert_shard(p, out, out_split or split, pol=pol)
        tot["images"] += st["images"]; tot["boxes"] += st["boxes"]; tot["shards"] += 1
        print(f"[OSSDD] {sh}: {st}")
        shutil.rmtree(cache_dir, ignore_errors=True)
    return tot
