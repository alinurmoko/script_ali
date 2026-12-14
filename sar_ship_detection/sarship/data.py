"""Konversi dataset SAR ke format YOLO (satu kelas: ship).

Didukung:
- COCO JSON  : SARDet-100K, HRSID, (dan dataset lain berformat COCO)
- Pascal VOC : LS-SSDD-v1.0, SSDD, MSAR (file .xml per gambar)

Gambar TIDAK disalin, melainkan di-symlink, supaya hemat storage
(penting di Kaggle: /kaggle/working hanya 20 GB, sedangkan /kaggle/input gratis).
"""

from __future__ import annotations

import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
SHIP_NAMES = {"ship", "ships", "vessel", "boat"}


def _link_or_copy(src: Path, dst: Path, mode: str = "symlink") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    if mode == "symlink":
        os.symlink(os.path.abspath(src), dst)
    else:
        shutil.copy2(src, dst)


def index_images(root: str | Path) -> dict[str, Path]:
    """Petakan nama file (basename) -> path lengkap, untuk semua gambar di bawah root."""
    idx: dict[str, Path] = {}
    for dirpath, _, files in os.walk(root, followlinks=True):
        for f in files:
            if Path(f).suffix.lower() in IMG_EXTS:
                idx.setdefault(f, Path(dirpath) / f)
    return idx


def _resolve_image(file_name: str, root: Path, split: str, idx: dict[str, Path] | None) -> Path | None:
    for cand in (
        root / file_name,
        root / "JPEGImages" / file_name,
        root / "JPEGImages" / split / file_name,
        root / "images" / file_name,
        root / "images" / split / file_name,
    ):
        if cand.exists():
            return cand
    if idx is not None:
        return idx.get(Path(file_name).name)
    return None


def find_coco_json(root: str | Path, split: str) -> Path:
    """Cari file anotasi COCO untuk split tertentu (mis. Annotations/train.json)."""
    root = Path(root)
    pats = [f"Annotations/{split}.json", f"annotations/{split}.json", f"**/{split}.json",
            f"**/*{split}*.json"]
    for p in pats:
        hits = sorted(root.glob(p))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Tidak menemukan anotasi COCO untuk split '{split}' di {root}")


def _yolo_line(x: float, y: float, w: float, h: float, W: int, H: int) -> str | None:
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(W), x + w), min(float(H), y + h)
    bw, bh = x2 - x1, y2 - y1
    if bw <= 1 or bh <= 1:
        return None
    return f"0 {(x1 + bw / 2) / W:.6f} {(y1 + bh / 2) / H:.6f} {bw / W:.6f} {bh / H:.6f}"


def coco_to_yolo(
    root: str | Path,
    out: str | Path,
    splits: Iterable[str] = ("train", "val"),
    split_map: dict[str, str] | None = None,
    negative_ratio: float = 0.05,
    prefix: str = "",
    mode: str = "symlink",
    seed: int = 0,
) -> dict[str, dict[str, int]]:
    """Konversi dataset COCO -> YOLO, hanya kategori kapal.

    negative_ratio: proporsi gambar TANPA kapal (mis. bandara/jembatan/pelabuhan di SARDet-100K)
    yang tetap diikutkan sebagai contoh negatif. Membantu menekan false positive di daratan.
    split_map: ganti nama split keluaran, mis. {"val": "val", "test": "val"}.
    """
    root, out = Path(root), Path(out)
    rng = random.Random(seed)
    split_map = split_map or {}
    idx = None
    stats: dict[str, dict[str, int]] = {}
    for split in splits:
        ann_path = find_coco_json(root, split)
        coco = json.loads(ann_path.read_text())
        ship_ids = {c["id"] for c in coco["categories"] if c["name"].strip().lower() in SHIP_NAMES}
        if not ship_ids:
            raise ValueError(f"Kategori kapal tidak ada di {ann_path}: {[c['name'] for c in coco['categories']]}")
        by_img: dict[int, list] = {}
        for a in coco["annotations"]:
            if a["category_id"] in ship_ids and not a.get("iscrowd", 0):
                by_img.setdefault(a["image_id"], []).append(a["bbox"])
        osplit = split_map.get(split, split)
        n_pos = n_neg = n_box = n_missing = 0
        for im in coco["images"]:
            boxes = by_img.get(im["id"], [])
            if not boxes and rng.random() >= negative_ratio:
                continue
            src = _resolve_image(im["file_name"], root, split, idx)
            if src is None and idx is None:
                idx = index_images(root)
                src = _resolve_image(im["file_name"], root, split, idx)
            if src is None:
                n_missing += 1
                continue
            W, H = int(im["width"]), int(im["height"])
            lines = [l for l in (_yolo_line(*b, W, H) for b in boxes) if l]
            stem = f"{prefix}{im['id']}_{Path(im['file_name']).stem}"
            _link_or_copy(src, out / "images" / osplit / f"{stem}{src.suffix.lower()}", mode)
            lbl = out / "labels" / osplit / f"{stem}.txt"
            lbl.parent.mkdir(parents=True, exist_ok=True)
            lbl.write_text("\n".join(lines) + ("\n" if lines else ""))
            n_box += len(lines)
            n_pos += bool(lines)
            n_neg += not lines
        stats[f"{prefix}{split}"] = dict(pos_images=n_pos, neg_images=n_neg, boxes=n_box, missing=n_missing)
    return stats


def voc_to_yolo(
    images_dir: str | Path,
    ann_dir: str | Path,
    out: str | Path,
    split: str,
    names: Iterable[str] | None = None,
    prefix: str = "",
    mode: str = "symlink",
    file_list: Iterable[str] | None = None,
) -> dict[str, int]:
    """Konversi anotasi Pascal VOC (.xml) -> YOLO. Untuk LS-SSDD-v1.0, SSDD, MSAR.

    file_list: daftar stem yang dipakai (mis. isi ImageSets/Main/train.txt). None = semua.
    """
    images_dir, ann_dir, out = Path(images_dir), Path(ann_dir), Path(out)
    names = {n.lower() for n in (names or SHIP_NAMES)}
    idx = {p.stem: p for p in images_dir.rglob("*") if p.suffix.lower() in IMG_EXTS}
    keep = set(file_list) if file_list is not None else None
    n_img = n_box = 0
    for xml in sorted(ann_dir.rglob("*.xml")):
        if keep is not None and xml.stem not in keep:
            continue
        src = idx.get(xml.stem)
        if src is None:
            continue
        r = ET.parse(xml).getroot()
        size = r.find("size")
        if size is not None and size.findtext("width"):
            W, H = int(float(size.findtext("width"))), int(float(size.findtext("height")))
        else:
            from PIL import Image
            with Image.open(src) as im:
                W, H = im.size
        lines = []
        for o in r.iter("object"):
            if (o.findtext("name") or "").strip().lower() not in names:
                continue
            bb = o.find("bndbox")
            if bb is None:
                continue
            x1, y1 = float(bb.findtext("xmin")), float(bb.findtext("ymin"))
            x2, y2 = float(bb.findtext("xmax")), float(bb.findtext("ymax"))
            l = _yolo_line(x1, y1, x2 - x1, y2 - y1, W, H)
            if l:
                lines.append(l)
        stem = f"{prefix}{xml.stem}"
        _link_or_copy(src, out / "images" / split / f"{stem}{src.suffix.lower()}", mode)
        lbl = out / "labels" / split / f"{stem}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("\n".join(lines) + ("\n" if lines else ""))
        n_img += 1
        n_box += len(lines)
    return dict(images=n_img, boxes=n_box)


def write_data_yaml(out: str | Path, train: str | list[str] = "images/train",
                    val: str | list[str] = "images/val", name: str = "data.yaml") -> Path:
    """Tulis file data YAML Ultralytics. train/val boleh berupa list folder (digabung)."""
    out = Path(out)
    y = out / name
    fmt = lambda v: json.dumps(v) if isinstance(v, (list, tuple)) else v  # noqa: E731
    y.write_text(f"path: {out.resolve()}\ntrain: {fmt(train)}\nval: {fmt(val)}\nnames:\n  0: ship\n")
    return y
