"""Deteksi bertile (sliding window) untuk citra SAR besar.

Scene Sentinel-1 berukuran puluhan ribu piksel, sedangkan detektor dilatih pada potongan ~640 px.
Citra dipotong menjadi tile yang saling tumpang-tindih, dideteksi per batch, lalu hasilnya
digabung kembali dengan NMS (ide yang sama dengan SAHI).
"""

from __future__ import annotations

import numpy as np


def tile_starts(n: int, tile: int, stride: int) -> list[int]:
    if n <= tile:
        return [0]
    s = list(range(0, n - tile, stride))
    s.append(n - tile)
    return s


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float = 0.5) -> np.ndarray:
    """NMS sederhana (numpy). Mengembalikan indeks yang dipertahankan."""
    if len(boxes) == 0:
        return np.zeros(0, dtype=int)
    try:
        import torch
        from torchvision.ops import nms as tnms
        return tnms(torch.as_tensor(boxes, dtype=torch.float32),
                    torch.as_tensor(scores, dtype=torch.float32), iou).numpy()
    except Exception:
        pass
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        o = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][o <= iou]
    return np.array(keep, dtype=int)


def detect_tiled(
    model,
    img_u8: np.ndarray,
    tile: int = 640,
    overlap: int = 128,
    conf: float = 0.25,
    iou: float = 0.5,
    upscale: float = 1.0,
    batch: int = 16,
    min_valid: float = 0.2,
    skip_mask: np.ndarray | None = None,
    device=None,
    verbose: bool = True,
) -> np.ndarray:
    """Jalankan model YOLO (Ultralytics) pada citra besar secara bertile.

    img_u8   : citra 8-bit (H, W)
    upscale  : perbesar citra dulu (mis. 2.0) bila kapal di Sentinel-1 10 m terlalu kecil
               dibanding data latih beresolusi tinggi.
    min_valid: lewati tile yang piksel valid (non-nodata) < proporsi ini.
    skip_mask: boolean (H, W), True = lewati (mis. daratan). Tile yang >95% di-mask dilewati.
    Return   : array (N, 5) -> x1, y1, x2, y2, score dalam koordinat piksel citra asli.
    """
    import cv2

    img = img_u8
    if upscale != 1.0:
        img = cv2.resize(img_u8, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_LINEAR)
    H, W = img.shape[:2]
    stride = tile - overlap
    coords = []
    for y in tile_starts(H, tile, stride):
        for x in tile_starts(W, tile, stride):
            t = img[y:y + tile, x:x + tile]
            if (t > 0).mean() < min_valid:
                continue
            if skip_mask is not None:
                sy, sx = int(y / upscale), int(x / upscale)
                st = int(tile / upscale)
                if skip_mask[sy:sy + st, sx:sx + st].mean() > 0.95:
                    continue
            coords.append((y, x))
    if verbose:
        print(f"[detect_tiled] citra {H}x{W}, {len(coords)} tile diproses")
    all_boxes, all_scores = [], []
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        tiles = []
        for y, x in chunk:
            t = img[y:y + tile, x:x + tile]
            if t.shape[0] != tile or t.shape[1] != tile:  # citra lebih kecil dari tile
                pad = np.zeros((tile, tile), np.uint8)
                pad[:t.shape[0], :t.shape[1]] = t
                t = pad
            tiles.append(np.repeat(t[:, :, None], 3, axis=2))
        res = model.predict(tiles, imgsz=tile, conf=conf, iou=iou, verbose=False, device=device)
        for (y, x), r in zip(chunk, res):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.cpu().numpy()
            b[:, [0, 2]] += x
            b[:, [1, 3]] += y
            all_boxes.append(b)
            all_scores.append(r.boxes.conf.cpu().numpy())
    if not all_boxes:
        return np.zeros((0, 5), np.float32)
    boxes = np.concatenate(all_boxes)
    scores = np.concatenate(all_scores)
    keep = nms(boxes, scores, iou)
    out = np.concatenate([boxes[keep] / upscale, scores[keep, None]], axis=1)
    return out.astype(np.float32)
