"""Baseline klasik: Cell-Averaging CFAR (Constant False Alarm Rate).

Dipakai sebagai pembanding tanpa deep learning, dan sebagai "detektor kandidat" di laut lepas.
Model clutter: intensitas laut ~ eksponensial (single-look). Untuk GRD multi-look ini
pendekatan kasar, jadi `pfa` diperlakukan sebagai parameter penyetel, bukan peluang sebenarnya.
"""

from __future__ import annotations

import numpy as np


def ca_cfar(
    amp: np.ndarray,
    guard: int = 5,
    background: int = 20,
    pfa: float = 1e-6,
    min_pixels: int = 3,
    max_pixels: int = 5000,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Deteksi target terang. Mengembalikan (N, 5): x1, y1, x2, y2, score (rasio SNR).

    amp        : amplitudo (H, W). Diubah ke intensitas (amp^2).
    guard      : setengah lebar jendela guard (piksel) di sekitar sel uji.
    background : setengah lebar jendela background (harus > guard).
    """
    from scipy import ndimage as ndi

    I = amp.astype(np.float32) ** 2
    valid = (amp > 0) if valid_mask is None else (valid_mask & (amp > 0))
    I = np.where(valid, I, 0)
    kb, kg = 2 * background + 1, 2 * guard + 1
    # jumlah via uniform_filter (mean * luas), hitung juga jumlah piksel valid
    sb = ndi.uniform_filter(I, kb, mode="constant") * kb * kb
    sg = ndi.uniform_filter(I, kg, mode="constant") * kg * kg
    nb = ndi.uniform_filter(valid.astype(np.float32), kb, mode="constant") * kb * kb
    ng = ndi.uniform_filter(valid.astype(np.float32), kg, mode="constant") * kg * kg
    n = np.maximum(nb - ng, 1.0)
    mean_bg = (sb - sg) / n
    N = float(kb * kb - kg * kg)
    alpha = N * (pfa ** (-1.0 / N) - 1.0)
    det = valid & (I > alpha * mean_bg) & (mean_bg > 0)
    lab, nlab = ndi.label(det)
    if nlab == 0:
        return np.zeros((0, 5), np.float32)
    objs = ndi.find_objects(lab)
    sizes = ndi.sum(det, lab, index=np.arange(1, nlab + 1))
    snr = I / np.maximum(mean_bg, 1e-6)
    peak = ndi.maximum(snr, lab, index=np.arange(1, nlab + 1))
    out = []
    for sl, s, p in zip(objs, sizes, peak):
        if sl is None or s < min_pixels or s > max_pixels:
            continue
        y, x = sl
        out.append([x.start, y.start, x.stop, y.stop, p])
    return np.array(out, np.float32).reshape(-1, 5)
