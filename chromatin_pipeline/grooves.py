"""
Step 3: groove map per image, and the groove-edge line mask per nucleus.

On grooves, the nucleus bends over each groove edge, which shows as a thin bright line in the
image. These lines are not chromatin, so they are cut out of each nucleus before counting foci.

Groove map (one per grooved image)
  line response  |second derivative across the grooves| (sigma 0.33 um) of the normalized image
                 (relative intensity, dome removed, local normalization) inside all nuclei of the
                 image (> 300 px, 3-px rim excluded)
  period         fixed per orientation (ortho 9.70 um, para 9.76 um)
  tilt           searched within +-2.5 deg
  score          coherent amplitude at the groove period / mean amplitude at unrelated periods (6-8 um)
  cutoff         99th percentile of the score on flat images, which have no grooves (about 1% of
                 images would pass by chance); images below the cutoff get no line mask
  edges          the two maxima of the line response against the groove phase, >= 0.3 period apart
Line mask (one per nucleus, images with a groove map)
  for each mapped edge crossing the nucleus, the strongest line within +-1 um of the edge is cut
  out (+-1 pixel), followed in 5 um pieces along the groove; if no line passes the threshold
  (config.LINE_THRESHOLD), the edge +-0.5 um is cut instead.

Output: <out>/groove_map.csv
"""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from . import config as C
from .io import load_image, load_mask
from .nucleus import local_normalize, poly_detrend

PX = C.PIXEL_UM
TILTS = np.arange(-C.GROOVE_TILT_RANGE_DEG, C.GROOVE_TILT_RANGE_DEG + 0.001, 0.1)
NULL_PERIODS = np.arange(6.0, 8.0, 0.05)
SIG = 0.33 / PX


# ------------------------------------------------------------------ groove map
def coherent_amp(c_um, v, periods):
    v = v - v.mean()
    return np.array([np.abs(np.mean(v * np.exp(-2j * np.pi * c_um / P))) for P in periods])


def response(image_path, mask_path):
    img = load_image(image_path)
    mask = load_mask(mask_path)
    bg = np.percentile(img[mask == 0], 20)
    Rn = np.full(img.shape, np.nan)
    for lab, sl in enumerate(ndi.find_objects(mask), 1):
        if sl is None:
            continue
        m = mask[sl] == lab
        if m.sum() < 300:
            continue
        S = img[sl] - bg
        R = np.where(m, S / np.median(S[m]), 0)
        n = local_normalize(poly_detrend(R, m), m, PX)
        e = ndi.binary_erosion(m, iterations=3)
        Rn[sl][e] = n[e]
    return Rn


def fit_axis(Rn, orient):
    across = 1 if orient == "ortho" else 0
    f = np.where(np.isfinite(Rn), Rn, 1.0)
    s = 0.33 / PX
    A = np.abs(ndi.gaussian_filter(f, s, order=(0, 2) if across == 1 else (2, 0)) * s * s)
    yy, xx = np.nonzero(np.isfinite(Rn))
    a = A[yy, xx]
    P = C.GROOVE_PERIOD_UM[orient]
    best = (-1, 0, None)
    for th in TILTS:
        t = np.radians(th)
        c = ((xx * np.cos(t) - yy * np.sin(t)) if across == 1 else (yy * np.cos(t) - xx * np.sin(t))) * PX
        amp = coherent_amp(c, a, [P])[0]
        if amp > best[0]:
            best = (amp, th, c)
    amp, th, c = best
    score = amp / coherent_amp(c, a, NULL_PERIODS).mean()
    ph = (c % P) / P
    nb = 60
    b = np.minimum((ph * nb).astype(int), nb - 1)
    lr = np.bincount(b, weights=a, minlength=nb) / np.maximum(np.bincount(b, minlength=nb), 1)
    lr_s = ndi.gaussian_filter1d(lr, 1.5, mode="wrap")
    e1 = int(np.argmax(lr_s))
    dist = np.minimum(np.abs(np.arange(nb) - e1), nb - np.abs(np.arange(nb) - e1))
    e2 = int(np.argmax(np.where(dist >= 0.3 * nb, lr_s, -np.inf)))
    return dict(score=score, tilt_deg=th, period_um=P, edge1_phase=e1 / nb, edge2_phase=e2 / nb, n_px=len(a))


def _one(args):
    image_path, mask_path, orients = args
    Rn = response(image_path, mask_path)
    return [dict(image_path=image_path, axis=o, **fit_axis(Rn, o)) for o in orients]


def run(nuclei, out_dir, workers=None):
    """nuclei: the nucleus table (one image per unique image_path). Flat images are fitted for both
    orientations to set the cutoff."""
    d = nuclei.drop_duplicates("image_path")
    jobs = [(r.image_path, r.mask_path, [r.groove_orientation]) for r in d[d.groove_orientation != "flat"].itertuples()]
    jobs += [(r.image_path, r.mask_path, ["ortho", "para"]) for r in d[d.groove_orientation == "flat"].itertuples()]
    rows = []
    with ProcessPoolExecutor(max_workers=workers or max(1, os.cpu_count() - 1)) as ex:
        for o in ex.map(_one, jobs, chunksize=2):
            rows.extend(o)
    F = pd.DataFrame(rows).merge(d[["image_path", "experiment_id", "height", "flow_condition", "groove_orientation"]],
                                 on="image_path")
    cut = float(np.percentile(F[F.groove_orientation == "flat"].score, C.GROOVE_CUTOFF_PERCENTILE))
    F["fitted"] = (F.groove_orientation != "flat") & (F.score >= cut)
    F["cutoff"] = cut
    F.to_csv(Path(out_dir) / "groove_map.csv", index=False)
    g = F[F.groove_orientation != "flat"]
    print(f"score cutoff {cut:.2f}; share of grooved images with a groove map:")
    print(g.pivot_table(index=["height", "groove_orientation"], columns="flow_condition", values="fitted",
                        aggfunc="mean").round(2))
    return F


def load_map(out_dir):
    G = pd.read_csv(Path(out_dir) / "groove_map.csv")
    return G[(G.groove_orientation != "flat") & G.fitted].set_index("image_path")


# ------------------------------------------------------------------ line mask
def across_um(sl, tilt_deg, orient):
    """Coordinate across the grooves (um) of every pixel of a crop."""
    Y, X = np.mgrid[sl[0], sl[1]]
    t = np.radians(tilt_deg)
    return ((X * np.cos(t) - Y * np.sin(t)) if orient == "ortho" else (Y * np.cos(t) - X * np.sin(t))) * PX


def along_um(sl, tilt_deg, orient):
    """Coordinate along the grooves (um) of every pixel of a crop."""
    Y, X = np.mgrid[sl[0], sl[1]]
    t = np.radians(tilt_deg)
    return ((Y * np.cos(t) + X * np.sin(t)) if orient == "ortho" else (X * np.cos(t) + Y * np.sin(t))) * PX


def row_profile_d2(n, m, k, min_px=6):
    nk = k.max() + 1
    cnt = np.bincount(k[m], minlength=nk)
    s = np.bincount(k[m], weights=n[m], minlength=nk)
    ok = cnt >= min_px
    if ok.sum() < 6:
        return None, None
    prof = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    y = np.arange(nk)
    pf = np.interp(y, y[ok], prof[ok])
    d2 = -ndi.gaussian_filter1d(pf, SIG, order=2) * SIG ** 2
    d2[~ok] = np.nan
    return d2, ok


def line_mask(n, m, c_um, period, edges, thr=C.LINE_THRESHOLD, a_um=None):
    """n, m: normalized crop and nucleus mask; c_um / a_um: across- / along-groove coordinate (um)
    of every crop pixel; edges: groove-edge phases (0-1). Returns (mask, n_found, n_fallback)."""
    k = np.round(c_um / PX).astype(int)
    k -= k[m].min() if m.any() else k.min()
    k = np.clip(k, 0, None)
    d2, ok = row_profile_d2(n, m, k)
    nk = k.max() + 1
    out_rows = np.zeros(nk, bool)
    if d2 is None:
        return out_rows[k] & m, 0, 0
    cnt = np.bincount(k[m], minlength=nk)
    crow = np.bincount(k[m], weights=c_um[m], minlength=nk) / np.maximum(cnt, 1)
    inn = ndi.binary_erosion(m, iterations=2)
    inner_rows = np.bincount(k[inn], minlength=nk) >= 6       # rim-only rows cannot be picked
    n_found = n_fallback = 0
    px_mask = np.zeros_like(m)
    seg = None
    if a_um is not None:
        seg = np.floor((a_um - a_um[m].min()) / C.LINE_SEGMENT_UM).astype(int)
    for e in edges:
        dist = (((crow / period - e) + 0.5) % 1 - 0.5) * period
        win = ok & (np.abs(dist) <= C.LINE_SEARCH_UM) & (cnt > 0)
        if not win.any():
            continue
        lab, nl = ndi.label(win)
        for j in range(1, nl + 1):
            w = lab == j
            found = False
            a = np.where(w & inner_rows, np.abs(np.nan_to_num(d2)), -np.inf)
            i = int(np.argmax(a))
            if a[i] > thr:
                found = True
                if seg is None:
                    out_rows[max(i - 1, 0):i + 2] = True
                else:
                    sgn = np.sign(d2[i])
                    for sg in np.unique(seg[m]):
                        ms = m & (seg == sg)
                        d2s, oks = row_profile_d2(n, ms, k, min_px=3) if ms.sum() >= 30 else (None, None)
                        jj = i
                        if d2s is not None:
                            lo, hi = max(i - 2, 0), min(i + 3, len(d2s))
                            cand = np.where(oks[lo:hi], sgn * np.nan_to_num(d2s[lo:hi]), -np.inf)
                            if np.isfinite(cand).any() and cand.max() > 0:
                                jj = lo + int(np.argmax(cand))
                        rows_j = np.zeros(nk, bool)
                        rows_j[max(jj - 1, 0):jj + 2] = True
                        px_mask |= ms & rows_j[k]
            if found:
                n_found += 1
            else:
                out_rows |= w & (np.abs(dist) <= C.LINE_FALLBACK_UM)
                n_fallback += 1
    return (out_rows[k] & m) | px_mask, n_found, n_fallback


def calibrate_line_threshold(crops, seed=0):
    """Recompute LINE_THRESHOLD from flat nuclei. crops: list of (R, m) with R the relative intensity
    (background-subtracted / median) of a flat nucleus crop and m its mask. Returns the 95th
    percentile of the largest line response in a random window of 2 x LINE_SEARCH_UM."""
    rng = np.random.default_rng(seed)
    w = int(round(2 * C.LINE_SEARCH_UM / PX)) + 1
    v = []
    for R, m in crops:
        n = local_normalize(poly_detrend(R, m), m, PX)
        k = np.broadcast_to(np.arange(m.shape[0])[:, None], m.shape)
        d2, ok = row_profile_d2(n, m, k)
        if d2 is None:
            continue
        rows = np.where(ok)[0]
        if len(rows) <= w:
            continue
        for _ in range(3):
            s0 = rng.integers(rows.min(), rows.max() - w + 2)
            seg = np.abs(d2[s0:s0 + w])
            if np.isfinite(seg).sum() >= w // 2:
                v.append(np.nanmax(seg))
    return float(np.percentile(v, 95))
