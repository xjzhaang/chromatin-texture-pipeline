"""
Step 4: per-nucleus readouts: texture and contrast (texture.py) and bright chromatin foci with a
fixed cutoff per date (this module).

Image     relative intensity (background-subtracted, divided by the nucleus median) divided by the
          4th-order dome fit; no local normalization; smoothed inside the nucleus (Gaussian 0.33 um)
Region    nucleus minus a 2-pixel rim, minus the groove-edge lines where a groove map exists
          (nothing is cut on flat images or on grooved images without a map), minus 1 pixel around
          the cut lines
Cutoff    per date: mean + K x SD of the smoothed image over the region pixels of all static flat
          nuclei of that date (pixels pooled); K = 1 (primary) and 1.5 (check)
Foci      connected regions above the cutoff (4-connectivity) of at least 4 pixels (0.44 um2)
Readouts  foci area (% of the analyzed region), foci per 100 um2, mean foci size (um2)

A per-nucleus cutoff (mean + 1 SD of the nucleus's own pixels) would always select ~16% of the
pixels, so foci could not become both larger and more numerous; the fixed per-date cutoff lets
area, number and size all change.

Cutting a nucleus into strips splits foci. For flat vs grooves comparisons, flat nuclei are cut
by random bands with the geometry of the groove edges (columns *_band), so both sides are cut alike.

Outputs: <out>/foci_cutoffs.csv, <out>/readouts.parquet
"""
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import measure, morphology

from . import config as C
from .grooves import across_um, along_um, line_mask, load_map
from .io import load_image, load_mask
from .nucleus import interior, local_normalize, poly_detrend, smooth_in_mask
from .table import passing_qc
from . import texture as TX

PX = C.PIXEL_UM


def prepare(img, mask, lab, bg, orient, fit, objs, thr=C.LINE_THRESHOLD, want_n=False):
    """Smoothed dome-corrected image, analysis region and line mask of one nucleus.
    With want_n, also returns the relative intensity R and the normalized image n (texture, contrast)."""
    sl = objs[lab - 1]
    m = mask[sl] == lab
    S = img[sl] - bg
    R = np.where(m, S / np.median(S[m]), 0)
    D = poly_detrend(R, m)
    s = smooth_in_mask(D, m, C.FOCI_SIGMA_UM / PX)
    lines = np.zeros_like(m)
    n = local_normalize(D, m, PX) if (want_n or (orient != "flat" and fit is not None)) else None
    if orient != "flat" and fit is not None:
        c = across_um(sl, fit["tilt_deg"], orient)
        a = along_um(sl, fit["tilt_deg"], orient)
        lines, _, _ = line_mask(n, m, c, fit["period_um"], (fit["edge1_phase"], fit["edge2_phase"]), thr, a_um=a)
    region = interior(m) & ~lines
    near = ndi.binary_dilation(lines, iterations=1) & m if lines.any() else np.zeros_like(m)
    if want_n:
        return m, s, region, region & ~near, lines, R, n
    return m, s, region, region & ~near, lines


def readouts(s, ana, cutoff):
    above = ana & (s > cutoff)
    f = morphology.remove_small_objects(above, C.FOCI_MIN_PX, connectivity=1)
    nf = measure.label(f, connectivity=1).max()
    area_um2 = ana.sum() * PX * PX
    fa = f.sum() * PX * PX
    return dict(area_pct=100 * f.sum() / ana.sum(), n_per100=nf / area_um2 * 100,
                size_um2=fa / nf if nf else np.nan), f


def random_bands(sl, m, rng):
    """Bands like the groove-edge cuts at a random position (flat control)."""
    ph0 = rng.random()
    Y = np.mgrid[sl[0], sl[1]][0] * PX
    ph = (Y % C.BAND_PERIOD_UM) / C.BAND_PERIOD_UM
    d = np.min([np.abs(((ph - e + 0.5) % 1) - 0.5) for e in (ph0, (ph0 + C.BAND_EDGE_SEP_UM / C.BAND_PERIOD_UM) % 1)],
               0) * C.BAND_PERIOD_UM
    return (d <= C.BAND_HALF_WIDTH_UM) & m


# ------------------------------------------------------------------ cutoffs
def _pixel_sums(args):
    image_path, mask_path, rows = args
    img = load_image(image_path)
    mask = load_mask(mask_path)
    objs = ndi.find_objects(mask)
    n = s1 = s2 = 0.0
    for r in rows:
        if objs[r["nucleus_id"] - 1] is None:
            continue
        m, s, region, ana, _ = prepare(img, mask, r["nucleus_id"], r["qc_background"], "flat", None, objs)
        v = s[region]
        n += v.size
        s1 += v.sum()
        s2 += (v * v).sum()
    return n, s1, s2


def cutoffs(nuclei, out_dir, exclude_dates=(), workers=None):
    M = passing_qc(nuclei, exclude_dates)
    st = M[(M.flow_condition == "static") & (M.groove_orientation == "flat")]
    rows = []
    for e, g in st.groupby("experiment_id"):
        jobs = [(p, x.mask_path.iloc[0], x[["nucleus_id", "qc_background"]].to_dict("records"))
                for p, x in g.groupby("image_path")]
        with ProcessPoolExecutor(max_workers=workers or max(1, os.cpu_count() - 1)) as ex:
            res = list(ex.map(_pixel_sums, jobs, chunksize=2))
        n = sum(r[0] for r in res); s1 = sum(r[1] for r in res); s2 = sum(r[2] for r in res)
        mu = s1 / n
        sd = np.sqrt(s2 / n - mu * mu)
        rows.append(dict(experiment_id=str(e), n_pixels=int(n), n_nuclei=len(g), mean=mu, sd=sd,
                         **{f"cutoff_k{k}": mu + k * sd for k in C.FOCI_KS}))
    T = pd.DataFrame(rows)
    T.to_csv(Path(out_dir) / "foci_cutoffs.csv", index=False)
    print(T.round(4).to_string(index=False))
    return T


# ------------------------------------------------------------------ all nuclei
def _one_image(args):
    image_path, mask_path, orient, rows, fit, cuts = args
    img = load_image(image_path)
    mask = load_mask(mask_path)
    objs = ndi.find_objects(mask)
    rng = np.random.default_rng(zlib.crc32(str(image_path).encode()))
    out = []
    for r in rows:
        lab = int(r["nucleus_id"])
        if lab - 1 >= len(objs) or objs[lab - 1] is None:
            continue
        m, s, region, ana, lines, R, n = prepare(img, mask, lab, r["qc_background"], orient, fit, objs,
                                                 want_n=True)
        if m.sum() < 100:
            continue
        rec = dict(image_path=image_path, nucleus_id=lab, lines_cut=bool(lines.any()))
        # texture and contrast (same line mask as the foci)
        along_axis = 0 if orient == "ortho" else 1
        rec.update(TX.texture(n, m, lines, along_axis))
        rec.update(TX.contrast(R, n, m, lines, smooth_in_mask(n, m, C.FOCI_SIGMA_UM / PX)))
        if ana.sum() >= 30:
            for k, c in cuts.items():
                res, _ = readouts(s, ana, c)
                rec.update({f"{key}_k{k}": v for key, v in res.items()})
        if orient == "flat":
            b = random_bands(objs[lab - 1], m, rng)
            ana_b = (region & ~b) & ~(ndi.binary_dilation(b, iterations=1) & m)
            if ana_b.sum() >= 30:
                for k, c in cuts.items():
                    res, _ = readouts(s, ana_b, c)
                    rec.update({f"{key}_k{k}_band": v for key, v in res.items()})
        out.append(rec)
    return out


def run(nuclei, out_dir, exclude_dates=(), workers=None):
    M = passing_qc(nuclei, exclude_dates)
    Cut = pd.read_csv(Path(out_dir) / "foci_cutoffs.csv", dtype={"experiment_id": str}).set_index("experiment_id")
    G = load_map(out_dir)
    jobs = []
    for p, g in M.groupby("image_path"):
        e = str(g.experiment_id.iloc[0])
        if e not in Cut.index:
            continue
        fit = G.loc[p][["tilt_deg", "period_um", "edge1_phase", "edge2_phase"]].to_dict() if p in G.index else None
        cuts = {k: float(Cut.loc[e, f"cutoff_k{k}"]) for k in C.FOCI_KS}
        jobs.append((p, g.mask_path.iloc[0], g.groove_orientation.iloc[0],
                     g[["nucleus_id", "qc_background"]].to_dict("records"), fit, cuts))
    rows = []
    with ProcessPoolExecutor(max_workers=workers or max(1, os.cpu_count() - 1)) as ex:
        for o in ex.map(_one_image, jobs, chunksize=2):
            rows.extend(o)
    D = pd.DataFrame(rows).merge(M, on=["image_path", "nucleus_id"], how="left")
    D.to_parquet(Path(out_dir) / "readouts.parquet")
    print(f"{len(D)} nuclei -> {Path(out_dir) / 'readouts.parquet'}")
    return D
