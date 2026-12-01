"""
Step 2: nucleus table. One row per nucleus with its condition, shape and quality-control values.

Nuclei left out of the table:
  - smaller than MIN_NUCLEUS_AREA pixels
  - bounding box closer than BORDER_MARGIN pixels to the image border
  - touching another nucleus
  - more than SATURATION_THRESHOLD of pixels at >= 95% of the image maximum, or mean intensity
    above the BRIGHTNESS_PERCENTILE of the image (mitotic / apoptotic, over-bright nuclei)
Quality control applied later, at analysis time (see config): background-subtracted median signal
>= QC_MIN_MEDIAN and saturated-pixel fraction < QC_MAX_SAT_FRAC.

Output: <out>/nuclei.parquet
"""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from skimage import measure
from skimage.segmentation import find_boundaries

from . import config as C
from .io import discover, load_image, load_mask
from .nucleus import edge_sharpness, local_background


def process(row):
    try:
        img = load_image(row["image_path"], dtype=np.float32)
        mask = load_mask(row["mask_path"])
    except Exception:
        return []
    if mask.shape != img.shape:
        return []
    nz = img[img > 0]
    bright_thr = np.percentile(nz, C.BRIGHTNESS_PERCENTILE)
    imax = img.max()
    touching = set(np.unique(mask[find_boundaries(mask, mode="outer")])) - {0}
    out = []
    H, W = img.shape
    for p in measure.regionprops(mask):
        if p.area < C.MIN_NUCLEUS_AREA:
            continue
        r0, c0, r1, c1 = p.bbox
        if r0 < C.BORDER_MARGIN or c0 < C.BORDER_MARGIN or r1 > H - C.BORDER_MARGIN or c1 > W - C.BORDER_MARGIN:
            continue
        if p.label in touching:
            continue
        sl = (slice(r0 - C.MARGIN_PX, r1 + C.MARGIN_PX), slice(c0 - C.MARGIN_PX, c1 + C.MARGIN_PX))
        ic = img[sl]
        mc = mask[sl] == p.label
        other = (mask[sl] > 0) & ~mc
        vals = ic[mc]
        if float((vals >= imax * 0.95).mean()) > C.SATURATION_THRESHOLD or vals.mean() > bright_thr:
            continue
        bg = local_background(ic, mc, C.PIXEL_UM, all_nuclei=other)
        med = np.median((ic.astype(float) - bg)[mc])
        if med <= 0:
            continue
        out.append(dict(
            experiment_id=row["experiment_id"], flow_condition=row["flow_condition"], height=row["height"],
            groove_orientation=row["groove_orientation"], image_path=row["image_path"],
            mask_path=row["mask_path"], nucleus_id=p.label,
            qc_area_um2=mc.sum() * C.PIXEL_UM ** 2, qc_median_int=med, qc_background=bg,
            qc_edge_sharpness=edge_sharpness(ic, mc, C.PIXEL_UM),
            qc_sat_frac=float((ic[mc] >= C.SAT_VALUE).mean()),
            axis_ratio=p.major_axis_length / max(p.minor_axis_length, 1e-6), solidity=p.solidity,
            orientation_deg=np.degrees(p.orientation), centroid_r=p.centroid[0], centroid_c=p.centroid[1]))
    return out


def run(data_root, out_dir, workers=None):
    T = discover(data_root, out_dir, require_mask=True)
    print(f"{len(T)} images with masks")
    rows = []
    with ProcessPoolExecutor(max_workers=workers or max(1, os.cpu_count() - 1)) as ex:
        for r in ex.map(process, T.to_dict("records"), chunksize=4):
            rows.extend(r)
    D = pd.DataFrame(rows)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    D.to_parquet(Path(out_dir) / "nuclei.parquet")
    print(f"{len(D)} nuclei -> {Path(out_dir) / 'nuclei.parquet'}")
    return D


def passing_qc(D, exclude_dates=()):
    """Nuclei used in the analysis."""
    keep = (D.qc_median_int >= C.QC_MIN_MEDIAN) & (D.qc_sat_frac < C.QC_MAX_SAT_FRAC)
    if exclude_dates:
        keep &= ~D.experiment_id.astype(str).isin([str(d) for d in exclude_dates])
    return D[keep]
