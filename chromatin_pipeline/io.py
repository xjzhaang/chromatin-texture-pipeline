"""
Finding images, reading their condition from the folder names, and loading images and masks.

Expected layout (any depth of nesting is accepted):

  <data root>/<date ...>/.../<condition folder>/<groove folder>/<image>.tif

  date              the first 6-digit number in the path, e.g. YYMMDD (used as experiment id)
  condition folder  contains "flow" (static then flow) or only "static", and the groove depth as
                    "h<depth>", e.g. "YYMMDD static24h flow48h h1.7" or "YYMMDD static72h h1.7"
  groove folder /   the orientation is read from the groove folder name, then from the file name:
  image name        "flat", "para" (grooves along the flow, image x) or "ortho" (across, image y)

Masks: "<image stem>_seg.npy" next to the image (an integer label image, or a Cellpose _seg.npy
dictionary), or, for masks made by this pipeline, the same relative path under <out>/masks/.
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from . import config as C


def parse_meta(cond_name, groove_dir_name, img_name):
    """Flow condition, groove depth and orientation from folder and file names."""
    m = re.search(r"(?<![a-zA-Z0-9])h(\d+\.?\d*)", cond_name)
    h = float(m.group(1)) if m and float(m.group(1)) in C.KNOWN_HEIGHTS else None
    flow = "flow" if "flow" in cond_name.lower() else ("static" if "static" in cond_name.lower() else None)
    orient = None
    for s in (groove_dir_name.lower(), img_name.lower()):
        for o in ("ortho", "para", "flat"):
            if o in s:
                orient = o
                break
        if orient:
            break
    return flow, h, orient


def mask_path(image_path, data_root, out_dir=None):
    """Where the mask of an image is: next to the image if present, else under <out>/masks/."""
    image_path = Path(image_path)
    beside = image_path.parent / (image_path.stem + "_seg.npy")
    if beside.exists() or out_dir is None:
        return beside
    rel = image_path.relative_to(data_root)
    return Path(out_dir) / "masks" / rel.parent / (image_path.stem + "_seg.npy")


def discover(data_root, out_dir=None, require_mask=False):
    """Table of all images with their date, flow condition, groove depth and orientation."""
    data_root = Path(data_root)
    rows = []
    files = sorted(Path(dp) / f for dp, _, fs in os.walk(data_root, followlinks=True) for f in fs
                   if f.lower().endswith((".tif", ".tiff")))
    for img in files:
        if "__MACOSX" in img.parts or img.name.startswith("._"):
            continue
        rel = img.relative_to(data_root)
        date = re.search(r"\d{6}", str(rel))
        flow, h, orient = parse_meta(img.parent.parent.name, img.parent.name, img.name)
        if date is None or flow is None or h is None or orient is None:
            continue
        mp = mask_path(img, data_root, out_dir)
        if require_mask and not mp.exists():
            continue
        rows.append(dict(experiment_id=date.group(0), flow_condition=flow, height=h, groove_orientation=orient,
                         image_path=str(img), mask_path=str(mp)))
    return pd.DataFrame(rows)


def load_image(path, dtype=np.float64):
    """DAPI image (channel C.DAPI_CHANNEL of an RGB image)."""
    img = tifffile.imread(path)
    if img.ndim == 3:
        img = img[:, :, C.DAPI_CHANNEL]
    return img.astype(dtype)


def load_mask(path):
    d = np.load(path, allow_pickle=True)
    if d.ndim == 0:
        d = d.item()
    if isinstance(d, dict):
        d = d["masks"]
    return d.astype(np.int32)
