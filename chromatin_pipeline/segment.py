"""
Step 1: nucleus segmentation with Cellpose 2.2.3 and a custom model trained on DAPI nuclei.

Masks are written as "<image stem>_seg.npy" (uint16 label image) under <out>/masks/, mirroring the
data folders. Images that already have a mask (next to the image or in <out>/masks/) are skipped.
"""
from pathlib import Path

import numpy as np
import tifffile

from . import config as C
from .io import discover


def run(data_root, out_dir, model_path=None, shard=0, n_shards=1, gpu=True):
    from cellpose import models
    model_path = model_path or C.CELLPOSE_MODEL
    model = models.CellposeModel(gpu=gpu, pretrained_model=str(model_path))
    T = discover(data_root, out_dir)
    todo = [r for r in T.itertuples() if not Path(r.mask_path).exists()][shard::n_shards]
    print(f"{len(T)} images, {len(todo)} to segment")
    for i, r in enumerate(todo):
        img = tifffile.imread(r.image_path)          # raw values, as used to train the model
        img = img[:, :, C.DAPI_CHANNEL] if img.ndim == 3 else img
        masks = model.eval(img, channels=[0, 0], diameter=C.CELLPOSE_DIAMETER)[0]
        mp = Path(r.mask_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        np.save(mp, masks.astype(np.uint16))
        if i % 50 == 0:
            print(i, len(todo), r.image_path, int(masks.max()), flush=True)
