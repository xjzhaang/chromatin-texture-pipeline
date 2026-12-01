"""
Texture and contrast of one nucleus.

Both use the normalized image n: relative intensity (background-subtracted / nucleus median),
dome removed (4th-order polynomial), local normalization (1.5 um). Groove-edge lines are cut out
where a groove map exists (the same line mask as the foci); nothing is cut on flat images or on
grooved images without a map.

Texture   n smoothed to 0.6 um; second derivative (Gaussian, sigma 1.33 um) in two directions:
          u along the grooves (along the flow, image x, on flat and para; image y on ortho) and v
          across them. Texture = root mean square of the second derivative over the nuclear core
          (pixels farther than 0.35 x the largest distance to the edge, on an outline smoothed by a
          1 um opening) outside the cut lines.
            texture_along  (u)  used on grooves: blind to the stripes the grooves imprint across
            texture_across (v)
            texture_iso    sqrt((u^2 + v^2) / 2), all directions, used on flat
          The second derivative responds to bright spots and dark gaps of about 1-3 um and ignores
          slow brightness gradients.
Contrast  pixels of n, smoothed 0.33 um inside the nucleus, above the nucleus's own mean + 1 SD
          (regions >= 4 pixels, 4-connected), over the interior (2-pixel rim removed) outside the
          cut lines and 1 pixel around them; contrast = mean relative intensity of these pixels /
          mean of the remaining pixels.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology

from . import config as C
from .nucleus import interior, masked_lowpass

PX = C.PIXEL_UM
CORE_FRAC = 0.35
TEXTURE_SMOOTH_UM = 0.6
TEXTURE_SCALE_UM = 1.33
CONTRAST_K = 1.0
CONTRAST_MIN_AREA_UM2 = 0.44


def core_mask(m, px=PX):
    """Inner part of the nucleus: distance to the edge > CORE_FRAC x the largest distance, computed on
    the outline smoothed by a 1 um opening (mask padded so the crop border is not taken as the edge)."""
    from skimage import morphology as morph
    r = max(1, int(round(1.0 / px)))
    mp = np.pad(m, r + 1)
    ms = morph.binary_opening(mp, morph.disk(r))
    if ms.sum() < 0.5 * mp.sum():
        ms = mp
    d = ndi.distance_transform_edt(ms)[r + 1:-(r + 1), r + 1:-(r + 1)]
    core = (d > CORE_FRAC * d.max()) & m
    lab = measure.label(core)
    if lab.max() > 1:
        core = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    return core


def texture(n, m, lines, along_axis):
    """along_axis: 1 if the grooves (or the flow) run along image x, 0 if along image y."""
    Rh = masked_lowpass(n, m, TEXTURE_SMOOTH_UM / PX)
    c = core_mask(m) & ~lines
    if c.sum() < 30:
        return {}
    sp = TEXTURE_SCALE_UM / PX
    o_al, o_ac = ((0, 2), (2, 0)) if along_axis == 1 else ((2, 0), (0, 2))
    duu = ndi.gaussian_filter(Rh, sp, order=o_al) * sp ** 2
    dvv = ndi.gaussian_filter(Rh, sp, order=o_ac) * sp ** 2
    eu, ev = np.sqrt(np.mean(duu[c] ** 2)), np.sqrt(np.mean(dvv[c] ** 2))
    return dict(texture_along=eu, texture_across=ev, texture_iso=np.sqrt((eu ** 2 + ev ** 2) / 2))


def contrast(R, n, m, lines, s):
    """R: relative intensity; n: normalized image; s: n smoothed 0.33 um inside the nucleus."""
    valid = interior(m) & ~lines
    if valid.sum() < 30:
        return {}
    near = ndi.binary_dilation(lines, iterations=1) & m if lines.any() else np.zeros_like(m)
    ana = valid & ~near
    if ana.sum() < 30:
        return {}
    v = s[valid]
    above = ana & (s > v.mean() + CONTRAST_K * v.std())
    min_px = max(int(round(CONTRAST_MIN_AREA_UM2 / (PX * PX))), 1)
    hc = morphology.remove_small_objects(above, min_px, connectivity=1)
    ec = ana & ~above
    return dict(contrast=float(R[hc].mean() / R[ec].mean()) if hc.any() and ec.any() else np.nan)
