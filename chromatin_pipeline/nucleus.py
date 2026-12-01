"""
Image-processing helpers for one nucleus: background, focus measure, intensity normalization and
analysis regions. Used by the nucleus table, the groove map and the foci.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage import filters

from . import config as C


def local_background(image, mask, pixel_um=C.PIXEL_UM, inner_um=1.0, outer_um=4.0, all_nuclei=None):
    """Median intensity in an annulus 1-4 um around the nucleus, excluding other nuclei."""
    inner = ndi.binary_dilation(mask, iterations=max(1, int(round(inner_um / pixel_um))))
    outer = ndi.binary_dilation(mask, iterations=max(2, int(round(outer_um / pixel_um))))
    ring = outer & ~inner
    if all_nuclei is not None:
        ring &= ~all_nuclei
    if ring.sum() < 20:
        return float(np.percentile(image[~mask], 5)) if (~mask).any() else 0.0
    return float(np.median(image[ring]))


def edge_sharpness(image, mask, pixel_um=C.PIXEL_UM):
    """Mean gradient magnitude on the nuclear rim divided by the nucleus median (per um).
    Depends on focus but only weakly on chromatin texture inside the nucleus."""
    g = filters.sobel(image.astype(float))
    rim = mask & ~ndi.binary_erosion(mask, iterations=max(1, int(round(0.33 / pixel_um))))
    rim |= ndi.binary_dilation(mask, iterations=max(1, int(round(0.33 / pixel_um)))) & ~mask
    med = np.median(image[mask])
    return float(g[rim].mean() / (med + 1e-9) * pixel_um)


def masked_lowpass(R, m, sigma_px):
    num = ndi.gaussian_filter(np.where(m, R, 0.0), sigma_px)
    den = ndi.gaussian_filter(m.astype(float), sigma_px)
    return num / np.maximum(den, 1e-6)


def poly_detrend(R, m, deg=C.POLY_DEG):
    """Divide by a polynomial surface fitted inside the nucleus (removes the bright-center "dome"
    that comes from nuclear thickness)."""
    ys, xs = np.where(m)
    yc, xc = ys.mean(), xs.mean()
    s = max(np.ptp(ys), np.ptp(xs)) / 2 + 1e-6
    Y, X = np.mgrid[0:R.shape[0], 0:R.shape[1]]
    Yn, Xn = (Y - yc) / s, (X - xc) / s
    terms = [Xn ** i * Yn ** j for i in range(deg + 1) for j in range(deg + 1 - i)]
    A = np.stack([t[m] for t in terms], 1)
    c, *_ = np.linalg.lstsq(A, R[m], rcond=None)
    fit = sum(ci * t for ci, t in zip(c, terms))
    # floor the fit and clip the ratio, so that edge pixels where the fit approaches zero do not explode
    fit = np.maximum(fit, 0.3 * np.median(R[m]))
    return np.where(m, np.clip(R / fit, 0.0, 4.0), 1.0)


def local_normalize(R, m, pixel_um=C.PIXEL_UM, sigma_um=C.NORM_SIGMA_UM):
    """Divide by the local mean (Gaussian, sigma 1.5 um) inside the nucleus."""
    low = masked_lowpass(R, m, sigma_um / pixel_um)
    floor = 0.1 * max(np.median(R[m]), 1e-6)
    return np.where(m, np.clip(R / np.maximum(low, floor), 0.0, 4.0), 1.0)


def smooth_in_mask(n, m, sigma_px):
    """Gaussian smoothing restricted to the nucleus (normalized convolution)."""
    w = ndi.gaussian_filter(m.astype(float), sigma_px)
    return ndi.gaussian_filter(np.where(m, n, 0.0), sigma_px) / np.maximum(w, 1e-6)


def interior(m):
    """Nucleus minus a 2-pixel rim."""
    return ndi.binary_erosion(m, iterations=C.INTERIOR_RIM_PX)


def orientation_to_axis_deg(orientation_rad):
    """skimage regionprops orientation (radians) -> long-axis angle from image x (deg, 0-180)."""
    return (90.0 + np.degrees(orientation_rad)) % 180.0
