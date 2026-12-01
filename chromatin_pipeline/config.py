"""
All parameters of the pipeline in one place. Defaults are for widefield DAPI images, 8-bit,
0.333 um/px.
"""

# ---------------------------------------------------------------- images
PIXEL_UM = 0.333          # pixel size (um)
DAPI_CHANNEL = 2          # channel used when an image is RGB (blue = DAPI); 2D images are used as they are
SAT_VALUE = 255           # saturated pixel value (8-bit)
KNOWN_HEIGHTS = (0.5, 1.7, 3.5, 5.1)   # groove depths (um) recognized in folder names ("h1.7")

# ---------------------------------------------------------------- segmentation (Cellpose 2.2.3)
# Custom Cellpose model trained on DAPI nuclei, shipped in models/CP_dapinuclei (used unless --model
# gives another file). Default diameter (0 = the model's own), channels [0, 0].
from pathlib import Path as _P
CELLPOSE_MODEL = _P(__file__).resolve().parent.parent / "models" / "CP_dapinuclei"
CELLPOSE_DIAMETER = 0

# ---------------------------------------------------------------- nucleus selection (nucleus table)
MIN_NUCLEUS_AREA = 500    # px
BORDER_MARGIN = 50        # px: nuclei whose bounding box comes closer to the image border are dropped
SATURATION_THRESHOLD = 0.05   # drop nuclei with > 5% pixels >= 95% of the image maximum
BRIGHTNESS_PERCENTILE = 99    # drop nuclei whose mean is above this percentile of the image
MARGIN_PX = 15            # crop margin around each nucleus
# quality control applied to the analysis (not to the table)
QC_MIN_MEDIAN = 20        # background-subtracted median nuclear signal (grey levels)
QC_MAX_SAT_FRAC = 0.01    # fraction of saturated (== SAT_VALUE) pixels

# ---------------------------------------------------------------- image normalization
NORM_SIGMA_UM = 1.5       # local normalization scale (groove map and line detection only)
POLY_DEG = 4              # degree of the polynomial "dome" removed from each nucleus

# ---------------------------------------------------------------- groove map
# Grooves are 5 um wide with a 10 um period. Para grooves run along image x (the flow direction),
# ortho grooves along image y.
GROOVE_PERIOD_UM = {"ortho": 9.70, "para": 9.76}
GROOVE_TILT_RANGE_DEG = 2.5   # tilt searched within +-2.5 deg in 0.1 deg steps
GROOVE_CUTOFF_PERCENTILE = 99 # score cutoff = this percentile of the scores of flat images

# ---------------------------------------------------------------- groove-edge line mask
LINE_SEARCH_UM = 1.0      # lines searched within +-1 um of each mapped edge
LINE_FALLBACK_UM = 0.5    # if no line passes the threshold, the edge +-0.5 um is cut
LINE_SEGMENT_UM = 5.0     # lines are followed in 5 um pieces along the groove
# Threshold: 95th percentile, over flat nuclei, of the largest line response in a random window of
# the same size (so a window without a line passes about 5% of the time). Calibrated on 2,000 flat
# nuclei of widefield DAPI images (0.333 um/px); recompute it for other microscopes with
# grooves.calibrate_line_threshold.
LINE_THRESHOLD = 0.04692111751917989

# ---------------------------------------------------------------- foci
FOCI_SIGMA_UM = 0.333     # smoothing before the cutoff (about the widefield resolution)
FOCI_MIN_PX = 4           # smallest focus: 4 pixels = 0.44 um2 at 0.333 um/px
FOCI_KS = (1.0, 1.5)      # cutoff = mean + K x SD of the static flat nuclei of the same date
INTERIOR_RIM_PX = 2       # a 2-pixel rim is left out of the analyzed area
# random bands cut out of flat nuclei, with the geometry of the groove edges, so that flat and
# grooved nuclei are cut the same way (cutting splits foci)
BAND_PERIOD_UM = 9.7
BAND_EDGE_SEP_UM = 3.07
BAND_HALF_WIDTH_UM = 0.5
