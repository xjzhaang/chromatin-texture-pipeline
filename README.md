# chromatin-texture-pipeline

Chromatin organization from DAPI images of cell nuclei on flat substrates and microgrooves, static or
under shear flow. Developed at LadHyX (Ecole Polytechnique) for widefield DAPI images, 8-bit,
0.333 µm/px.

For each nucleus the pipeline gives:

| Readout | Meaning |
|---|---|
| texture | how strongly the DNA signal alternates between bright and dim patches 1–3 µm across (higher = more clumped chromatin) |
| contrast | mean brightness of the brightest patches of the nucleus divided by the rest |
| foci area | % of the analyzed nucleus covered by bright foci (heterochromatin-like spots) |
| number of foci | foci per 100 µm² |
| foci size | mean size of a focus (µm²) |

All readouts use brightness relative to each nucleus (its own median, with the thickness gradient
removed), so bright and dim nuclei can be compared. Samples are then compared (static vs flow, flat
vs grooves) with one value per sample.

## Steps

| Step | Command | Output (in `--out`) |
|---|---|---|
| 1. Segmentation (Cellpose) | `segment` | `masks/…/<image>_seg.npy` |
| 2. Nucleus table and quality control | `nuclei` | `nuclei.parquet` |
| 3. Groove map per image | `grooves` | `groove_map.csv` |
| 4. Texture, contrast and foci per nucleus | `readouts` | `foci_cutoffs.csv`, `readouts.parquet` |
| 5. Sample-level statistics | `stats` | `stats/*.csv`, `stats/*.png` |

```bash
conda env create -f environment.yml
conda activate chromatin-pipeline

python -m chromatin_pipeline segment  --data /path/to/images --out results
python -m chromatin_pipeline nuclei   --data /path/to/images --out results
python -m chromatin_pipeline grooves  --out results
python -m chromatin_pipeline readouts --out results
python -m chromatin_pipeline stats    --out results [--groups groups.csv]
```

`all` runs the five steps in order. Segmentation runs on the GPU if one is available; for large
datasets run several shards in parallel (`--shard 0 --n-shards 3`, `--shard 1 --n-shards 3`, …).
`--exclude-dates` leaves dates out of steps 4 and 5 (for example a date whose nuclei mostly fail
quality control). `--groups` takes a CSV with columns `experiment_id,group` to run the statistics
per group of dates (see `groups_example.csv`).

## Data layout

```
<data root>/<date …>/…/<condition folder>/<groove folder>/<image>.tif
```

- **date**: the first 6-digit number in the path (e.g. `YYMMDD`), used as the experiment id
- **condition folder**: contains `flow` (static then flow) or only `static`, and the groove depth as
  `h<depth>` (0.5, 1.7, 3.5 or 5.1 by default, see `KNOWN_HEIGHTS` in `config.py`),
  e.g. `YYMMDD static24h flow48h h1.7` or `YYMMDD static72h h1.7`
- **groove folder or file name**: `flat`, `para` (grooves along the flow = image x) or `ortho`
  (grooves across the flow = image y)

RGB images are read on channel 2 (blue, DAPI); single-channel images as they are. Existing masks
`<image stem>_seg.npy` next to the images are used if present.

Segmentation uses the custom Cellpose model `models/CP_dapinuclei` (Cellpose 2.2.3, trained on
widefield DAPI images of endothelial cell monolayers); another model can be given with `--model`.

## Method

**Nucleus selection.** Cellpose masks; nuclei < 500 px, within 50 px of the image border, touching
another nucleus, saturated (> 5% of pixels near the image maximum) or over-bright (mean above the
99th percentile of the image) are left out. Analysis keeps nuclei with a background-subtracted
median signal ≥ 20 grey levels and < 1% saturated pixels.

**Normalization.** Local background (annulus 1–4 µm around the nucleus, other nuclei excluded)
subtracted, divided by the nucleus median, divided by a 4th-order polynomial surface fitted inside
the nucleus (removes the bright-center "dome" from nuclear thickness). For texture and contrast,
also divided by the local mean (Gaussian, 1.5 µm).

**Groove edges.** Where a nucleus bends over a groove edge, the image shows a thin bright line that
is not chromatin. For each grooved image a groove map (period, tilt, edge positions) is fitted from
the line response of all its nuclei; the map is kept if its score exceeds the 99th percentile of the
scores of flat images. In each nucleus, the strongest line within ±1 µm of each mapped edge is cut
out (±1 pixel, followed in 5 µm pieces); if none passes the threshold, the edge ±0.5 µm is cut.
Images without a map, and flat images, are not cut.

**Texture.** Normalized image smoothed to 0.6 µm; root mean square of the second derivative
(Gaussian, σ = 1.33 µm) over the nuclear core (pixels farther than 0.35 × the largest distance to
the edge), outside the cut lines. `texture_along` is measured along the grooves (along the flow on
flat), which is blind to the brightness stripes that grooves imprint across the nucleus;
`texture_across` across them; `texture_iso` in all directions (used on flat). The second derivative
responds to bright spots and dark gaps of 1–3 µm and ignores slow brightness gradients.

**Contrast.** Normalized image smoothed 0.33 µm; pixels above the nucleus's own mean + 1 SD
(regions ≥ 4 pixels) vs the rest of the nucleus interior; ratio of their mean relative intensities.

**Foci.** Dome-corrected image (no local normalization) smoothed 0.33 µm. Cutoff per date = mean +
K·SD of the pixels of all static flat nuclei of that date (K = 1; K = 1.5 as a check); dates without
static flat images get no cutoff. Foci = 4-connected regions above the cutoff of at least 4 pixels
(0.44 µm² at 0.333 µm/px). A per-nucleus cutoff would always select ~16% of the pixels, so foci
could not become both larger and more numerous; the per-date cutoff lets area, number and size change.

**Statistics.** A sample is one date × condition × groove-depth folder; its value is the median
over its nuclei. Paired t-test on log values over samples; % change = exp(mean log ratio) − 1.
Static vs flow: nuclei matched on edge sharpness (a focus measure), texture in all directions on flat
and along the grooves on grooves, foci on grooved images only for nuclei with cut groove edges.
Flat vs grooves: texture along the grooves (along the flow on flat); foci of grooved nuclei with cut
edges vs flat nuclei cut by random bands of the same geometry (cutting splits foci).

## Caveats

- On grooves, the part of a nucleus inside a groove is out of focus. Blur and brightness steps can
  change foci size on their own, so foci size on grooves vs flat should be interpreted with care;
  comparisons on the same kind of grooves (static vs flow) are not affected.
- The number of foci depends on the cutoff (neighboring foci merge at the lower cutoff); check
  K = 1.5 (`--k 1.5`).
- Parameters (pixel size, bit depth, groove period, line threshold) are in
  `chromatin_pipeline/config.py`. For other microscopes, recompute the line threshold with
  `grooves.calibrate_line_threshold` on flat nuclei.

## Licence and citation

MIT licence (see `LICENSE`). If you use this pipeline, please cite it (see `CITATION.cff`).
