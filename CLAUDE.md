# Notes for Claude

This repository measures chromatin texture, contrast and bright foci in DAPI images of nuclei on
flat substrates and microgrooves (static or under flow). Read README.md first.

## Running it on new data

1. Check the folder layout against README.md ("Data layout").
   `python -c "from chromatin_pipeline.io import discover; print(discover('DATA').groupby(['experiment_id','flow_condition','height','groove_orientation']).size())"`
   shows what was recognized; images whose condition cannot be read are skipped silently, so check
   the counts with the user before running anything long.
2. Check pixel size and bit depth. Parameters are in `chromatin_pipeline/config.py` and assume
   0.333 µm/px, 8-bit. If the data differ, tell the user before changing them: thresholds such as
   QC_MIN_MEDIAN (grey levels) and SAT_VALUE depend on bit depth.
3. Segmentation uses `models/CP_dapinuclei`. Before the full run, segment a few images and show the
   user overlays to confirm the masks.
4. Run the steps one at a time (`nuclei`, `grooves`, `readouts`, `stats`) and report the outputs of
   each: number of nuclei, groove map coverage, per-date foci cutoffs.
5. Report the median `qc_median_int` per date. Dates where most nuclei fall below QC_MIN_MEDIAN
   should be discussed with the user (they can be left out with `--exclude-dates`).

## Rules that matter for the results

- The unit of replication is the sample (date x condition x groove depth), not the nucleus. Do not
  run tests over nuclei.
- Foci cutoffs are set per date from that date's static flat nuclei; a date without static flat
  images gets no foci.
- On grooves, out-of-focus parts can change foci size; be careful with foci size on grooves vs flat.
- For data from a different microscope, recompute config.LINE_THRESHOLD with
  `grooves.calibrate_line_threshold` on flat nuclei.
- Never commit image data or results to the repository.
