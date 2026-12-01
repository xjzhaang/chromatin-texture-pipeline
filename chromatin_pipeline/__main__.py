"""
Command line:

  python -m chromatin_pipeline segment  --data DATA --out OUT [--model other_model]
  python -m chromatin_pipeline nuclei   --data DATA --out OUT
  python -m chromatin_pipeline grooves  --out OUT
  python -m chromatin_pipeline readouts --out OUT [--exclude-dates YYMMDD ...]   (texture, contrast, foci)
  python -m chromatin_pipeline stats    --out OUT [--groups groups.csv] [--k 1.0]
  python -m chromatin_pipeline all      --data DATA --out OUT (runs every step)

Steps read and write files in OUT, so each step can be rerun on its own.
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(prog="chromatin_pipeline")
    ap.add_argument("step", choices=["segment", "nuclei", "grooves", "readouts", "stats", "all"])
    ap.add_argument("--data", help="root folder of the images")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--model", help="Cellpose model file (segment step; default models/CP_dapinuclei)")
    ap.add_argument("--exclude-dates", nargs="*", default=[], help="dates (experiment ids) left out of readouts and stats")
    ap.add_argument("--groups", help="CSV with columns experiment_id,group for the stats step")
    ap.add_argument("--k", default="1.0", help="foci cutoff K used by the stats step (1.0 or 1.5)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0, help="segment step: run shard i of n (parallel runs)")
    ap.add_argument("--n-shards", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    steps = ["segment", "nuclei", "grooves", "readouts", "stats"] if a.step == "all" else [a.step]

    if "segment" in steps:
        from . import segment
        segment.run(a.data, out, a.model, a.shard, a.n_shards)
    if "nuclei" in steps:
        from . import table
        table.run(a.data, out, a.workers)
    if "grooves" in steps:
        from . import grooves
        grooves.run(pd.read_parquet(out / "nuclei.parquet"), out, a.workers)
    if "readouts" in steps:
        from . import foci
        N = pd.read_parquet(out / "nuclei.parquet")
        foci.cutoffs(N, out, a.exclude_dates, a.workers)
        foci.run(N, out, a.exclude_dates, a.workers)
    if "stats" in steps:
        from . import stats
        F = pd.read_parquet(out / "readouts.parquet")
        if a.exclude_dates:
            F = F[~F.experiment_id.astype(str).isin(a.exclude_dates)]
        stats.run(F, out, a.groups, a.k)


if __name__ == "__main__":
    main()
