"""
Step 5: sample-level comparisons.

Unit of replication: the sample = one date x condition (static / flow) x groove-depth folder.
Nuclei of a sample are not independent, so each sample contributes one value: the median over its
nuclei. Tests are paired t-tests on log values over samples (% change = exp(mean log ratio) - 1).

  flow vs static   per substrate (flat, para, ortho), static and flow nuclei of the same date and
                   depth matched on edge sharpness (same number per quintile bin), because flow
                   nuclei are sharper; on grooves only nuclei with cut groove edges
  grooves vs flat  per condition, grooved nuclei with cut groove edges vs flat nuclei of the same
                   sample cut by random bands (columns *_band)

Optional groups: a CSV with columns experiment_id,group (e.g. two cell batches or treatments); each
comparison is then run per group.

Outputs: <out>/stats/*.csv and <out>/stats/*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

MEASURES = {"texture": "texture (a.u.)", "contrast": "contrast (ratio)", "area": "foci area (% of nucleus)",
            "n": "foci per 100 µm²", "size": "mean foci size (µm²)"}
FOCI = {"area": "area_pct", "n": "n_per100", "size": "size_um2"}   # column stems in readouts.parquet


def col(m, k, texture_dir="along", band=False):
    """Column of measure m. Texture: 'iso' (all directions, flat) or 'along' (along the grooves; along
    the flow on flat). Foci: cutoff K, and the band-cut version for flat nuclei vs grooves."""
    if m == "texture":
        return f"texture_{texture_dir}"
    if m == "contrast":
        return "contrast"
    return f"{FOCI[m]}_k{k}" + ("_band" if band else "")


def paired_test(a, b):
    """a, b aligned Series of positive values; paired t-test on log; % change of b vs a."""
    ok = a.notna() & b.notna() & (a > 0) & (b > 0)
    r = np.log(b[ok] / a[ok])
    p = stats.ttest_1samp(r, 0).pvalue if len(r) >= 3 else np.nan
    return 100 * (np.exp(r.mean()) - 1), p, int(ok.sum())


def stars(p):
    return "ns" if not np.isfinite(p) or p >= 0.05 else "***" if p < 0.001 else "**" if p < 0.01 else "*"


def matched(groups, rng, col="qc_edge_sharpness", nbins=5):
    """groups: dict name -> DataFrame of one sample. Same number of nuclei per sharpness bin from each."""
    allv = pd.concat([g[col] for g in groups.values()]).dropna()
    if len(allv) < 20:
        return {k: g.iloc[0:0] for k, g in groups.items()}
    edges = np.unique(np.quantile(allv, np.linspace(0, 1, nbins + 1)))
    out = {k: [] for k in groups}
    for lo, hi in zip(edges[:-1], edges[1:]):
        parts = {k: g[(g[col] >= lo) & (g[col] <= hi)] for k, g in groups.items()}
        nmin = min(len(p) for p in parts.values())
        if nmin == 0:
            continue
        for k, p in parts.items():
            out[k].append(p.sample(nmin, random_state=int(rng.integers(1e9))))
    return {k: (pd.concat(v) if v else groups[k].iloc[0:0]) for k, v in out.items()}


def flow_vs_static(D, substrate, k="1.0", min_n=10, seed=1):
    s = D[D.groove_orientation == substrate]
    if substrate != "flat":
        s = s[s.lines_cut]   # grooved images: nuclei with cut groove edges (same optics on both sides)
    rng = np.random.default_rng(seed)
    rows = []
    for (e, h), g in s.groupby(["experiment_id", "height"]):
        grp = {c: g[g.flow_condition == c] for c in ("static", "flow")}
        if min(len(x) for x in grp.values()) < min_n:
            continue
        mt = matched(grp, rng)
        for c, v in mt.items():
            tdir = "iso" if substrate == "flat" else "along"
            rows.append(dict(experiment_id=e, height=h, condition=c, n_nuclei=len(v),
                             **{f: v[col(f, k, tdir)].median() for f in MEASURES}))
    return pd.DataFrame(rows)


def grooves_vs_flat(D, condition, orient=None, k="1.0"):
    """Texture and contrast: all grooved nuclei vs flat nuclei. Foci: grooved nuclei with cut groove
    edges vs flat nuclei cut by random bands of the same geometry."""
    s = D[D.flow_condition == condition]
    flat = s[s.groove_orientation == "flat"]
    ga = s[s.groove_orientation != "flat"]
    if orient is not None:
        ga = ga[ga.groove_orientation == orient]
    rows = []
    for (e, h), f in flat.groupby(["experiment_id", "height"]):
        g_all = ga[(ga.experiment_id == e) & (ga.height == h)]
        g_cut = g_all[g_all.lines_cut]
        if len(f) == 0 or len(g_all) == 0:
            continue
        rows.append(dict(experiment_id=e, height=h, condition="flat", n_nuclei=len(f),
                         **{m: f[col(m, k, "along", band=m in FOCI)].median() for m in MEASURES}))
        rows.append(dict(experiment_id=e, height=h, condition="grooves", n_nuclei=len(g_all),
                         **{m: (g_cut if m in FOCI else g_all)[col(m, k, "along")].median() for m in MEASURES}))
    return pd.DataFrame(rows)


def test(T, a, b):
    out = []
    for m in MEASURES:
        P = T.pivot_table(index=["experiment_id", "height"], columns="condition", values=m)
        if a not in P or b not in P:
            continue
        pc, p, n = paired_test(P[a], P[b])
        out.append(dict(measure=m, comparison=f"{b} vs {a}", pct_change=pc, p=p, n_samples=n))
    return pd.DataFrame(out)


def plot(T, a, b, title, path):
    fig, axs = plt.subplots(1, len(MEASURES), figsize=(4.0 * len(MEASURES), 4.5))
    for ax, m in zip(axs, MEASURES):
        P = T.pivot_table(index=["experiment_id", "height"], columns="condition", values=m).dropna()
        if a not in P or b not in P:
            ax.axis("off")
            continue
        for _, r in P.iterrows():
            ax.plot([0, 1], [r[a], r[b]], color="0.75", lw=1)
        for x, c in ((0, a), (1, b)):
            ax.scatter(np.full(len(P), x), P[c], s=40, zorder=3)
            ax.errorbar(x + 0.15, P[c].mean(), yerr=P[c].std(ddof=1), fmt="_", color="k", capsize=5)
        pc, p, n = paired_test(P[a], P[b])
        ax.set_title(f"{stars(p)}  ({pc:+.1f}%, n = {n})", fontsize=11)
        ax.set_xticks([0, 1], [a, b])
        ax.set_xlim(-0.4, 1.5)
        ax.set_ylabel(MEASURES[m])
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()


def run(foci, out_dir, groups_csv=None, k="1.0"):
    out = Path(out_dir) / "stats"
    out.mkdir(parents=True, exist_ok=True)
    D = foci.copy()
    D["experiment_id"] = D.experiment_id.astype(str)
    if groups_csv:
        G = pd.read_csv(groups_csv, dtype={"experiment_id": str})
        D = D.merge(G, on="experiment_id", how="inner")
    else:
        D["group"] = "all"
    results = []
    for grp, Dg in D.groupby("group"):
        jobs = [(f"flow_vs_static_{sub}", flow_vs_static(Dg, sub, k), "static", "flow") for sub in ("flat", "para", "ortho")]
        jobs.append(("grooves_vs_flat_static", grooves_vs_flat(Dg, "static", None, k), "flat", "grooves"))
        for o in ("para", "ortho"):
            jobs.append((f"grooves_vs_flat_flow_{o}", grooves_vs_flat(Dg, "flow", o, k), "flat", "grooves"))
        for name, T, a, b in jobs:
            if T.empty:
                continue
            T.to_csv(out / f"{name}_{grp}_samples.csv", index=False)
            R = test(T, a, b).assign(analysis=name, group=grp, k=k)
            results.append(R)
            plot(T, a, b, f"{name.replace('_', ' ')}, {grp}", out / f"{name}_{grp}.png")
    R = pd.concat(results, ignore_index=True)
    R.to_csv(out / f"summary_k{k}.csv", index=False)
    pd.set_option("display.width", 200)
    print(R.round({"pct_change": 1, "p": 4}).to_string(index=False))
    return R
