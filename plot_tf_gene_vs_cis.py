#!/usr/bin/env python3
"""
Figures from the 'tables' folder of regulon_gwas.py:

  1. cis_loss_vs_tf_gene_p.png
     Cis loss of each regulon (x) against the SNP-count-corrected lowest p in the
     TF's own gene (y). Tested TFs are dots (orange = FDR < 5%); TFs whose gene
     could not be tested (masked / no SNPs / not annotated) are shown in a strip
     below, at their cis loss, so you can see whether untestable TFs are the ones
     with heavy masking.

  2. tf_gene_p_vs_n_snps.png
     Number of tested SNPs in the TF gene (x) against the lowest p, raw (orange)
     and corrected for the SNP count (blue), one pair per TF joined by a line.
     Dashed lines are the expected medians with no effect: the raw lowest p falls
     as SNPs are added; the corrected p should not depend on the SNP count.

  Also writes tf_gene_vs_cis.csv: the merged per-TF table behind both figures.

Needs tf_gene_test.csv and cis_loss_per_regulon.csv (written by the version of
regulon_gwas.py that has the TF-gene test).

Usage
-----
    python plot_tf_gene_vs_cis.py results/tables
    python plot_tf_gene_vs_cis.py results/tables --out my_figures --cis-measure bp
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# same palette as regulon_gwas.py (validated default slots 1-2, light surface)
BLUE, ORANGE = "#257de0", "#f47230"
GREY, INK, INK2, GRID = "#b8b8b8", "#191919", "#666666", "#e6e6e6"
UNTESTED = {  # status -> (marker, label)
    "masked": ("X", "TF gene cis-masked"),
    "no_snps": ("s", "no SNP in TF gene"),
    "no_tf_gene": ("^", "TF gene not annotated"),
}
CIS = {
    "snps": ("pct_snps_cis_masked", "% of QC-passing SNPs ignored as cis for the regulon"),
    "bp": ("pct_genome_bp_cis_masked", "% of the genome (bp) ignored as cis for the regulon"),
}
DOT = dict(s=64, lw=1.5, edgecolor="white", zorder=3)   # >= 8 px markers with a surface ring


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": "#c8c8c8", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False,
    })


def nlog10(p):
    return -np.log10(np.clip(pd.to_numeric(p, errors="coerce").astype(float), 1e-300, 1))


def load(tables):
    need = {"tf_gene_test.csv": tables / "tf_gene_test.csv",
            "cis_loss_per_regulon.csv": tables / "cis_loss_per_regulon.csv"}
    missing = [k for k, v in need.items() if not v.exists()]
    if missing:
        sys.exit(f"missing in {tables}: {', '.join(missing)} "
                 "(run the version of regulon_gwas.py with the TF-gene test)")
    t = pd.read_csv(need["tf_gene_test.csv"])
    c = pd.read_csv(need["cis_loss_per_regulon.csv"])
    keep = [k for k in ["tf", "n_genes_used", "pct_snps_cis_masked", "pct_genome_bp_cis_masked"] if k in c]
    d = t.merge(c[keep], on="tf", how="left")
    d["neglog10_tf_gene_p"] = nlog10(d["tf_gene_p"])
    d["neglog10_tf_gene_min_p"] = nlog10(d["tf_gene_min_p"])
    d["sig_fdr5"] = d["tf_gene_q"] < 0.05
    return d


def spearman_text(x, y, label):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.unique(x[ok]).size < 2 or np.unique(y[ok]).size < 2:
        return f"{label}: too few TFs for a correlation"
    rho, p = stats.spearmanr(x[ok], y[ok])
    return f"{label}: Spearman rho = {rho:.2f} (p = {p:.2g}, n = {int(ok.sum())})"


def label_points(ax, d, xcol, ycol, n_top=5, n_right=2):
    """Name only a few TFs: the strongest few and the most-masked few."""
    pick = pd.concat([d.nlargest(n_top, ycol), d.nlargest(n_right, xcol)]).drop_duplicates("tf")
    for r in pick.itertuples():
        ax.annotate(r.tf, (getattr(r, xcol), getattr(r, ycol)), xytext=(5, 4), textcoords="offset points",
                    fontsize=7, color=INK2)


# --------------------------------------------------------------------------- #
def fig_cis_vs_p(d, cis_measure, path):
    xcol, xlab = CIS[cis_measure]
    if xcol not in d:
        sys.exit(f"column {xcol} not in cis_loss_per_regulon.csv")
    tested = d[d["tf_gene_status"] == "tested"].dropna(subset=[xcol, "neglog10_tf_gene_p"])
    untested = d[d["tf_gene_status"] != "tested"].dropna(subset=[xcol])
    statuses = [s for s in UNTESTED if (untested["tf_gene_status"] == s).any()]

    if statuses:
        fig, (ax, au) = plt.subplots(2, 1, figsize=(7.6, 5.6), sharex=True,
                                     gridspec_kw=dict(height_ratios=[4, 0.45 + 0.35 * len(statuses)]))
    else:
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        au = None

    ns, sg = tested[~tested["sig_fdr5"]], tested[tested["sig_fdr5"]]
    ax.scatter(ns[xcol], ns["neglog10_tf_gene_p"], color=BLUE, label="tested", **DOT)
    if len(sg):
        ax.scatter(sg[xcol], sg["neglog10_tf_gene_p"], color=ORANGE, label="tested, FDR < 5%", **DOT)
    ax.axhline(-np.log10(0.05), color=INK2, ls="--", lw=0.8)
    ax.text(1.0, -np.log10(0.05), "p = 0.05", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=7, color=INK2)
    label_points(ax, tested, xcol, "neglog10_tf_gene_p")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("-log10 lowest p in TF gene\n(corrected for SNP count)")
    ax.set_title("Cis loss of the regulon vs association in the TF's own gene", pad=30)

    med_t = tested[xcol].median() if len(tested) else np.nan
    sub = spearman_text(tested[xcol].values, tested["neglog10_tf_gene_p"].values, "tested TFs")
    sub += f"\nmedian cis loss: tested {med_t:.1f}%"
    for s in statuses:
        sub += f", {UNTESTED[s][1].replace('TF gene ', '')} {untested.loc[untested['tf_gene_status'] == s, xcol].median():.1f}%"
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
    if len(sg):
        ax.legend(loc="upper right", fontsize=8)

    if au is not None:
        rng = np.random.default_rng(0)
        for i, s in enumerate(statuses):
            u = untested[untested["tf_gene_status"] == s]
            au.scatter(u[xcol], i + rng.uniform(-0.15, 0.15, len(u)), marker=UNTESTED[s][0], s=52, color=GREY,
                       lw=1.2, edgecolor="white", zorder=3)
        au.set_yticks(range(len(statuses)))
        au.set_yticklabels([UNTESTED[s][1] for s in statuses], fontsize=7)
        au.set_ylim(len(statuses) - 0.5, -0.5)
        au.grid(axis="y", visible=False)
        au.set_xlabel(xlab)
        au.text(0, 1.04, "not tested (no p-value)", transform=au.transAxes, fontsize=7, color=INK2, va="bottom")
    else:
        ax.set_xlabel(xlab)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_p_vs_nsnps(d, path):
    t = d[d["tf_gene_status"] == "tested"].dropna(subset=["tf_gene_n_snps", "neglog10_tf_gene_p"]).copy()
    if t.empty:
        print("no tested TFs - skipping", path.name)
        return
    rng = np.random.default_rng(1)
    k = t["tf_gene_n_snps"].astype(float).values
    logx = k.max() > 60
    jit = rng.uniform(-0.18, 0.18, len(t)) * (k * 0.08 if logx else 1)   # separate TFs with the same count
    x = k + jit

    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    for xi, a, b in zip(x, t["neglog10_tf_gene_min_p"], t["neglog10_tf_gene_p"]):
        ax.plot([xi, xi], [a, b], color=GRID, lw=1.2, zorder=1)
    ax.scatter(x, t["neglog10_tf_gene_min_p"], color=ORANGE, label="raw lowest p", **DOT)
    ax.scatter(x, t["neglog10_tf_gene_p"], color=BLUE, label="corrected for SNP count", **DOT)

    kk = np.geomspace(1, max(2, k.max()), 200) if logx else np.linspace(1, max(2, k.max()), 200)
    ax.plot(kk, -np.log10(1 - 0.5 ** (1 / kk)), color=ORANGE, ls="--", lw=1, zorder=2,
            label="expected median, raw (no effect, unlinked SNPs)")
    ax.axhline(-np.log10(0.5), color=BLUE, ls="--", lw=1, zorder=2, label="expected median, corrected (no effect)")
    ax.axhline(-np.log10(0.05), color=INK2, ls=":", lw=0.8)
    ax.text(0.005, -np.log10(0.05), "p = 0.05", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=7, color=INK2)

    for r in t.assign(xj=x).nlargest(5, "neglog10_tf_gene_p").itertuples():
        ax.annotate(r.tf, (r.xj, r.neglog10_tf_gene_p), xytext=(6, -3), textcoords="offset points",
                    fontsize=7, color=INK2)
    if logx:
        ax.set_xscale("log")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("tested SNPs in the TF gene")
    ax.set_ylabel("-log10 p")
    ax.set_title("Lowest p in the TF gene vs number of SNPs tested", pad=30)
    sub = (spearman_text(k, t["neglog10_tf_gene_min_p"].values, "raw") + "\n"
           + spearman_text(k, t["neglog10_tf_gene_p"].values, "corrected")
           + "  (should be near 0 if the correction works)")
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tables", help="the 'tables' folder of a regulon_gwas.py run")
    ap.add_argument("--out", help="output folder (default: <run>/figures/tf_gene)")
    ap.add_argument("--cis-measure", choices=list(CIS), default="snps",
                    help="cis loss as %% of SNPs (default) or %% of genome bp")
    a = ap.parse_args()

    tables = Path(a.tables)
    out = Path(a.out) if a.out else tables.parent / "figures" / "tf_gene"
    out.mkdir(parents=True, exist_ok=True)
    style()
    d = load(tables)
    d.to_csv(out / "tf_gene_vs_cis.csv", index=False)
    fig_cis_vs_p(d, a.cis_measure, out / "cis_loss_vs_tf_gene_p.png")
    fig_p_vs_nsnps(d, out / "tf_gene_p_vs_n_snps.png")
    print(f"{len(d)} TFs ({int((d['tf_gene_status'] == 'tested').sum())} tested) -> {out}/")


if __name__ == "__main__":
    main()