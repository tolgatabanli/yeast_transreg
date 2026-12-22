#!/usr/bin/env python3
"""
Global expression factor in the regulon scores: diagnosis, removal and its effect
on the regulon GWAS, the shared hotspots and the TF-gene test.

Works on the output folders of regulon_gwas.py (one or more runs) and imports the
pipeline's own functions (strain selection, expression z-scores, regulon scores,
genotype QC, mixed model, cis-masking, TF-gene test), so every number is computed
exactly as in regulon_gwas.py. Each run is re-analysed with the settings stored in
its run_config.json. This script must sit in the same folder as regulon_gwas.py.

What it does
------------
1. Diagnosis (first run only)
   * correlation between the scores of every pair of regulons, against the share
     of genes they have in common (Jaccard index)
   * PCA of the regulon scores (strains x regulons, each regulon standardised):
     variance explained per component and the loading of every regulon
   * which strain variables of isolates.parquet explain the factor (R2 of the
     group means, compared with label permutations)
   * whether the factor is specific to the regulons: correlation of the factor
     with every expressed gene, and with the ribosomal protein genes (RPL*/RPS*)
2. Removal (every run)
   * the first --n-factors principal components (of the regulon scores, or of all
     genes with --factor-source expression) are regressed out of every regulon
     score; the residuals are the corrected scores
3. GWAS on the corrected scores (every run)
   * same mixed model, kinship, covariates, cis-masking and TF-gene test as the
     run; hits, shared hits, calibration and the TF-gene test are compared with
     the original run
4. Hotspots (first run)
   * every SNP that hit >= --min-hotspot-regulons regulons in the original run:
     effect on each regulon before and after the correction, association of the
     SNP with the factor itself, LD between hotspot SNPs, allele frequency per
     clade and the genes around it
5. Focus TF (--tf, default yap7)
   * TF-gene test before and after the correction in every run
   * check that the lead SNPs are not associated with the factor (removing a
     factor that depended on the SNP could create false associations)
   * cis-eQTL test of the TF gene's own expression, mediation check (does the
     association survive regressing the TF gene's expression out of the score?)
     and correlation between TF expression and regulon score
   * regulons whose strongest corrected association lies near the TF gene

Single-SNP tests (factor ~ SNP, TF expression ~ SNP) use the genomic kinship
matrix (leave-one-chromosome-out unless the run used --no-loco) and the run's
covariates; a clade kernel, if the run used one, is not mixed in for these tests.

Usage
-----
    python global_factor.py --data /path/to/processed --runs results_baseline
    python global_factor.py --data proj --runs results_baseline results_all_uncorrected \\
        results_aneuploidy_corrected --out results_global_factor
    python global_factor.py --data proj --runs results_baseline --n-factors 3
    python global_factor.py --data proj --runs results_baseline --factor-source expression

The first run in --runs is the primary run (diagnosis, hotspots, locus figures).
The original GWAS results are read from <run>/regulons/<tf>/gwas.parquet; if a
regulon's file is missing, the original GWAS is recomputed for that run.

Output layout (--out)
---------------------
    README.md, run_config.json
    tables/                    diagnosis, comparison and focus-TF tables
    tables/<run>/              corrected scores, factor scores, corrected GWAS hits,
                               shared hits, per-regulon summary, TF-gene test
    figures/                   all figures
    gwas/<run>/<tf>.parquet    corrected per-regulon GWAS (only with --write-gwas)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import regulon_gwas as rg  # noqa: E402
except ImportError:
    sys.exit("global_factor.py must be in the same folder as regulon_gwas.py")

ROMAN, S288C_LEN = rg.ROMAN, rg.S288C_LEN
BLUE, ORANGE, GREEN = rg.BLUE, rg.ORANGE, rg.GREEN
BLUE_LIGHT, GREY, INK, INK2, GRID = rg.BLUE_LIGHT, rg.GREY, rg.INK, rg.INK2, rg.GRID
log, find = rg.log, rg.find

DEFAULT_DRIVERS = ["library", "run", "clade", "ecology", "domestication", "mating_type",
                   "ploidy", "heterozygous", "aneuploid", "reads"]


# --------------------------------------------------------------------------- #
# 1. loading a run with its own settings
# --------------------------------------------------------------------------- #
def load_run(data, run_dir):
    """Strains, z-scores, regulon scores, gene sets and QC'd genotypes for one run,
    recomputed with the run's settings (run_config.json) by the pipeline's functions."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "run_config.json").read_text())
    name = run_dir.name
    log(f"=== run {name} ===")
    strains, fam, iso, _ = rg.select_strains(data, keep_aneuploid=cfg.get("keep_aneuploid", False))
    used = [l.strip() for l in open(run_dir / "tables" / "strains_used.txt") if l.strip()]
    if set(used) != set(strains):
        log(f"  note: strains_used.txt differs from the current strain selection; using strains_used.txt")
    strains = used
    Z, _ = rg.load_zscores(data, strains, set(cfg["statuses"]), cfg["min_gene_coverage"], iso=iso,
                           correct_aneuploidy=cfg.get("correct_aneuploidy", False))
    Y, info, gene_sets = rg.regulon_scores(data, Z, set(cfg.get("tfs") or []), cfg["min_genes"],
                                           drop_tf_gene=cfg.get("keep_tf_locus", False))
    saved = pd.read_csv(run_dir / "tables" / "regulon_scores.csv", index_col=0).T
    common = [c for c in Y.columns if c in saved.columns]
    diff = float(np.nanmax(np.abs(Y[common].values - saved.loc[Y.index, common].values))) if common else np.nan
    log(f"  regulon scores recomputed; max difference to regulon_scores.csv = {diff:.2e}")
    Xc, snps, sd, gmean, _, _ = rg.load_genotypes(data, strains, fam, cfg["max_missing"], cfg["min_maf"])
    X0 = rg.build_covariates(iso, strains, cfg.get("covariates") or [])
    C = rg.build_clade_kernel(iso, strains) if cfg.get("clade_kernel") else None
    return dict(name=name, dir=run_dir, cfg=cfg, strains=strains, iso=iso, Z=Z, Y=Y, info=info,
                gene_sets=gene_sets, Xc=Xc, snps=snps, sd=sd, gmean=gmean, X0=X0, C=C)


def cis_masks(R, genes):
    """One boolean mask per regulon (SNPs inside or upstream of the regulon's genes), as in the pipeline."""
    cfg = R["cfg"]
    return {tf: rg.mask_from_intervals(R["snps"], rg.cis_intervals(genes, gl, cfg["cis_upstream"],
                                                                     cfg.get("cis_downstream", 0)))
            for tf, gl in R["gene_sets"].items()}


# --------------------------------------------------------------------------- #
# 2. the factor
# --------------------------------------------------------------------------- #
def pca(M):
    """PCA of a strains x variables matrix; every variable is standardised, NaN -> 0.
    Returns strain scores (strains x k), variance explained and loadings (variables x k)."""
    X = (M - M.mean()) / M.std(ddof=1)
    X = X.fillna(0.0)
    U, s, Vt = np.linalg.svd(X.values, full_matrices=False)
    k = min(10, len(s))
    cols = [f"PC{i + 1}" for i in range(k)]
    scores = pd.DataFrame(U[:, :k] * s[:k], index=M.index, columns=cols)
    loadings = pd.DataFrame(Vt[:k].T, index=M.columns, columns=cols)
    # sign convention: PC1 loads positively on the majority of variables
    for c in cols:
        if np.median(loadings[c]) < 0:
            scores[c] *= -1
            loadings[c] *= -1
    return scores, s ** 2 / np.sum(s ** 2), loadings


def regress_out(Y, F):
    """Residuals of every column of Y (strains x regulons) after an OLS fit on [1, F]."""
    A = np.column_stack([np.ones(len(F)), F.values])
    B, *_ = np.linalg.lstsq(A, Y.values, rcond=None)
    return pd.DataFrame(Y.values - A @ B, index=Y.index, columns=Y.columns)


def factors_for(R, n_factors, source):
    if source == "expression":
        sc, ve, _ = pca(R["Z"].T)                                   # strains x genes
    else:
        sc, ve, _ = pca(R["Y"])
    return sc.iloc[:, :n_factors], ve


def r2_groups(y, labels):
    lab = labels.astype(object).where(labels.notna(), "missing")
    m = y.groupby(lab).transform("mean")
    return float(1 - ((y - m) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def factor_drivers(f, iso, columns, n_perm, seed):
    """R2 of each strain variable for the factor: group means for text columns,
    linear fit for numeric ones; null = the same R2 after permuting the labels."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in columns:
        if c not in iso.columns:
            continue
        v = iso.loc[f.index, c]
        if v.nunique(dropna=False) < 2:
            continue
        # continuous columns (e.g. read depth) -> linear fit; IDs and small integer codes -> groups
        numeric = v.dtype.kind == "f" or (v.dtype.kind in "iu" and v.nunique() > 50)
        if numeric:
            ok = v.notna()
            obs = float(np.corrcoef(f[ok], v[ok].astype(float))[0, 1] ** 2)
            null = [float(np.corrcoef(f[ok], rng.permutation(v[ok].astype(float).values))[0, 1] ** 2)
                    for _ in range(n_perm)]
            ngr = "numeric"
        else:
            obs = r2_groups(f, v)
            null = [r2_groups(f, pd.Series(rng.permutation(v.values), index=v.index)) for _ in range(n_perm)]
            ngr = int(v.astype(object).where(v.notna(), "missing").nunique())
        null = np.array(null)
        rows.append(dict(variable=c, groups=ngr, r2=obs, r2_null_mean=null.mean(),
                         r2_null_95=np.quantile(null, 0.95), p_perm=(np.sum(null >= obs) + 1) / (n_perm + 1)))
    return pd.DataFrame(rows).sort_values("r2", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 3. GWAS helpers
# --------------------------------------------------------------------------- #
def scan(R, Y, masks):
    """Genome-wide GWAS of every column of Y with the run's model; cis SNPs set to NaN."""
    cfg = R["cfg"]
    res, fits = rg.run_gwas(R["Xc"], R["snps"], R["sd"], Y, R["X0"], loco=not cfg.get("no_loco", False),
                            C=R["C"], clade_grid=cfg.get("clade_grid", [0.0]), reml=cfg.get("reml", False))
    for tf, r in res.items():
        r["chrom"] = r["chrom"].astype(str)
        r["cis_masked"] = masks[tf]
        r.loc[r["cis_masked"], ["beta", "se", "p"]] = np.nan
    return res, fits


def original_results(R, masks):
    """Per-regulon GWAS of the run as written by regulon_gwas.py; recomputed if any file is missing."""
    files = {tf: R["dir"] / "regulons" / tf / "gwas.parquet" for tf in R["Y"].columns}
    if all(f.exists() for f in files.values()):
        log("  reading the original per-regulon GWAS results")
        out = {}
        for tf, f in files.items():
            g = pd.read_parquet(f, columns=["snp", "beta", "se", "p", "cis_masked"]).set_index("snp")
            g = g.reindex(R["snps"]["snp"].values)
            r = R["snps"][["snp", "chrom", "pos"]].reset_index(drop=True).copy()
            r["chrom"] = r["chrom"].astype(str)
            r["beta"], r["se"], r["p"] = g["beta"].values, g["se"].values, g["p"].values
            r["cis_masked"] = g["cis_masked"].fillna(False).astype(bool).values
            out[tf] = r
        return out
    log("  original per-regulon GWAS files not found: recomputing the original GWAS")
    res, _ = scan(R, R["Y"], masks)
    return res


def scan_summary(res, hit_p):
    """Hits, shared hits and calibration from a dict of per-regulon results."""
    parts, lam, rows = [], {}, []
    for tf, r in res.items():
        p = r["p"].values
        ok = np.isfinite(p)
        lam[tf] = float(np.median(stats.chi2.isf(np.clip(p[ok], 1e-300, 1), 1)) / 0.4549)
        bonf = 0.05 / max(ok.sum(), 1)
        rows.append(dict(tf=tf, lambda_gc=lam[tf], n_snps_tested=int(ok.sum()), bonferroni_p=bonf,
                         n_sig_bonferroni=int((p[ok] < bonf).sum()), n_hits=int((p[ok] < hit_p).sum()),
                         top_snp=r["snp"].iloc[int(np.nanargmin(np.where(ok, p, np.inf)))] if ok.any() else None,
                         top_p=float(np.nanmin(p)) if ok.any() else np.nan))
        h = r[r["p"] < hit_p][["snp", "chrom", "pos", "beta", "se", "p"]].copy()
        h.insert(0, "tf", tf)
        parts.append(h)
    hits = pd.concat(parts, ignore_index=True).sort_values("p")
    shared = pd.DataFrame(columns=["snp", "n_regulons", "regulons", "min_p", "chrom", "pos"])
    if len(hits):
        shared = (hits.groupby("snp").agg(n_regulons=("tf", "nunique"),
                                          regulons=("tf", lambda s: ",".join(sorted(set(s)))),
                                          min_p=("p", "min"), chrom=("chrom", "first"), pos=("pos", "first"))
                  .query("n_regulons > 1").sort_values(["n_regulons", "min_p"], ascending=[False, True])
                  .reset_index())
    return hits, shared, pd.DataFrame(rows)


def tf_gene_table(res, info, genes, Xc, upstream):
    """TF-gene test of every regulon (pipeline function) + BH q-values over the tested TFs."""
    rows = []
    for tf, r in res.items():
        tg = info.loc[info["tf"] == tf, "tf_gene_id"].iloc[0]
        gl = genes[genes["gene_id"] == tg]
        out = rg.tf_gene_test(r, gl.iloc[0] if len(gl) else None, Xc, upstream)
        out.pop("tf_gene_lead_idx", None)
        rows.append(dict(tf=tf, tf_gene_id=tg, **out))
    t = pd.DataFrame(rows)
    tested = t["tf_gene_status"] == "tested"
    t["tf_gene_q"] = rg.bh_qvalues(t["tf_gene_p"].where(tested))
    return t.sort_values(["tf_gene_p", "tf"], na_position="last").reset_index(drop=True)


class SingleSNP:
    """Mixed-model tests of a few SNPs for arbitrary phenotypes, with the run's genomic
    kinship (leave-one-chromosome-out unless --no-loco) and covariates. Same algebra
    as regulon_gwas.run_gwas; eigendecompositions are cached per chromosome."""

    def __init__(self, R):
        self.Xc, self.snps, self.X0 = R["Xc"], R["snps"], R["X0"]
        self.loco = not R["cfg"].get("no_loco", False)
        self.reml = R["cfg"].get("reml", False)
        self.chrom = self.snps["chrom"].astype(str).values
        self.row = pd.Series(np.arange(len(self.snps)), index=self.snps["snp"].values)
        self.m = self.Xc.shape[1]
        self.Kc = {}
        for c in [c for c in ROMAN if c in set(self.chrom)]:
            j = np.where(self.chrom == c)[0]
            Zs = self.Xc[:, j].astype(np.float64) / R["sd"][j][None, :]
            self.Kc[c] = Zs @ Zs.T
        self.Ktot = sum(self.Kc.values())
        self.eig = {}

    def _eig(self, c):
        if c not in self.eig:
            n = self.Xc.shape[0]
            K = (self.Ktot - self.Kc[c]) / (self.m - (self.chrom == c).sum()) if self.loco else self.Ktot / self.m
            K = K - K.mean(axis=0)[None, :] - K.mean(axis=1)[:, None] + K.mean()
            S, U = np.linalg.eigh(K - 1.0 / n)
            self.eig[c] = (np.clip(S, 0, None), U)
        return self.eig[c]

    def test(self, y, snp_ids):
        """y: values in strain order, no NaN. Returns DataFrame (snp, beta, se, p)."""
        y = np.asarray(y, dtype=float)
        snp_ids = [s for s in snp_ids if s in self.row.index]
        out = []
        for c in pd.unique(self.chrom[self.row[snp_ids].values]):
            sel = [s for s in snp_ids if self.chrom[self.row[s]] == c]
            S, U = self._eig(c)
            X0t, yt = U.T @ self.X0, U.T @ y
            d, _ = rg.fit_delta(yt, X0t, S, reml=self.reml)
            b, se, p = rg.test_snps(yt, X0t, S, U.T @ self.Xc[:, self.row[sel].values].astype(np.float64), d)
            out.append(pd.DataFrame(dict(snp=sel, beta=b, se=se, p=p)))
        if not out:
            return pd.DataFrame(columns=["snp", "beta", "se", "p"])
        return pd.concat(out, ignore_index=True)


def dosage(R, snp_id, imputed_as_nan=True):
    """Dosage of one QC-passing SNP in the analysed strains. Missing calls were mean-imputed
    by the pipeline; with imputed_as_nan they are returned as NaN (non-integer values)."""
    j = int(np.where(R["snps"]["snp"].values == snp_id)[0][0])
    d = R["Xc"][:, j].astype(float) + R["gmean"][j]
    if imputed_as_nan:
        d = np.where(np.isclose(d, np.round(d), atol=1e-4), np.round(d), np.nan)
    return d


# --------------------------------------------------------------------------- #
# 4. figures (English)
# --------------------------------------------------------------------------- #
def fig_correlation(C, J, path):
    plt = rg.setup_style()
    order = C.index
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    im = a1.imshow(C.loc[order, order].values, cmap="RdBu_r", vmin=-1, vmax=1)
    a1.set_xticks(range(len(order))); a1.set_xticklabels(order, rotation=90, fontsize=6)
    a1.set_yticks(range(len(order))); a1.set_yticklabels(order, fontsize=6)
    a1.grid(False)
    fig.colorbar(im, ax=a1, shrink=0.8, label="Pearson r between regulon scores")
    a1.set_title("Correlation between regulon scores")
    iu = np.triu_indices(len(C), k=1)
    a2.scatter(J.values[iu], C.values[iu], s=10, color=BLUE, alpha=0.5, lw=0)
    a2.set_xlabel("shared target genes (Jaccard index)")
    a2.set_ylabel("correlation of regulon scores")
    a2.set_title("Regulon scores correlate without sharing genes")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_variance(ve, loadings, path):
    plt = rg.setup_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw=dict(width_ratios=[1, 2.2]))
    k = min(10, len(ve))
    a1.bar(range(1, k + 1), ve[:k], color=BLUE)
    a1.set_xlabel("principal component"); a1.set_ylabel("share of variance")
    a1.set_title("Variance explained (regulon scores)")
    lo = loadings["PC1"].sort_values()
    a2.bar(range(len(lo)), lo.values, color=BLUE)
    a2.set_xticks(range(len(lo))); a2.set_xticklabels(lo.index, rotation=90, fontsize=6)
    a2.axhline(0, color=INK2, lw=0.6)
    a2.set_ylabel("loading on PC1"); a2.set_title("Every regulon loads on PC1 in the same direction")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_genes(gcorr, f, rp_mean, all_mean, path):
    plt = rg.setup_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.linspace(-1, 1, 61)
    a1.hist(gcorr.loc[~gcorr["ribosomal_protein"], "r"], bins=bins, color=BLUE, alpha=0.8,
            label="all other genes", density=True)
    a1.hist(gcorr.loc[gcorr["ribosomal_protein"], "r"], bins=bins, color=ORANGE, alpha=0.8,
            label="ribosomal protein genes", density=True)
    a1.axvline(0, color=INK2, lw=0.6)
    a1.set_xlabel("correlation of the gene's z-score with the factor"); a1.set_ylabel("density")
    a1.set_title("The factor moves most of the transcriptome"); a1.legend(fontsize=8)
    a2.scatter(f, all_mean, s=6, color=BLUE, alpha=0.5, lw=0, label="mean z of all genes")
    a2.scatter(f, rp_mean, s=6, color=ORANGE, alpha=0.5, lw=0, label="mean z of ribosomal protein genes")
    a2.set_xlabel("factor score (PC1)"); a2.set_ylabel("mean z-score per strain")
    a2.set_title("Ribosomal protein genes go the opposite way"); a2.legend(fontsize=8, markerscale=3)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_drivers(drv, path):
    plt = rg.setup_style()
    d = drv.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(d) + 1.2))
    y = np.arange(len(d))
    ax.barh(y, d["r2"], color=BLUE, height=0.6, label="observed")
    ax.scatter(d["r2_null_95"], y, marker="|", s=140, color=ORANGE, zorder=3,
               label="95th percentile with permuted labels")
    ax.set_yticks(y); ax.set_yticklabels(d["variable"])
    ax.set_xlabel("share of the factor's variance explained (R2)")
    ax.set_title("Which strain variables explain the factor?"); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_scan(snps, P_orig, P_corr, hot, offs, centers, bonf, path):
    plt = rg.setup_style()
    chrom = snps["chrom"].astype(str)
    keep = chrom.isin(offs).values
    x = snps["pos"].values[keep] + chrom[keep].map(offs).astype(float).values
    par = chrom[keep].map({c: i % 2 for i, c in enumerate(offs)}).values
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.4), sharex=True, sharey=True)
    for ax, (title, P) in zip(axes, [("Original regulon scores", P_orig), ("Corrected regulon scores", P_corr)]):
        best = -np.log10(np.clip(P.min(axis=1).values[keep], 1e-300, 1))
        for k, col in enumerate([BLUE, BLUE_LIGHT]):
            m = par == k
            ax.scatter(x[m], best[m], s=4, color=col, lw=0)
        hx = snps["snp"].values[keep]
        hm = np.isin(hx, list(hot))
        ax.scatter(x[hm], best[hm], s=22, color=ORANGE, lw=0, zorder=3, label="hotspot SNPs of the original run")
        ax.axhline(-np.log10(bonf), color=INK2, ls="--", lw=0.8)
        ax.set_ylabel("-log10 p (best regulon)"); ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[1].set_xticks([c[0] for c in centers]); axes[1].set_xticklabels([c[1] for c in centers], fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_hotspots(eff, path):
    plt = rg.setup_style()
    snps_ = list(dict.fromkeys(eff["snp"]))
    fig, axes = plt.subplots(1, len(snps_), figsize=(3.6 * len(snps_) + 0.6, 4.2), squeeze=False)
    for ax, s in zip(axes[0], snps_):
        e = eff[eff["snp"] == s].sort_values("p_original")
        y = np.arange(len(e))[::-1]
        a, b = -np.log10(e["p_original"]), -np.log10(e["p_corrected"])
        ax.hlines(y, b, a, color=GREY, lw=1.2)
        ax.scatter(a, y, color=BLUE, s=30, zorder=3, label="original")
        ax.scatter(b, y, color=ORANGE, s=30, zorder=3, label="corrected")
        ax.set_yticks(y); ax.set_yticklabels(e["tf"], fontsize=8)
        ax.set_xlim(left=0)
        ax.set_xlabel("-log10 p"); ax.set_title(s, fontsize=9)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, loc="upper right", ncol=2)
    fig.suptitle("Hotspot SNPs: association with each regulon before and after the correction",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(path, dpi=140); plt.close(fig)


def fig_tf_qq(t_orig, t_corr, path):
    plt = rg.setup_style()
    fig, ax = plt.subplots(figsize=(5, 4.6))
    mx = 0
    for t, col, lab in [(t_orig, BLUE, "original"), (t_corr, ORANGE, "corrected")]:
        p = np.sort(t.loc[t["tf_gene_status"] == "tested", "tf_gene_p"].dropna().values)
        e = (np.arange(1, len(p) + 1) - 0.5) / len(p)
        ax.scatter(-np.log10(e), -np.log10(p), s=22, color=col, label=lab, zorder=3)
        mx = max(mx, -np.log10(p).max(), -np.log10(e).max())
    ax.plot([0, mx], [0, mx], color=INK2, lw=0.8, ls="--")
    ax.set_xlabel("expected -log10 p"); ax.set_ylabel("observed -log10 p (TF-gene test)")
    ax.set_title("TF-gene test, tested TFs"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_focus_runs(tab, tf, path):
    plt = rg.setup_style()
    runs = list(dict.fromkeys(tab["run"]))
    fig, ax = plt.subplots(figsize=(1.9 * len(runs) + 2.5, 3.8))
    w = 0.38
    for k, (ver, col) in enumerate([("original", BLUE), ("corrected", ORANGE)]):
        v = tab[tab["scores"] == ver].set_index("run").reindex(runs)
        ax.bar(np.arange(len(runs)) + (k - 0.5) * w, -np.log10(v["tf_gene_q"]), width=w, color=col, label=ver)
    ax.axhline(-np.log10(0.05), color=INK2, ls="--", lw=0.8)
    ax.text(len(runs) - 0.5, -np.log10(0.05), " q = 0.05", va="bottom", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(range(len(runs))); ax.set_xticklabels(runs, fontsize=8)
    ax.set_ylabel("-log10 q (TF-gene test)"); ax.set_title(f"{tf}: TF-gene test in every run")
    ax.legend(fontsize=8); ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_focus_locus(snps, P_orig, P_corr, regs, grow, genes, zoom, region, path):
    plt = rg.setup_style()
    c = str(grow["chrom"])
    lo, hi = int(grow["start"]) - zoom, int(grow["end"]) + zoom
    win = ((snps["chrom"].astype(str) == c) & snps["pos"].between(lo, hi)).values
    x = snps["pos"].values[win] / 1e3
    cols = [BLUE, ORANGE, GREEN, INK2]
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.2), sharex=True,
                             gridspec_kw=dict(height_ratios=[3, 3, 1.1]))
    for ax, (title, P) in zip(axes[:2], [("Original regulon scores", P_orig), ("Corrected regulon scores", P_corr)]):
        for reg, col in zip(regs, cols):
            ax.scatter(x, -np.log10(P[reg].values[win]), s=12, color=col, alpha=0.85, lw=0, label=f"{reg} regulon")
        ax.axvspan(region[0] / 1e3, region[1] / 1e3, color=GREY, alpha=0.25, lw=0)
        ax.set_ylabel("-log10 p"); ax.set_title(title); ax.legend(fontsize=8, loc="upper left")
    ag = axes[2]
    gw = genes[(genes["chrom"] == c) & (genes["end"] >= lo) & (genes["start"] <= hi)]
    for k, g in enumerate(gw.itertuples()):
        yk = k % 3
        is_tf = g.gene_id == grow["gene_id"]
        ag.plot([g.start / 1e3, g.end / 1e3], [yk, yk], lw=4 if is_tf else 2.5, color=ORANGE if is_tf else GREY,
                solid_capstyle="butt")
        nm = g.gene_name if isinstance(g.gene_name, str) else g.gene_id
        ag.text((g.start + g.end) / 2e3, yk + 0.35, nm, ha="center", va="bottom", fontsize=6.5,
                color=INK if is_tf else INK2)
    ag.set_ylim(-0.6, 3.1); ag.set_yticks([]); ag.grid(False)
    ag.set_xlabel(f"chromosome {c} (kb); shaded = TF gene + promoter tested by the TF-gene test")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_focus_eqtl(d, tf_gene_name, snp, p_lmm, path):
    plt = rg.setup_style()
    fig, ax = plt.subplots(figsize=(5, 4))
    groups = [(g, d.loc[d["dosage"] == g, "expression"]) for g in (0, 1, 2) if (d["dosage"] == g).any()]
    ax.boxplot([v for _, v in groups], tick_labels=[f"{g}\n(n = {len(v)})" for g, v in groups], widths=0.5,
               medianprops=dict(color=ORANGE, lw=1.5), flierprops=dict(marker=".", markersize=3, color=GREY))
    ax.set_xlabel(f"alternative-allele dosage of {snp}")
    ax.set_ylabel(f"{tf_gene_name} expression (z-score)")
    ax.set_title(f"cis-eQTL test of {tf_gene_name}: mixed-model p = {p_lmm:.2g}")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


# --------------------------------------------------------------------------- #
README = """# Global expression factor in the regulon scores

Generated by global_factor.py on {when}.
Runs: {runs} (primary run: `{primary}`). Correction: first {k} principal component(s) of the
{source} regressed out of every regulon score. Focus TF: `{tf}`.

## Main numbers
{numbers}

## Folders
- `tables/`
  - `regulon_correlation.csv`: every pair of regulons: correlation of their scores and Jaccard index of their genes
  - `factor_variance.csv`: share of variance per principal component of the regulon scores, per run
  - `factor_loadings.csv`: loading of every regulon on the first components (primary run)
  - `factor_drivers.csv`: R2 of strain variables for the factor, with the permutation null
  - `factor_gene_correlation.csv`: correlation of every expressed gene with the factor (ribosomal proteins flagged)
  - `scan_comparison.csv`: per run, original vs corrected: hits, Bonferroni hits, shared hits, calibration
  - `tf_gene_test_comparison.csv`: TF-gene test of every TF, original vs corrected, every run
  - `hotspot_effects.csv`, `hotspot_snps.csv`, `hotspot_ld_r2.csv`, `hotspot_clade_frequency.csv`,
    `hotspot_genes.csv`: the hotspot SNPs of the original primary run
  - `focus_tf.csv`, `focus_tf_snps.csv`: the focus TF (lead SNPs, association with the factor, cis-eQTL,
    mediation, correlation with the TF's expression)
  - `top_hits_corrected.csv`: strongest corrected associations of the primary run, with the distance to
    the regulon's TF gene and nearby genes
  - `<run>/`: `regulon_scores_corrected.csv`, `factor_scores.csv`, `hits_corrected.csv`,
    `shared_hits_corrected.csv`, `summary_corrected.csv`, `tf_gene_test_corrected.csv`
- `figures/`: `factor_regulon_correlation.png`, `factor_variance.png`, `factor_genes.png`,
  `factor_drivers.png`, `scan_comparison.png`, `hotspot_effects.png`, `tf_gene_qq_comparison.png`,
  `focus_tf_runs.png`, `focus_tf_locus.png`, `focus_tf_eqtl.png`

## Definitions
- **Factor**: principal component of the regulon scores (strains x regulons, every regulon standardised)
  or, with `--factor-source expression`, of the z-scores of all expressed genes. PC1 is oriented so that
  most regulons load positively.
- **Corrected score**: residual of an ordinary least-squares fit of the regulon score on an intercept
  and the first k factor scores.
- **GWAS, cis-masking and TF-gene test**: exactly as in the run (functions imported from
  regulon_gwas.py, settings from its run_config.json). Hits: p < {hit_p:g}.
- **Single-SNP tests** (factor ~ SNP, TF expression ~ SNP): same mixed model with the genomic kinship
  matrix (leave-one-chromosome-out unless the run used --no-loco) and the run's covariates.
- **Mediation check**: the corrected score is also regressed on the TF gene's own expression; if the
  SNP acted through the amount of TF mRNA, its association would drop.
"""


# --------------------------------------------------------------------------- #
def main():
    class Fmt(argparse.RawDescriptionHelpFormatter):
        def _get_help_string(self, action):
            h = action.help or ""
            if action.default not in (None, False, argparse.SUPPRESS) and "%(default)" not in h:
                d = " ".join(map(str, action.default)) if isinstance(action.default, list) else action.default
                h += f" [default: {d}]"
            return h
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=Fmt)
    g = ap.add_argument_group("input / output")
    g.add_argument("--data", required=True, metavar="PATH", help="project folder, searched recursively (as regulon_gwas.py)")
    g.add_argument("--runs", required=True, nargs="+", metavar="DIR",
                   help="output folders of regulon_gwas.py; the first one is the primary run")
    g.add_argument("--out", default="global_factor_results", metavar="PATH", help="output folder")
    g.add_argument("--no-plots", action="store_true", help="write tables only, no figures")
    g.add_argument("--write-gwas", action="store_true", help="also write the corrected per-regulon GWAS (large)")
    g = ap.add_argument_group("factor")
    g.add_argument("--n-factors", type=int, default=1, metavar="K", help="principal components regressed out")
    g.add_argument("--factor-source", choices=["scores", "expression"], default="scores",
                   help="PCA of the regulon scores or of all expressed genes")
    g.add_argument("--drivers", nargs="*", default=DEFAULT_DRIVERS, metavar="COL",
                   help="columns of isolates.parquet tested as drivers of the factor")
    g.add_argument("--n-perm", type=int, default=200, metavar="N", help="label permutations for the driver null")
    g.add_argument("--seed", type=int, default=0, help="random seed")
    g = ap.add_argument_group("hotspots and focus TF")
    g.add_argument("--min-hotspot-regulons", type=int, default=3, metavar="N",
                   help="a shared hit of the original primary run with at least N regulons counts as a hotspot")
    g.add_argument("--hotspot-window", type=int, default=20000, metavar="BP", help="genes listed around each hotspot SNP")
    g.add_argument("--tf", default="yap7", help="focus TF")
    g.add_argument("--zoom", type=int, default=25000, metavar="BP", help="half-width of the focus-TF locus figure")
    g.add_argument("--hit-p", type=float, default=None, metavar="P",
                   help="p threshold for hits [default: hit_p of the primary run]")
    g.add_argument("--top-p", type=float, default=1e-6, metavar="P", help="threshold for top_hits_corrected.csv")
    a = ap.parse_args()
    if a.n_factors < 1:
        sys.exit("--n-factors must be >= 1")

    out = Path(a.out)
    tdir, fdir = out / "tables", out / "figures"
    for d in (tdir, fdir):
        d.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(json.dumps(vars(a), indent=2))

    genes = pd.read_parquet(find(a.data, "gene_annotation.parquet"))
    genes["chrom"] = genes["chrom"].astype(str)
    gname = genes.set_index("gene_id")["gene_name"]
    rp_ids = set(genes.loc[genes["gene_name"].fillna("").str.match(r"^RP[LS]\d"), "gene_id"])
    regulons = pd.read_parquet(find(a.data, "chip/regulons.parquet"))
    all_sets = {tf: set(s["gene_id"]) for tf, s in regulons.groupby("name")}

    numbers, focus_runs, cmp_rows, tf_cmp = [], [], [], []
    primary = None
    for i_run, run_dir in enumerate(a.runs):
        R = load_run(a.data, run_dir)
        is_primary = i_run == 0
        hit_p = a.hit_p if a.hit_p is not None else R["cfg"].get("hit_p", 1e-5)
        rdir = tdir / R["name"]; rdir.mkdir(exist_ok=True)
        Y = R["Y"]
        masks = cis_masks(R, genes)

        # ---- the factor and the corrected scores
        F, ve_src = factors_for(R, a.n_factors, a.factor_source)
        sc_scores, ve_scores, load_scores = pca(Y)
        Yc = regress_out(Y, F)
        Yc.T.to_csv(rdir / "regulon_scores_corrected.csv")
        F.to_csv(rdir / "factor_scores.csv")
        pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(ve_scores))], "run": R["name"],
                      "share_of_variance": ve_scores}).to_csv(rdir / "factor_variance.csv", index=False)
        log(f"  PC1 of the regulon scores explains {ve_scores[0]:.1%} of their variance; "
            f"{(load_scores['PC1'] > 0).sum()} of {len(load_scores)} regulons load positively")

        # ---- diagnosis (primary run)
        if is_primary:
            C = Y.corr()
            regs = list(C.index)
            J = pd.DataFrame([[len(all_sets[x] & all_sets[y]) / len(all_sets[x] | all_sets[y]) for y in regs]
                              for x in regs], index=regs, columns=regs)
            iu = np.triu_indices(len(regs), k=1)
            pairs = pd.DataFrame({"tf_a": np.array(regs)[iu[0]], "tf_b": np.array(regs)[iu[1]],
                                  "r": C.values[iu], "jaccard": J.values[iu]})
            pairs.to_csv(tdir / "regulon_correlation.csv", index=False)
            load_scores.to_csv(tdir / "factor_loadings.csv")
            f1 = sc_scores["PC1"]
            drv = factor_drivers(f1, R["iso"], a.drivers, a.n_perm, a.seed)
            drv.to_csv(tdir / "factor_drivers.csv", index=False)
            Zt = R["Z"].T                                            # strains x genes
            gc = Zt.corrwith(f1)
            gcorr = pd.DataFrame({"gene_id": gc.index, "gene_name": gname.reindex(gc.index).values, "r": gc.values,
                                  "ribosomal_protein": [g_ in rp_ids for g_ in gc.index]})
            gcorr.to_csv(tdir / "factor_gene_correlation.csv", index=False)
            rp_cols = [g_ for g_ in Zt.columns if g_ in rp_ids]
            rp_mean, all_mean = Zt[rp_cols].mean(axis=1), Zt.mean(axis=1)
            r_all, r_rp = float(np.corrcoef(f1, all_mean)[0, 1]), float(np.corrcoef(f1, rp_mean)[0, 1])
            log(f"  factor vs genes: {(gc > 0).mean():.0%} of {len(gc)} genes correlate positively; "
                f"r(mean of all genes) = {r_all:.2f}; r(mean of {len(rp_cols)} ribosomal protein genes) = {r_rp:.2f}")
            numbers += [
                f"- Regulon scores: median correlation between regulons {np.median(pairs['r']):.2f}, "
                f"median Jaccard index of their genes {np.median(pairs['jaccard']):.3f}.",
                f"- PC1 of the regulon scores: {ve_scores[0]:.1%} of the variance (PC2: {ve_scores[1]:.1%}); "
                f"{(load_scores['PC1'] > 0).sum()} of {len(load_scores)} regulons load positively.",
                f"- The factor follows {(gc > 0).mean():.0%} of {len(gc)} expressed genes "
                f"(r with their mean = {r_all:.2f}) and runs opposite to the ribosomal protein genes "
                f"(r = {r_rp:.2f}).",
                "- Strain variables (R2, permutation 95th percentile): " + "; ".join(
                    f"{r.variable} {r.r2:.3f} ({r.r2_null_95:.3f})" for r in drv.head(4).itertuples()) + ".",
            ]
            if not a.no_plots:
                o = load_scores["PC1"].sort_values().index
                fig_correlation(C.loc[o, o], J.loc[o, o], fdir / "factor_regulon_correlation.png")
                fig_variance(ve_scores, load_scores, fdir / "factor_variance.png")
                fig_genes(gcorr, f1, rp_mean, all_mean, fdir / "factor_genes.png")
                fig_drivers(drv, fdir / "factor_drivers.png")

        # ---- GWAS: original (read) and corrected (computed)
        orig = original_results(R, masks)
        log(f"  GWAS on the corrected scores ({a.n_factors} factor(s) removed) ...")
        corr, fits = scan(R, Yc, masks)
        if a.write_gwas:
            gd = out / "gwas" / R["name"]; gd.mkdir(parents=True, exist_ok=True)
            for tf, r in corr.items():
                r.to_parquet(gd / f"{tf}.parquet", index=False)
        h_o, s_o, sum_o = scan_summary(orig, hit_p)
        h_c, s_c, sum_c = scan_summary(corr, hit_p)
        h_c.to_csv(rdir / "hits_corrected.csv", index=False)
        s_c.to_csv(rdir / "shared_hits_corrected.csv", index=False)
        sum_c.to_csv(rdir / "summary_corrected.csv", index=False)
        for ver, h, s, sm in [("original", h_o, s_o, sum_o), ("corrected", h_c, s_c, sum_c)]:
            per = h.groupby("snp")["tf"].nunique()
            cmp_rows.append(dict(run=R["name"], scores=ver, strains=len(R["strains"]), hit_p=hit_p, hits=len(h),
                                 hits_bonferroni=int(sm["n_sig_bonferroni"].sum()),
                                 snps_in_2plus_regulons=int((per >= 2).sum()),
                                 max_regulons_per_snp=int(per.max()) if len(per) else 0,
                                 snp_with_most_regulons=per.idxmax() if len(per) else None,
                                 lambda_median=float(sm["lambda_gc"].median()),
                                 lambda_min=float(sm["lambda_gc"].min()), lambda_max=float(sm["lambda_gc"].max())))
        log(f"  hits p < {hit_p:g}: {len(h_o)} original -> {len(h_c)} corrected; "
            f"max regulons per SNP {cmp_rows[-2]['max_regulons_per_snp']} -> {cmp_rows[-1]['max_regulons_per_snp']}")

        # ---- TF-gene test
        up = R["cfg"].get("tf_upstream", 0)
        t_o = tf_gene_table(orig, R["info"], genes, R["Xc"], up)
        t_c = tf_gene_table(corr, R["info"], genes, R["Xc"], up)
        t_c.to_csv(rdir / "tf_gene_test_corrected.csv", index=False)
        keep = ["tf", "tf_gene_status", "tf_gene_n_snps", "tf_gene_m_eff", "tf_gene_min_p", "tf_gene_lead_snp",
                "tf_gene_lead_beta", "tf_gene_p", "tf_gene_q"]
        for ver, t in [("original", t_o), ("corrected", t_c)]:
            x = t[keep].copy()
            x.insert(0, "scores", ver); x.insert(0, "run", R["name"])
            x["rank"] = np.arange(1, len(x) + 1)
            tf_cmp.append(x)
            tested = t[t["tf_gene_status"] == "tested"]
            row = tested[tested["tf"] == a.tf]
            focus_runs.append(dict(run=R["name"], scores=ver, strains=len(R["strains"]), tfs_tested=len(tested),
                                   tfs_p_below_005=int((tested["tf_gene_p"] < 0.05).sum()),
                                   expected_by_chance=round(0.05 * len(tested), 1),
                                   tfs_q_below_005=int((tested["tf_gene_q"] < 0.05).sum()),
                                   **({k: row.iloc[0][k] for k in ["tf_gene_lead_snp", "tf_gene_lead_beta",
                                                                    "tf_gene_min_p", "tf_gene_p", "tf_gene_q"]}
                                      if len(row) else {}),
                                   tf_rank=int(np.where(tested["tf"].values == a.tf)[0][0]) + 1 if len(row) else None))
        log(f"  TF-gene test, {a.tf}: q = {focus_runs[-2].get('tf_gene_q', np.nan):.2g} original -> "
            f"{focus_runs[-1].get('tf_gene_q', np.nan):.2g} corrected")

        # ---- hotspots and focus TF (primary run)
        if is_primary:
            primary = R["name"]
            ss = SingleSNP(R)
            P_o = pd.DataFrame({tf: r["p"].values for tf, r in orig.items()}, index=R["snps"]["snp"].values)
            P_c = pd.DataFrame({tf: r["p"].values for tf, r in corr.items()}, index=R["snps"]["snp"].values)
            B_o = pd.DataFrame({tf: r["beta"].values for tf, r in orig.items()}, index=R["snps"]["snp"].values)
            B_c = pd.DataFrame({tf: r["beta"].values for tf, r in corr.items()}, index=R["snps"]["snp"].values)
            hot = s_o[s_o["n_regulons"] >= a.min_hotspot_regulons]
            hot_ids = [s for s in hot["snp"] if s in P_o.index]
            if hot_ids:
                eff, hrows = [], []
                fac_assoc = ss.test(F.iloc[:, 0].values, hot_ids).set_index("snp")
                for _, h in hot.iterrows():
                    s = h["snp"]
                    if s not in P_o.index:
                        continue
                    for tf in h["regulons"].split(","):
                        eff.append(dict(snp=s, tf=tf, beta_original=B_o.loc[s, tf], p_original=P_o.loc[s, tf],
                                        beta_corrected=B_c.loc[s, tf], p_corrected=P_c.loc[s, tf]))
                    pos = int(h["pos"]); c = str(h["chrom"])
                    near = genes[(genes["chrom"] == c) & (genes["end"] >= pos - a.hotspot_window)
                                 & (genes["start"] <= pos + a.hotspot_window)].copy()
                    near["dist_bp"] = np.where((near["start"] <= pos) & (near["end"] >= pos), 0,
                                               np.minimum((near["start"] - pos).abs(), (near["end"] - pos).abs()))
                    near.insert(0, "snp", s)
                    hrows.append(near.sort_values("dist_bp"))
                eff = pd.DataFrame(eff)
                eff.to_csv(tdir / "hotspot_effects.csv", index=False)
                hg = pd.concat(hrows, ignore_index=True)
                hg.to_csv(tdir / "hotspot_genes.csv", index=False)
                hs = hot.set_index("snp").loc[hot_ids, ["chrom", "pos", "n_regulons", "regulons", "min_p"]].copy()
                hs["n_regulons_corrected"] = [int((P_c.loc[s] < hit_p).sum()) for s in hot_ids]
                hs["factor_beta"] = fac_assoc.reindex(hot_ids)["beta"].values
                hs["factor_p"] = fac_assoc.reindex(hot_ids)["p"].values
                hs["median_beta_ratio_corrected_vs_original"] = [
                    float(np.median(np.abs(eff.loc[eff["snp"] == s, "beta_corrected"])
                                    / np.abs(eff.loc[eff["snp"] == s, "beta_original"]))) for s in hot_ids]
                hs["genes_within_window"] = [", ".join(
                    hg.loc[hg["snp"] == s].apply(lambda r: r["gene_name"] if isinstance(r["gene_name"], str)
                                                 else r["gene_id"], axis=1).head(6)) for s in hot_ids]
                hs.reset_index().to_csv(tdir / "hotspot_snps.csv", index=False)
                D = pd.DataFrame({s: dosage(R, s) for s in hot_ids}, index=R["strains"])
                (D.corr() ** 2).to_csv(tdir / "hotspot_ld_r2.csv")
                clade = R["iso"].loc[R["strains"], "clade"].astype(object).where(
                    R["iso"].loc[R["strains"], "clade"].notna(), "missing")
                big = clade.value_counts()
                big = big[big >= 15].index
                cf = (D.groupby(clade).mean().loc[big] / 2)
                cf.loc["all strains"] = D.mean() / 2
                cf.insert(0, "n_strains", list(clade.value_counts().loc[big]) + [len(clade)])
                cf.to_csv(tdir / "hotspot_clade_frequency.csv")
                numbers.append("- Hotspots of the original run (>= {} regulons): ".format(a.min_hotspot_regulons) + "; ".join(
                    f"{s}: {int(hs.loc[s, 'n_regulons'])} -> {int(hs.loc[s, 'n_regulons_corrected'])} regulons, "
                    f"factor ~ SNP p = {hs.loc[s, 'factor_p']:.1g}" for s in hot_ids) + ".")
                if not a.no_plots:
                    fig_hotspots(eff, fdir / "hotspot_effects.png")

            # top corrected associations
            tg_of = R["info"].set_index("tf")["tf_gene_id"]
            gidx = genes.set_index("gene_id")
            ann_f = find(a.data, "snp_annotation.parquet", required=False)
            top = P_c.stack().rename("p").reset_index()
            top.columns = ["snp", "tf", "p"]
            top = top[top["p"] < a.top_p].sort_values("p")
            snp_pos = R["snps"].set_index("snp")
            rows = []
            for r in top.itertuples():
                c, pos = str(snp_pos.loc[r.snp, "chrom"]), int(snp_pos.loc[r.snp, "pos"])
                tg = tg_of.get(r.tf)
                d = np.nan
                if tg in gidx.index and str(gidx.loc[tg, "chrom"]) == c:
                    d = max(0, int(gidx.loc[tg, "start"]) - pos, pos - int(gidx.loc[tg, "end"]))
                rows.append(dict(tf=r.tf, snp=r.snp, chrom=c, pos=pos, p_corrected=r.p, p_original=P_o.loc[r.snp, r.tf],
                                 beta_corrected=B_c.loc[r.snp, r.tf], tf_gene_id=tg,
                                 tf_gene_name=gname.get(tg), dist_to_tf_gene_bp=d))
            top = pd.DataFrame(rows)
            if len(top) and ann_f is not None:
                sa = pd.read_parquet(ann_f)
                sa = sa[sa["snp"].isin(set(top["snp"]))].copy()
                nm = sa["gene_name"].fillna(sa["gene_id"]).fillna("unknown gene").astype(str)
                sa["label"] = nm + " (" + sa["region"].fillna("unknown region").astype(str) + ")"
                top = top.merge(sa.groupby("snp")["label"].apply("; ".join).rename("nearby_genes").reset_index(),
                                on="snp", how="left")
            top.to_csv(tdir / "top_hits_corrected.csv", index=False)

            # focus TF
            fx = R["info"][R["info"]["tf"] == a.tf]
            if len(fx) and a.tf in Y.columns:
                tg = fx["tf_gene_id"].iloc[0]
                grow = gidx.loc[tg].copy(); grow["gene_id"] = tg
                leads = [x for x in dict.fromkeys(
                    [t_o.loc[t_o["tf"] == a.tf, "tf_gene_lead_snp"].iloc[0],
                     t_c.loc[t_c["tf"] == a.tf, "tf_gene_lead_snp"].iloc[0]]) if isinstance(x, str)]
                srows = []
                for s in leads:
                    row = dict(snp=s, bp_from_tf_atg=abs(int(snp_pos.loc[s, "pos"]) - int(grow["atg"]))
                               if "atg" in grow.index else np.nan)
                    row.update({f"original_{k}": v for k, v in ss.test(Y[a.tf].values, [s]).iloc[0].items() if k != "snp"})
                    row.update({f"corrected_{k}": v for k, v in ss.test(Yc[a.tf].values, [s]).iloc[0].items() if k != "snp"})
                    for k in range(F.shape[1]):
                        row[f"factor{k + 1}_p"] = float(ss.test(F.iloc[:, k].values, [s])["p"].iloc[0])
                    if tg in R["Z"].index and R["Z"].loc[tg].notna().all():
                        e = R["Z"].loc[tg, R["strains"]].values
                        row["tf_expression_eqtl_beta"] = float(ss.test(e, [s])["beta"].iloc[0])
                        row["tf_expression_eqtl_p"] = float(ss.test(e, [s])["p"].iloc[0])
                        med = regress_out(Yc[[a.tf]], pd.DataFrame({"e": e}, index=Yc.index))[a.tf]
                        mt = ss.test(med.values, [s]).iloc[0]
                        row["corrected_minus_tf_expression_beta"], row["corrected_minus_tf_expression_p"] = mt["beta"], mt["p"]
                    srows.append(row)
                fs = pd.DataFrame(srows)
                if len(leads) > 1:
                    d1, d2 = dosage(R, leads[0]), dosage(R, leads[1])
                    fs["r_with_other_lead"] = float(pd.Series(d1).corr(pd.Series(d2)))
                fs.to_csv(tdir / "focus_tf_snps.csv", index=False)
                ftab = pd.DataFrame(dict(item=["tf_gene_id", "tf_gene_name"], value=[tg, gname.get(tg)]))
                if tg in R["Z"].index:
                    e = R["Z"].loc[tg, R["strains"]]
                    ftab = pd.concat([ftab, pd.DataFrame(dict(
                        item=["r(TF expression, original score)", "r(TF expression, corrected score)"],
                        value=[float(np.corrcoef(e, Y[a.tf])[0, 1]), float(np.corrcoef(e, Yc[a.tf])[0, 1])]))])
                win = ((R["snps"]["chrom"].astype(str) == str(grow["chrom"]))
                       & R["snps"]["pos"].between(int(grow["start"]) - a.zoom, int(grow["end"]) + a.zoom)).values
                best_in_win = P_c.loc[win].min()
                comap = [t for t in best_in_win[best_in_win < a.top_p].sort_values().index if t != a.tf][:2]
                ftab = pd.concat([ftab, pd.DataFrame(dict(item=["regulons with p < top-p near the TF gene (corrected)"],
                                                          value=[", ".join([a.tf] + comap) if best_in_win.get(a.tf, 1) < a.top_p
                                                                 else ", ".join(comap) or "none"]))])
                ftab.to_csv(tdir / "focus_tf.csv", index=False)
                if not a.no_plots:
                    lo, hi = rg.tf_region(grow, up)[1:]
                    fig_focus_locus(R["snps"], P_o, P_c, [a.tf] + comap, grow, genes, a.zoom, (lo, hi),
                                    fdir / "focus_tf_locus.png")
                    if "tf_expression_eqtl_p" in fs.columns:
                        s = leads[-1]
                        dd = pd.DataFrame({"expression": R["Z"].loc[tg, R["strains"]].values,
                                           "dosage": dosage(R, s)}).dropna()
                        fig_focus_eqtl(dd, gname.get(tg) or tg, s, float(fs.set_index("snp").loc[s, "tf_expression_eqtl_p"]),
                                       fdir / "focus_tf_eqtl.png")
                if "tf_expression_eqtl_p" in fs.columns:
                    numbers.append(f"- {a.tf}: cis-eQTL of {gname.get(tg)} for the lead SNPs: " + "; ".join(
                        f"{r.snp} p = {r.tf_expression_eqtl_p:.2g}" for r in fs.itertuples())
                        + "; association with the corrected score after removing the TF's expression: " + "; ".join(
                        f"{r.snp} p = {r.corrected_minus_tf_expression_p:.2g}" for r in fs.itertuples())
                        + "; association of the lead SNPs with the factor: " + "; ".join(
                        f"{r.snp} p = {r.factor1_p:.2g}" for r in fs.itertuples()) + ".")
            if not a.no_plots:
                offs, total, centers = rg.genome_axis({c: S288C_LEN[c] for c in ROMAN})
                bonf = float(sum_o["bonferroni_p"].median())
                fig_scan(R["snps"], P_o, P_c, set(hot_ids), offs, centers, bonf, fdir / "scan_comparison.png")
                fig_tf_qq(t_o, t_c, fdir / "tf_gene_qq_comparison.png")
            del ss
        del orig, corr, R

    # ---- across runs
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(tdir / "scan_comparison.csv", index=False)
    pd.concat(tf_cmp, ignore_index=True).to_csv(tdir / "tf_gene_test_comparison.csv", index=False)
    pd.concat([pd.read_csv(tdir / r / "factor_variance.csv") for r in [Path(x).name for x in a.runs]],
              ignore_index=True).to_csv(tdir / "factor_variance.csv", index=False)
    fr = pd.DataFrame(focus_runs)
    fr.to_csv(tdir / "focus_tf_runs.csv", index=False)
    if not a.no_plots and "tf_gene_q" in fr:
        fig_focus_runs(fr, a.tf, fdir / "focus_tf_runs.png")
    for r in cmp_df.itertuples():
        numbers.append(f"- {r.run}, {r.scores} scores: {r.hits} hits (p < {r.hit_p:g}), {r.hits_bonferroni} "
                       f"Bonferroni, max {r.max_regulons_per_snp} regulons per SNP, median lambda {r.lambda_median:.3f}.")
    if "tf_gene_q" in fr:
        for r in fr.itertuples():
            numbers.append(f"- {a.tf} TF-gene test, {r.run}, {r.scores}: lead {r.tf_gene_lead_snp}, "
                           f"q = {r.tf_gene_q:.2g}, rank {r.tf_rank} of {r.tfs_tested}; "
                           f"{r.tfs_q_below_005} TF(s) with q < 0.05, {r.tfs_p_below_005} with p < 0.05 "
                           f"(expected {r.expected_by_chance}).")
    (out / "README.md").write_text(README.format(
        when=time.strftime("%Y-%m-%d %H:%M"), runs=", ".join(f"`{Path(x).name}`" for x in a.runs),
        primary=primary, k=a.n_factors, source="regulon scores" if a.factor_source == "scores" else "expression of all genes",
        tf=a.tf, numbers="\n".join(numbers), hit_p=a.hit_p if a.hit_p is not None else 1e-5))
    log(f"done. results in {out}/")


if __name__ == "__main__":
    main()
