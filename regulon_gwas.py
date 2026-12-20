#!/usr/bin/env python3
"""
Regulon-activity GWAS in yeast (linear mixed model with a relatedness matrix),
with cis-masking, genotype-loss accounting, a test of the TF's own gene, and an
organised output folder.

Pipeline
--------
1. Strains   : genotyped (isolates.txt) AND expression available AND euploid
               (aneuploid == False in isolates.parquet; aneuploid and unknown
               strains are dropped). With --keep-aneuploid the aneuploid strains
               are kept and only an unknown status drops a strain. Strain
               attrition is logged.
2. Expression: expression.parquet + genes.parquet (row-aligned, joined on
               isolate/local_gene_id) -> keep reference genes (gene_id not null),
               gene status in --statuses; everything else = NaN. log2(TPM+1),
               genes measured in >= --min-gene-coverage of strains, z-scored per
               gene ACROSS the analysed strains. With --correct-aneuploidy each
               gene is first regressed on log2(copies of its chromosome / ploidy)
               and the residuals are z-scored instead (copies_I .. copies_XVI in
               isolates.parquet; slopes written to tables/aneuploidy_slopes.csv).
3. Phenotype : ONE regulon score per strain and regulon = mean z-score of the
               regulon's genes (chip/regulons.parquet). Computed once, never per
               SNP. One GWAS per regulon.
4. Genotypes : G.npy (SNPs x strains, alt-allele dosage 0/1/2, -1 = missing).
               SNP filters (missingness, MAF, monomorphic) are applied in the
               analysed strains; missing calls are mean-imputed; the loss at every
               step is logged.
5. Model     : y = intercept (+ covariates) + beta * dosage + g + e,
               g ~ N(0, s_g^2 K), e ~ N(0, s_e^2 I). K = genomic relatedness
               (standardised dosage, leave-one-chromosome-out by default).
               Optional --clade-kernel mixes in a clade co-membership matrix C:
               K_a = (1-a) K + a C, a chosen by likelihood per regulon and
               chromosome. The variance ratio delta = s_e^2 / s_g^2 is estimated
               under the null (no SNP) by maximum likelihood (default) or REML
               (--reml), then held fixed for every SNP on that chromosome
               (EMMAX / P3D); each SNP is tested by GLS (t-test).
               Note: K is double-centred, so the overall mean carries no genetic
               variance; ML is computed on the contrasts orthogonal to the
               intercept. With no covariates ML and REML therefore give the same
               delta; they differ only when --covariates are used.
6. Cis       : SNPs inside a regulon gene or within --cis-upstream bp (>= 1000)
               upstream of it (strand aware) are removed from that regulon's test
               (p = NaN, cis_masked = True). The loss (% of SNPs and % of genome
               bp) is recorded per regulon.
7. TF gene   : in each regulon's GWAS, look only at the SNPs inside the gene that
               encodes the TF (tf_gene_id; optionally plus --tf-upstream bp of
               promoter, strand aware). Status per TF:
                 no_tf_gene : TF gene not found in gene_annotation.parquet
                 masked     : any SNP in that region is cis-masked for this
                              regulon -> uninformative, no p-value
                 no_snps    : no QC-passing SNP in the region
                 tested     : lowest p among the region's SNPs, corrected for
                              the number of SNPs: p_gene = 1 - (1 - p_min)^M_eff,
                              M_eff = effective number of independent SNPs
                              (Li & Ji 2005, from the SNPs' correlation matrix).
               Across tested TFs: Benjamini-Hochberg q-value and Bonferroni.
               With --keep-tf-locus the TF gene is removed from its own regulon
               score (no circularity) and is therefore not masked.

Input files
-----------
All files are found by searching --data recursively; if a name occurs more than
once, the first path in alphabetical order is used. Only regulons.parquet must
sit in a folder named 'chip'. Extra columns are ignored unless stated.

Shared conventions (checked only where noted - get these right):
  * chromosomes are Roman numerals 'I' ... 'XVI' in snps.parquet and
    gene_annotation.parquet; other names (e.g. 'Mito') are kept but not tested
  * one gene-ID system (e.g. systematic names like YAL001C) in genes.parquet,
    chip/regulons.parquet and gene_annotation.parquet
  * SNP and gene positions in the same reference assembly and coordinate system
  * rows of G.npy = rows of snps.parquet, columns of G.npy = lines of
    isolates.txt, in the same order (shapes are checked, order is not)

isolates.parquet      one row per isolate
    isolate           str          strain ID
    has_expression    bool         strains without expression are dropped
    aneuploid         bool / null  only False is kept (True and missing dropped);
                                   with --keep-aneuploid only missing is dropped
    ploidy            int          chromosome sets of the strain; --correct-aneuploidy only
    copies_I .. copies_XVI
                      float        copies of each chromosome; --correct-aneuploidy only
    clade             str / null   clade kernel and colours in top_snp_by_clade.png;
                                   strains without a clade are singletons
    <any column>                   usable as a fixed effect via --covariates

isolates.txt          plain text, one isolate ID per line, no header; the column
                      order of G.npy. List every genotyped strain, also ones that
                      are dropped later (the count is checked against G.npy).

expression.parquet    long format, one row per isolate x gene
    isolate           str
    local_gene_id     str          gene ID in that strain's own annotation
    tpm               float >= 0   transformed to log2(TPM + 1)

genes.parquet         maps local genes to the reference
    isolate           str
    local_gene_id     str          same IDs as in expression.parquet
    gene_id           str / null   reference gene; null = no reference gene, dropped
    status            str          only values in --statuses count as measured
    If the rows are in the same order as expression.parquet they are joined
    directly, otherwise merged on isolate + local_gene_id. Each isolate may have
    at most one row per gene_id after the join (else the script stops).

chip/regulons.parquet one row per TF x target gene
    name              str          TF name; used by --tfs and as the folder name
                                   under regulons/ (avoid '/' and spaces)
    gene_id           str          a target gene
    tf_gene_id        str          gene encoding the TF; only the first row per TF
                                   is read, so keep it identical on all its rows.
                                   A row with gene_id == tf_gene_id = self-regulation.

G.npy                 NumPy array, shape (n_SNPs, n_strains), any integer type
                      (int8 recommended); 0/1/2 = alt-allele copies, negative =
                      missing. Haploid strains coded 0/2. Opened memory-mapped.

snps.parquet          one row per row of G.npy
    snp               str          SNP ID
    chrom             str          'I' ... 'XVI'
    pos               int          position (same system as the gene annotation)
    <other columns>                copied into each gwas.parquet; do not name a
                                   column 'maf' or 'missing' (overwritten)

gene_annotation.parquet
    gene_id           str
    chrom             str          'I' ... 'XVI'
    start, end        int          start < end on both strands; inclusive
    strand            '+' / '-'    decides which side is upstream
    gene_name         str / null   plot labels (gene_id if missing)
    Regulon targets missing here are not cis-masked; a missing TF gene gives
    the status no_tf_gene.

snp_annotation.parquet  optional, only labels hits.csv
    snp               str
    gene_id, gene_name str         nearby / overlapping gene
    region            str          e.g. missense, upstream, intergenic
    Several rows per SNP are allowed (joined with '; ').

Options
-------
Input / output
  --data PATH            project folder, searched recursively (required)
  --out PATH             output folder [gwas_results]
  --no-plots             write tables only, no figures (much faster)

Aneuploidy
  --keep-aneuploid       keep aneuploid strains instead of dropping them
  --correct-aneuploidy   regress every gene on log2(copies of its chromosome / ploidy)
                         and z-score the residuals; needs --keep-aneuploid

Regulons
  --tfs NAME ...         only these TFs (names from regulons.parquet) [all]
  --min-genes N          skip regulons with fewer measured targets [10]

Expression filters
  --statuses S ...       gene statuses that count as measured [present unannotated]
  --min-gene-coverage F  keep a gene if measured in >= F of the strains [0.9]

SNP filters (applied in the analysed strains)
  --max-missing F        drop SNPs missing in > F of strains [0.10]
  --min-maf F            drop SNPs with minor allele frequency < F [0.05]

Mixed model
  --covariates COL ...   fixed effects: columns of isolates.parquet [none: intercept
                         only]. Text columns -> dummy variables (one level dropped,
                         missing = own level). Numeric columns are standardised and
                         must have no missing values and must not be constant.
                         Typical: technical batch, read depth. Avoid anything that
                         the genotype influences; 'clade' removes all between-clade
                         differences (consider --clade-kernel instead).
  --no-loco              one kinship matrix from all SNPs instead of
                         leave-one-chromosome-out
  --clade-kernel         mix a clade co-membership matrix into the kinship matrix
  --clade-grid W ...     clade weights tried with --clade-kernel
                         [0 0.1 0.25 0.5 0.75]
  --reml                 estimate delta by REML instead of maximum likelihood;
                         identical results without covariates

Cis-masking
  --cis-upstream BP      bp upstream of each target gene masked as cis, >= 1000 [1000]
  --cis-downstream BP    bp downstream of each target gene masked as cis [0]

TF-gene test
  --keep-tf-locus        leave the TF out of its own regulon score so its gene is
                         not masked and can be tested (turns 'masked' TFs into
                         testable ones)
  --tf-upstream BP       promoter bp (strand aware) added to the TF gene body [0]

Figures
  --zoom BP              half-width of the locus zoom around the TF gene [100000]
  --hit-p P              p threshold for hits.csv, hit map and hotspots [1e-5]

Output layout (--out)
---------------------
    README.md                  run parameters + file guide
    run_config.json            all arguments
    tables/                    summary, TF-gene test, per-regulon loss,
                               genotype/strain loss, hits, hotspots, scores,
                               variance ratios, aneuploidy slopes
    figures/overview/          figures across all regulons
    regulons/<tf>/             gwas.parquet + manhattan, locus zoom, top-SNP plot

Usage
-----
    python regulon_gwas.py --data /path/to/project --out results
    python regulon_gwas.py --data proj --out res_test --tfs abf1 reb1 --no-plots
    python regulon_gwas.py --data proj --out res_tf --keep-tf-locus --tf-upstream 1000
    python regulon_gwas.py --data proj --out res_cov --covariates library reads
    python regulon_gwas.py --data proj --out res_clade --clade-kernel
    python regulon_gwas.py --data proj --out res_aneu --keep-aneuploid --correct-aneuploidy
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
         "XI", "XII", "XIII", "XIV", "XV", "XVI"]
# S288C chromosome lengths (bp); used only for genome-fraction maths and plot axes.
S288C_LEN = {"I": 230218, "II": 813184, "III": 316620, "IV": 1531933, "V": 576874,
             "VI": 270161, "VII": 1090940, "VIII": 562643, "IX": 439888, "X": 745751,
             "XI": 666816, "XII": 1078177, "XIII": 924431, "XIV": 784333,
             "XV": 1091291, "XVI": 948066}
MIN_CIS_UPSTREAM = 1000

# palette (validated default set, light surface)
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
BLUE_LIGHT, GREY, INK, INK2, GRID = "#9cc4f2", "#b8b8b8", "#191919", "#666666", "#e6e6e6"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find(root, pattern, required=True):
    hits = sorted(Path(root).rglob(pattern))
    if not hits:
        if required:
            sys.exit(f"Could not find '{pattern}' under {root}")
        return None
    return hits[0]


def loss_table(steps):
    """steps: list of (label, n_remaining) -> table with absolute and % loss."""
    t = pd.DataFrame(steps, columns=["step", "n_remaining"])
    t["n_lost_vs_previous"] = (-t["n_remaining"].diff()).fillna(0).astype(int)
    t["pct_lost_vs_previous"] = 100 * t["n_lost_vs_previous"] / t["n_remaining"].shift(1).fillna(t["n_remaining"])
    t["pct_lost_vs_start"] = 100 * (1 - t["n_remaining"] / t["n_remaining"].iloc[0])
    return t


# --------------------------------------------------------------------------- #
# 1. strains
# --------------------------------------------------------------------------- #
def select_strains(root, keep_aneuploid=False):
    iso = pd.read_parquet(find(root, "isolates.parquet")).set_index("isolate")
    fam = [l.strip() for l in open(find(root, "isolates.txt")) if l.strip()]
    geno = [s for s in fam if s in iso.index]
    sub = iso.loc[geno]
    with_expr = sub[sub["has_expression"].astype(bool)]
    n_an = int((with_expr["aneuploid"] == True).sum())  # noqa: E712
    n_unk = int(with_expr["aneuploid"].isna().sum())
    if keep_aneuploid:
        kept = with_expr[with_expr["aneuploid"].notna()]
        step = "... aneuploidy status known (aneuploid strains kept)"
        msg = f"{n_an} aneuploid kept, {n_unk} unknown dropped"
    else:
        kept = with_expr[with_expr["aneuploid"] == False]  # noqa: E712
        step = "... euploid (aneuploid and unknown dropped)"
        msg = f"{n_an} aneuploid and {n_unk} unknown dropped"
    strains = list(kept.index)
    loss = loss_table([
        ("isolates in isolates.parquet", len(iso)),
        ("genotyped (listed in isolates.txt)", len(geno)),
        ("... with expression data", len(with_expr)),
        (step, len(strains)),
    ])
    log(f"strains: {len(iso)} isolates, {len(geno)} genotyped, {msg} -> {len(strains)} analysed "
        f"({loss['pct_lost_vs_start'].iloc[-1]:.1f}% of all isolates lost)")
    return strains, fam, iso, loss


# --------------------------------------------------------------------------- #
# 2. expression -> z-scores
# --------------------------------------------------------------------------- #
def aneuploidy_residuals(root, M, iso, strains):
    """Remove the chromosome copy-number effect from each gene's expression.

    Per gene i, regress y_i,s = log2(TPM + 1) on log2(c_i,s), where c_i,s = copies of
    gene i's chromosome in strain s / ploidy of s, and return the residuals (plus the
    gene's mean). Slope 1 = expression proportional to copy number, 0 = fully
    compensated. Euploid strains have log2(c) = 0 and stay unchanged."""
    ann = pd.read_parquet(find(root, "gene_annotation.parquet"), columns=["gene_id", "chrom"])
    chrom_of = ann.drop_duplicates("gene_id").set_index("gene_id")["chrom"].astype(str)
    ploidy = iso.loc[strains, "ploidy"].astype(float).values
    R = M.copy()
    slopes = []
    for c in ROMAN:
        col = f"copies_{c}"
        if col not in iso.columns:
            continue
        ratio = iso.loc[strains, col].astype(float).values / ploidy
        if np.isnan(ratio).any():
            sys.exit(f"missing copy number in {col} for an analysed strain")
        x = np.log2(ratio)
        n_aneu = int((x != 0).sum())
        genes_c = [g for g in M.index if chrom_of.get(g) == c]
        if not genes_c or n_aneu == 0:
            continue
        Yc = M.loc[genes_c].values                                # genes x strains
        ok = ~np.isnan(Yc)
        Xb = np.where(ok, x[None, :], np.nan)
        xm = np.nanmean(Xb, axis=1, keepdims=True)
        ym = np.nanmean(Yc, axis=1, keepdims=True)
        sxx = np.nansum((Xb - xm) ** 2, axis=1, keepdims=True)
        sxy = np.nansum((Xb - xm) * (Yc - ym), axis=1, keepdims=True)
        bc = np.where(sxx > 0, sxy / np.where(sxx > 0, sxx, 1.0), 0.0)
        R.loc[genes_c] = Yc - bc * (x[None, :] - xm)              # = residual + gene mean
        slopes.append(pd.DataFrame({"gene_id": genes_c, "chrom": c, "n_aneuploid_strains": n_aneu,
                                    "slope_log2_copy_ratio": bc[:, 0]}))
    slopes = pd.concat(slopes, ignore_index=True) if slopes else pd.DataFrame()
    if len(slopes):
        q = slopes["slope_log2_copy_ratio"].quantile([0.25, 0.5, 0.75]).values
        log(f"aneuploidy correction: {len(slopes)} genes corrected; slope on log2 copy ratio "
            f"median {q[1]:.2f} (IQR {q[0]:.2f} to {q[2]:.2f}); 1 = proportional to copy number")
    return R, slopes


def load_zscores(root, strains, statuses, min_cov, iso=None, correct_aneuploidy=False):
    log("reading expression ...")
    e = pd.read_parquet(find(root, "expression.parquet"),
                        columns=["isolate", "local_gene_id", "tpm"])
    g = pd.read_parquet(find(root, "genes.parquet"),
                        columns=["isolate", "local_gene_id", "gene_id", "status"])
    if (len(e) == len(g) and (e["isolate"].values == g["isolate"].values).all()
            and (e["local_gene_id"].values == g["local_gene_id"].values).all()):
        e["gene_id"] = g["gene_id"].values
        e["status"] = g["status"].values
    else:
        e = e.merge(g, on=["isolate", "local_gene_id"], how="inner")
    e = e[e["isolate"].isin(set(strains)) & e["gene_id"].notna()]
    usable = e["status"].isin(statuses).values
    e = e.assign(y=np.where(usable, np.log2(e["tpm"].astype(float) + 1.0), np.nan))
    if e.duplicated(["isolate", "gene_id"]).any():
        sys.exit("duplicate isolate/gene_id pairs in expression - cannot pivot")
    M = e.pivot(index="gene_id", columns="isolate", values="y").reindex(columns=strains)
    cov = M.notna().mean(axis=1)
    M = M[cov >= min_cov]
    sd = M.std(axis=1, ddof=1)
    M = M[sd > 0]
    slopes = pd.DataFrame()
    if correct_aneuploidy:
        M, slopes = aneuploidy_residuals(root, M, iso, strains)
        M = M[M.std(axis=1, ddof=1) > 0]
    Z = M.sub(M.mean(axis=1), axis=0).div(M.std(axis=1, ddof=1), axis=0)
    log(f"expression: {Z.shape[0]} genes x {Z.shape[1]} strains after filtering "
        f"(status in {sorted(statuses)}, measured in >= {min_cov:.0%} of strains)")
    return Z, slopes


# --------------------------------------------------------------------------- #
# 3. regulon scores (one value per strain and regulon)
# --------------------------------------------------------------------------- #
def regulon_scores(root, Z, tfs, min_genes, drop_tf_gene=False):
    """drop_tf_gene: leave the TF's own gene out of its regulon score, so that SNPs in
    the TF gene can be tested without circularity (TF mRNA would otherwise be part
    of the score)."""
    reg = pd.read_parquet(find(root, "chip/regulons.parquet"))
    out, info, gene_sets = {}, [], {}
    for name, sub in reg.groupby("name"):
        if tfs and name not in tfs:
            continue
        tf_gene = sub["tf_gene_id"].iloc[0]
        genes = set(sub["gene_id"]) & set(Z.index)
        if drop_tf_gene:
            genes.discard(tf_gene)
        genes = sorted(genes)
        ok = len(genes) >= min_genes
        if ok:
            score = Z.loc[genes].mean(axis=0, skipna=True)      # strain-specific score
            if score.isna().any():
                ok = False
        info.append(dict(tf=name, tf_gene_id=tf_gene, n_genes_regulon=sub["gene_id"].nunique(),
                         n_genes_used=len(genes), tf_in_regulon=bool(tf_gene in set(sub["gene_id"])),
                         used=ok))
        if ok:
            out[name] = score
            gene_sets[name] = genes
    info = pd.DataFrame(info)
    log(f"regulons: {len(out)} of {len(info)} TFs usable (>= {min_genes} measured genes)")
    return pd.DataFrame(out), info, gene_sets


# --------------------------------------------------------------------------- #
# 4. genotypes
# --------------------------------------------------------------------------- #
def load_genotypes(root, strains, fam, max_miss, min_maf):
    G = np.load(find(root, "G.npy"), mmap_mode="r")            # SNPs x strains
    snps = pd.read_parquet(find(root, "snps.parquet")).reset_index(drop=True)
    if G.shape[0] != len(snps) or G.shape[1] != len(fam):
        sys.exit(f"G.npy shape {G.shape} does not match snps ({len(snps)}) / strains ({len(fam)})")
    n_total = len(snps)
    col = [fam.index(s) for s in strains]
    X = np.asarray(G[:, col], dtype=np.float32)
    X[X < 0] = np.nan
    miss = np.isnan(X).mean(axis=1)
    mean = np.nanmean(X, axis=1)
    maf = np.minimum(mean / 2, 1 - mean / 2)
    k1 = miss <= max_miss
    k2 = k1 & (maf >= min_maf)
    X, snps, mean = X[k2], snps[k2].reset_index(drop=True), mean[k2]
    snps["maf"], snps["missing"] = maf[k2], miss[k2]
    r, c = np.where(np.isnan(X))                                 # mean imputation
    X[r, c] = mean[r]
    sd = X.std(axis=1)
    ok = sd > 0
    X, snps, mean, sd = X[ok], snps[ok].reset_index(drop=True), mean[ok], sd[ok]
    loss = loss_table([
        ("SNPs in G.npy (after dataset-build filters)", n_total),
        (f"missing <= {max_miss:.0%} in analysed strains", int(k1.sum())),
        (f"... and MAF >= {min_maf} in analysed strains", int(k2.sum())),
        ("... and polymorphic", len(snps)),
    ])
    log(f"SNPs: {n_total} -> {len(snps)} after QC "
        f"({loss['pct_lost_vs_start'].iloc[-1]:.1f}% lost: missingness, MAF in the "
        f"{len(strains)} analysed strains, monomorphic)")
    Xc = np.ascontiguousarray((X - mean[:, None]).T)             # strains x SNPs, centred dosage
    return Xc, snps, sd, mean, loss, n_total


# --------------------------------------------------------------------------- #
# cis intervals and masking
# --------------------------------------------------------------------------- #
def cis_intervals(genes, gene_ids, upstream, downstream=0):
    """Merged cis intervals (chrom, lo, hi) of the given genes: gene body plus
    `upstream` bp upstream and `downstream` bp downstream (strand aware)."""
    g = genes[genes["gene_id"].isin(set(gene_ids))]
    rows = []
    for c, sub in g.groupby("chrom"):
        minus = (sub["strand"] == "-").values
        s, e = sub["start"].values.astype(np.int64), sub["end"].values.astype(np.int64)
        lo = np.where(minus, s - downstream, s - upstream)
        hi = np.where(minus, e + upstream, e + downstream)
        order = np.argsort(lo)
        cur_lo, cur_hi = None, None
        for a, b in zip(np.maximum(lo[order], 1), hi[order]):
            if cur_lo is None:
                cur_lo, cur_hi = a, b
            elif a <= cur_hi + 1:
                cur_hi = max(cur_hi, b)
            else:
                rows.append((str(c), int(cur_lo), int(cur_hi)))
                cur_lo, cur_hi = a, b
        if cur_lo is not None:
            rows.append((str(c), int(cur_lo), int(cur_hi)))
    return pd.DataFrame(rows, columns=["chrom", "lo", "hi"])


def mask_from_intervals(snps, iv):
    chrom = snps["chrom"].astype(str).values
    pos = snps["pos"].values
    mask = np.zeros(len(snps), dtype=bool)
    for c, sub in iv.groupby("chrom"):
        ix = np.where(chrom == c)[0]
        if len(ix) == 0:
            continue
        los, his = sub["lo"].values, sub["hi"].values
        k = np.searchsorted(los, pos[ix], side="right") - 1
        inside = (k >= 0) & (pos[ix] <= his[np.clip(k, 0, None)])
        mask[ix[inside]] = True
    return mask


def interval_bp(iv, chrom_len):
    iv = iv[iv["chrom"].isin(chrom_len)]
    clipped = np.minimum(iv["hi"].values, iv["chrom"].map(chrom_len).values)
    return int(np.clip(clipped - iv["lo"].values + 1, 0, None).sum())


# --------------------------------------------------------------------------- #
# 5. mixed model
# --------------------------------------------------------------------------- #
def build_clade_kernel(iso, strains):
    """C[i, j] = 1 if strains i and j share a clade; strains without a clade are singletons."""
    lab = iso.loc[strains, "clade"].astype(object).values.copy()
    for i, v in enumerate(lab):
        if v is None or v != v:
            lab[i] = f"unknown_{i}"
    lab = np.asarray(lab)
    return (lab[:, None] == lab[None, :]).astype(np.float64)


def fit_delta(yt, X0t, S, reml=False):
    """Estimate delta = s_e^2 / s_g^2 in the rotated null model (no SNP), with
    s_g^2 profiled out. Returns (delta, negative log-likelihood up to a constant).

    ML (default):  0.5 * [ n' log(RSS/n') + sum' log(S + delta) ]
    REML:          0.5 * [ (n-p) log(RSS/(n-p)) + sum log(S + delta) + log|X0' H^-1 X0| ]
    where RSS is the GLS residual sum of squares at that delta.

    ML and the intercept: K is double-centred (K 1 = 0), so the all-ones direction
    is an eigenvector with eigenvalue 0 and is fitted exactly by the intercept. Plain
    ML would then improve without bound as delta -> 0 (no maximum). ML is therefore
    computed on the n' = n - 1 contrasts orthogonal to the intercept (the overall
    mean is removed; sum' leaves out that coordinate), with the other covariates as
    ML fixed effects. With an intercept only, this equals REML; ML and REML differ
    only when covariates are given (ML ignores the degrees of freedom they use).
    Requires the intercept in column 0 of X0 and U from a double-centred kernel."""
    n, p = X0t.shape
    if not reml:
        i0 = int(np.argmax(np.abs(X0t[:, 0])))          # coordinate carrying the intercept
        if X0t[i0, 0] ** 2 < 0.999 * (X0t[:, 0] ** 2).sum() or S[i0] > 1e-8 * max(S.max(), 1e-12):
            raise ValueError("ML fit needs a double-centred kernel whose null direction is the intercept")
        keep = np.arange(n) != i0
        yt, X0t, S = yt[keep], X0t[keep][:, 1:], S[keep]
        n, p = len(yt), X0t.shape[1]

    def nll(logd):
        d = np.exp(logd)
        sw = 1.0 / np.sqrt(S + d)
        yw = yt * sw
        if p:
            Q, R = np.linalg.qr(X0t * sw[:, None])
            r = yw - Q @ (Q.T @ yw)
        else:                                            # ML with intercept only: nothing left to fit
            r = yw
        rss = float(r @ r)
        if reml:
            return 0.5 * ((n - p) * np.log(rss / (n - p)) + np.log(S + d).sum()
                          + 2 * np.log(np.abs(np.diag(R))).sum())
        return 0.5 * (n * np.log(rss / n) + np.log(S + d).sum())

    grid = np.linspace(-8, 8, 33)
    vals = [nll(x) for x in grid]
    best = grid[int(np.argmin(vals))]
    res = optimize.minimize_scalar(nll, bounds=(best - 0.5, best + 0.5), method="bounded")
    if res.fun <= min(vals):
        return float(np.exp(res.x)), float(res.fun)
    return float(np.exp(best)), float(min(vals))


def test_snps(yt, X0t, S, Gr, delta):
    """GLS t-test for each rotated SNP column in Gr (n x m)."""
    n, p = X0t.shape
    sw = 1.0 / np.sqrt(S + delta)
    Q, _ = np.linalg.qr(X0t * sw[:, None])
    yw = yt * sw
    yr = yw - Q @ (Q.T @ yw)
    Gw = Gr * sw[:, None]
    Gw = Gw - Q @ (Q.T @ Gw)
    gg = (Gw ** 2).sum(axis=0)
    gg = np.where(gg > 1e-10, gg, np.nan)
    beta = (Gw.T @ yr) / gg
    dfree = n - p - 1
    s2 = (yr @ yr - beta ** 2 * gg) / dfree
    se = np.sqrt(s2 / gg)
    pval = 2 * stats.t.sf(np.abs(beta / se), dfree)
    return beta, se, pval


def build_covariates(iso, strains, names):
    n = len(strains)
    cols = [np.ones(n)]
    for name in names or []:
        v = iso.loc[strains, name]
        if v.dtype.kind in "OSU" or str(v.dtype) in ("str", "category"):
            d = pd.get_dummies(v.fillna("NA"), drop_first=True).astype(float)
            cols += [d[c].values for c in d.columns]
        else:
            v = v.astype(float)
            cols.append(((v - v.mean()) / v.std()).values)
    return np.column_stack(cols)


def run_gwas(Xc, snps, sd, Y, X0, loco, C=None, clade_grid=(0.0,), reml=False):
    """Xc: strains x SNPs (centred dosage), Y: strains x regulons. One GWAS per column."""
    n, m = Xc.shape
    chrom = snps["chrom"].astype(str).values
    chroms = [c for c in ROMAN if c in set(chrom)]
    idx = {c: np.where(chrom == c)[0] for c in chroms}
    grid = tuple(clade_grid) if C is not None else (0.0,)

    log("computing relatedness matrix ...")
    Kc = {}
    for c in chroms:
        Z = Xc[:, idx[c]].astype(np.float64) / sd[idx[c]][None, :]
        Kc[c] = Z @ Z.T
    Ktot = sum(Kc.values())

    results = {tf: [] for tf in Y.columns}
    fitrows = []
    for c in chroms:
        K = (Ktot - Kc[c]) / (m - len(idx[c])) if loco else Ktot / m
        eig, fits = {}, {tf: [] for tf in Y.columns}
        for a in grid:
            Ka = K if a == 0 else (1 - a) * K + a * C
            # double-centre (a no-op for K; changes nothing for REML or the SNP tests, which
            # depend only on contrasts orthogonal to the intercept) and shift the all-ones
            # direction to eigenvalue -1 so eigh returns it as its own eigenvector exactly
            Ka = Ka - Ka.mean(axis=0)[None, :] - Ka.mean(axis=1)[:, None] + Ka.mean()
            S, U = np.linalg.eigh(Ka - 1.0 / n)
            S = np.clip(S, 0, None)
            eig[a] = (S, U)
            X0t = U.T @ X0
            for tf in Y.columns:
                d, nll = fit_delta(U.T @ Y[tf].values, X0t, S, reml=reml)
                fits[tf].append((nll, a, d))
        best = {tf: min(fits[tf]) for tf in Y.columns}
        for a in grid:
            tfs_a = [tf for tf in Y.columns if best[tf][1] == a]
            if not tfs_a:
                continue
            S, U = eig[a]
            Gr = U.T @ Xc[:, idx[c]].astype(np.float64)
            X0t = U.T @ X0
            for tf in tfs_a:
                beta, se, p = test_snps(U.T @ Y[tf].values, X0t, S, Gr, best[tf][2])
                results[tf].append(pd.DataFrame({"i": idx[c], "beta": beta, "se": se, "p": p}))
        for tf in Y.columns:
            fitrows.append(dict(tf=tf, chrom=c, method="REML" if reml else "ML", clade_weight=best[tf][1],
                                delta=best[tf][2], h2_like=1 / (1 + best[tf][2]), neg_loglik=best[tf][0]))
        log(f"  chromosome {c}: {len(idx[c])} SNPs tested for {Y.shape[1]} regulons")
    out = {}
    for tf, parts in results.items():
        # index by SNP row so results stay aligned with snps / Xc columns even if some
        # SNPs (e.g. non-nuclear chromosomes) were not tested; those get NaN.
        r = pd.concat(parts).set_index("i").reindex(range(m))
        out[tf] = pd.concat([snps.reset_index(drop=True), r.reset_index(drop=True)], axis=1)
    return out, pd.DataFrame(fitrows)


# --------------------------------------------------------------------------- #
# 6. TF-gene test: lowest p among the SNPs in the gene that encodes the TF
# --------------------------------------------------------------------------- #
def tf_region(g, upstream):
    """(chrom, lo, hi): TF gene body plus `upstream` bp of promoter (strand aware)."""
    lo, hi = int(g["start"]), int(g["end"])
    if upstream:
        if g["strand"] == "-":
            hi += upstream
        else:
            lo = max(1, lo - upstream)
    return str(g["chrom"]), lo, hi


def m_eff_li_ji(Gsub):
    """Effective number of independent SNPs (Li & Ji 2005) for a strains x k dosage
    matrix: sum over the eigenvalues l of the SNPs' correlation matrix of
    I(|l| >= 1) + (|l| - floor(|l|)). Equals k for independent SNPs, ~1 for SNPs in
    perfect LD."""
    k = Gsub.shape[1]
    if k <= 1:
        return float(k)
    R = np.nan_to_num(np.corrcoef(Gsub, rowvar=False), nan=0.0)
    np.fill_diagonal(R, 1.0)
    lam = np.abs(np.linalg.eigvalsh(R))
    return float(np.clip(((lam >= 1) + (lam - np.floor(lam))).sum(), 1, k))


def tf_gene_test(res, tf_gene_row, Xc, upstream):
    """Lowest p among the SNPs in the TF's own gene, in this regulon's GWAS.

    Status:
      no_tf_gene : TF gene not in the annotation
      masked     : at least one QC-passing SNP in the region is cis-masked for this
                   regulon -> uninformative, no p-value is reported
      no_snps    : no tested SNP in the region
      tested     : tf_gene_p = 1 - (1 - min p)^M_eff (Sidak with the effective
                   number of independent SNPs in the region)
    """
    out = dict(tf_gene_status=None, tf_chrom=None, tf_start=np.nan, tf_end=np.nan,
               tf_region_lo=np.nan, tf_region_hi=np.nan, tf_gene_n_snps=0, tf_gene_n_masked=0,
               tf_gene_m_eff=np.nan, tf_gene_min_p=np.nan, tf_gene_lead_snp=None,
               tf_gene_lead_pos=np.nan, tf_gene_lead_beta=np.nan, tf_gene_p=np.nan,
               tf_gene_lead_idx=None)
    if tf_gene_row is None:
        out["tf_gene_status"] = "no_tf_gene"
        return out
    c, lo, hi = tf_region(tf_gene_row, upstream)
    out.update(tf_chrom=c, tf_start=int(tf_gene_row["start"]), tf_end=int(tf_gene_row["end"]),
               tf_region_lo=lo, tf_region_hi=hi)
    ix = np.where((res["chrom"].astype(str).values == c)
                  & (res["pos"].values >= lo) & (res["pos"].values <= hi))[0]
    masked = res["cis_masked"].values[ix].astype(bool)
    out.update(tf_gene_n_snps=int(len(ix)), tf_gene_n_masked=int(masked.sum()))
    if masked.any():
        out["tf_gene_status"] = "masked"
        return out
    p = res["p"].values[ix]
    ok = np.isfinite(p)
    ix, p = ix[ok], p[ok]
    if len(ix) == 0:
        out["tf_gene_status"] = "no_snps"
        return out
    k = int(np.argmin(p))
    j = int(ix[k])
    pmin = float(p[k])
    m_eff = m_eff_li_ji(Xc[:, ix].astype(np.float64))
    p_gene = float(-np.expm1(m_eff * np.log1p(-pmin))) if pmin < 1 else 1.0   # 1-(1-p)^M, precise for small p
    out.update(tf_gene_status="tested", tf_gene_n_snps=int(len(ix)), tf_gene_m_eff=m_eff,
               tf_gene_min_p=pmin, tf_gene_lead_snp=res["snp"].iloc[j],
               tf_gene_lead_pos=int(res["pos"].iloc[j]), tf_gene_lead_beta=float(res["beta"].iloc[j]),
               tf_gene_p=min(p_gene, 1.0), tf_gene_lead_idx=j)
    return out


def bh_qvalues(p):
    """Benjamini-Hochberg q-values; NaN stays NaN and is not counted."""
    p = np.asarray(p, dtype=float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    n = int(ok.sum())
    if n:
        pv = p[ok]
        o = np.argsort(pv)
        r = pv[o] * n / np.arange(1, n + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        qq = np.empty(n)
        qq[o] = np.minimum(r, 1.0)
        q[ok] = qq
    return q


def summarise(tf, res, info_row, tf_gene_row, Xc, upstream, loss):
    p = res["p"].values
    ok = np.isfinite(p)
    bonf = 0.05 / max(ok.sum(), 1)
    chi2 = stats.chi2.isf(np.clip(p[ok], 1e-300, 1), 1)
    row = dict(tf=tf, tf_gene_id=info_row["tf_gene_id"], tf_in_regulon=info_row["tf_in_regulon"],
               n_genes_used=info_row["n_genes_used"],
               lambda_gc=float(np.median(chi2) / 0.4549) if ok.any() else np.nan,
               n_snps_after_qc=len(res), n_snps_cis_masked=int(res["cis_masked"].sum()),
               n_snps_tested=int(ok.sum()), **loss,
               bonferroni_p=bonf, n_sig_bonferroni=int((p[ok] < bonf).sum()))
    if ok.any():
        j = int(np.nanargmin(np.where(ok, p, np.inf)))
        top = res.iloc[j]
        row.update(top_snp=top["snp"], top_chrom=str(top["chrom"]), top_pos=int(top["pos"]),
                   top_p=float(top["p"]), top_beta=float(top["beta"]), top_idx=j)
    else:
        row.update(top_snp=None, top_chrom=None, top_pos=np.nan, top_p=np.nan, top_beta=np.nan, top_idx=None)
    row["top_dist_to_tf_gene"] = np.nan
    if tf_gene_row is not None and ok.any() and str(row["top_chrom"]) == str(tf_gene_row["chrom"]):
        row["top_dist_to_tf_gene"] = max(0, tf_gene_row["start"] - row["top_pos"], row["top_pos"] - tf_gene_row["end"])
    row.update(tf_gene_test(res, tf_gene_row, Xc, upstream))
    return row


def pve_of(res, j, Xc, score):
    """Percent of the regulon-score variance explained by SNP j (marginal effect):
    beta^2 * var(dosage) / var(score)."""
    if j is None or not np.isfinite(res["beta"].iloc[j]):
        return np.nan
    vy = float(np.var(score))
    return float(min(1.0, res["beta"].iloc[j] ** 2 * float(Xc[:, j].var()) / vy) * 100) if vy > 0 else np.nan


def tf_gene_status_table(summ):
    """How many TFs could be tested, and why the others could not."""
    labels = {"tested": "tested (lowest p in TF gene reported)",
              "masked": "uninformative: TF gene cis-masked for its regulon",
              "no_snps": "uninformative: no QC-passing SNP in TF gene",
              "no_tf_gene": "uninformative: TF gene not in annotation"}
    t = summ["tf_gene_status"].value_counts().reindex(list(labels), fill_value=0).rename("n_tfs").reset_index()
    t.columns = ["status", "n_tfs"]
    t["meaning"] = t["status"].map(labels)
    t["pct_tfs"] = 100 * t["n_tfs"] / max(len(summ), 1)
    t["tfs"] = [",".join(sorted(summ.loc[summ["tf_gene_status"] == s, "tf"])) for s in t["status"]]
    return t


# --------------------------------------------------------------------------- #
# 7. figures
# --------------------------------------------------------------------------- #
def setup_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": "#c8c8c8", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "figure.dpi": 100,
    })
    return plt


def genome_axis(chrom_len, gap=2e5):
    offs, o, centers = {}, 0, []
    for c in ROMAN:
        if c in chrom_len:
            offs[c] = o
            centers.append((o + chrom_len[c] / 2, c))
            o += chrom_len[c] + gap
    return offs, o, centers


def fig_manhattan(res, tf, grow, offs, centers, path, bonf, subtitle):
    plt = setup_style()
    res = res[res["chrom"].isin(offs)]                          # nuclear chromosomes only
    x = res["pos"].values + res["chrom"].map(offs).values
    p = res["p"].values
    ok = np.isfinite(p)
    par = res["chrom"].map({c: i % 2 for i, c in enumerate(offs)}).values
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for k, col in enumerate([BLUE, BLUE_LIGHT]):
        mk = ok & (par == k)
        ax.scatter(x[mk], -np.log10(p[mk]), s=4, color=col, lw=0)
    if (~ok).any():
        ax.plot(x[~ok], np.zeros((~ok).sum()), "|", color=GREY, ms=5, alpha=0.6, label="cis-masked (not tested)")
    ax.axhline(-np.log10(bonf), color=INK2, ls="--", lw=0.8)
    ax.text(0.003, -np.log10(bonf), "Bonferroni ", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            color=INK2, fontsize=8)
    if grow is not None:
        gx = offs[grow["chrom"]] + (grow["start"] + grow["end"]) / 2
        ax.axvline(gx, color=ORANGE, lw=1.4, label=f"{tf} gene ({grow['gene_id']})")
    if ok.any():
        k = int(np.nanargmin(np.where(ok, p, np.inf)))
        ax.annotate(res["snp"].iloc[k], (x[k], -np.log10(p[k])), xytext=(6, 4), textcoords="offset points",
                    fontsize=8, color=INK)
    ax.set_xticks([c[0] for c in centers]); ax.set_xticklabels([c[1] for c in centers], fontsize=8)
    ax.set_xlim(-1e5, x.max() + 1e5)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("-log10 p"); ax.set_title(f"{tf}: regulon score GWAS", pad=20)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_locus_zoom(res, tf, grow, genes, zoom, path, bonf, region=None, status=None):
    if grow is None:
        return
    plt = setup_style()
    from matplotlib.patches import Rectangle
    c, lo, hi = grow["chrom"], grow["start"] - zoom, grow["end"] + zoom
    r = res[(res["chrom"].astype(str) == c) & (res["pos"] >= lo) & (res["pos"] <= hi)]
    if r.empty:
        return
    fig, (ax, ag) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[4, 1.2]))
    ok = r["p"].notna().values
    ax.scatter(r["pos"].values[ok] / 1e6, -np.log10(r["p"].values[ok]), s=14, color=BLUE, lw=0)
    if (~ok).any():
        ax.plot(r["pos"].values[~ok] / 1e6, np.zeros((~ok).sum()), "|", color=GREY, ms=6, label="cis-masked (not tested)")
    ax.axhline(-np.log10(bonf), color=INK2, ls="--", lw=0.8)
    rlo, rhi = region if region is not None else (grow["start"], grow["end"])
    ax.axvspan(rlo / 1e6, rhi / 1e6, color=ORANGE, alpha=0.25, lw=0, label="TF-gene test region")
    inreg = ok & (r["pos"].values >= rlo) & (r["pos"].values <= rhi)
    if inreg.any():
        ax.scatter(r["pos"].values[inreg] / 1e6, -np.log10(r["p"].values[inreg]), s=22, color=ORANGE, lw=0,
                   zorder=3, label="SNPs used by the TF-gene test")
    ax.set_ylabel("-log10 p"); ax.set_ylim(bottom=0)
    ax.set_title(f"{tf}: association near its own gene (+-{zoom // 1000} kb)", pad=20)
    if status is not None:
        ax.text(0, 1.02, f"TF-gene test: {status}", transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
    ax.legend(loc="upper right", fontsize=8)
    gr = genes[(genes["chrom"] == c) & (genes["end"] >= lo) & (genes["start"] <= hi)]
    lead = r.loc[r["p"].idxmin()] if ok.any() else None
    for g in gr.itertuples():
        y0 = 0.55 if g.strand == "+" else 0.1
        isTF = g.gene_id == grow["gene_id"]
        ag.add_patch(Rectangle((g.start / 1e6, y0), (g.end - g.start) / 1e6, 0.35,
                               color=ORANGE if isTF else GREY, lw=0))
        if isTF:
            ag.text((g.start + g.end) / 2e6, y0 + (0.45 if g.strand == "+" else -0.08),
                    g.gene_name if isinstance(g.gene_name, str) else g.gene_id, ha="center",
                    va="bottom" if g.strand == "+" else "top", fontsize=8, color=ORANGE)
    if lead is not None and len(gr):
        mid = (gr["start"] + gr["end"]) / 2
        near = gr.iloc[int(np.argmin(np.abs(mid.values - lead["pos"])))]
        ax.annotate(f"lead SNP {lead['snp']}\nnearest gene: " +
                    (near["gene_name"] if isinstance(near["gene_name"], str) else near["gene_id"]),
                    (lead["pos"] / 1e6, -np.log10(lead["p"])), xytext=(8, -4), textcoords="offset points",
                    fontsize=8, color=INK)
    ag.set_ylim(-0.1, 1.3); ag.set_yticks([]); ag.grid(False)
    ag.set_xlim(lo / 1e6, hi / 1e6)
    ag.set_xlabel(f"chromosome {c} position (Mb)")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_top_snp(tf, res, score, Xc, gmean, iso, strains, path):
    p = res["p"].values
    if not np.isfinite(p).any():
        return
    plt = setup_style()
    j = int(np.nanargmin(np.where(np.isfinite(p), p, np.inf)))
    d = Xc[:, j] + gmean[j]
    near = np.abs(d - np.round(d)) < 1e-3                       # drop mean-imputed calls
    clade = iso.loc[strains, "clade"].astype(object).where(iso.loc[strains, "clade"].notna(), "no clade")
    top = [c for c in clade.value_counts().index if c != "no clade"][:3]
    cols = {top[i]: [BLUE, ORANGE, GREEN][i] for i in range(len(top))}
    colour = np.array([cols.get(c, GREY) for c in clade.values])
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    levels = sorted(set(np.round(d[near]).astype(int)))
    for lv in levels:
        mk = near & (np.round(d) == lv)
        ax.scatter(lv + rng.uniform(-0.18, 0.18, mk.sum()), score[mk], s=14, c=colour[mk], lw=0, alpha=0.85)
        ax.hlines(np.median(score[mk]), lv - 0.3, lv + 0.3, color=INK, lw=1.6)
    for lab, col in list(cols.items()) + [("other / no clade", GREY)]:
        ax.scatter([], [], s=24, color=col, label=lab)
    ax.legend(fontsize=7, loc="best")
    ax.set_xticks(levels); ax.set_xlabel("alt-allele dosage (lead SNP)"); ax.set_ylabel("regulon score (mean z)")
    ax.set_title(f"{tf}: lead SNP {res['snp'].iloc[j]}", pad=20)
    ax.text(0, 1.02, f"p = {p[j]:.1e}, beta = {res['beta'].iloc[j]:.2f}; bars = median", transform=ax.transAxes,
            fontsize=8, color=INK2, va="bottom")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_hit_map(summ, hits, offs, centers, total, thr, path):
    plt = setup_style()
    from matplotlib.colors import LinearSegmentedColormap
    order = summ.copy()
    order["_c"] = order["tf_chrom"].map({c: i for i, c in enumerate(ROMAN)}).fillna(99)
    order = order.sort_values(["_c", "tf_start"]).reset_index(drop=True)
    n = len(order)
    cmap = LinearSegmentedColormap.from_list("seq", ["#c9defa", BLUE, "#0b3a78"])
    fig, ax = plt.subplots(figsize=(11, 1.8 + 0.22 * n))
    for c, o in offs.items():
        ax.axvline(o, color=GRID, lw=0.6)
    h = hits.copy()
    h["x"] = h["pos"] + h["chrom"].map(offs)
    ymap = {tf: i for i, tf in enumerate(order["tf"])}
    h = h[h["tf"].isin(ymap)]
    sc = None
    if len(h):
        sc = ax.scatter(h["x"], h["tf"].map(ymap), c=-np.log10(h["p"]), cmap=cmap, s=14, lw=0,
                        vmin=-np.log10(thr), vmax=max(-np.log10(h["p"].min()), -np.log10(thr) + 1))
    for i, r in order.iterrows():
        if pd.notna(r["tf_start"]):
            ax.scatter(offs[r["tf_chrom"]] + (r["tf_start"] + r["tf_end"]) / 2, i, marker="D", s=34,
                       facecolor="none", edgecolor=ORANGE, lw=1.4, zorder=3)
    ax.set_yticks(range(n)); ax.set_yticklabels(order["tf"], fontsize=7)
    ax.set_xticks([c[0] for c in centers]); ax.set_xticklabels([c[1] for c in centers], fontsize=8)
    ax.set_xlim(-1e5, total); ax.set_ylim(-0.7, n - 0.3); ax.invert_yaxis()
    ax.grid(False)
    ax.scatter([], [], marker="D", s=34, facecolor="none", edgecolor=ORANGE, lw=1.4, label="TF's own gene")
    ax.legend(loc="lower right", fontsize=8, bbox_to_anchor=(1.0, 1.0), ncol=1)
    if sc is not None:
        cb = fig.colorbar(sc, ax=ax, pad=0.01, fraction=0.025); cb.set_label("-log10 p", fontsize=8)
    ax.set_title(f"SNPs with p < {thr:g} per regulon (rows ordered by TF gene position)")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_tf_gene_qq(summ, path):
    """QQ plot of the SNP-count-corrected TF-gene p-values across tested TFs."""
    t = summ[summ["tf_gene_status"] == "tested"].dropna(subset=["tf_gene_p"]).sort_values("tf_gene_p")
    d = np.clip(t["tf_gene_p"].values, 1e-300, 1)
    n = len(d)
    if n < 3:
        return
    plt = setup_style()
    i = np.arange(1, n + 1)
    e = (i - 0.5) / n
    lo, hi = stats.beta.ppf(0.025, i, n - i + 1), stats.beta.ppf(0.975, i, n - i + 1)
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.fill_between(e, lo, hi, color=GRID, lw=0, label="95% band if no TF gene has an effect")
    ax.plot([e.min(), 1], [e.min(), 1], color=INK2, lw=0.8)
    ax.scatter(e, d, s=22, color=BLUE, lw=0, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("expected p (uniform)"); ax.set_ylabel("TF-gene p (corrected for SNP count)")
    for k, nm in enumerate(t["tf"].values[:3]):
        ax.annotate(nm, (e[k], d[k]), xytext=(5, -9), textcoords="offset points", fontsize=8, color=INK)
    n_un = int((summ["tf_gene_status"] != "tested").sum())
    ax.set_title("Do variants in the TF's own gene matter?", pad=20)
    ax.text(0, 1.02, f"{int((d < 0.05).sum())} of {n} tested TFs with p < 0.05 (expected {0.05 * n:.1f}); "
            f"{n_un} uninformative", transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_tf_gene_overview(summ, path):
    """One row per TF: -log10 TF-gene p for tested TFs; the reason for the others."""
    if summ.empty:
        return
    plt = setup_style()
    order = {"tested": 0, "masked": 1, "no_snps": 2, "no_tf_gene": 3}
    d = summ.assign(_o=summ["tf_gene_status"].map(order),
                    _p=-np.log10(np.clip(summ["tf_gene_p"].astype(float), 1e-300, 1)))
    d = d.sort_values(["_o", "_p"], ascending=[True, False]).reset_index(drop=True)
    reason = {"masked": "TF gene cis-masked", "no_snps": "no SNP in TF gene", "no_tf_gene": "TF gene not annotated"}
    fig, ax = plt.subplots(figsize=(6.2, 1.6 + 0.2 * len(d)))
    tested = d["tf_gene_status"] == "tested"
    sig = tested & (d["tf_gene_q"] < 0.05)
    ax.scatter(d.loc[tested & ~sig, "_p"], d.index[tested & ~sig], s=24, color=BLUE, lw=0, label="tested")
    ax.scatter(d.loc[sig, "_p"], d.index[sig], s=30, color=ORANGE, lw=0, label="FDR < 5%")
    xmax = max(2.0, float(d.loc[tested, "_p"].max()) if tested.any() else 2.0)
    for i, r in d[~tested].iterrows():
        ax.text(0.02 * xmax, i, reason.get(r["tf_gene_status"], r["tf_gene_status"]), va="center",
                fontsize=7, color=GREY)
    ax.axvline(-np.log10(0.05), color=INK2, ls="--", lw=0.8)
    ax.set_yticks(range(len(d))); ax.set_yticklabels(d["tf"], fontsize=7)
    ax.set_ylim(len(d) - 0.5, -0.5); ax.set_xlim(0, xmax * 1.08)
    ax.set_xlabel("-log10 TF-gene p (corrected for SNP count; dashed = 0.05)")
    ax.set_title("Lowest p in the TF's own gene, per regulon")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_hotspots(hits, genes, offs, centers, total, thr, path):
    if hits.empty:
        return
    plt = setup_style()
    bin_bp = 100_000
    h = hits.assign(bin=hits["pos"] // bin_bp)
    cnt = h.groupby(["chrom", "bin"])["tf"].nunique().reset_index(name="n_regulons")
    cnt["x"] = cnt["chrom"].map(offs) + (cnt["bin"] + 0.5) * bin_bp
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.bar(cnt["x"], cnt["n_regulons"], width=bin_bp * 0.9, color=BLUE, lw=0)
    for r in cnt[cnt["n_regulons"] >= max(3, cnt["n_regulons"].max() * 0.6)].itertuples():
        gc = genes[genes["chrom"] == r.chrom]
        mid = r.bin * bin_bp + bin_bp / 2
        if len(gc):
            near = gc.iloc[int(np.argmin(np.abs((gc["start"] + gc["end"]).values / 2 - mid)))]
            nm = near["gene_name"] if isinstance(near["gene_name"], str) else near["gene_id"]
            ax.annotate(f"{nm}", (r.x, r.n_regulons), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=7, color=INK)
    ax.set_xticks([c[0] for c in centers]); ax.set_xticklabels([c[1] for c in centers], fontsize=8)
    ax.set_xlim(-1e5, total)
    ax.set_ylabel("regulons with a hit"); ax.set_title(f"Shared loci: regulons with p < {thr:g} per 100 kb bin")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_loss(snp_loss, strain_loss, cis_df, path):
    plt = setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1]))
    for ax, t, title in [(axes[0], strain_loss, "Strains"), (axes[1], snp_loss, "SNPs (global QC)")]:
        y = np.arange(len(t))[::-1]
        ax.barh(y, t["n_remaining"], color=BLUE, height=0.6)
        for yi, (n, pl) in zip(y, zip(t["n_remaining"], t["pct_lost_vs_start"])):
            ax.text(n, yi, f" {n:,}" + (f"  (-{pl:.1f}%)" if pl > 0 else ""), va="center", fontsize=8, color=INK)
        ax.set_yticks(y); ax.set_yticklabels([s.replace(" (", "\n(") for s in t["step"]], fontsize=7)
        ax.set_xlim(0, t["n_remaining"].max() * 1.4); ax.grid(axis="y", visible=False)
        ax.set_title(title); ax.set_xlabel("remaining")
    ax = axes[2]
    ax.hist(cis_df["pct_snps_cis_masked"], bins=15, color=BLUE, lw=0)
    ax.set_xlabel("% SNPs ignored as cis"); ax.set_ylabel("regulons")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_title("Cis loss per regulon")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_lambda(summ, path):
    plt = setup_style()
    d = summ.sort_values("lambda_gc").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(5.2, 1.8 + 0.16 * len(d)))
    ax.scatter(d["lambda_gc"], range(len(d)), s=22, color=BLUE, lw=0)
    ax.axvline(1, color=INK2, lw=0.8, ls="--")
    ax.set_yticks(range(len(d))); ax.set_yticklabels(d["tf"], fontsize=7)
    ax.set_xlabel("genomic inflation lambda (1 = calibrated)"); ax.set_title("Calibration per regulon")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


# --------------------------------------------------------------------------- #
README = """# Regulon GWAS results

Generated by regulon_gwas.py on {when}.

## Folders
- `tables/`
  - `summary.csv`: one row per regulon: calibration (lambda), best SNP, TF-gene test, cis loss
  - `tf_gene_test.csv`: the TF-gene test only, one row per TF, sorted by corrected p
  - `tf_gene_status.csv`: how many TFs could be tested and why the others are uninformative
  - `cis_loss_per_regulon.csv`: % of SNPs and % of genome (bp) ignored as cis, and total genotype loss
  - `genotype_loss.csv`, `strain_loss.csv`: attrition at every filtering step (n and %)
  - `hits.csv`: all SNP-regulon pairs with p < {hit_p:g}, annotated with nearby genes
  - `shared_hits.csv`: SNPs that hit more than one regulon (candidate hubs)
  - `regulon_scores.csv`: strain-specific regulon scores (regulons x strains)
  - `regulon_info.csv`, `variance_ratio.csv`, `strains_used.txt`
- `figures/overview/`
  - `hit_map.png`: SNPs with p < {hit_p:g} per regulon against the TF's own gene (orange diamond)
  - `tf_gene_overview.png`: corrected TF-gene p per regulon, and the reason where it could not be tested
  - `tf_gene_qq.png`: TF-gene p-values of the tested TFs against the uniform expectation
  - `shared_hotspots.png`, `loss_overview.png`, `calibration_lambda.png`
- `regulons/<tf>/`: `gwas.parquet` (all SNPs, p = NaN where cis-masked), `manhattan.png`,
  `locus_zoom.png` (orange = SNPs used by the TF-gene test), `top_snp_by_clade.png`

## Definitions
- **cis-masked SNP**: inside a regulon gene or within {cis_up} bp upstream (and {cis_down} bp downstream)
  of one; removed from that regulon's test only.
- **pct_snps_cis_masked**: masked SNPs / SNPs passing QC. **pct_genome_bp_cis_masked**: merged cis
  intervals / S288C chromosome length (bp). **pct_genotype_lost_total**: 1 - tested SNPs / SNPs in G.npy.
- **TF-gene test**: in each regulon's GWAS, only the SNPs inside the gene encoding the TF
  ({tf_region}) are looked at. `tf_gene_status`:
  - `tested`: `tf_gene_min_p` = lowest p among them; `tf_gene_p` = 1 - (1 - min p)^M_eff, where
    `tf_gene_m_eff` is the effective number of independent SNPs in the gene (Li & Ji 2005; equals the
    SNP count for unlinked SNPs, ~1 for SNPs in perfect LD). `tf_gene_q` = Benjamini-Hochberg
    q-value and `tf_gene_p_bonf` = Bonferroni-adjusted p across the tested TFs.
  - `masked`: at least one SNP in the TF gene is cis-masked for this regulon (usually because the TF
    is in its own regulon). Uninformative: no p-value is reported.{keep_note}
  - `no_snps`: no QC-passing SNP in the TF gene. Uninformative.
  - `no_tf_gene`: the TF gene is not in the annotation. Uninformative.
- **tf_gene_pve_pct**: % of the regulon-score variance explained by the lead SNP in the TF gene
  (beta^2 * var(dosage) / var(score)). **top_pve_pct** is the same for the genome-wide best SNP and
  **tf_gene_pve_frac_of_top** their ratio. Single-SNP (marginal) measures.
- Model: linear mixed model, relatedness {kin}{clade}. Variance ratio (delta) estimated by {fit} under
  the null model and held fixed for all SNPs (EMMAX / P3D); see `variance_ratio.csv`.
"""


def main():
    class Fmt(argparse.RawDescriptionHelpFormatter):
        def _get_help_string(self, action):           # show defaults, but not for flags or None
            h = action.help or ""
            if action.default not in (None, False, argparse.SUPPRESS) and "%(default)" not in h:
                d = " ".join(map(str, action.default)) if isinstance(action.default, list) else action.default
                h += f" [default: {d if d != '' else 'none'}]"
            return h
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=Fmt)
    g = ap.add_argument_group("input / output")
    g.add_argument("--data", required=True, metavar="PATH", help="project folder, searched recursively for the input files")
    g.add_argument("--out", default="gwas_results", metavar="PATH", help="output folder")
    g.add_argument("--no-plots", action="store_true", help="write tables only, no figures")
    g = ap.add_argument_group("aneuploidy")
    g.add_argument("--keep-aneuploid", action="store_true",
                   help="keep aneuploid strains (default: drop them)")
    g.add_argument("--correct-aneuploidy", action="store_true",
                   help="regress each gene's log2 expression on log2(copies of its chromosome / ploidy) "
                        "and z-score the residuals; needs --keep-aneuploid")
    g = ap.add_argument_group("regulons")
    g.add_argument("--tfs", nargs="*", metavar="NAME", help="only these TFs (names from regulons.parquet); default: all")
    g.add_argument("--min-genes", type=int, default=10, metavar="N", help="skip regulons with fewer measured targets")
    g = ap.add_argument_group("expression filters")
    g.add_argument("--statuses", nargs="*", default=["present", "unannotated"], metavar="S",
                   help="gene statuses (genes.parquet) that count as measured")
    g.add_argument("--min-gene-coverage", type=float, default=0.9, metavar="F",
                   help="keep a gene only if measured in at least this share of strains")
    g = ap.add_argument_group("SNP filters (in the analysed strains)")
    g.add_argument("--max-missing", type=float, default=0.10, metavar="F", help="drop SNPs missing in more than this share of strains")
    g.add_argument("--min-maf", type=float, default=0.05, metavar="F", help="drop SNPs with a minor allele frequency below this")
    g = ap.add_argument_group("mixed model")
    g.add_argument("--covariates", nargs="*", default=[], metavar="COL",
                   help="fixed effects: columns of isolates.parquet (text -> dummies; numeric -> standardised, "
                        "no missing values, not constant), e.g. library reads")
    g.add_argument("--no-loco", action="store_true",
                   help="one kinship matrix from all SNPs instead of leave-one-chromosome-out")
    g.add_argument("--clade-kernel", action="store_true",
                   help="mix a clade co-membership matrix into the kinship matrix (weight chosen by likelihood)")
    g.add_argument("--clade-grid", type=float, nargs="*", default=[0.0, 0.1, 0.25, 0.5, 0.75], metavar="W",
                   help="clade weights tried with --clade-kernel")
    g.add_argument("--reml", action="store_true",
                   help="estimate the variance ratio by REML instead of maximum likelihood "
                        "(identical without covariates)")
    g = ap.add_argument_group("cis-masking")
    g.add_argument("--cis-upstream", type=int, default=MIN_CIS_UPSTREAM, metavar="BP",
                   help=f"bp upstream of each regulon target masked as cis (>= {MIN_CIS_UPSTREAM})")
    g.add_argument("--cis-downstream", type=int, default=0, metavar="BP",
                   help="bp downstream of each regulon target masked as cis")
    g = ap.add_argument_group("TF-gene test")
    g.add_argument("--keep-tf-locus", action="store_true",
                   help="leave the TF out of its own regulon score, so its gene is not cis-masked "
                        "and its SNPs can be tested without circularity")
    g.add_argument("--tf-upstream", type=int, default=0, metavar="BP",
                   help="bp of promoter (strand aware) added to the TF gene body for the test")
    g = ap.add_argument_group("figures")
    g.add_argument("--zoom", type=int, default=100000, metavar="BP", help="half-width of the locus zoom around the TF gene")
    g.add_argument("--hit-p", type=float, default=1e-5, metavar="P", help="p threshold for hits.csv, the hit map and hotspots")
    a = ap.parse_args()
    if a.correct_aneuploidy and not a.keep_aneuploid:
        sys.exit("--correct-aneuploidy needs --keep-aneuploid")
    if a.cis_upstream < MIN_CIS_UPSTREAM:
        sys.exit(f"--cis-upstream must be >= {MIN_CIS_UPSTREAM} bp")

    out = Path(a.out)
    tdir, odir, rdir = out / "tables", out / "figures" / "overview", out / "regulons"
    for d in (tdir, odir, rdir):
        d.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(json.dumps(vars(a), indent=2))

    strains, fam, iso, strain_loss = select_strains(a.data, keep_aneuploid=a.keep_aneuploid)
    Z, aneu_slopes = load_zscores(a.data, strains, set(a.statuses), a.min_gene_coverage,
                                  iso=iso, correct_aneuploidy=a.correct_aneuploidy)
    if len(aneu_slopes):
        aneu_slopes.to_csv(tdir / "aneuploidy_slopes.csv", index=False)
    Y, info, gene_sets = regulon_scores(a.data, Z, set(a.tfs or []), a.min_genes, drop_tf_gene=a.keep_tf_locus)
    if Y.empty:
        sys.exit("no usable regulons")
    Xc, snps, sd, gmean, snp_loss, n_snps_total = load_genotypes(a.data, strains, fam, a.max_missing, a.min_maf)
    X0 = build_covariates(iso, strains, a.covariates)
    C = build_clade_kernel(iso, strains) if a.clade_kernel else None
    if C is not None:
        log(f"clade kernel: {iso.loc[strains, 'clade'].nunique()} clades, "
            f"{int(iso.loc[strains, 'clade'].isna().sum())} strains without clade as singletons, "
            f"weights {a.clade_grid}")

    genes = pd.read_parquet(find(a.data, "gene_annotation.parquet"))
    genes["chrom"] = genes["chrom"].astype(str)
    chroms_present = [c for c in ROMAN if c in set(snps["chrom"].astype(str))]
    obs_max = snps.assign(chrom=snps["chrom"].astype(str)).groupby("chrom")["pos"].max().to_dict()
    chrom_len = {c: int(max(S288C_LEN.get(c, 0), obs_max.get(c, 0))) for c in chroms_present}
    genome_bp = sum(chrom_len.values())

    # cis intervals / masks: one per regulon (the score itself never changes)
    masks, cis_rows = {}, []
    for tf, gl in gene_sets.items():
        iv = cis_intervals(genes, gl, a.cis_upstream, a.cis_downstream)
        masks[tf] = mask_from_intervals(snps, iv)
        nm, bp = int(masks[tf].sum()), interval_bp(iv, chrom_len)
        cis_rows.append(dict(tf=tf, n_genes_used=len(gl), n_snps_after_qc=len(snps), n_snps_cis_masked=nm,
                             pct_snps_cis_masked=100 * nm / len(snps), cis_bp=bp,
                             pct_genome_bp_cis_masked=100 * bp / genome_bp,
                             n_snps_tested=len(snps) - nm,
                             pct_genotype_lost_total=100 * (1 - (len(snps) - nm) / n_snps_total)))
    cis_df = pd.DataFrame(cis_rows)
    log(f"cis-masked SNPs per regulon: median {cis_df['pct_snps_cis_masked'].median():.1f}%, "
        f"max {cis_df['pct_snps_cis_masked'].max():.1f}% (upstream {a.cis_upstream} bp, downstream {a.cis_downstream} bp)")

    log(f"variance ratio estimated by {'REML' if a.reml else 'maximum likelihood'}")
    res, fits = run_gwas(Xc, snps, sd, Y, X0, loco=not a.no_loco, C=C, clade_grid=a.clade_grid, reml=a.reml)

    # tables that do not depend on results
    Y.T.to_csv(tdir / "regulon_scores.csv")
    pd.Series(strains).to_csv(tdir / "strains_used.txt", index=False, header=False)
    fits.to_csv(tdir / "variance_ratio.csv", index=False)
    info.to_csv(tdir / "regulon_info.csv", index=False)
    snp_loss.to_csv(tdir / "genotype_loss.csv", index=False)
    strain_loss.to_csv(tdir / "strain_loss.csv", index=False)
    cis_df.to_csv(tdir / "cis_loss_per_regulon.csv", index=False)

    # per regulon: finalize, summary, locus statistics, per-regulon figures
    offs, total, centers = genome_axis(chrom_len)
    ann = find(a.data, "snp_annotation.parquet", required=False)
    rows, hit_parts = [], []
    for tf, r in res.items():
        r["chrom"] = r["chrom"].astype(str)
        r["cis_masked"] = masks[tf]
        r.loc[r["cis_masked"], ["beta", "se", "p"]] = np.nan
        (rdir / tf).mkdir(exist_ok=True)
        r.to_parquet(rdir / tf / "gwas.parquet", index=False)
        irow = info[info["tf"] == tf].iloc[0]
        gl = genes[genes["gene_id"] == irow["tf_gene_id"]]
        grow = gl.iloc[0] if len(gl) else None
        loss = cis_df[cis_df["tf"] == tf].iloc[0][["pct_snps_cis_masked", "pct_genome_bp_cis_masked",
                                                    "pct_genotype_lost_total"]].to_dict()
        row = summarise(tf, r, irow, grow, Xc, a.tf_upstream, loss)
        row["top_pve_pct"] = pve_of(r, row.pop("top_idx"), Xc, Y[tf].values)
        j = row.pop("tf_gene_lead_idx", None)
        row["tf_gene_pve_pct"] = pve_of(r, j, Xc, Y[tf].values)
        row["tf_gene_pve_frac_of_top"] = (row["tf_gene_pve_pct"] / row["top_pve_pct"]
                                          if row["top_pve_pct"] and np.isfinite(row["tf_gene_pve_pct"]) else np.nan)
        rows.append(row)
        h = r[r["p"] < a.hit_p][["snp", "chrom", "pos", "beta", "se", "p", "maf"]].copy()
        h.insert(0, "tf", tf)
        hit_parts.append(h)
        if not a.no_plots:
            sub = (f"lambda = {row['lambda_gc']:.2f}; {row['n_snps_tested']:,} SNPs tested; "
                   f"{row['pct_snps_cis_masked']:.1f}% cis-masked")
            fig_manhattan(r, tf, grow, offs, centers, rdir / tf / "manhattan.png", row["bonferroni_p"], sub)
            st = row["tf_gene_status"]
            if st == "tested":
                st = (f"lowest p = {row['tf_gene_min_p']:.2g} over {row['tf_gene_n_snps']} SNPs "
                      f"(M_eff = {row['tf_gene_m_eff']:.1f}) -> corrected p = {row['tf_gene_p']:.2g}")
            elif st == "masked":
                st = f"uninformative ({row['tf_gene_n_masked']} of {row['tf_gene_n_snps']} SNPs in the TF gene cis-masked)"
            else:
                st = f"uninformative ({st})"
            region = (row["tf_region_lo"], row["tf_region_hi"]) if grow is not None else None
            fig_locus_zoom(r, tf, grow, genes, a.zoom, rdir / tf / "locus_zoom.png", row["bonferroni_p"],
                           region=region, status=st)
            fig_top_snp(tf, r, Y[tf].values, Xc, gmean, iso, strains, rdir / tf / "top_snp_by_clade.png")
        res[tf] = r[["snp", "chrom", "pos", "p"]]            # free memory; full table is on disk
        log(f"  {tf}: results written")

    summ = pd.DataFrame(rows)
    tested = summ["tf_gene_status"] == "tested"
    n_tested = int(tested.sum())
    summ["tf_gene_q"] = bh_qvalues(summ["tf_gene_p"].where(tested))
    summ["tf_gene_p_bonf"] = np.minimum(summ["tf_gene_p"].where(tested) * max(n_tested, 1), 1.0)
    summ = summ.sort_values("top_p").reset_index(drop=True)
    summ.to_csv(tdir / "summary.csv", index=False)
    tf_cols = ["tf", "tf_gene_id", "tf_in_regulon", "tf_gene_status", "tf_chrom", "tf_region_lo", "tf_region_hi",
               "tf_gene_n_snps", "tf_gene_n_masked", "tf_gene_m_eff", "tf_gene_min_p", "tf_gene_lead_snp",
               "tf_gene_lead_pos", "tf_gene_lead_beta", "tf_gene_pve_pct", "tf_gene_p", "tf_gene_q", "tf_gene_p_bonf"]
    summ[tf_cols].sort_values(["tf_gene_p", "tf"], na_position="last").to_csv(tdir / "tf_gene_test.csv", index=False)
    status = tf_gene_status_table(summ)
    status.to_csv(tdir / "tf_gene_status.csv", index=False)
    log("TF-gene test: " + ", ".join(f"{r.n_tfs} {r.status}" for r in status.itertuples())
        + f"; {int((summ['tf_gene_q'] < 0.05).sum())} with FDR < 5%")

    hits = pd.concat(hit_parts, ignore_index=True)
    if ann is not None and len(hits):
        sa = pd.read_parquet(ann)
        sa = sa[sa["snp"].isin(set(hits["snp"]))].copy()
        name = sa["gene_name"].fillna(sa["gene_id"]).fillna("unknown gene").astype(str)
        sa["label"] = name + " (" + sa["region"].fillna("unknown region").astype(str) + ")"
        hits = hits.merge(sa.groupby("snp")["label"].apply("; ".join).rename("nearby_genes").reset_index(),
                          on="snp", how="left")
    hits.sort_values("p").to_csv(tdir / "hits.csv", index=False)
    if len(hits):
        shared = (hits.groupby("snp").agg(n_regulons=("tf", "nunique"), regulons=("tf", lambda s: ",".join(sorted(set(s)))),
                                          min_p=("p", "min"), chrom=("chrom", "first"), pos=("pos", "first"))
                  .query("n_regulons > 1").sort_values(["n_regulons", "min_p"], ascending=[False, True]))
        shared.to_csv(tdir / "shared_hits.csv")

    if not a.no_plots:
        log("overview figures ...")
        fig_hit_map(summ, hits, offs, centers, total, a.hit_p, odir / "hit_map.png")
        fig_tf_gene_overview(summ, odir / "tf_gene_overview.png")
        fig_tf_gene_qq(summ, odir / "tf_gene_qq.png")
        fig_hotspots(hits, genes, offs, centers, total, a.hit_p, odir / "shared_hotspots.png")
        fig_loss(snp_loss, strain_loss, cis_df, odir / "loss_overview.png")
        fig_lambda(summ, odir / "calibration_lambda.png")

    (out / "README.md").write_text(README.format(
        when=time.strftime("%Y-%m-%d %H:%M"), hit_p=a.hit_p, cis_up=a.cis_upstream, cis_down=a.cis_downstream,
        tf_region="gene body" + (f" plus {a.tf_upstream} bp upstream" if a.tf_upstream else ""),
        keep_note=(" Run with --keep-tf-locus: the TF gene was left out of its own regulon score and not masked."
                   if a.keep_tf_locus else " Rerun with --keep-tf-locus to leave the TF gene out of its own "
                   "score and test it."),
        kin="matrix (leave-one-chromosome-out)" if not a.no_loco else "matrix (all SNPs)",
        clade=", mixed with a clade kernel (weight chosen by likelihood)" if a.clade_kernel else "",
        fit="REML (restricted maximum likelihood)" if a.reml else "maximum likelihood"))
    log(f"done. results in {out}/")


if __name__ == "__main__":
    main()
