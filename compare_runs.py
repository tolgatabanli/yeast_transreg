#!/usr/bin/env python3
"""Compare two or more regulon_gwas.py runs.

Reads only the output folders, runs no GWAS. Six sections:

1. overview      one row per run: strains, SNPs, calibration (lambda), how many TFs
                 reach FDR 5%, and how many of the tested TFs have p < 0.05 against
                 the number expected by chance (0.05 * tested)
2. focus TF      the TF-gene test of one TF (--tf, default yap7) in every run:
                 lowest p in the TF region, M_eff, corrected p, q
3. focus SNP     one SNP (--snp; by default the lead SNP of the focus TF in the first
                 run) in every run: effect, standard error, p
4. kinship       h2_like from variance_ratio.csv for the focus TF: the share of the
                 regulon-score variance the mixed model attributes to relatedness
5. q-values      the TFs with the lowest q in the first run, across all runs
6. hits          SNPs with p < hit_p per chromosome (needs hits.csv)

Usage
-----
    python compare_runs.py results_baseline results_all_uncorrected results_aneuploidy_corrected
    python compare_runs.py --tf abf1 run1 run2
"""
import argparse
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def read_run(run):
    d = Path(run)
    out = dict(name=d.name)
    out["tf_test"] = pd.read_csv(d / "tables" / "tf_gene_test.csv")
    out["summary"] = pd.read_csv(d / "tables" / "summary.csv")
    out["var"] = pd.read_csv(d / "tables" / "variance_ratio.csv")
    out["n_strains"] = sum(1 for line in open(d / "tables" / "strains_used.txt") if line.strip())
    f = d / "tables" / "hits.csv"
    out["hits"] = pd.read_csv(f) if f.exists() else None
    out["dir"] = d
    return out


def overview(runs):
    rows = []
    for r in runs:
        t, s = r["tf_test"], r["summary"]
        tested = t[t["tf_gene_status"] == "tested"]
        n = len(tested)
        rows.append({
            "run": r["name"],
            "strains": r["n_strains"],
            "snps_after_qc": int(s["n_snps_after_qc"].iloc[0]),
            "tfs_tested": n,
            "lambda_med": round(float(s["lambda_gc"].median()), 3),
            "lambda_min": round(float(s["lambda_gc"].min()), 3),
            "lambda_max": round(float(s["lambda_gc"].max()), 3),
            "tf_p<0.05": int((tested["tf_gene_p"] < 0.05).sum()),
            "expected": round(0.05 * n, 1),
            "tf_q<0.05": int((t["tf_gene_q"] < 0.05).sum()),
            "tf_q<0.10": int((t["tf_gene_q"] < 0.10).sum()),
            "best_tf": tested.sort_values("tf_gene_p")["tf"].iloc[0] if n else "-",
            "best_q": round(float(tested.sort_values("tf_gene_p")["tf_gene_q"].iloc[0]), 4) if n else float("nan"),
        })
    return pd.DataFrame(rows)


def focus_tf(runs, tf):
    cols = ["tf_gene_status", "tf_region_lo", "tf_region_hi", "tf_gene_n_snps",
            "tf_gene_m_eff", "tf_gene_min_p", "tf_gene_lead_snp", "tf_gene_lead_beta",
            "tf_gene_p", "tf_gene_q"]
    rows = {}
    for r in runs:
        sub = r["tf_test"][r["tf_test"]["tf"] == tf]
        rows[r["name"]] = sub.iloc[0][cols] if len(sub) else pd.Series(index=cols, dtype=object)
    return pd.DataFrame(rows)


def focus_snp(runs, tf, snp):
    rows = {}
    for r in runs:
        f = r["dir"] / "regulons" / tf / "gwas.parquet"
        if not f.exists():
            continue
        g = pd.read_parquet(f, columns=["snp", "chrom", "pos", "maf", "beta", "se", "p", "cis_masked"])
        sub = g[g["snp"] == snp]
        if not len(sub):
            rows[r["name"]] = pd.Series({"note": "SNP not in this run (QC)"})
            continue
        x = sub.iloc[0]
        rows[r["name"]] = pd.Series({
            "maf": round(float(x["maf"]), 4),
            "beta": round(float(x["beta"]), 4) if pd.notna(x["beta"]) else None,
            "se": round(float(x["se"]), 4) if pd.notna(x["se"]) else None,
            "p": float(x["p"]) if pd.notna(x["p"]) else None,
            "cis_masked": bool(x["cis_masked"]),
        })
    return pd.DataFrame(rows)


def kinship(runs, tf):
    rows = {}
    for r in runs:
        v = r["var"][r["var"]["tf"] == tf]
        rows[r["name"]] = pd.Series({
            "h2_like_median": round(float(v["h2_like"].median()), 4) if len(v) else None,
            "h2_like_min": round(float(v["h2_like"].min()), 4) if len(v) else None,
            "h2_like_max": round(float(v["h2_like"].max()), 4) if len(v) else None,
            "delta_median": round(float(v["delta"].median()), 3) if len(v) else None,
        })
    return pd.DataFrame(rows)


def qtable(runs, n_show):
    q = pd.DataFrame({r["name"]: r["tf_test"].set_index("tf")["tf_gene_q"] for r in runs})
    return q.sort_values(q.columns[0]).head(n_show).round(4)


def hit_table(runs, n_show):
    cols = {r["name"]: r["hits"]["chrom"].value_counts() for r in runs if r["hits"] is not None}
    if not cols:
        return None
    h = pd.DataFrame(cols).fillna(0).astype(int)
    return h.sort_values(list(cols)[0], ascending=False).head(n_show)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="DIR", help="output folders of regulon_gwas.py")
    ap.add_argument("--tf", default="yap7", help="TF to look at in detail [default: yap7]")
    ap.add_argument("--snp", default=None,
                    help="SNP to follow; default: the lead SNP of --tf in the first run")
    ap.add_argument("--n-show", type=int, default=10, metavar="N",
                    help="rows in the q-value and hit tables [default: 10]")
    a = ap.parse_args()

    runs = [read_run(r) for r in a.runs]

    print("\n=== 1. overview ===")
    print(overview(runs).to_string(index=False))

    print(f"\n=== 2. TF-gene test for {a.tf} ===")
    ft = focus_tf(runs, a.tf)
    print(ft.to_string())

    snp = a.snp
    if snp is None and "tf_gene_lead_snp" in ft.index:
        lead = ft.loc["tf_gene_lead_snp"].dropna()
        snp = lead.iloc[0] if len(lead) else None
    if snp:
        print(f"\n=== 3. SNP {snp} in the {a.tf} GWAS ===")
        print(focus_snp(runs, a.tf, snp).to_string())

    print(f"\n=== 4. variance attributed to relatedness, {a.tf} (h2_like over chromosomes) ===")
    print(kinship(runs, a.tf).to_string())

    print(f"\n=== 5. TF-gene q-values, {a.n_show} best in {runs[0]['name']} ===")
    print(qtable(runs, a.n_show).to_string())

    h = hit_table(runs, a.n_show)
    print("\n=== 6. hits per chromosome ===")
    print(h.to_string() if h is not None else "no hits.csv in any run")
    print()


if __name__ == "__main__":
    main()
