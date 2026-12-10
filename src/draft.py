# goal1

import data_loader
import pandas as pd

data = data_loader.Data()

# get experimental regulons: TF -> {genes}
# "annotated regulons of known TFs"
tf2genes = data.chip_regulons.groupby('tf_gene_id')['gene_id'].agg(set).to_dict()

# pseudocode: this is probably very problematic, but just as an example
regulon_score_df = a score for all target gene expressions per isolate using calc_regulon_score
tf2snp = data.snp_annotation[data.snp_annotation['gene_id'].isin(tf2genes.keys())][['snp', 'gene_id']]
snp2idx = pd.Series(data.snps.index, index=data.snps["snp"])
tf2snp["snp_idx"] = tf2snp["snp"].map(snp2idx)

G = Subset data.genotype_matrix to TF SNP rows
isolate2snp_dosage = pivot longer G so that we have 'snp', 'isolate', 'dosage' with -1 as NA # > potential speed issue
merged = merge tf2snp with isolate2snp_dosage on 'snp'
merged = merge regulon_score_df with merged on regulon_score_df['isolate']==merged['isolate'] & merged['gene_id']==regulon_score_df['TF'], keep only columns isolate, snp, dosage, TF and regulon_score
for each TF:
    tf_snps <- get SNPs in TF (snp_annotation: snp, gene_id)
    for each snp in tf_snps:
        fit regulon_score_df ~ dosage of snp + CONFOUNDERS
    FDR-correction for fitted models

calc_regulon_score: -> df['isolate', 'tf', 'regulon_score']
    df = data.expression.copy()
    df['expr_norm'] = log(data.expression['tpm'] + 1) followed by z-score norm
    For each isolate in unique data.expression['isolate']:
        res['isolate'] = isolate
        For each tf in tf2genes.keys:
            res['tf'] = tf
            get target_genes
            calculate regulon_score = sum(expr_norm of target genes in isolate) / n(target_genes)
            res['regulon_score'] = regulon_score
    return res



for tf in tf2genes.keys():
    regulon_expr_score =
    tf_snps = data.snp_annotation[data.snp_annotation['gene_id'] == tf]
    snp_idx = data.snps[data.snps['snp'].isin(tf_snps['snp'])].index
    data.genotype_matrix

# example query for if a SNP exists in an isolate, without using genotype_matrix
data.genotype[(data.genotype['isolate'] == "SACE_YDO") & (data.snps['snp'] == "XVI:928020:G:T")]

# group genes by TFs and get expression data
data.expression # isolate, gene_id, tpm
data.expression.filter

data.snp_annotation
data.genotype # isolate, snp, gene_id

# sae regulons
data.sae_regulons
