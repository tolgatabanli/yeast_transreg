```bash
data/
├── chip
│   └── regulons.parquet        # 'chrom', 'start', 'end', 'score', 'name', 'tf_gene_id', 'gene_id', 'gene_name', 'gene_strand', 'dist_to_atg', 'motif_id', 'motif_score', 'motif_strand', 'lfdr', 'site_id'
├── expression.parquet          # 'isolate', 'gene_id', 'local_gene_id', 'tpm', 'count'
├── gene_annotation.parquet     # 'chrom', 'start', 'end', 'strand', 'gene_id', 'gene_name', 'biotype', 'atg', 'stop_end'
├── genes.parquet               # 'isolate', 'local_gene_id', 'gene_id', 'gene_name', 'pangenome_id', 'pangenome', 'group', 'collapsed_gene_ids', 'status'
├── genotypes
│   ├── BUILD.json
│   ├── genotype.parquet        # 'isolate', 'chrom', 'start', 'end', 'snp', 'ref', 'alt', 'dosage',
       'gene_id', 'gene_name', 'strand', 'region', 'dist_to_atg'
│   ├── G.npy
│   ├── isolates.txt
│   ├── snp_annotation.parquet  # 'snp', 'gene_id', 'gene_name', 'strand', 'region', 'dist_to_atg'
│   ├── snps.bed
│   ├── snps.bim
│   ├── snps.fam
│   └── snps.parquet            # 'snp', 'chrom', 'start', 'end', 'pos', 'ref', 'alt', 'alt_freq', 'maf',
       'missing'
├── isolates.parquet            # 'isolate', 'ploidy', 'aneuploid', 'aneuploidy', 'mating_type', 'heterozygous', 'ho_deletion', 'library', 'run', 'reads', 'clade', 'subclade', 'domestication', 'ecology', 'isolation', 'geo_origin', 'continent', 'haploid', 'has_expression', 'has_genotypes', 'copies_I'...'copies_XVI'
└── sae
    ├── BUILD.json
    ├── features.parquet        # 'feature_idx', 'prio_score', 'prio_rank', 'ic_diff', 'blocky_corr', 'prop_not_repeat', 'consensus_iupac', 'motif_q_value', 'is_motif', 'best_tf', 'best_matrix_id', 'best_p', 'best_q', 'tf_gene_ids', 'n_peaks', 'n_ctrl', 'pi0_storey', 'n_kept', 'kept_fdr', 'min_activation_kept', 'n_regulon_peaks', 'n_genes'
    ├── peaks.parquet           # 'feature_idx', 'peak_number', 'chrom', 'start', 'end', 'score', 'width', 'peak_rank', 'motif_score', 'lfdr', 'p_motif', 'fdr', 'kept'
    └── regulons.parquet        # 'chrom', 'start', 'end', 'score', 'feature_idx', 'gene_id', 'gene_name', 'gene_strand', 'dist_to_atg', 'peak_number', 'peak_rank', 'motif_score', 'lfdr'
```
