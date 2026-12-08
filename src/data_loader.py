from dataclasses import dataclass

ROOT = "../data"

@dataclass
class RawPaths:
    gtf: str = f"{ROOT}/raw/R64-1-1.115.gtf.gz"                         # Ensembl R64-1-1 release 115 annotation
    sae_binding_sites: str = f"{ROOT}/raw/sae_binding_sites.parquet"    # peaks of the top 500 SAE features, cut at 10 % motif-inclusion FDR
    chip_binding_sites: str = f"{ROOT}/raw/chip_binding_sites.parquet"  # ChIP-exo (Rossi et al. 2021) peaks carrying their JASPAR motif (lfdr <= 0.1): 3,703 sites, 53 TFs

@dataclass
class ProcessedPaths:
    genes: str = f"{ROOT}/processed/genes.parquet"                      # [isolate, local_gene_id, gene_id, gene_name, pangenome_id, ...]: RNA-seq ORF -> reference gene
    gene_annotation: str = f"{ROOT}/processed/gene_annotation.parquet"  # reference genes [gene_id, gene_name, biotype, chrom, start, end, strand, atg, stop_end]
    isolates: str = f"{ROOT}/processed/isolates.parquet"                # [isolate, ploidy, aneuploid, mating_type, library, ..., clade, ecology, copies_I..XVI, has_genotypes]
    snps: str = f"{ROOT}/processed/genotypes/snps.parquet"              # [snp, chrom, start, end, pos, ref, alt, alt_freq, maf, missing], row order of G
    snp_annotation: str = f"{ROOT}/processed/genotypes/snp_annotation.parquet"  # [snp, gene_id, region, strand, dist_to_atg]
    genotype_matrix: str = f"{ROOT}/processed/genotypes/G.npy"          # int8 SNP x isolate (105,671 x 943), ALT allele count, -1 missing
    genotype_isolates: str = f"{ROOT}/processed/genotypes/isolates.txt" # column order of G
    plink: str = f"{ROOT}/processed/genotypes/snps"                     # plink 1 .bed/.bim/.fam of G (A1 = ALT)
    genotype: str = f"{ROOT}/processed/genotypes/genotype.parquet"      # per isolate, non-reference calls [isolate, chrom, start, end, snp, ref, alt, dosage, gene_id, region, dist_to_atg, ...]
    expression: str = f"{ROOT}/processed/expression.parquet"            # per isolate [isolate, gene_id, local_gene_id, tpm, count]
    sae_features: str = f"{ROOT}/processed/sae/features.parquet"        # the top 500 SAE features: rank, scores, motif, best JASPAR TF, n_kept, n_genes
    sae_peaks: str = f"{ROOT}/processed/sae/peaks.parquet"              # all peaks (top 5,000) of the top 500 features, with motif lfdr and the FDR cut
    sae_regulons: str = f"{ROOT}/processed/sae/regulons.parquet"        # SAE sites assigned to genes (site within 1,000 bp upstream of the ATG)
    chip_regulons: str = f"{ROOT}/processed/chip/regulons.parquet"      # ChIP-exo sites assigned to genes, same rule
