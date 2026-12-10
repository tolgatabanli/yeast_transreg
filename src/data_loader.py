from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

# Resolve relative to this file, so loading works from any working directory.
ROOT = Path(__file__).resolve().parent.parent / "data"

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


GTF_COLUMNS = ["seqname", "source", "feature", "start", "end", "score", "strand", "frame", "attribute"]


def read_gtf(path: str) -> pd.DataFrame:
    """Read a GTF into a DataFrame; the attribute column is expanded into one column per key."""
    df = pd.read_csv(path, sep="\t", comment="#", header=None, names=GTF_COLUMNS,
                     dtype={"seqname": str}, low_memory=False)
    pairs = df.pop("attribute").str.extractall(r'(\w+) "([^"]*)"')
    # Keys like "tag" can repeat within a record: keep the first occurrence.
    pairs = pairs.reset_index(level="match", drop=True).reset_index()
    attrs = pairs.drop_duplicates(["index", 0]).pivot(index="index", columns=0, values=1)
    attrs.columns.name = None
    return df.join(attrs)


class Data:
    """Lazy access to the project data: each attribute is read from disk on first use and cached.

    >>> data = Data()
    >>> data.expression          # read now
    >>> data.expression          # cached
    >>> del data.expression      # drop from memory; next access reads again
    """

    def __init__(self, raw: RawPaths | None = None, processed: ProcessedPaths | None = None):
        self.raw_paths = raw or RawPaths()
        self.paths = processed or ProcessedPaths()

    # ---- raw ----
    @cached_property
    def gtf(self) -> pd.DataFrame:
        return read_gtf(self.raw_paths.gtf)

    @cached_property
    def sae_binding_sites(self) -> pd.DataFrame:
        return pd.read_parquet(self.raw_paths.sae_binding_sites)

    @cached_property
    def chip_binding_sites(self) -> pd.DataFrame:
        return pd.read_parquet(self.raw_paths.chip_binding_sites)

    # ---- processed ----
    @cached_property
    def genes(self) -> pd.DataFrame:
        return pd.read_parquet(self.paths.genes)

    @cached_property
    def gene_annotation(self) -> pd.DataFrame:
        return pd.read_parquet(self.paths.gene_annotation)

    @cached_property
    def isolates(self) -> pd.DataFrame:
        return pd.read_parquet(self.paths.isolates)

    @cached_property
    def snps(self) -> pd.DataFrame:
        return pd.read_parquet(self.paths.snps)

    @cached_property
    def snp_annotation(self) -> pd.DataFrame:
        return pd.read_parquet(self.paths.snp_annotation)

    @cached_property
    def genotype_matrix(self) -> np.ndarray:
        """SNP x isolate int8 matrix, memory-mapped (read-only): rows follow `snps`, columns `genotype_isolates`."""
        return np.load(self.paths.genotype_matrix, mmap_mode="r")

    @cached_property
    def genotype_isolates(self) -> list[str]:
        return Path(self.paths.genotype_isolates).read_text().split()

    @cached_property
    def plink_bim(self) -> pd.DataFrame:
        return pd.read_csv(f"{self.paths.plink}.bim", sep=r"\s+", header=None,
                           names=["chrom", "snp", "cm", "pos", "a1", "a2"], dtype={"chrom": str})

    @cached_property
    def plink_fam(self) -> pd.DataFrame:
        return pd.read_csv(f"{self.paths.plink}.fam", sep=r"\s+", header=None,
                           names=["fid", "iid", "father", "mother", "sex", "phenotype"], dtype=str)

    @cached_property
    def genotype(self) -> pd.DataFrame:
        return pd.read_parquet(self.paths.genotype)

    @cached_property
    def expression(self) -> pd.DataFrame:
        return pd.read_parquet(self.paths.expression)

    @cached_property
    def sae_features(self) -> pd.DataFrame:
        return pd.read_parquet(self.paths.sae_features)

    @cached_property
    def sae_peaks(self) -> pd.DataFrame:
        return pd.read_parquet(self.paths.sae_peaks)

    @cached_property
    def sae_regulons(self) -> pd.DataFrame:
        return pd.read_parquet(self.paths.sae_regulons)

    @cached_property
    def chip_regulons(self) -> pd.DataFrame:
        return pd.read_parquet(self.paths.chip_regulons)
