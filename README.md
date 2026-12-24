# R2P-MIL: Bulk-Transcriptome-Guided Hierarchical Pretraining for Image-Only Molecular Prediction in Colorectal Cancer

Official code and reproducibility repository for the IEEE Journal of Biomedical and Health Informatics (JBHI) manuscript:

> **Bulk-Transcriptome-Guided Hierarchical Pretraining for Image-Only Molecular Prediction in Colorectal Cancer**  
> Yibo Zhang, Weijun Pan, Kaixiang Sun, Yasi Zou, Heng Yang, Liang Zhao, Dexing Zhong, and Yanqing Ding

![R2P-MIL Architecture](assets/fig1_architecture.png)

## Overview

**R2P-MIL** (Region-to-Pathway Multiple-Instance Learning) organizes frozen 20x UNI2-h patch features into a spatially contextualized patch-to-region-to-slide hierarchy (`8x8` bins at `3,584` level-0 px, ~0.90 mm, with 4-band Fourier local coordinates and within-slide 4-head relative-position self-attention). During fold-local pretraining, the visual backbone is guided by:
1. **Global Slide-RNA Alignment** (`L_global`): symmetric InfoNCE (`tau = 0.1`, `B = 4`) against 1,024 inner-train HVGs.
2. **Auxiliary 20-Hallmark Pathway Readout** (`0.1 L_pathway + 0.01 L_orth`): 20 learnable prototypes supervising patient-level MSigDB Hallmark targets computed from *all measured genes* (96.2% mean coverage in TCGA; 100% in CPTAC).

All RNA encoders, slide projections, and pathway heads are discarded before downstream **image-only** fine-tuning and zero-shot external inference.

## Key Verified Results

- **Primary TCGA 5-Fold CV (`n = 344` paired, `328` MSI/TMB):** R2P-MIL achieves **0.887 ± 0.062** MSI AUROC and **0.619** continuous TMB Pearson `r` (RMSE `0.810`), outperforming WSI-only (`0.805`), ABMIL (`0.814`), TransMIL (`0.848`), Shuffled RNA (`0.806`), Visual SSL (`0.865`), and TANGLE (`0.856`).
- **3-Seed Retraining Stability (`20260715 / 20260716 / 20260717`):** R2P-MIL (`0.876 ± 0.014` MSI, `0.635 ± 0.019` TMB `r`, `0.800 ± 0.015` RMSE) achieved higher MSI AUROC and TMB Pearson `r` than WSI-only, ABMIL, and TANGLE across **3/3 seeds** with **3.8x fewer parameters** (`1.89M` vs. `7.09M`), **2.7x lower VRAM** (`3.44` vs. `9.35 GiB`), and **2.9x faster inference** (`8.57` vs. `24.95 ms/case`) than TANGLE (note: primary-seed R2P vs. TANGLE MSI paired difference is `+0.030`, adjusted 95% CI `[-0.015, +0.083]`).
- **2x2 Architecture-by-Schedule Comparisons:** R2P Region hierarchy outperformed Flat ABMIL under *both* R2P (Global-only matched `w/o Pathway`: `0.883` vs. `0.820` MSI, `0.611` vs. `0.566` TMB `r`; full R2P: `0.887` vs. `0.820`) and TANGLE (`0.870` vs. `0.856`; CPTAC MSI `0.923`, PAIP `0.952`; sole reversal: CPTAC TMB `r` `0.628` Flat vs. `0.584` R2P) schedules.
- **All-Label TCGA Data Efficiency (`+195 MSI / +174 TMB` patients per outer training fold):** Paired-only R2P-MIL (`0.887`) exceeded all-label ABMIL (`0.818`), WSI-only (`0.840`), and TransMIL (`0.854`); R2P paired pretraining + all-label fine-tuning reaches TMB `r = 0.652`, RMSE `0.795`, MSI `0.883 ± 0.043`.
- **Auxiliary Pathway Validation & Honest Boundaries:** Zero-shot Hallmark prediction reaches `r = 0.361` on held-out TCGA and `r = 0.285` on external CPTAC (highest diagonal specificity `+0.121` vs. w/o Global `+0.103` and Shuffled `-0.003`), prototypes show no collapse and track MSigDB gene-set Jaccard overlap (`rho = 0.594`), and frozen TCGA CMS1-4 macro AUROC reaches `0.822` (vs. Shuffled `0.662`). External zero-shot MSI AUROCs reach `0.897` (CPTAC), `0.945` (PAIP 2020), and `0.799 / 0.829` (SurGen SR1482/SR386) without establishing superiority over TANGLE; within-MSS continuous TMB attenuates on CPTAC, and HEST-1k spot-level spatial localization is negative (`AUC 0.472-0.505`).

## Repository Structure

```text
R2P-MIL/
├── assets/                     # Architecture schematic preview
├── manifests/                  # Locked outer 5-fold patient manifests, 20-case QC exclusions, and 35-checkpoint inner train/val/test class counts (tcga_inner_split_counts.csv)
├── src/
│   ├── wsi/                    # Fourier positional encoding & relative-position attention modules (habmil.py)
│   ├── core/                   # Core R2P-MIL model (RegionHierPathwayMIL in train_region_molecular_guided.py), fold-local RNA preprocessing (prepare_fold_local_rna.py, prepare_tcga_multimodal_step2_hallmark_hvg.py), training, fine-tuning, and routing export
│   ├── revision_experiments/   # Revision-study evaluation & ablation scripts (prefixes: 1a/1b = statistical & external audits; w2 = pathway/CMS/spatial; w3 = 2x2, batch sweep, Visual SSL, all-label, TransMIL; w4 = 3-seed, sensitivity, compute; gpu4_resource_gate.py = portable device-check shim)
│   └── figures/                # Pure-code vector figure (Figs. 1-5) and Supplementary Material table generators
├── results_summary/            # Audited CSV summaries backing Tables I–VI and S1–S11
├── requirements.txt
└── LICENSE
```

## Installation & Public Data Sources

```bash
pip install -r requirements.txt
```

All datasets are publicly available under their original repositories and access terms:
- **TCGA-COAD/READ**: Diagnostic FFPE WSIs from [NCI GDC](https://portal.gdc.cancer.gov/); PanCancer Atlas clinical/molecular labels from [cBioPortal](https://www.cbioportal.org/); official CMS1-4 labels from Synapse (`syn4978511`).
- **CPTAC-COAD**: WSIs from [TCIA](https://doi.org/10.7937/TCIA.YZWQ-ZZ63); molecular & STAR RNA-seq annotations via GDC/cBioPortal.
- **PAIP 2020**: Colorectal MSI challenge slides ([Kim et al., *Med. Image Anal.* 2023](https://doi.org/10.1016/j.media.2023.102886)).
- **SurGen**: Colorectal WSI dataset (`S-BIAD1285`, [Myles et al., 2025](https://arxiv.org/abs/2502.04946)).
- **HEST-1k**: Spatial transcriptomics benchmark ([Jaume et al., NeurIPS 2024](https://github.com/mahmoodlab/HEST)).
- **Patch Encoder & Comparators**: [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) via TRIDENT v0.3.0; [TITAN](https://github.com/mahmoodlab/TITAN) embeddings; [TANGLE](https://github.com/mahmoodlab/TANGLE).

## License

This repository is released under the MIT License (see `LICENSE`), subject to the respective access terms of the underlying public datasets and pretrained patch encoders.

## Minimal Usage & Artifact Provenance

```bash
# 1. Point DATA_ROOT to your local dataset directory containing CRC/ and add repo root to PYTHONPATH
export DATA_ROOT=/path/to/datasets
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# 2. Prepare strictly fold-local RNA HVGs and 20-Hallmark targets
python src/core/prepare_fold_local_rna.py

# 3. Primary JBHI fold-local training & evaluation entrypoint
python src/core/train_foldlocal_jbhi_models.py --method r2p --fold 0 --out_dir results/r2p_fold0
# Supported methods in train_foldlocal_jbhi_models.py:
#   --method r2p | abmil | tangle_official
# R2P-MIL ablations:
#   --method r2p --r2p_variant no_pathway
#   --method r2p --r2p_variant no_global
# Additional comparators / ablations use dedicated entrypoints in src/core/ and src/revision_experiments/:
#   WSI-only: src/core/train_jbhi_wsi_only.py
#   w/o Region: src/core/run_no_region_final_protocol.py
#   Shuffled RNA / Visual SSL / 2x2 / TransMIL / 3-seed: src/revision_experiments/
```

- **Official TANGLE Reference & Placement:** TANGLE comparators follow the official CVPR 2024 implementation (`MahmoodLab/TANGLE`, commit `266a756a2574e18baab0b56a6809b5b274d48f14`; 100 epochs, `B = 64`, `tau = 0.01`, smooth-rank checkpoint selection; requires `einops`). When running `--method tangle_official`, clone it to `${DATA_ROOT}/CRC/projects/02_tcga_multimodal_mol_guided/external_baselines/TANGLE_official_266a756/` (not required for `--method r2p` or `--method abmil`).
- **Required Local Input Files under `${DATA_ROOT}/CRC/`:** `paired_5fold.csv` (locked outer 5-fold patient manifest), `paired_wsi_rna_case_manifest.csv` (patient-to-WSI feature manifest), `tcga_crc_case_master.csv` (patient molecular endpoints), `rna_case_expression_hiseqv2_log2.tsv.gz` (TCGA HiSeqV2 log2 RNA expression), `h.all.v2023.2.Hs.symbols.gmt` (MSigDB Hallmark gene sets), `pathway_targets_paired_raw.csv`, and extracted 20x UNI2-h patch feature `.h5` files (`features`, `coords`).
- **Fig. 5C Pretraining Checkpoint Provenance:** Fold-0 R2P-MIL pretraining checkpoint (`fold0.pt`) — SHA-256 `5ecf455fb36439615420073c9ffc76edb669f289f96fd486766113a274ddb1f8`.
- **Deterministic Inner Splits, RNA Scalers & Hallmark Gene Lists:** Running `src/core/prepare_fold_local_rna.py` on `paired_5fold.csv`, `rna_case_expression_hiseqv2_log2.tsv.gz`, and `h.all.v2023.2.Hs.symbols.gmt` (MSigDB Hallmark v2023.2, SHA-256 `8ff1f036f0988c99d42cf9e5ea24d355f10b8ece5e0d4f6edf26a0458f480780`) deterministically reproduces the pretraining inner train/validation splits (`val_frac = 0.15`, `seed = 20260715 + 1009 * fold`), fold-local gene standardization parameters, 1,024 HVGs, and exact Hallmark gene intersections.
- **Scope of Released Artifacts, Verification & Checkpoint Commitment:** This lightweight repository (release tag `jbhi-revision`) provides the core model (`RegionHierPathwayMIL` in `src/core/train_region_molecular_guided.py`; Fourier/RelPos attention modules in `src/wsi/habmil.py`), core training and fold-local RNA preprocessing (`src/core/prepare_fold_local_rna.py`, `src/core/prepare_tcga_multimodal_step2_hallmark_hvg.py`), evaluation, revision-experiment (with a portable device-check shim `gpu4_resource_gate.py` preserving the original cluster signature), and figure-generation scripts, outer five-fold patient manifests, 35-checkpoint inner train/val/test class counts (`manifests/tcga_inner_split_counts.csv`), the 20-case missing-MPP QC exclusion audit (`manifests/tcga_mpp_qc_exclusion_audit.json`), and audited summary CSV artifacts (`results_summary/`). Legacy cluster job-scheduling wrappers are not bundled separately; for the Shuffled RNA negative control, RNA profiles and their corresponding pathway targets were jointly permuted within the pretraining and validation partitions separately, with permutations fixed throughout pretraining and outer-test patients excluded. Clean-environment checks verified compilation, module imports, CLI argument parsing, and a synthetic `RegionHierPathwayMIL` forward pass (full dataset retraining requires local public data files). Honoring the original manuscript commitment, binary `.pt` checkpoints and patient-level prediction files will be archived and released upon acceptance (and can be made available to editors/reviewers upon request during review), subject to source-data and model licenses.
