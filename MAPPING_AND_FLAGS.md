# Source mapping

Where each file in this repository came from.

## Core package (`tgraasp/`)

| File | Source |
|---|---|
| `models.py` / `train.py` / `datasets.py` / `TGraaspData.py` / `utils.py` / `SGWTConv.py` / `CustomFunc.py` / `sqrtm.py` / `__init__.py` | `soft_final/T-GRAASP/T-GRAASP/tgraasp/` |
| `SGWTConv_fast.py` / `train_fast.py` | `soft_final/T-GRAASP/T-GRAASP/tgraasp/` |

## Analysis (`analysis/`)

| File | Source |
|---|---|
| `dlpfc/comprehensive_eval.py` | `Rebuttle/comprehensive_eval_v4.py` |
| `alignment/*` | `Rebuttle/tmp/pipeline_code/*` |
| `gbm/plot_spatial_gene_pairs.py` | `tgraasp_kit/scripts/spatial_pair_relminmax.py` |
| `gbm/tcga_survival.py` | `tgraasp_kit/scripts/forest_12pairs.py` |
| `gbm/cellular_state_enrichment.py` | `tgraasp_kit/scripts/enrichment_nature_fig.py` |
| `gbm/gbm_spatial_corr_alpha.py` | `Rebuttle/tmp/pipeline_code/gbm_spatial_corr_alpha.py` |
| `cross_platform/*` | wrappers around `scripts/finetune.py` (dataset = slideseq / stereo / visium) |

## Figures (`figures/`)

Copied from `Rebuttle/` and `tgraasp_kit/scripts/`; see the file docstrings for the exact source.

## Tutorials (`tutorials/`)

| Notebook | Source |
|---|---|
| `01_pretrain.ipynb` | `soft_final/T-GRAASP/T-GRAASP/Pretrained.ipynb` |
| `02_finetune.ipynb` | `soft_final/T-GRAASP/T-GRAASP/finetuned.ipynb` |
| `03_gene_pair_analysis.ipynb` | rewritten (ABBA / effect_disc) |
| `05_stereo_seq.ipynb` | `SGE2/ARVGA/finetune_stereoseq_demo.ipynb` |
| `06_slide_seq.ipynb` | `ARVGA/data/slideseqv2/slideseqv2_p01.ipynb` |
| `07_visium_hd.ipynb` | `ARVGA/Visium_hd/corr_demo.ipynb` |
