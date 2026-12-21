# -*- coding: utf-8 -*-
"""allcells-G full pipeline: gene-set reconstruction -> AB+BA permutation test -> effect ranking / model merging."""
r"""
# allcells-G full pipeline (single file)

A reproducible pipeline that packages "rebuild G0/G1 gene sets with the allcells basis -> AB+BA permutation test -> effect ranking / four-model merge / pair selection -> box + scatter plots" into a runnable script. Each stage can be run on its own.

## 0. What the allcells basis is
- **PCA**: fit only on the embedding `z` of the [972 boundary nodes] (boundary results unchanged)
- **Inference**: use that PC basis to `transform` onto [all 3431 cells] (the old pipeline zeroed z_pca for non-boundary nodes,
  so it could only compute importance over the 972 boundary edges; here all 13414 edges get a real score)
- **First Ridge**: fit `x[all] -> z_pca[all]` on [all cells], yielding the 1869-dim gene coefficients for each PC
- **Permutation test**: positive samples = [all 13414 graph edges]; negative samples = 10× non-edge pairs from all-cell kNN(N)
  (the old boundary config was 972 boundary edges + pairs within boundary cells)
- **Use PC0/PC1 only** (PC2 does not participate in group building or plotting)

## 1. PC assignment for G0/G1 (consistent with the old boundary basis)
| group | P | D | PL | DL |
|---|---|---|---|---|
| G0 | PC0 | PC0 | **PC1** | PC0 |
| G1 | PC1 | PC1 | **PC0** | PC1 |
> PL is "flipped" (G0 takes PC1) —— this is not a typo: in the boundary-basis PC×PC edge-importance correlation matrix,
> `PL-PC1 ~ DL-PC0 (+0.64)`, `PL-PC1 ~ P-PC0 (+0.33)`, `DL-PC0 ~ D-PC0 (+0.77)` happen to link
> the four G0 members into one cluster; if PL is switched to PC0, the within-group mean correlation drops from +0.41 to +0.02 (see `PC_similarity_edges_*`).
Each model takes the **top500** genes of that PC (sorted by |coef| descending);
**ge2** = a gene appears in >=2 of the 4 models on that side (ge3 = >=3 times), G_union = G0 ∪ G1.

## 2. The five stages (`--stage`, default all)
| stage | what it does | main outputs |
|---|---|---|
| `g0g1` | compute the top500 of the allcells coefficients, build groups per the table above + ge2/ge3 | `G0G1_analysis_allcells/{top500/{model}/PCn.csv, coef_*.csv, G0_ge2.csv, G1_ge2.csv, G_union_ge2.csv, build_summary.txt}` |
| `perm` | for each model × {PPI,LR} run ridge(α=10)+1000 permutations -> BH-FDR | under `G0G1_{group}_{tag}_N{N}/{pair}/{model}/`: `results, significant_p0.05, significant_p0.01, samples, volcano, genePC, merged_G, summary.txt` |
| `rank` | compute `effect_all=|β|·W_all`, `effect_pos`, `effect_disc=|β|·(W_pos−W_neg)`, each descending | `{config}/{pair}/{model}/151676_pair_ranking_effect_{all,pos,disc}_{pair}.csv` |
| `merge` | four-model merge (`p<--p_max` recorded into models/n_models; keep rows with `n_models>=--min_models`) + per-model pair selection | `effect_ranking/pair_effect_disc_{config}_4models.csv`, `{config}/{pair}/{model}/151676_pair_ranking_effect_selected_{pair}.csv`, `151676_merged_G_top500x3.csv` |
| `fig` | draw box + scatter plots for the selected pairs | `{config}/{pair}/{box_paired,scatter_paired}/{model}/*.png` |

## 3. Usage
```bash
# (1) full pipeline (each model takes ~7 min for PPI, measured on this machine)
python allcellsG_pipeline.py --stage all --group all --N 250 --tag ge2ac

# (2) only rebuild the gene sets
python allcellsG_pipeline.py --stage g0g1

# (3) only produce figures (reuse the existing merged table)
python allcellsG_pipeline.py --stage fig --merged_csv .../pair_effect_disc_all_ge2ac_N250_4models.csv

# (4) smoke test: run only one model + LR
python allcellsG_pipeline.py --stage perm --models PL --pairs LR --tag smoke
```

## 4. Performance notes (pitfalls hit on this machine — do not delete)
- This machine's "first-touch memory" bandwidth is only **~40 MB/s** (2.6 GB/s once resident), so the **number of large-array allocations** is the main cost.
  Optimizations done: (1) standardization made **in-place** (saves 3 temporary 3.9 GB arrays); (2) `ridge_perm` does not copy when already float32.
- The number of BLAS threads **must be limited**, otherwise kernel-mode time explodes (measured sys time for the same matrix multiply:
  1 thread 0.7s / 4 threads 2.5s / 8 threads 12.6s / 32 threads 113.9s). Recommended launch:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
MALLOC_MMAP_THRESHOLD_=20000000000 MALLOC_TRIM_THRESHOLD_=-1 \
python allcellsG_pipeline.py --stage all --group all --N 250 --tag ge2ac
```
"""
import argparse
import json
import os
import shutil
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr, t as tdist, wilcoxon, mannwhitneyu
from scipy.stats import linregress as stats_linregress
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

# ============================================================================
# global constants
# ============================================================================
OUT = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/tmp/tmp_out/前额叶_v2"
RAW = "/home/ubuntu/sda1/qiyuan/fengyang/SGE2/raw"
RES = "/home/ubuntu/sda1/qiyuan/fengyang/soft_final/Rebuttle/tmp"
LR_FILE = f"{RES}/PPI_LR_corr/PPI_LR.txt"                      # LR candidate pairs (columns 4/5 = ligand/receptor)
PPI_FILE = "/home/ubuntu/sda1/qiyuan/fengyang/ARVGA/PPI/PPI.connect1_400.txt"   # PPI candidate edges
ANNO = f"{RES}/context_ppi/gene_symbol_id_mapping_CORRECT.csv"  # gene_symbol <-> column index (column index = HVG row order)
MARKERS = f"{OUT}/151676_markers_all_layers_sig.csv"            # marker genes (used to count hits)
MAP = {"PL": "best_model_edge_y_MT_76", "P": "best_model_edge_noy_test_76",
       "DL": "best_model_knn_y_run", "D": "best_model_knn_noy_test"}
ORDER = ["PL", "P", "DL", "D"]
ALPHA, NPERM, SEED, CHUNK = 10.0, 1000, 42, 200      # ridge α / number of permutations / random seed / permutation chunk
PCA_VAR, TOP_K, N_PC = 0.90, 500, 2                  # PCA explained-variance threshold / top genes per PC / number of PCs used
PCA_FIT = "boundary"                                 # which cells' z the PCA basis is fit on: "boundary" (default)
                                                     # or "all" (all cells, = the fit basis of the 8PC heatmap all_alledges)
NEG_POS_RATIO = 10                                   # negative samples = positive samples × 10
G0_PC = {"P": 0, "D": 0, "PL": 1, "DL": 0}           # default = the 151676 visual grouping (PL is flipped); overridden by the scenario table
G1_PC = {"P": 1, "D": 1, "PL": 0, "DL": 1}
P_THRS = [0.1, 0.05, 0.01]                           # thresholds tallied in summary.txt
LAYER_COLORS = {0: "#A8E890", 1: "#EA047E", 2: "#FF9A00", 3: "#FCE38A",
                4: "red", 5: "#00ADB5", 6: "#775F56"}
SAMPLE_ID = "151676"


# ---- dataset scenario table: switch with --sample; default 151676 => behavior identical to before the change ----
OUT_151676 = OUT
SCENARIOS = {
    "151676": {"out": OUT_151676, "sample_id": "151676",
               "map": {"PL": "best_model_edge_y_MT_76", "P": "best_model_edge_noy_test_76",
                       "DL": "best_model_knn_y_run", "D": "best_model_knn_noy_test"},
               "markers": f"{OUT_151676}/151676_markers_all_layers_sig.csv",
               # visual grouping for 76: PL flipped (PL-PC1 groups with the PC0 of the other three models, r=+0.64/+0.45)
               "g0_pc": {"P": 0, "D": 0, "PL": 1, "DL": 0},
               "g1_pc": {"P": 1, "D": 1, "PL": 0, "DL": 1},
               # the "old G" used in stage g0g1 to compare gene sets (the corrected-mapping version for 76; 151676 uses the original path)
               "compare_g": f"{OUT_151676}/G0G1_analysis_CORRECT/G_union_ge2.csv"},
    # 151673: the 4 model file names are the same family as 76 (edge_y / edge_noy / knn_y / knn_noy), mapped one-to-one by name;
    # the output directory is independent; never overwrites 76's results.
    "151673": {"out": f"{os.path.dirname(OUT_151676)}/前额叶_v2_151673", "sample_id": "151673",
               "map": {"PL": "best_model_edge_y_151673", "P": "best_model_edge_noy_151673",
                       "DL": "best_model_knn_y_151673", "D": "best_model_knn_noy_151673"},
               # 73 reuses 76's marker set (only for hit counting; the file lives in 76's output directory)
               "markers": f"{OUT_151676}/151676_markers_all_layers_sig.csv",
               # visual grouping for 73: PL is NOT flipped (in 73 PL-PC0 groups with the PC0 of the other three models, r=+0.87/+0.48/+0.41;
               # using 76's flipped version drops the separation from +0.745 to +0.164) see the boundary-fit edge-importance correlation matrix check
               "g0_pc": {"P": 0, "D": 0, "PL": 0, "DL": 0},
               "g1_pc": {"P": 1, "D": 1, "PL": 1, "DL": 1},
               # compare against 76's corrected-mapping G to check the cross-dataset gene-set overlap
               "compare_g": f"{OUT_151676}/G0G1_analysis_CORRECT/G_union_ge2.csv"},
    # ---- 4-sample shared models (151673/674/675/676 trained together, test_4sample/best_model_{PL,P,DL,D}.pkl)
    #      attribution directory is attribution_{sample}_4sample_{PL,P,DL,D}; how z is obtained: PL/P pass train_edge_index,
    #      DL/D pass None (decided by explainer_4sample_*.py, see the encode-z-convention note)
    #      grouping decided by pick_g0g1_grouping.py: both samples [do not flip PL]
    #      (151673 separation +0.231 vs −0.106; 151676 +0.042 vs −0.102, weak)
    "151673_4sample": {"out": f"{os.path.dirname(OUT_151676)}/前额叶_v2_151673_4sample",
                       "sample_id": "151673",
                       "map": {"PL": "4sample_PL", "P": "4sample_P",
                               "DL": "4sample_DL", "D": "4sample_D"},
                       "markers": f"{OUT_151676}/151676_markers_all_layers_sig.csv",
                       "g0_pc": {"PL": 0, "P": 0, "DL": 0, "D": 0},
                       "g1_pc": {"PL": 1, "P": 1, "DL": 1, "D": 1},
                       "compare_g": f"{OUT_151676}/G0G1_analysis_CORRECT/G_union_ge2.csv"},
    "151676_4sample": {"out": f"{os.path.dirname(OUT_151676)}/前额叶_v2_151676_4sample",
                       "sample_id": "151676",
                       "map": {"PL": "4sample_PL", "P": "4sample_P",
                               "DL": "4sample_DL", "D": "4sample_D"},
                       "markers": f"{OUT_151676}/151676_markers_all_layers_sig.csv",
                       "g0_pc": {"PL": 0, "P": 0, "DL": 0, "D": 0},
                       "g1_pc": {"PL": 1, "P": 1, "DL": 1, "D": 1},
                       "compare_g": f"{OUT_151676}/G0G1_analysis_CORRECT/G_union_ge2.csv"},
    # ---- 4-sample shared models v2 (2026-09-25 archive; DL/D retrained, md5 in
    #      tmp/test_4sample/archive/v2_20260925/VERSION.txt). Attribution directory attribution_{sample}_4sample_v2_*,
    #      model weights pinned to the archived copy (so the training script cannot overwrite them mid-run). Grouping decided by pick_g0g1_grouping.py:
    #      both samples [do not flip PL] (151673 +0.303 vs −0.154; 151676 +0.043 vs −0.059)
    "151673_4sample_v2": {"out": f"{os.path.dirname(OUT_151676)}/前额叶_v2_151673_4sample_v2",
                          "sample_id": "151673",
                          "map": {"PL": "4sample_v2_PL", "P": "4sample_v2_P",
                                  "DL": "4sample_v2_DL", "D": "4sample_v2_D"},
                          "markers": f"{OUT_151676}/151676_markers_all_layers_sig.csv",
                          "g0_pc": {"PL": 0, "P": 0, "DL": 0, "D": 0},
                          "g1_pc": {"PL": 1, "P": 1, "DL": 1, "D": 1},
                          "compare_g": f"{OUT_151676}/G0G1_analysis_CORRECT/G_union_ge2.csv"},
    "151676_4sample_v2": {"out": f"{os.path.dirname(OUT_151676)}/前额叶_v2_151676_4sample_v2",
                          "sample_id": "151676",
                          "map": {"PL": "4sample_v2_PL", "P": "4sample_v2_P",
                                  "DL": "4sample_v2_DL", "D": "4sample_v2_D"},
                          "markers": f"{OUT_151676}/151676_markers_all_layers_sig.csv",
                          "g0_pc": {"PL": 0, "P": 0, "DL": 0, "D": 0},
                          "g1_pc": {"PL": 1, "P": 1, "DL": 1, "D": 1},
                          "compare_g": f"{OUT_151676}/G0G1_analysis_CORRECT/G_union_ge2.csv"},
    # ---- single-sample models round 2 (2026-09-27 archive: tmp/test_151673/archive/single_v2_20260927/,
    #      pkl named directly best_model_{PL,P,DL,D}_{151673,151676}; encoding rule same as before: PL/P pass
    #      train_edge_index, DL/D pass None). Grouping decided by pick_g0g1_grouping.py (allcells fit):
    #      both samples [do not flip PL] (151673 +0.278 vs −0.219; 151676 +0.536 vs −0.069)
    "151673_single_v2": {"out": f"{os.path.dirname(OUT_151676)}/前额叶_v2_151673_single_v2",
                         "sample_id": "151673",
                         "map": {"PL": "single_v2_PL", "P": "single_v2_P",
                                 "DL": "single_v2_DL", "D": "single_v2_D"},
                         "markers": f"{OUT_151676}/151676_markers_all_layers_sig.csv",
                         "g0_pc": {"PL": 0, "P": 0, "DL": 0, "D": 0},
                         "g1_pc": {"PL": 1, "P": 1, "DL": 1, "D": 1},
                         "compare_g": f"{OUT_151676}/G0G1_analysis_CORRECT/G_union_ge2.csv"},
    "151676_single_v2": {"out": f"{os.path.dirname(OUT_151676)}/前额叶_v2_151676_single_v2",
                         "sample_id": "151676",
                         "map": {"PL": "single_v2_PL", "P": "single_v2_P",
                                 "DL": "single_v2_DL", "D": "single_v2_D"},
                         "markers": f"{OUT_151676}/151676_markers_all_layers_sig.csv",
                         "g0_pc": {"PL": 0, "P": 0, "DL": 0, "D": 0},
                         "g1_pc": {"PL": 1, "P": 1, "DL": 1, "D": 1},
                         "compare_g": f"{OUT_151676}/G0G1_analysis_CORRECT/G_union_ge2.csv"},
    # ---- same models and grouping as single_v2, but the PCA basis for building G0/G1 is switched to [fit on all cells]
    #      (= the fit basis of the 8PC heatmap PC_similarity_edges_all_alledges; under this basis both samples' cluster
    #      consistency is 1.000 with separation 0.657/0.821, the highest of any basis; grouping likewise makes PL:PC0 -> G0)
    "151673_single_v2_pcaall": {"out": f"{os.path.dirname(OUT_151676)}/前额叶_v2_151673_single_v2_pcaall",
                                "sample_id": "151673",
                                "map": {"PL": "single_v2_PL", "P": "single_v2_P",
                                        "DL": "single_v2_DL", "D": "single_v2_D"},
                                "pca_fit": "all",
                                "markers": f"{OUT_151676}/151676_markers_all_layers_sig.csv",
                                "g0_pc": {"PL": 0, "P": 0, "DL": 0, "D": 0},
                                "g1_pc": {"PL": 1, "P": 1, "DL": 1, "D": 1},
                                "compare_g": f"{OUT_151676}/G0G1_analysis_CORRECT/G_union_ge2.csv"},
    "151676_single_v2_pcaall": {"out": f"{os.path.dirname(OUT_151676)}/前额叶_v2_151676_single_v2_pcaall",
                                "sample_id": "151676",
                                "map": {"PL": "single_v2_PL", "P": "single_v2_P",
                                        "DL": "single_v2_DL", "D": "single_v2_D"},
                                "pca_fit": "all",
                                "markers": f"{OUT_151676}/151676_markers_all_layers_sig.csv",
                                "g0_pc": {"PL": 0, "P": 0, "DL": 0, "D": 0},
                                "g1_pc": {"PL": 1, "P": 1, "DL": 1, "D": 1},
                                "compare_g": f"{OUT_151676}/G0G1_analysis_CORRECT/G_union_ge2.csv"},
    # ---- 151675: the third independent sample (models best_model_{PL,P,DL,D}_151675.pkl, archived together on 2026-09-27 to
    #      tmp/test_151673/archive/single_v2_20260927/). Grouping likewise decided by the 8PC heatmap all_alledges basis.
    "151675_single_v2_pcaall": {"out": f"{os.path.dirname(OUT_151676)}/前额叶_v2_151675_single_v2_pcaall",
                                "sample_id": "151675",
                                "map": {"PL": "single_v2_PL", "P": "single_v2_P",
                                        "DL": "single_v2_DL", "D": "single_v2_D"},
                                "pca_fit": "all",
                                "markers": f"{OUT_151676}/151676_markers_all_layers_sig.csv",
                                "g0_pc": {"PL": 0, "P": 0, "DL": 0, "D": 0},
                                "g1_pc": {"PL": 1, "P": 1, "DL": 1, "D": 1},
                                "compare_g": f"{OUT_151676}/G0G1_analysis_CORRECT/G_union_ge2.csv"},
    # ---- 4-sample shared models v3 (2026-09-28 rerun; weights = 4-sample shared weights, md5 identical to the v2 archive copy:
    #      test_4sample/archive/v2_20260925/best_model_{PL,P,DL,D}.pkl. The "v3" in the name is just a marker for "the new round",
    #      attribution directory attribution_{sample}_4sample_v3_{PL,P,DL,D}, generated by explainer_4sample_v3_*.py.
    #      Basis same as _single_v2_pcaall: PCA basis fit on [all cells] (pca_fit="all").
    #      All three samples are covered (151675 is the newly added 4-sample attribution for this round).
    #      ⚠ grouping G0_PC/G1_PC to be backfilled after visual confirmation —— the two fit bases disagree:
    #         fit=all (computed on boundary edges): 73 not flipped −0.013/−0.031 (both ≈0); 75 flipped +0.481/+0.024; 76 flipped +0.337/−0.005
    #         fit=allcells        : 73 not flipped +0.313/−0.157; 75 not flipped +0.106/−0.040; 76 not flipped +0.048/−0.054
    #         decision criteria in tmp_scripts/_g0g1_grouping/4sample_v3/grouping_decision.log
    "151673_4sample_v3": {"out": f"{os.path.dirname(OUT_151676)}/前额叶_v2_151673_4sample_v3",
                          "sample_id": "151673",
                          "map": {"PL": "4sample_v3_PL", "P": "4sample_v3_P",
                                  "DL": "4sample_v3_DL", "D": "4sample_v3_D"},
                          "markers": f"{OUT_151676}/151676_markers_all_layers_sig.csv",
                          "g0_pc": {"PL": 0, "P": 0, "DL": 0, "D": 1},   # 2026-09-28 user determined by eye from the allcells 8PC heatmap
                          "g1_pc": {"PL": 1, "P": 1, "DL": 1, "D": 0},
                          "compare_g": f"{OUT_151676}/G0G1_analysis_CORRECT/G_union_ge2.csv"},
    # 151674: the 4th sample of the 4-sample training set; its data lives in SGE2/raw (151674_hvg_counts/truth/position.txt,
    #      1869 genes, order identical to 73/75/76). Attribution attribution_151674_4sample_v3_*, weights same as the 4-sample shared weights.
    "151674_4sample_v3": {"out": f"{os.path.dirname(OUT_151676)}/前额叶_v2_151674_4sample_v3",
                          "sample_id": "151674",
                          "map": {"PL": "4sample_v3_PL", "P": "4sample_v3_P",
                                  "DL": "4sample_v3_DL", "D": "4sample_v3_D"},
                          "markers": f"{OUT_151676}/151676_markers_all_layers_sig.csv",
                          "g0_pc": {"PL": 0, "P": 0, "DL": 0, "D": 1},   # 2026-09-28 user determined by eye from the allcells 8PC heatmap
                          "g1_pc": {"PL": 1, "P": 1, "DL": 1, "D": 0},
                          "compare_g": f"{OUT_151676}/G0G1_analysis_CORRECT/G_union_ge2.csv"},
    "151675_4sample_v3": {"out": f"{os.path.dirname(OUT_151676)}/前额叶_v2_151675_4sample_v3",
                          "sample_id": "151675",
                          "map": {"PL": "4sample_v3_PL", "P": "4sample_v3_P",
                                  "DL": "4sample_v3_DL", "D": "4sample_v3_D"},
                          "markers": f"{OUT_151676}/151676_markers_all_layers_sig.csv",
                          "g0_pc": {"PL": 0, "P": 1, "DL": 0, "D": 1},   # 2026-09-28 user determined by eye from the allcells 8PC heatmap
                          "g1_pc": {"PL": 1, "P": 0, "DL": 1, "D": 0},
                          "compare_g": f"{OUT_151676}/G0G1_analysis_CORRECT/G_union_ge2.csv"},
    "151676_4sample_v3": {"out": f"{os.path.dirname(OUT_151676)}/前额叶_v2_151676_4sample_v3",
                          "sample_id": "151676",
                          "map": {"PL": "4sample_v3_PL", "P": "4sample_v3_P",
                                  "DL": "4sample_v3_DL", "D": "4sample_v3_D"},
                          "markers": f"{OUT_151676}/151676_markers_all_layers_sig.csv",
                          "g0_pc": {"PL": 0, "P": 1, "DL": 0, "D": 1},   # 2026-09-28 user determined by eye from the allcells 8PC heatmap
                          "g1_pc": {"PL": 1, "P": 0, "DL": 1, "D": 0},
                          "compare_g": f"{OUT_151676}/G0G1_analysis_CORRECT/G_union_ge2.csv"},
    # ---- [reproducibility control] a second independent rerun of 151675_4sample_v3 (2026-09-28). Identical to 151675_4sample_v3
    #      except for the attribution output directory (attribution_151675_4sample_v3_1_*), used to quantify
    #      "does rerunning the same script with the same weights change the heatmap results". Conclusion: DL/D reproducible
    #      (max|Δ|=8e-6 after alignment), PL/P not reproducible (z max|Δ|≈1.5) —— root cause: dropout_edge in conv.forward
    #      in the explainer is not controlled by eval (T-GRAASP/scripts/CustomFunc.py:45).
    #      This is a diagnostic scenario; once confirmed it can be deleted together with attribution_151675_4sample_v3_1_*.
    "151675_4sample_v3_1": {"out": f"{os.path.dirname(OUT_151676)}/前额叶_v2_151675_4sample_v3_1",
                            "sample_id": "151675",
                            "map": {"PL": "4sample_v3_1_PL", "P": "4sample_v3_1_P",
                                    "DL": "4sample_v3_1_DL", "D": "4sample_v3_1_D"},
                            "markers": f"{OUT_151676}/151676_markers_all_layers_sig.csv",
                            "g0_pc": {"PL": 0, "P": 0, "DL": 0, "D": 0},   # 2026-09-28 user determined by eye from the allcells 8PC heatmap
                            "g1_pc": {"PL": 1, "P": 1, "DL": 1, "D": 1},
                            "compare_g": f"{OUT_151676}/G0G1_analysis_CORRECT/G_union_ge2.csv"},
}

SCEN = {}          # the currently active scenario dict (filled by apply_scenario; empty when not called => each falls back to the 151676 path)


def apply_scenario(sample):
    """Switch global config by dataset (OUT / SAMPLE_ID / MAP / MARKERS / G0_PC / G1_PC).

    151676 is the default; behavior is identical to before the change.
    """
    global OUT, SAMPLE_ID, MAP, MARKERS, G0_PC, G1_PC, PCA_FIT, SCEN
    if sample not in SCENARIOS:
        raise SystemExit(f"unknown dataset {sample}; options: {sorted(SCENARIOS)}")
    c = SCENARIOS[sample]
    OUT, SAMPLE_ID, MAP, MARKERS = c["out"], c["sample_id"], c["map"], c["markers"]
    G0_PC, G1_PC = dict(c["g0_pc"]), dict(c["g1_pc"])
    PCA_FIT = c.get("pca_fit", "boundary")          # default = original basis (fit on boundary nodes); behavior unchanged
    SCEN = c
    print(f"[scenario] sample={SAMPLE_ID}  OUT={OUT}")
    print(f"[scenario] MAP={MAP}")
    print(f"[scenario] MARKERS={MARKERS}")
    print(f"[scenario] G0_PC={G0_PC}  G1_PC={G1_PC}  PCA_FIT={PCA_FIT}")
    return c


# ============================================================================
# common utilities
# ============================================================================
def clean(c):
    """Strip quotes and whitespace from column names/strings (the source files are double-quoted)."""
    return str(c).strip().strip('"').strip("'")


def sym2id_map():
    """Gene symbol (uppercase) -> expression matrix column index. The column index is determined by the row order of 151676_hvg_counts.txt (not alphabetical)."""
    return {str(r.gene_symbol).upper().strip(): int(r.gene_id)
            for _, r in pd.read_csv(ANNO).iterrows()}


def id2sym_map():
    """Column index -> gene symbol (inverse table)."""
    return {v: k for k, v in sym2id_map().items()}


# ============================================================================
# context loading
# ============================================================================
def load_ctx(model):
    """Read one model's analysis context.

    Returns
    -------
    x : [3431, 1869] float32   expression, log1p then normalized to [0,1] (consistent with the old pipeline)
    z : [3431, 16]  float64    GNN encoder embedding (PCA input for the first Ridge, source of the permutation-test y)
    u, v : [13414]  int64      the two endpoints of the graph edges (each model's pos_edge_index differs!)
    labels : [3431] float      the layer of each cell (used to determine boundary edges/nodes and to color by layer)
    coords : [3431, 2] float   spatial coordinates (x/y already swapped, consistent with the old figures)
    """
    idir = os.path.join(os.path.dirname(OUT), f"attribution_{SAMPLE_ID}_{model}")
    x = np.load(f"{idir}/node_input_x_run1_epoch1.npy").astype(np.float64)
    z = np.load(f"{idir}/node_embedding_z_run1_epoch1.npy").astype(np.float64)
    ei = np.load(f"{idir}/pos_edge_index_run1_epoch1.npy").astype(np.int64)
    x = np.log1p(x)
    x = (x - x.min()) / (x.max() - x.min() + 1e-12)
    tr = pd.read_csv(f"{RAW}/{SAMPLE_ID}_truth.txt", sep=" ", header=0, index_col=0)
    tr.columns = [clean(c) for c in tr.columns]
    layer = pd.to_numeric(tr["layer"], errors="coerce").to_numpy(dtype=float)
    valid = ~np.isnan(layer)
    if valid.sum() != x.shape[0]:                     # fallback: when the node count differs from the valid cell count, truncate to the first N
        valid = np.zeros(len(layer), dtype=bool); valid[:x.shape[0]] = True
    labels = layer[valid].astype(float)
    pos = pd.read_csv(f"{RAW}/{SAMPLE_ID}_position.txt", sep=" ", header=0, index_col=0)
    coords = pos.iloc[:, [4, 5]].to_numpy(dtype=float)[valid][:, [1, 0]]
    return x, z, ei[0], ei[1], labels, coords


def boundary_of(u, v, labels):
    """Boundary edges (the two endpoints have different layers) and the boundary node set. 972 edges / 972 nodes."""
    bm = labels[u] != labels[v]
    bnodes = np.unique(np.concatenate([u[bm], v[bm]])) if bm.sum() else np.array([], dtype=int)
    return bm, bnodes


def load_pairs(pair_type):
    """Read candidate gene pairs and [symmetrically deduplicate] them (AB and BA are the same pair).

    LR  : columns 4/5 of PPI_LR.txt (ligand/receptor)
    PPI : the last two columns of PPI.connect1_400.txt
    Returns columns A, B (uppercase gene symbols), with empty/NaN removed and deduplicated by "sorted A||B".
    """
    if pair_type == "LR":
        lr = pd.read_csv(LR_FILE, sep=r"\s+", engine="python")
        lr.columns = [clean(c) for c in lr.columns]
        df = pd.DataFrame({"A": lr.V4.map(lambda s: clean(s).upper()),
                           "B": lr.V5.map(lambda s: clean(s).upper())})
    else:
        p = pd.read_csv(PPI_FILE, header=None, sep=r"\s+")
        df = pd.DataFrame({"A": p.iloc[:, -2].map(lambda s: clean(s).upper()),
                           "B": p.iloc[:, -1].map(lambda s: clean(s).upper())})
    df = df[(df.A != "") & (df.B != "") & (df.A != "NAN") & (df.B != "NAN")]
    k = df.apply(lambda r: "||".join(sorted([r.A, r.B])), axis=1)
    return df[~k.duplicated()].reset_index(drop=True)


def pairs_in_G(pair_type, G, s2i):
    """Candidate pairs ∩ gene set G, mapped to column indices. Returns a DataFrame with Aid/Bid."""
    pairs = load_pairs(pair_type)
    pairs = pairs[pairs.A.isin(G) & pairs.B.isin(G)].reset_index(drop=True)
    pairs["Aid"] = pairs.A.map(s2i); pairs["Bid"] = pairs.B.map(s2i)
    return pairs.dropna().astype({"Aid": int, "Bid": int}).reset_index(drop=True)


# ============================================================================
# stage 1: rebuild G0 / G1 / G with the allcells basis
# ============================================================================
def allcells_pc_coef(model, alpha=ALPHA, pca_var=PCA_VAR, fit=None):
    """First Ridge under the allcells basis: returns (coef[k,1869], PCA object, number of cells the PCA was fit on, total cell count).

    Steps: fit PCA on [the z of the cells specified by fit] -> transform onto [all cells]
           -> fit Ridge(α) on all cells for x[all] -> z_pca[all]

    fit:
      "boundary" (default): fit PCA on [boundary nodes] (original basis, consistent with old results)
      "all"               : fit PCA on [all cells] (= the fit basis of the 8PC heatmap PC_similarity_edges_all_alledges)
    """
    if fit is None:
        fit = PCA_FIT
    x, z, u, v, labels, coords = load_ctx(model)
    _, bnodes = boundary_of(u, v, labels)
    pca = PCA(n_components=pca_var, random_state=0)
    if fit == "all":
        pca.fit(z)                            # all cells
        n_fit = z.shape[0]
    else:
        pca.fit(z[bnodes])                    # fit only on boundary nodes
        n_fit = len(bnodes)
    zp = pca.transform(z)                     # all cells get PC scores (this is the key difference from the boundary basis)
    pipe = make_pipeline(StandardScaler(with_mean=True, with_std=True),
                         Ridge(alpha=alpha, random_state=0))
    pipe.fit(x, zp)                           # the Ridge is also inferred on all cells
    coef = pipe.named_steps["ridge"].coef_
    if coef.ndim == 1:
        coef = coef[np.newaxis, :]
    return coef, pca, n_fit, x.shape[0]


def stage_g0g1(args):
    """Stage 1: compute the top500 per model per PC -> build groups per G0_PC/G1_PC -> ge2/ge3 union.

    Output directory (default {OUT}/G0G1_analysis_allcells):
      top500/{model}/PC0.csv, PC1.csv(, PC2.csv)   # gene, abs_coef, column
      coef_{model}.csv                             # full coefficient matrix PC × 1869; reproduces any top-N
      G0_ge2.csv / G1_ge2.csv / G_union_ge2.csv (ge3 likewise)
      build_summary.txt                            # per-model PCA/Ridge parameters + intersection with the old G
    """
    dst = args.gdir_out
    os.makedirs(f"{dst}/top500", exist_ok=True)
    i2s = id2sym_map()
    lines, sets_g0, sets_g1 = [], {}, {}
    for ab in ORDER:
        model = MAP[ab]
        coef, pca, n_b, n_cell = allcells_pc_coef(model)
        k = coef.shape[0]
        os.makedirs(f"{dst}/top500/{model}", exist_ok=True)
        pd.DataFrame(coef, index=[f"PC{i}" for i in range(k)],
                     columns=[f"g{i}" for i in range(coef.shape[1])]).to_csv(f"{dst}/coef_{model}.csv")
        msg = (f"{ab} ({model}): PCA nodes {n_b} -> transform {n_cell} cells;"
               f"Ridge fit on {n_cell} cells; k={k}; explained variance={pca.explained_variance_ratio_.sum():.4f}")
        print("  " + msg); lines.append(msg)
        for pc in range(min(args.n_pc_save, k)):
            order = np.argsort(-np.abs(coef[pc]))
            genes, cols, absc = [], [], []
            for gid in order[:args.topk_gene]:
                sym = i2s.get(int(gid))
                if sym is None or sym.startswith("UNKNOWN"):
                    continue
                genes.append(sym); cols.append(int(gid)); absc.append(float(abs(coef[pc][gid])))
            pd.DataFrame({"gene": genes, "abs_coef": absc, "column": cols}).to_csv(
                f"{dst}/top500/{model}/PC{pc}.csv", index=False)
        sets_g0[ab] = set(pd.read_csv(f"{dst}/top500/{model}/PC{G0_PC[ab]}.csv")["gene"])
        sets_g1[ab] = set(pd.read_csv(f"{dst}/top500/{model}/PC{G1_PC[ab]}.csv")["gene"])

    for thr in (2, 3):
        for tag, sets in (("G0", sets_g0), ("G1", sets_g1)):
            c = Counter()
            for s in sets.values():
                for g in s:
                    c[g] += 1
            pd.Series(sorted({g for g, n in c.items() if n >= thr}), name="gene").to_csv(
                f"{dst}/{tag}_ge{thr}.csv", index=False)
        u2 = sorted(set(pd.read_csv(f"{dst}/G0_ge{thr}.csv")["gene"]) |
                    set(pd.read_csv(f"{dst}/G1_ge{thr}.csv")["gene"]))
        pd.Series(u2, name="gene").to_csv(f"{dst}/G_union_ge{thr}.csv", index=False)
        print(f"  ge{thr}: |G0|={len(pd.read_csv(f'{dst}/G0_ge{thr}.csv'))} "
              f"|G1|={len(pd.read_csv(f'{dst}/G1_ge{thr}.csv'))} |G_union|={len(u2)}")

    old_f = SCEN.get("compare_g") or f"{OUT}/G0G1_analysis_CORRECT/G_union_ge2.csv"
    if os.path.exists(old_f):
        old = set(pd.read_csv(old_f)["gene"].map(lambda s: str(s).upper().strip()))
        new = set(pd.read_csv(f"{dst}/G_union_ge2.csv")["gene"].map(lambda s: str(s).upper().strip()))
        line = (f"intersection with the old boundary-basis G_union_ge2 ({len(old)} genes): {len(old & new)}, "
                f"Jaccard={len(old & new)/len(old | new):.3f}, new {len(new-old)}, lost {len(old-new)}")
        print("  " + line); lines.append(line)
    head = (f"allcells-basis G0/G1 PC contributed by each model: "
            f"G0={{{', '.join(f'{a}:PC{G0_PC[a]}' for a in ORDER)}}}  "
            f"G1={{{', '.join(f'{a}:PC{G1_PC[a]}' for a in ORDER)}}}"
            f"   | PCA fit basis = {PCA_FIT}\n")
    open(f"{dst}/build_summary.txt", "w").write(head + "\n".join(lines) + "\n")
    print(f"  → {dst}")


# ============================================================================
# stage 2: permutation test (ridge + permutation)
# ============================================================================
def build_samples(group, N, z, u, v, labels, coords, rng):
    """Construct positive/negative sample cell pairs.

    group="all"      : positive samples = all graph edges (13414); negative pool = kNN(N) non-edge pairs over all cells
    group="boundary" : positive samples = 972 boundary edges; negative pool = pairs only within the 972 boundary cells
    negative sample count = positive sample count × NEG_POS_RATIO(10).

    Returns uu, vv (the two endpoints of each sample), y=σ(zᵤᵀzᵥ), y_binary, n_pos, n_neg, candidate pool size
    """
    if group == "boundary":
        bm = labels[u] != labels[v]
        pos_u, pos_v = u[bm], v[bm]
        pool = np.unique(np.concatenate([pos_u, pos_v]))
    else:
        pos_u, pos_v = u, v
        pool = np.arange(z.shape[0])
    eset = set()                                     # edges already in the graph; negative samples must exclude them
    for a, b in zip(u.tolist(), v.tolist()):
        eset.add((a, b) if a < b else (b, a))
    tree = cKDTree(coords[pool]); k = min(N, len(pool) - 1)
    _, nn = tree.query(coords[pool], k=k + 1)
    cand = set()
    for i in range(len(pool)):
        for j in nn[i][1:]:
            gi, gj = int(pool[i]), int(pool[j])
            key = (gi, gj) if gi < gj else (gj, gi)
            if key not in eset:
                cand.add(key)
    cand = sorted(cand)
    n_pos = len(pos_u); n_neg = n_pos * NEG_POS_RATIO
    sel = rng.choice(len(cand), size=n_neg, replace=len(cand) < n_neg)
    nu = np.array([cand[i][0] for i in sel]); nv = np.array([cand[i][1] for i in sel])
    sp = expit(np.sum(z[pos_u] * z[pos_v], axis=1))
    sn = expit(np.sum(z[nu] * z[nv], axis=1))
    uu = np.concatenate([pos_u, nu]); vv = np.concatenate([pos_v, nv])
    y = np.concatenate([sp, sn])
    yb = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
    return uu, vv, y, yb, n_pos, n_neg, len(cand)


def ridge_perm(Xs, y, alpha=ALPHA, B=NPERM, seed=SEED):
    """Multivariate Ridge + permutation test (fit all F gene pairs at once, yielding each pair's partial effect and permutation p).

        β = (XᵀX + αI)⁻¹ Xᵀ y_c          (y_c is y after mean-centering)
        p = (1 + #{|β_perm| >= |β|}) / (B + 1)     <- hence the minimum p is 1/(B+1)=0.000999

    When Xs is already float32 it is not copied (saves one 3.9 GB allocation; this machine is extremely slow on page faults).
    Returns (β, p, R²).
    """
    if Xs.dtype != np.float32:
        Xs = Xs.astype(np.float32)
    n, F = Xs.shape
    yc = (y - y.mean()).astype(np.float32)
    A_ = Xs.T @ Xs + alpha * np.eye(F, dtype=np.float32)
    cA, low = cho_factor(A_, lower=True)
    b = cho_solve((cA, low), Xs.T @ yc).astype(np.float64)
    yp = Xs @ b
    sst = float(np.dot(yc, yc)); rss = float(np.dot(yc - yp, yc - yp))
    r2 = 1 - rss / sst if sst > 0 else 0.0
    rng = np.random.default_rng(seed)
    counts = np.zeros(F, np.int64); absb = np.abs(b)
    for s in range(0, B, CHUNK):
        m = min(CHUNK, B - s)
        Yp = np.empty((n, m), np.float32)
        for j in range(m):
            Yp[:, j] = yc[rng.permutation(n)]
        BP = cho_solve((cA, low), (Xs.T @ Yp)).astype(np.float32)
        counts += (np.abs(BP) >= absb[:, None]).sum(axis=1)
    return b, (counts + 1.0) / (B + 1.0), r2


def stage_perm(args):
    """Stage 2: run the permutation test for each model × {PPI, LR} and write out the full result files.

    Under each {config}/{pair}/{model}/ the following are produced:
      results.csv / significant_p0.05.csv / significant_p0.01.csv   (with coef, abs_coef, p, q, significant)
      samples.csv                                                    (u, v, y_binary, sigmoid_score, for re-checking sampling)
      volcano_*.png / genePC.csv / merged_G_top500x3.csv / summary.txt
    plus the allcells 2PC edge-importance figures (color + grayscale) and npy under PC/{model}/.
    """
    cfg = f"G0G1_{args.group}_{args.tag}_N{args.N}"
    cfgdir = f"{OUT}/{cfg}"
    G = set(pd.read_csv(f"{args.gdir}/G_union_{args.gset}.csv")["gene"].map(
        lambda s: str(s).upper().strip()))
    s2i = sym2id_map()
    mk = set(pd.read_csv(MARKERS)["names"].astype(str).str.upper())
    models = [a for a in (args.models.split(",") if args.models else ORDER) if a in MAP]
    pairs_todo = args.pairs.split(",") if args.pairs else ["PPI", "LR"]
    print(f"[perm] config={cfg}  G={args.gset} ({len(G)} genes)  models={models}  types={pairs_todo}")

    for pair in pairs_todo:
        pairs = pairs_in_G(pair, G, s2i)
        for ab in models:
            model = MAP[ab]
            outdir = f"{cfgdir}/{pair}/{model}"; os.makedirs(outdir, exist_ok=True)
            x, z, u, v, labels, coords = load_ctx(model)
            rng = np.random.default_rng(SEED)
            uu, vv, y, yb, n_pos, n_neg, n_cand = build_samples(
                args.group, args.N, z, u, v, labels, coords, rng)
            F = len(pairs)
            # --- build the AB+BA feature matrix X[sample, pair] = x_u[A]·x_v[B] + x_u[B]·x_v[A] ---
            xb = x[uu].astype(np.float32); xv = x[vv].astype(np.float32)
            X = np.empty((len(uu), F), np.float32)
            for s in range(0, F, 500):
                e = min(s + 500, F)
                Aid = pairs.Aid.values[s:e]; Bid = pairs.Bid.values[s:e]
                X[:, s:e] = xb[:, Aid] * xv[:, Bid] + xb[:, Bid] * xv[:, Aid]
            keep = np.where(X.std(axis=0) >= 1e-12)[0]      # drop zero-variance (the pair has no variation across these samples)
            pk = pairs.iloc[keep].reset_index(drop=True); X = X[:, keep]
            # --- in-place standardization (saves 3 temporary 3.9GB arrays: page faults are the main cost on this machine) ---
            _mu = X.mean(0); _sd = X.std(0) + 1e-12
            X -= _mu; X /= _sd
            Xs = X; del xb, xv
            b, p, r2 = ridge_perm(Xs, y, ALPHA, NPERM, SEED); del Xs
            _, q, _, _ = multipletests(p, method="fdr_bh")
            res = pd.DataFrame({"gene_A": pk.A, "gene_B": pk.B, "coef": b,
                                "abs_coef": np.abs(b), "p_value": p, "fdr_p_value": q,
                                "significant": p < 0.05}).sort_values("p_value").reset_index(drop=True)
            res.to_csv(f"{outdir}/{SAMPLE_ID}_cellpair_ABBA_{pair}_results.csv", index=False)
            res[res.p_value < 0.05].to_csv(
                f"{outdir}/{SAMPLE_ID}_cellpair_ABBA_significant_p0.05.csv", index=False)
            res[res.p_value < 0.01].to_csv(
                f"{outdir}/{SAMPLE_ID}_cellpair_ABBA_significant_p0.01.csv", index=False)
            pd.DataFrame({"u": uu, "v": vv, "y_binary": yb, "sigmoid_score": y}).to_csv(
                f"{outdir}/{SAMPLE_ID}_cellpair_ABBA_samples.csv", index=False)
            # volcano plot
            fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
            colors = np.where(res.fdr_p_value < 0.05, "red",
                              np.where(res.p_value < 0.05, "orange", "gray"))
            ax.scatter(res.coef, -np.log10(np.clip(res.p_value, 1e-300, None)),
                       c=colors, s=20, alpha=0.7)
            ax.axhline(-np.log10(0.05), ls="--", c="gray", lw=1)
            ax.set_xlabel("coef"); ax.set_ylabel("-log10(p)")
            ax.set_title(f"{SAMPLE_ID} {model} | {pair} | volcano ({args.group} N{args.N} {args.tag})")
            fig.tight_layout()
            fig.savefig(f"{outdir}/{SAMPLE_ID}_cellpair_ABBA_volcano_{pair}.png",
                        bbox_inches="tight", dpi=150); plt.close(fig)
            # genePC: which PCs' top500 lists contain each pair's genes for this model
            pcm = {}
            for pc in [f"PC{i}" for i in range(args.n_pc_save)]:
                f_ = f"{args.gdir}/top500/{model}/{pc}.csv"
                if not os.path.exists(f_):
                    continue
                for g in pd.read_csv(f_)["gene"]:
                    pcm.setdefault(str(g).upper().strip(), set()).add(pc)
            rows_ = []
            for _, r in res.iterrows():
                ga, gb = str(r.gene_A).upper(), str(r.gene_B).upper()
                sa, sb = pcm.get(ga, set()), pcm.get(gb, set())
                rows_.append({"gene_A": r.gene_A, "gene_B": r.gene_B,
                              "gene_A_PCs": ",".join(sorted(sa)) or "none",
                              "gene_B_PCs": ",".join(sorted(sb)) or "none",
                              "gene_A_inPC0": int("PC0" in sa), "gene_A_inPC1": int("PC1" in sa),
                              "gene_B_inPC0": int("PC0" in sb), "gene_B_inPC1": int("PC1" in sb)})
            pd.DataFrame(rows_).to_csv(f"{outdir}/{SAMPLE_ID}_cellpair_{pair}_genePC.csv", index=False)
            # G×PC table
            gpc = [{"gene_id": SYM2ID[k_], "gene_symbol": k_, "PCs": ",".join(sorted(v_))}
                   for k_, v_ in pcm.items() if k_ in SYM2ID]
            pd.DataFrame(gpc).sort_values("gene_symbol").to_csv(
                f"{outdir}/{SAMPLE_ID}_merged_G_top500x3.csv", index=False)
            # summary.txt
            def hit(thr):
                s_ = res[res.p_value < thr]
                gs_ = set(s_.gene_A.astype(str).str.upper()) | set(s_.gene_B.astype(str).str.upper())
                return len(gs_ & mk)
            with open(f"{outdir}/summary.txt", "w") as f:
                f.write(f"model={model}  pair={pair}  group={args.group}  N={args.N}  "
                        f"G={args.tag} (gdir={args.gdir})\n")
                f.write(f"n_pairs_in_G={F}  n_features_used={len(pk)}\n")
                f.write(f"n_samples={len(uu)} (pos={n_pos}, neg={n_neg}, candidates={n_cand})\n")
                f.write(f"R2={r2:.4f}\n")
                f.write(f"p<0.1: {int((res.p_value<0.1).sum())}  p<0.05: {int((res.p_value<0.05).sum())}  "
                        f"p<0.01: {int((res.p_value<0.01).sum())}  q<0.05: {int((res.fdr_p_value<0.05).sum())}\n")
                f.write(f"marker genes hit: p<0.1={hit(0.1)}  p<0.05={hit(0.05)}  p<0.01={hit(0.01)}\n")
            print(f"  [{pair}/{ab}] F={F} n={len(uu)} R2={r2:.3f} saved", flush=True)

    pc_figures(cfgdir, models)


def pc_figures(cfgdir, models):
    """PC edge-importance figures (all graph edges): one figure per model with N_PC PCs, one color + one grayscale each.

    The PCA basis follows the global PCA_FIT ("all" = fit on all cells; "boundary" = fit only on boundary nodes),
    and the output filenames/titles are written as allfit / allcells accordingly —— **kept consistent with the G0/G1 basis**.
    (fixed 2026-09-27: previously this always used the boundary-fit basis but named it allcells, which did not match the allfit scenario)
    """
    # ---- PC edge-importance figures (PCA_FIT basis: per fit basis -> all cells -> all graph edges) ----
    for ab in models:
        model = MAP[ab]
        pcdir = f"{cfgdir}/PC/{model}"; os.makedirs(pcdir, exist_ok=True)
        x, z, u, v, labels, coords = load_ctx(model)
        bmask_edge, bnodes = boundary_of(u, v, labels)
        # the PCA basis follows the scenario's PCA_FIT ("all" = fit on all cells; "boundary" = fit only on boundary nodes)
        p_ = PCA(n_components=N_PC, random_state=0)
        if PCA_FIT == "all":
            p_.fit(z)
        else:
            p_.fit(z[bnodes])
        zfull = p_.transform(z)
        fit_txt = "ALL cells" if PCA_FIT == "all" else f"{len(bnodes)} boundary nodes"
        all_nodes = np.arange(z.shape[0])
        # evaluation domain (strict definition):
        #   PCA_FIT="all"      -> two figures: `all` (evaluate all cells/all edges) + `allfit` (evaluate boundary cells/boundary edges only)
        #   PCA_FIT="boundary" -> `allcells` (evaluate all cells/all edges; original behavior, name unchanged)
        if PCA_FIT == "all":
            variants = [("all",    "all",      u, v,                        all_nodes),
                        ("allfit", "boundary", u[bmask_edge], v[bmask_edge], bnodes)]
        else:
            variants = [("allcells", "all",    u, v,                        all_nodes)]
        for fit_tag, edge_tag, uu, vv, nodes_show in variants:
            imp = np.abs(zfull[uu]) + np.abs(zfull[vv])    # GradAbs
            np.save(f"{pcdir}/{SAMPLE_ID}_edge_z_attr_{fit_tag}_GradAbs_{N_PC}PC.npy", imp)
            segs = np.stack([coords[uu], coords[vv]], axis=1)
            for gray in (False, True):
                fig, axes = plt.subplots(1, N_PC, figsize=(9 * N_PC, 8), dpi=200)
                axes = np.atleast_1d(axes)
                if gray:
                    # shared normalization across PCs (originally each PC was normalized separately -> panels incomparable and no shared colorbar)
                    norm = plt.Normalize(vmin=float(imp.min()), vmax=float(imp.max()))
                    for i, ax in enumerate(axes):
                        ax.add_collection(LineCollection(segs, colors=plt.cm.Greys(norm(imp[:, i])),
                                                         linewidths=1.2, alpha=0.85))
                        ax.scatter(coords[nodes_show, 0], coords[nodes_show, 1], s=3,
                                   c="lightgray", alpha=0.35)
                        _axlim(ax, coords); ax.set_title(f"PC{i}", fontsize=13)
                    sm = plt.cm.ScalarMappable(cmap=plt.cm.Greys, norm=norm); sm.set_array([])
                    fig.colorbar(sm, ax=list(axes), shrink=0.7, pad=0.02).set_label("Edge importance")
                else:
                    norm = plt.Normalize(vmin=float(imp.min()), vmax=float(imp.max()))
                    for i, ax in enumerate(axes):
                        ax.add_collection(LineCollection(segs, colors=plt.cm.Greys(norm(imp[:, i])),
                                                         linewidths=1.2, alpha=0.85))
                        hs = _scatter_layers(ax, coords[nodes_show], labels[nodes_show])
                        ax.legend(handles=hs, fontsize=8, loc="best", framealpha=0.6)
                        _axlim(ax, coords); ax.set_title(f"PC{i}", fontsize=12)
                    sm = plt.cm.ScalarMappable(cmap=plt.cm.Greys, norm=norm); sm.set_array([])
                    fig.colorbar(sm, ax=list(axes), shrink=0.7, pad=0.02).set_label("Edge importance")
                ttl = (f"Dataset {SAMPLE_ID} | {model} | {fit_tag}: PCA fit on {fit_txt}, evaluated on "
                       f"{'all cells/edges' if edge_tag == 'all' else 'BOUNDARY cells/edges only'} "
                       f"({len(uu)} edges, {len(nodes_show)} cells): "
                       f"{N_PC} PCs edge importance (GradAbs)" + (" gray" if gray else ""))
                fig.suptitle(ttl, fontsize=13)
                tag = "_gray" if gray else ""
                fig.savefig(f"{pcdir}/{SAMPLE_ID}_{fit_tag}_edges_{edge_tag}_{N_PC}PCs_GradAbs{tag}.png",
                            bbox_inches="tight", dpi=200)
                fig.savefig(f"{pcdir}/{SAMPLE_ID}_{fit_tag}_edges_{edge_tag}_{N_PC}PCs_GradAbs{tag}.pdf",
                            bbox_inches="tight")
                plt.close(fig)
            print(f"  [PC/{ab}] {fit_tag} ({edge_tag} eval) {N_PC}PC attribution + figures saved")
    print(f"  → {cfgdir}")


def _scatter_layers(ax, coords, labels, node_size=8, alpha=0.7):
    """Color cells by layer (L0 is labeled WM), returns legend handles."""
    hs = []
    for lv in np.unique(labels):
        m = labels == lv
        col = LAYER_COLORS.get(int(lv), plt.cm.tab10(int(lv) % 10))
        hs.append(ax.scatter(coords[m, 0], coords[m, 1], s=node_size, c=[col], alpha=alpha,
                             linewidths=0, label=("WM" if int(lv) == 0 else f"Layer{int(lv)}")))
    return hs


def _axlim(ax, coords, pad=0.03):
    """Unified coordinate range + equal aspect + inverted y-axis (consistent with the old figures)."""
    vc = ~np.isnan(coords[:, 0]) & ~np.isnan(coords[:, 1])
    xmn, xmx = np.nanmin(coords[vc, 0]), np.nanmax(coords[vc, 0])
    ymn, ymx = np.nanmin(coords[vc, 1]), np.nanmax(coords[vc, 1])
    ax.set_xlim(xmn - (xmx - xmn) * pad, xmx + (xmx - xmn) * pad)
    ax.set_ylim(ymn - (ymx - ymn) * pad, ymx + (ymx - ymn) * pad)
    ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")


# ============================================================================
# stage 3/4: effect ranking, four-model merge, per-model pair selection
# ============================================================================
def meanW_matrix(xb, xv):
    """M[A,B] = mean_s(x_u[A]·x_v[B]); one matrix multiply yields the mean over all gene pairs."""
    return (xb.T.astype(np.float64) @ xv.astype(np.float64)) / xb.shape[0]


def stage_pcfig(args):
    """Stage pcfig: only recompute the PC edge-importance figures under `PC/{model}/` (reuses pc_figures, no permutation test).

    Purpose: refresh these figures without rerunning perm when the scenario's PCA_FIT changes or this step's code is fixed.
    """
    cfg = f"G0G1_{args.group}_{args.tag}_N{args.N}"
    cfgdir = f"{OUT}/{cfg}"
    os.makedirs(cfgdir, exist_ok=True)
    models = [a for a in (args.models.split(",") if args.models else ORDER) if a in MAP]
    print(f"[pcfig] config={cfg}  models={models}  PCA_FIT={PCA_FIT}")
    pc_figures(cfgdir, models)


def stage_rank(args):
    """Stage 3: compute three effect sizes and write one descending-sorted file each.

    effect_all  = |β| × mean_W_all    (W averaged over positive + negative samples)
    effect_pos  = |β| × mean_W_pos
    effect_disc = |β| × (mean_W_pos − mean_W_neg)   <- most common (discriminative), sorted descending by abs
    Output: {config}/{pair}/{model}/151676_pair_ranking_effect_{all,pos,disc}_{pair}.csv
    (with pc/marker/MT/selfpair annotation columns and their respective rank columns)
    """
    cfg = f"G0G1_{args.group}_{args.tag}_N{args.N}"
    cfgdir = f"{OUT}/{cfg}"
    s2i = sym2id_map()
    mk = set(pd.read_csv(MARKERS)["names"].astype(str).str.upper())
    is_mt = lambda g: str(g).upper().startswith("MT-")
    for pair in (args.pairs.split(",") if args.pairs else ["PPI", "LR"]):
        for ab in ORDER:
            model = MAP[ab]
            d = pd.read_csv(f"{cfgdir}/{pair}/{model}/{SAMPLE_ID}_cellpair_ABBA_{pair}_results.csv")
            x, z, u, v, labels, coords = load_ctx(model)
            rng = np.random.default_rng(SEED)
            uu, vv, _, _, n_pos, _, _ = build_samples(args.group, args.N, z, u, v, labels, coords, rng)
            pu, pv = uu[:n_pos], vv[:n_pos]        # build_samples returns a "positive+negative" concatenated array
            nu, nv = uu[n_pos:], vv[n_pos:]
            M_all = meanW_matrix(x[np.concatenate([pu, nu])], x[np.concatenate([pv, nv])])
            M_pos = meanW_matrix(x[pu], x[pv]); M_neg = meanW_matrix(x[nu], x[nv])
            pcm = {}
            for pc in [f"PC{i}" for i in range(args.n_pc_save)]:
                f_ = f"{args.gdir}/top500/{model}/{pc}.csv"
                if os.path.exists(f_):
                    for g in pd.read_csv(f_)["gene"]:
                        pcm.setdefault(str(g).upper().strip(), set()).add(pc.lower())
            rows = []
            for _, r in d.iterrows():
                ga, gb = str(r.gene_A).upper(), str(r.gene_B).upper()
                ia, ib = s2i.get(ga), s2i.get(gb)
                mw_all = mw_pos = mw_neg = np.nan
                if ia is not None and ib is not None:
                    mw_all = M_all[ia, ib] + M_all[ib, ia]
                    mw_pos = M_pos[ia, ib] + M_pos[ib, ia]
                    mw_neg = M_neg[ia, ib] + M_neg[ib, ia]
                eff_disc = abs(r.coef) * (mw_pos - mw_neg)
                rows.append({
                    "配置": f"{args.group}_{args.tag}_N{args.N}", "类型": pair, "模型": ab,
                    "gene_A": r.gene_A, "gene_B": r.gene_B,
                    "gene_A_pc": "|".join(sorted(pcm.get(ga, set()))) or "pc-",
                    "gene_B_pc": "|".join(sorted(pcm.get(gb, set()))) or "pc-",
                    "is_marker_A": int(ga in mk), "is_marker_B": int(gb in mk),
                    "any_marker": int(ga in mk or gb in mk),
                    "coef": r.coef, "p_value": r.p_value, "fdr_p_value": r.fdr_p_value,
                    "mean_W_all": mw_all, "mean_W_pos": mw_pos, "mean_W_neg": mw_neg,
                    "effect_all": abs(r.coef) * mw_all, "effect_pos": abs(r.coef) * mw_pos,
                    "effect_disc": eff_disc, "abs_effect_disc": abs(eff_disc),
                    "is_MT_A": int(is_mt(ga)), "is_MT_B": int(is_mt(gb)),
                    "any_MT": int(is_mt(ga) or is_mt(gb)), "is_selfpair": int(ga == gb)})
            out = pd.DataFrame(rows)
            for col, rk in (("effect_all", "rank_effect"), ("effect_pos", "rank_effect_pos"),
                            ("abs_effect_disc", "rank_effect_disc")):
                out[rk] = out[col].rank(ascending=False).astype(int)
            out["rank_p"] = out.p_value.rank(ascending=True).astype(int)
            for col, tagf in (("effect_all", "all"), ("effect_pos", "pos"), ("abs_effect_disc", "disc")):
                out.sort_values(col, ascending=False).reset_index(drop=True).to_csv(
                    f"{cfgdir}/{pair}/{model}/{SAMPLE_ID}_pair_ranking_effect_{tagf}_{pair}.csv", index=False)
            print(f"  [{cfg} {pair} {ab}] {len(out)} pairs (p<0.05: "
                  f"{int((out.p_value < 0.05).sum())}) -> 3 ranking files", flush=True)


def stage_merge(args):
    """Stage 4: four-model merge + per-model pair selection.

    Merge: keyed by (config, type, gene pair), collect p/q/β/disc from the 4 models;
           `models` = in which models p < --p_max; keep rows with `n_models >= --min_models`.
    Pair selection: `n_models >= --sel_min_models` and significant in this model -> sort by this model's |β|×|ΔmeanW| descending;
           keep all LR / take the top `--topk` for PPI.
    Output: effect_ranking/pair_effect_disc_{config}_4models.csv
            {config}/{pair}/{model}/151676_pair_ranking_effect_selected_{pair}.csv
            {config}/{pair}/{model}/151676_merged_G_top500x3.csv
    """
    cfg = f"G0G1_{args.group}_{args.tag}_N{args.N}"
    cfgdir = f"{OUT}/{cfg}"
    cfig = f"{args.group}_{args.tag}_N{args.N}"
    recs = {}
    for pair in ["PPI", "LR"]:
        for ab in ORDER:
            d = pd.read_csv(f"{cfgdir}/{pair}/{MAP[ab]}/{SAMPLE_ID}_pair_ranking_effect_disc_{pair}.csv")
            for _, r in d.iterrows():
                k = (cfig, pair, str(r.gene_A).upper().strip(), str(r.gene_B).upper().strip())
                rec = recs.setdefault(k, {"配置": k[0], "类型": k[1], "gene_A": k[2], "gene_B": k[3]})
                rec[f"pval_{ab}"] = float(r.p_value); rec[f"fdr_{ab}"] = float(r.fdr_p_value)
                rec[f"coef_{ab}"] = float(r.coef); rec[f"disc_{ab}"] = float(r.abs_effect_disc)
    df = pd.DataFrame(list(recs.values()))
    for c in [f"{p}_{a}" for p in ("pval", "fdr", "coef", "disc") for a in ORDER]:
        if c not in df.columns:
            df[c] = np.nan
    df["models"] = ["|".join(a for a in ORDER
                            if not np.isnan(r.get(f"pval_{a}", np.nan)) and r[f"pval_{a}"] < args.p_max)
                    for _, r in df.iterrows()]
    df["n_models"] = [0 if m == "" else len(m.split("|")) for m in df["models"]]
    n0 = len(df)
    df = df[df.n_models >= args.min_models].reset_index(drop=True)
    df["p_median"] = df[[f"pval_{a}" for a in ORDER]].median(axis=1)
    df["p_min"] = df[[f"pval_{a}" for a in ORDER]].min(axis=1)
    df["disc_max"] = df[[f"disc_{a}" for a in ORDER]].max(axis=1)
    cols = (["配置", "类型", "gene_A", "gene_B", "models", "n_models", "p_median", "p_min", "disc_max"]
            + [f"pval_{a}" for a in ORDER] + [f"fdr_{a}" for a in ORDER]
            + [f"coef_{a}" for a in ORDER] + [f"disc_{a}" for a in ORDER])
    df = df[cols].sort_values(["配置", "类型", "n_models", "p_median", "disc_max"],
                              ascending=[True, True, False, True, False]).reset_index(drop=True)
    mpath = f"{OUT}/effect_ranking/pair_effect_disc_{cfig}_4models.csv"
    os.makedirs(os.path.dirname(mpath), exist_ok=True)
    df.to_csv(mpath, index=False)
    print(f"  p<{args.p_max} and significant in >= {args.min_models} models: {n0} -> {len(df)} rows\n  -> {mpath}")
    print(df.groupby("类型").agg(pairs=("gene_A", "size"),
                                four_model=("n_models", lambda s: int((s == 4).sum())),
                                three_model=("n_models", lambda s: int((s == 3).sum()))).to_string())
    for pair in ["PPI", "LR"]:
        for ab in ORDER:
            sub = df[df.类型 == pair].copy()
            sub = sub[sub.models.fillna("").str.split("|").apply(lambda L: ab in L)]
            sub = sub[sub.n_models >= args.sel_min_models]
            sub["coef"] = sub[f"coef_{ab}"]; sub["p_value"] = sub[f"pval_{ab}"]
            sub["fdr_p_value"] = sub[f"fdr_{ab}"]; sub["abs_effect_disc"] = sub[f"disc_{ab}"]
            sub = sub.sort_values("abs_effect_disc", ascending=False).reset_index(drop=True)
            sub["rank_selected"] = np.arange(1, len(sub) + 1)
            if pair == "PPI":
                sub = sub.head(args.topk)
            sub.rename(columns={"models": "sig_models"}).to_csv(
                f"{cfgdir}/{pair}/{MAP[ab]}/{SAMPLE_ID}_pair_ranking_effect_selected_{pair}.csv", index=False)
            print(f"  [{cfg} {pair} {ab}] selected {len(sub)} pairs")
    # G×PC table (one per pair×model, using only PC0/PC1)
    for pair in ["PPI", "LR"]:
        for ab in ORDER:
            pcm = {}
            for pc in [f"PC{i}" for i in range(args.n_pc_save)]:
                f_ = f"{args.gdir}/top500/{MAP[ab]}/{pc}.csv"
                if os.path.exists(f_):
                    for g in pd.read_csv(f_)["gene"]:
                        pcm.setdefault(str(g).upper().strip(), set()).add(pc)
            rows = [{"gene_id": SYM2ID[k], "gene_symbol": k, "PCs": ",".join(sorted(v))}
                    for k, v in sorted(pcm.items()) if k in SYM2ID]
            pd.DataFrame(rows).to_csv(f"{cfgdir}/{pair}/{MAP[ab]}/{SAMPLE_ID}_merged_G_top500x3.csv", index=False)
    print("  G×PC tables written (8 files)")


# ============================================================================
# stage 5: box plots + scatter plots
# ============================================================================
def wbalanced_sample(Wp, Wn, rng, bins, n_target, min_pairs):
    """Sample by [inverse-density weighting (W-stratified matching)] over the AB+BA value range so the two groups have strictly identical W distributions.

    Stratification: equal-width bins over `[0, hi]` plus one extra stratum for the `W=0` point mass (hi = min of the two groups' 99.5 percentile).
    Within each stratum draw t = min(pos_in_stratum, neg_in_stratum, cap) samples per side (without replacement within the stratum);
    sort each stratum by W ascending -> the k-th pos pairs with the k-th neg (W nearly identical) => the paired Wilcoxon is valid.
    Returns dict(ip, iN, strat, hi, n_strata, over_p, over_n, cap, avail_p, avail_n) or None.
    """
    if Wp.size < 2 or Wn.size < 2:
        return None
    hi = float(min(np.quantile(Wp, 0.995), np.quantile(Wn, 0.995)))
    if not np.isfinite(hi) or hi <= 0:
        return None
    n_strata = bins + 1
    cap = int(np.ceil(n_target / n_strata))
    over_p, over_n = Wp > hi, Wn > hi

    def strat_of(W):
        s = np.zeros(W.size, dtype=np.int64)
        nz = W > 0
        s[nz] = np.minimum((W[nz] / hi * bins).astype(np.int64) + 1, bins)
        return s

    sp_, sn_ = strat_of(Wp), strat_of(Wn)
    ip_l, in_l, st_l = [], [], []
    avail_p = np.zeros(n_strata, dtype=np.int64); avail_n = np.zeros(n_strata, dtype=np.int64)
    for b in range(n_strata):
        ip = np.nonzero((sp_ == b) & (~over_p))[0]
        inn = np.nonzero((sn_ == b) & (~over_n))[0]
        avail_p[b], avail_n[b] = ip.size, inn.size
        t = int(min(ip.size, inn.size, cap))
        if t <= 0:
            continue
        spb = rng.choice(ip, t, replace=False); spb = spb[np.argsort(Wp[spb], kind="stable")]
        snb = rng.choice(inn, t, replace=False); snb = snb[np.argsort(Wn[snb], kind="stable")]
        ip_l.append(spb); in_l.append(snb); st_l.append(np.full(t, b, dtype=np.int64))
    if not ip_l:
        return None
    ip_ = np.concatenate(ip_l); in_ = np.concatenate(in_l); stv = np.concatenate(st_l)
    if ip_.size < min_pairs:
        return None
    return dict(ip=ip_, iN=in_, strat=stv, hi=hi, n_strata=n_strata,
                over_p=int(over_p.sum()), over_n=int(over_n.sum()), cap=cap,
                avail_p=avail_p, avail_n=avail_n)


def safe_linregress(xv, yv):
    """W takes discrete values; in degenerate cases the sampled W may be all equal -> linregress would error, so return None here."""
    if xv.size < 3 or float(np.ptp(xv)) <= 0 or not np.isfinite(xv).all():
        return None
    try:
        return stats_linregress(xv, yv)
    except Exception:
        return None


def safe_ancova(xa, ya, grp):
    """ANCOVA: y ~ W + group. Returns (coef, p, ok, se, s2, XtXinv); ok=False when rank-deficient.

    The group term coef[2] is the regression version of "pos−neg under W matching"; se/s2/XtXinv are used for coefficient CIs and fit-line confidence bands.
    """
    A = np.column_stack([np.ones_like(xa), xa, grp.astype(float)])
    if np.linalg.matrix_rank(A) < 3:
        return np.zeros(3), np.full(3, np.nan), False, np.full(3, np.nan), np.nan, np.eye(3)
    coef, *_ = np.linalg.lstsq(A, ya, rcond=None)
    resid = ya - A @ coef
    dof = max(len(ya) - 3, 1)
    s2 = float(resid @ resid) / dof
    XtXinv = np.linalg.pinv(A.T @ A)
    se = np.sqrt(np.diag(s2 * XtXinv))
    return coef, 2 * tdist.sf(np.abs(coef / np.maximum(se, 1e-300)), dof), True, se, s2, XtXinv


def ci_band(gx, coef, XtXinv, s2, tcrit, grp_flag):
    """95% confidence band of the fitted line: se(ŷ|x0)=s·sqrt(x0ᵀ(AᵀA)⁻¹x0), x0=[1, W, group]."""
    Xg = np.column_stack([np.ones_like(gx), gx, np.full_like(gx, grp_flag)])
    se_fit = np.sqrt(np.maximum(s2 * np.einsum("ij,jk,ik->i", Xg, XtXinv, Xg), 0.0))
    fit = coef[0] + coef[1] * gx + coef[2] * grp_flag
    return fit, fit - tcrit * se_fit, fit + tcrit * se_fit


def plot_box_pair(ga, gb, ab, pair, r, Wp_all, Wn, outpath, sel_txt=""):
    """Box plot: **draw the box only on W>0** (filtered on both groups, symmetric), y-axis = log1p(W).

    W's zero mass is too large (often >90% for LR); a box including 0 would collapse onto 0. Only the non-zero part reveals the distribution shape,
    and the zero mass is reported via the x-axis label "W>0: n of N, x%". A secondary axis with the original W values is added on the right for readability.
    """
    P0, N0 = Wp_all[Wp_all > 0], Wn[Wn > 0]
    if P0.size < 5 or N0.size < 5:
        return False
    nzp, nzn = P0.size / Wp_all.size, N0.size / Wn.size
    mp, mn = float(P0.mean()), float(N0.mean())
    medp, medn = float(np.median(P0)), float(np.median(N0))
    _, p_nz = mannwhitneyu(P0, N0, alternative="two-sided")
    _, p_all = mannwhitneyu(Wp_all, Wn, alternative="two-sided")
    fig, ax = plt.subplots(figsize=(6.8, 7.2), dpi=200)
    L0, L1 = np.log1p(P0), np.log1p(N0)
    bp = ax.boxplot([L0, L1], widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.6),
                    whiskerprops=dict(color="0.35"), capprops=dict(color="0.35"))
    for p_, col in zip(bp["boxes"], ["#D62728", "#1F77B4"]):
        p_.set_facecolor(col); p_.set_alpha(0.65)
    ax.plot([1, 2], [np.log1p(mp), np.log1p(mn)], "D", color="black", ms=5, zorder=5, label="mean")
    ymax = float(np.quantile(np.concatenate([L0, L1]), 0.995))
    ax.set_ylim(float(min(L0.min(), L1.min())) * 0.9, ymax * 1.25)
    sec = ax.secondary_yaxis("right", functions=(np.expm1, np.log1p))
    sec.set_ylabel("W (original scale)", fontsize=8); sec.tick_params(labelsize=7)
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"positive edges\n(W>0: {P0.size} of {Wp_all.size}, {nzp:.1%})",
                        f"negative pairs\n(W>0: {N0.size} of {Wn.size}, {nzn:.1%})"], fontsize=10)
    ax.set_ylabel("AB+BA gene-gene interaction strength\n"
                  "log1p(W),  W = x_u[A]*x_v[B] + x_u[B]*x_v[A]   (W>0 only)", fontsize=9)
    ax.legend(fontsize=8, loc="best", framealpha=0.7)
    ax.set_title(
        f"{ga}-{gb}  [{ab}]  {pair}   |   W > 0 only, y = log1p(W)\n"
        f"multivariate: β={r.coef:+.4f}, p={r.p_value:.2e}   |   "
        f"Mann–Whitney (W>0 subsets): p={p_nz:.2e}   |   incl. zeros: p={p_all:.2e}\n"
        f"mean W: pos {mp:.3e} vs neg {mn:.3e}   |   median W: pos {medp:.3e} vs neg {medn:.3e}\n"
        f"⚠ conditioned on W>0: the zero mass is not drawn (reported above as W>0 fraction);\n"
        f"   see scatter_paired for the W-matched comparison" + sel_txt,
        fontsize=8.4)
    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight", dpi=200)
    plt.close(fig)
    return True


def plot_scatter_pair(ga, gb, ab, pair, r, Wp_all, Wn, sam, outpath,
                      score_pos_all, score_neg, subsample=20000, deg_txt="", sel_txt=""):
    """Scatter plot: x = W (already uniformized), y = σ(zᵤᵀz); draw only the scatter + two ANCOVA regression lines + their 95% confidence bands.

    - do not connect any data points (the within-stratum median polyline was deprecated)
    - ANCOVA `y ~ W + group`: the two groups share the slope; the group term Δ(pos−neg) is the "under W matching" effect
    - confidence band = the fitted line's own 95% CI (not a ±1.96·RMSE residual band — that one is ~0.3 wide and would smother the figure)
    """
    ip, iN = sam["ip"], sam["iN"]
    n_s = ip.size
    Wp_s, Wn_s = Wp_all[ip], Wn[iN]
    y_pos, y_neg = score_pos_all[ip], score_neg[iN]
    dy = y_pos - y_neg
    p_pair = wilcoxon(dy)[1] if np.any(dy != 0) else 1.0
    rng = np.random.default_rng(SEED)
    s_p = np.arange(n_s); s_n = np.arange(n_s)
    if n_s > subsample:
        s_p = rng.choice(s_p, size=subsample, replace=False)
        s_n = rng.choice(s_n, size=subsample, replace=False)
    xa = np.concatenate([Wp_s[s_p], Wn_s[s_n]])
    ya = np.concatenate([y_pos[s_p], y_neg[s_n]])
    grp = np.concatenate([np.ones(s_p.size, bool), np.zeros(s_n.size, bool)])
    lr_ = safe_linregress(xa, ya)
    lr_nat = safe_linregress(Wp_all, score_pos_all)
    coef, pp, anc_ok, se, s2, XtXinv = safe_ancova(xa, ya, grp)
    tcrit = float(tdist.ppf(0.975, max(len(ya) - 3, 1)))
    anc_txt = (f"Δ(pos−neg)={coef[2]:+.4f} [95% CI {coef[2]-tcrit*se[2]:+.4f}, "
               f"{coef[2]+tcrit*se[2]:+.4f}], p={pp[2]:.2e}; "
               f"W slope={coef[1]:+.3f}±{tcrit*se[1]:.3f}, p={pp[1]:.2e}"
               if anc_ok else "rank-deficient / constant W → n/a")
    xhi = float(sam["hi"]); gx = np.linspace(0, xhi, 200)
    fig, ax = plt.subplots(figsize=(8.2, 7.6), dpi=200)
    ax.scatter(xa[~grp], ya[~grp], s=5, c="#1F77B4", alpha=0.25, linewidths=0,
               label=f"negative (n={s_n.size})")
    ax.scatter(xa[grp], ya[grp], s=5, c="#D62728", alpha=0.35, linewidths=0,
               label=f"positive (n={s_p.size})")
    ylo_q = float(np.quantile(ya, 0.001)); yhi_q = float(np.quantile(ya, 0.9995))
    if anc_ok:
        ciw = 0.0; fits = {}
        for gg, col in ((0.0, "#1F77B4"), (1.0, "#D62728")):
            fit, lo, hi = ci_band(gx, coef, XtXinv, s2, tcrit, gg)
            fits[gg] = fit
            ax.fill_between(gx, lo, hi, color=col, alpha=0.35, lw=0)
            ax.plot(gx, lo, color=col, lw=0.9, alpha=0.9)
            ax.plot(gx, hi, color=col, lw=0.9, alpha=0.9)
            ylo_q = min(ylo_q, float(lo.min())); yhi_q = max(yhi_q, float(hi.max()))
            ciw = max(ciw, float(np.max(0.5 * (hi - lo))))
        ax.plot(gx, fits[0.0], color="#1F77B4", ls="--", lw=1.7, label="ANCOVA fit, negative")
        ax.plot(gx, fits[1.0], color="#D62728", ls="--", lw=1.7, label="ANCOVA fit, positive (+Δ)")
        h0, l0 = ax.get_legend_handles_labels()
        ax.legend(handles=[*h0, Patch(facecolor="0.45", alpha=0.35)],
                  labels=[*l0, f"95% CI of each fit (half-width ≤ {ciw:.2e})"],
                  fontsize=7.5, loc="best", framealpha=0.75)
    else:
        ax.legend(fontsize=7.5, loc="best", framealpha=0.75)
    ax.set_xlim(-0.015 * xhi, xhi)
    ax.set_ylim(max(0.0, ylo_q), min(1.0, yhi_q))
    ax.set_xlabel("AB+BA interaction strength W  (sampled ~uniform on [0, hi]; stratum 0 = W=0 atom)",
                  fontsize=9)
    ax.set_ylabel("regression target  y = σ(zᵤᵀz)", fontsize=9)
    sf = (f"slope={lr_.slope:+.3f}, p={lr_.pvalue:.2e}" if lr_ else "constant W → n/a")
    sfn = (f"slope={lr_nat.slope:+.3f}, p={lr_nat.pvalue:.2e}" if lr_nat else "constant W → n/a")
    ax.set_title(f"{ga}-{gb}  [{ab}]  {pair}   (W-balanced sample: pos {n_s} vs neg {n_s}, W-matched)\n"
                 f"multivariate: β={r.coef:+.4f}, p={r.p_value:.2e}   |   "
                 f"paired Wilcoxon (W-matched): p={p_pair:.2e}\n"
                 f"ANCOVA y~W+group: {anc_txt}\n"
                 f"single-factor (balanced, no group term): {sf}   |   "
                 f"natural positive edges: {sfn}"
                 + deg_txt + sel_txt, fontsize=8.2)
    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight", dpi=200)
    plt.close(fig)
    return dict(p_pair=p_pair, med_dy=float(np.median(dy)),
                frac_up=float(np.mean(dy > 0)), n_s=int(n_s))


def stage_fig(args):
    """Stage 5: for the pairs selected in the merged table, draw box plots and scatter plots per model.

    Pair selection (merged basis, same as stage 4): the pair is significant in this model and `n_models >= --sel_min_models`,
    sorted by this model's |β|×|ΔmeanW| descending; draw all LR / take the top --topk for PPI.
    Output: {config}/{pair}/box_paired/{model}/*.png and scatter_paired/{model}/*.png
    """
    cfg = f"G0G1_{args.group}_{args.tag}_N{args.N}"
    tag_cfg = f"{args.group}_{args.tag}_N{args.N}"
    merged = pd.read_csv(args.merged_csv)
    models = [a for a in (args.models.split(",") if args.models else ORDER) if a in MAP]
    pairs_todo = args.pairs.split(",") if args.pairs else ["PPI", "LR"]
    for pair in pairs_todo:
        for ab in models:
            model = MAP[ab]
            d = merged[(merged.配置 == tag_cfg) & (merged.类型 == pair)
                       & (merged.n_models >= args.sel_min_models)].copy()
            d = d[d.models.fillna("").str.split("|").apply(lambda L: ab in L)]
            d["coef"] = d[f"coef_{ab}"]; d["p_value"] = d[f"pval_{ab}"]
            d["fdr_p_value"] = d[f"fdr_{ab}"]; d["abs_effect_disc"] = d[f"disc_{ab}"]
            d = d.sort_values("abs_effect_disc", ascending=False).reset_index(drop=True)
            if pair == "PPI":
                d = d.head(args.topk)
            if args.demo:
                d = d.head(args.demo)
            d = d.rename(columns={"models": "sig_models"})   # called models in the merged table, sig_models in the figure titles
            bdir = f"{OUT}/{cfg}/{pair}/box_paired/{model}"
            sdir = f"{OUT}/{cfg}/{pair}/scatter_paired/{model}"
            for _d in (bdir, sdir):
                if os.path.isdir(_d):
                    shutil.rmtree(_d)
                os.makedirs(_d, exist_ok=True)
            x, z, u, v, labels, coords = load_ctx(model)
            _, bnodes = boundary_of(u, v, labels)
            # positive/negative samples: the "all" basis = all graph edges + all-cell kNN negative samples
            # [note] negative sampling and per-pair W-balanced sampling must use two independent random streams,
            # otherwise wbalanced_sample would receive an rng already advanced by build_samples and the figures would differ from the old version.
            uu, vv, _, _, n_pos, _, _ = build_samples(args.group, args.N, z, u, v, labels, coords,
                                                      np.random.default_rng(SEED))
            pu, pv = uu[:n_pos], vv[:n_pos]        # build_samples returns a "positive+negative" concatenated array
            nu, nv = uu[n_pos:], vv[n_pos:]
            score_pos_all = expit(np.sum(z[pu] * z[pv], axis=1))
            score_neg = expit(np.sum(z[nu] * z[nv], axis=1))
            rng = np.random.default_rng(SEED)      # dedicated to per-pair W-balanced sampling
            s2i = sym2id_map()
            n_box = n_sca = n_skip = 0
            for _, r in d.iterrows():
                ga, gb = str(r.gene_A), str(r.gene_B)
                ia, ib = s2i.get(ga.upper()), s2i.get(gb.upper())
                if ia is None or ib is None:
                    continue
                sel_txt = (f"   |   selected: p<0.05 in {int(r.n_models)} models [{r.sig_models}]")
                Wp_all = x[pu, ia] * x[pv, ib] + x[pu, ib] * x[pv, ia]
                Wn = x[nu, ia] * x[nv, ib] + x[nu, ib] * x[nv, ia]
                if plot_box_pair(ga, gb, ab, pair, r, Wp_all, Wn,
                                 f"{bdir}/{SAMPLE_ID}_pairedbox_{ga}_{gb}_{pair}.png", sel_txt):
                    n_box += 1
                sam = wbalanced_sample(Wp_all, Wn, rng, args.bins, args.n_target, args.min_pairs)
                if sam is None:
                    n_skip += 1
                    continue
                ip = sam["ip"]
                deg = float(np.ptp(np.concatenate([Wp_all[ip], Wn[sam["iN"]]]))) <= 0
                deg_txt = ("   |   ⚠ all sampled W identical → only the W=0 stratum is shared"
                           if deg else "")
                plot_scatter_pair(ga, gb, ab, pair, r, Wp_all, Wn, sam,
                                  f"{sdir}/{SAMPLE_ID}_pairedscatter_{ga}_{gb}_{pair}.png",
                                  score_pos_all, score_neg, deg_txt=deg_txt, sel_txt=sel_txt)
                n_sca += 1
            print(f"  [{cfg} {pair} {ab}] box plots {n_box} / scatter plots {n_sca} (skipped {n_skip})", flush=True)


# ============================================================================
# command-line entry point
# ============================================================================
def build_parser():
    """Command-line arguments: stage selection + the parameters each stage needs (defaults = the actual values used in this production run)."""
    ap = argparse.ArgumentParser(
        description="allcells-G full pipeline: build groups -> permutation test -> rank/merge/select pairs -> box/scatter plots",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--sample", default="151676", choices=sorted(SCENARIOS),
                    help="dataset scenario; 151676=default (前额叶_v2), 151673=independent output directory 前额叶_v2_151673")
    ap.add_argument("--stage", default="all",
                    choices=["all", "g0g1", "perm", "pcfig", "rank", "merge", "fig"],
                    help="which stage to run (all = run everything in order; pcfig = only recompute PC edge-importance figures)")
    ap.add_argument("--group", default="all", choices=["all", "boundary"], help="sampling basis")
    ap.add_argument("--N", type=int, default=250, help="number of kNN neighbors for negative samples")
    ap.add_argument("--gset", default="ge2", choices=["ge2", "ge3"], help="gene-set threshold tier")
    ap.add_argument("--tag", default="ge2ac", help="config tag (determines the output directory name G0G1_{group}_{tag}_N{N})")
    ap.add_argument("--gdir", default=f"{OUT}/G0G1_analysis_allcells",
                    help="directory holding G_union_{gset}.csv and top500/{model}/PCn.csv")
    ap.add_argument("--gdir_out", default=f"{OUT}/G0G1_analysis_allcells", help="output directory for stage g0g1")
    ap.add_argument("--topk_gene", type=int, default=TOP_K, help="how many genes to take per PC")
    ap.add_argument("--n_pc_save", type=int, default=3, help="how many top PCs to save per model in stage g0g1")
    ap.add_argument("--models", default="", help="only run the specified model abbreviations, e.g. PL,P (default: all)")
    ap.add_argument("--pairs", default="", help="only run the specified types, e.g. LR or PPI,LR (default: all)")
    ap.add_argument("--p_max", type=float, default=0.05, help="threshold for judging 'significant' in the merged table")
    ap.add_argument("--min_models", type=int, default=2, help="keep only rows significant in at least this many models in the merged table")
    ap.add_argument("--sel_min_models", type=int, default=3, help="threshold for pair selection when plotting")
    ap.add_argument("--topk", type=int, default=50, help="how many top-effect pairs per model to plot for PPI")
    ap.add_argument("--merged_csv", default=f"{OUT}/effect_ranking/pair_effect_disc_all_ge2ac_N250_4models.csv",
                    help="merged table used by stage fig")
    ap.add_argument("--bins", type=int, default=40, help="number of W strata (W=0 occupies one extra stratum)")
    ap.add_argument("--n_target", type=int, default=5000, help="upper bound on samples per group in stratified sampling")
    ap.add_argument("--min_pairs", type=int, default=20, help="skip the scatter plot when paired samples are fewer than this")
    ap.add_argument("--demo", type=int, default=0, help="only plot the first N pairs (for debugging)")
    return ap


def main():
    """Execute in order per --stage; stages are chained via files on disk (g0g1 -> perm -> rank -> merge -> fig)."""
    # first parse only --sample to switch the global config, then parse fully (so each default picks up the switched OUT)
    apply_scenario(build_parser().parse_known_args()[0].sample)
    args = build_parser().parse_args()
    if args.stage in ("all", "g0g1"):
        print("\n=== stage 1/5: rebuild G0/G1/G with the allcells basis ===")
        stage_g0g1(args)
    if args.stage in ("all", "perm"):
        print("\n=== stage 2/5: permutation test (ridge + permutation) ===")
        stage_perm(args)
    if args.stage == "pcfig":
        print("\n=== stage pcfig: only recompute PC edge-importance figures ===")
        stage_pcfig(args)
    if args.stage in ("all", "rank"):
        print("\n=== stage 3/5: effect-size ranking (all/pos/disc) ===")
        stage_rank(args)
    if args.stage in ("all", "merge"):
        print("\n=== stage 4/5: four-model merge + per-model pair selection ===")
        stage_merge(args)
    if args.stage in ("all", "fig"):
        print("\n=== stage 5/5: box plots + scatter plots ===")
        stage_fig(args)
    print("\nAll done.")


# global symbol table (filled before main, used by the stages)
SYM2ID = {}

if __name__ == "__main__":
    SYM2ID.update(sym2id_map())
    main()
