# Demo data

A small synthetic spatial-transcriptomics dataset used to run the tutorials / scripts without downloading the real data. Formats match the real data.

| File | Content |
|---|---|
| `demo_sp_counts.txt` | UMI count matrix (150 genes x 400 spots) |
| `demo_meta_sp.txt` | Spot metadata with `integrated_snn_res.0.4` cluster labels |
| `demo_position_sp.txt` | Spot 2-D coordinates (x / y) |
| `demo_hvg_data.txt` | Single-cell expression (150 genes x 600 cells) |
| `demo_meta.txt` | Single-cell metadata (cluster labels) |
| `demo_ppi.txt` | 8 PPI connectivity edges |

## Structure

- 400 spots on a 20x20 grid, split into 5 spatial clusters.
- 150 genes include real markers: myelin (MBP/PLP1/MOG/OLIG2, cluster 0), neuronal (NRGN/PCP4/SNAP25/SYT1/NEFL, cluster 1), TAM/vascular (SPP1/VEGFA/CD44, cluster 2), tumour (HSPA5/PGK1/IGFBP5, cluster 3).
- Each gene is up-regulated in its own cluster (Poisson sampling, 1.5-4x specificity).

## Usage

Point the scripts' `DATA` / `DATA_SP` paths at this directory and use `sample = "demo"`:

```python
DATA = ".../data/demo"      # demo_sp_counts.txt / demo_meta_sp.txt
DATA_SP = ".../data/demo"   # demo_position_sp.txt
```
