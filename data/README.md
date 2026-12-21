# Data

Raw inputs are **not** bundled in the repository. `download_data.py` is the entry point for
fetching/preparing them (currently a placeholder — see `MAPPING_AND_FLAGS.md` question 16).

Expected per-sample `{S}` files (GBM / Visium):

| File | Content |
|---|---|
| `{S}_sp_counts.txt` | spot × gene UMI count matrix (genes × spots) |
| `{S}_meta_sp.txt` | spot metadata incl. `integrated_snn_res.0.4` cluster labels |
| `{S}_position_sp.txt` | spot 2-D coordinates |

MERFISH data (4 sections, 16 cell classes) are prepared into per-section PyG `Data` objects on the
training server (see the MERFISH notebook referenced in the analyses).

`demo/` is reserved for a small de-identified demo dataset (empty for now).
