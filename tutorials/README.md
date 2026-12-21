# Tutorials

| Notebook | Content | Data |
|---|---|---|
| `01_pretrain.ipynb` | Single-cell encoder pretraining (`TGraaspTrainer.pretrain()`) | sc |
| `02_finetune.ipynb` | ST-to-sc fine-tuning + cross-modality alignment | ST + sc |
| `03_gene_pair_analysis.ipynb` | Gene-pair selection (ABBA / effect_disc) | GBM / DLPFC |
| `05_stereo_seq.ipynb` | Stereo-seq / Slide-seq fine-tune demo | Stereo-seq |
| `06_slide_seq.ipynb` | Slide-seq V2 hippocampus full workflow | Slide-seq V2 |
| `07_visium_hd.ipynb` | Visium HD correlation (Corr) workflow | Visium HD |

> Run `pip install -e .` first (installs the `tgraasp` package). Absolute paths in the notebooks (`/shareN/...`, `/home/...`) must be updated to your local paths.

## Model import (single entry point for all datasets)

```python
from tgraasp import STx_encoder, STx_discriminator, STx_ARGVA, Alignment_Model
```

The four datasets differ only in the `m` parameter (number of clusters):

| Dataset | `m` |
|---|---|
| gbm | 18 |
| stereo | 41 |
| slideseq | 14 |
| visium | 38 |

```python
M = 18   # gbm=18 / stereo=41 / slideseq=14 / visium=38

encoder = STx_encoder(
    in_channels     = F_inputs,      # number of genes (HVG)
    hidden_channels = 96,
    out_channels    = 16,
    m = M, l = 3, K = 3,
    connect = connectivity,          # PPI connectivity (torch.LongTensor [2, n_edges])
    pi = 0.75,
    n_heads = 8,
)
discriminator = STx_discriminator(in_channels=16, hidden_channels=64, out_channels=1)
model = STx_ARGVA(encoder, discriminator, l=3)
```

- `connectivity` is built from PPI edges via `tgraasp.utils.load_ppi_connectivity`.
- Training flow: `tgraasp/train.py` (`TGraaspTrainer`) or `scripts/finetune.py` (protocol-corrected finetune_v2).
