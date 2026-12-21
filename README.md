# T-GRAASP

**T-GRAASP** (Tumor **GRA**ph **A**ttention for **S**patial **P**athway inference) is a graph-attention autoencoder that reconstructs cell–cell connectivity from spatial transcriptomics **gene expression alone** (no spatial coordinates as input). It is used here to characterise the tumour–immune interface in glioblastoma (GBM) and is benchmarked on a MERFISH dataset of the mouse hypothalamic preoptic area.

## Repository layout

```
T-GRAASP/
├── tgraasp/                 # core package (models, SGWT conv, data, training, utils)
├── scripts/                 # user-facing entry scripts (pretrain / finetune / alignment)
├── configs/                 # dataset/experiment parameters (YAML)
├── analysis/                # paper analyses (dlpfc / alignment / gbm / cross_platform)
├── figures/                 # final figure scripts
├── tests/                   # minimal tests
├── data/                    # data download + demo
├── requirements.txt
├── environment.yml
├── pyproject.toml
└── README.md
```

## Installation

```bash
mamba env create -f environment.yml
conda activate tgraasp
# or
pip install -e .            # installs the tgraasp package
```

> `torch` / `torch-geometric` versions should match your CUDA driver.

## Quick start

1. Prepare the input data (see `data/README.md`; the raw matrices are not bundled).
2. Configure a `configs/*.yaml`.
3. Run the entry scripts in `scripts/` (pretrain → finetune → alignment), or
   reproduce specific paper analyses under `analysis/`.

For step-by-step examples, see the notebooks referenced in `analysis/` / `tutorials/`.

## Status / mapping notes

This is a first-pass organisation of the codebase. See **MAPPING_AND_FLAGS.md** for the exact
source of each file and the open questions that still need confirmation.

## License

MIT — see [LICENSE](LICENSE).
