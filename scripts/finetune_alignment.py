"""Unsupervised cross-modality alignment entry point.

Thin wrapper around ``tgraasp.train.TGraaspTrainer.finetune_unsup()``. Freezes all parameters
except the alignment module and aligns the single-cell cluster centres (``__v__``) to frozen
spatial prototypes with MSE.

Usage:
    python scripts/finetune_alignment.py --config configs/gbm.yaml
"""
import argparse

from tgraasp.train import TGraaspTrainer
from tgraasp import datasets, models


def main(args):
    model = models.build_model(**args.model_kwargs)          # TODO: match your final model factory
    sp_graph_list = datasets.load_sp_graph_list(args.raw_dir, args.sample)
    sc_graph_list = datasets.load_sc_graph_list(args.raw_dir, args.sample)

    # sp_proto: frozen spatial prototypes, computed by encoding spatial data with a frozen model.
    sp_proto = datasets.compute_spatial_prototype(model, sp_graph_list)  # TODO: final helper

    trainer = TGraaspTrainer(
        model=model,
        sp_graph_list=sp_graph_list,
        sc_graph_list=sc_graph_list,
        F_inputs=model.F_inputs,
        save_dir=args.save_dir,
        log_dir=args.log_dir,
        use_cluster=args.use_cluster,
    )
    trainer.finetune_unsup(
        x_sc=datasets.sc_expression(sc_graph_list),  # TODO: final accessor
        sp_proto=sp_proto,
        epochs=args.epochs,
        lr=args.lr,
        proto=args.proto,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--proto", choices=["v", "m"], default="v")
    parser.add_argument("--save_dir", default="./checkpoints")
    parser.add_argument("--log_dir", default="./logs")
    parser.add_argument("--use_cluster", default="y")
    args = parser.parse_args()
    main(args)
