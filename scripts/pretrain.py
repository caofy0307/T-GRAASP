"""Single-cell encoder pretraining entry point.

Thin wrapper around ``tgraasp.train.TGraaspTrainer.pretrain()``. The training logic lives in
``tgraasp/train.py``; this script only wires data loading and the command-line interface.

Usage:
    python scripts/pretrain.py --config configs/gbm.yaml
"""
import argparse

from tgraasp.train import TGraaspTrainer
from tgraasp import datasets, models


def main(args):
    model = models.build_model(**args.model_kwargs)          # TODO: match your final model factory
    sc_graph_list = datasets.load_sc_graph_list(args.raw_dir, args.sample)   # TODO: final loader
    sp_graph_list = datasets.load_sp_graph_list(args.raw_dir, args.sample)   # TODO: final loader

    trainer = TGraaspTrainer(
        model=model,
        sp_graph_list=sp_graph_list,
        sc_graph_list=sc_graph_list,
        F_inputs=model.F_inputs,
        pretrain_epochs=args.pretrain_epochs,
        save_dir=args.save_dir,
        log_dir=args.log_dir,
        use_cluster=args.use_cluster,
    )
    trainer.pretrain()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--pretrain_epochs", type=int, default=50)
    parser.add_argument("--save_dir", default="./checkpoints")
    parser.add_argument("--log_dir", default="./logs")
    parser.add_argument("--use_cluster", default="y")
    args = parser.parse_args()
    main(args)
