"""Slide-seq v2 cross-platform fine-tuning.

Thin wrapper around ``scripts/finetune.py`` (finetune_v2) with ``dataset=slideseq``.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from finetune import main

if __name__ == "__main__":
    sys.argv.insert(1, "slideseq")
    main()
