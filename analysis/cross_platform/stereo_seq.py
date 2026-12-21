"""Stereo-seq cross-platform fine-tuning.

Thin wrapper around ``scripts/finetune.py`` (finetune_v2) with ``dataset=stereo``.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from finetune import main

if __name__ == "__main__":
    sys.argv.insert(1, "stereo")
    main()
