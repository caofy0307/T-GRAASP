#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Back-fill TCGA GBM gene expression (cBioPortal API).

The original `gene2entrez.json` had only 63 genes (left over from an old analysis);
of the 54 genes in the new gene set, 39 were not fetched -> the signature shrank to 15
genes and the conclusion was unreliable.

This script:
  1. Looks up entrez ids from HGNC symbols (cBioPortal /genes API)
  2. Fetches GBM mRNA expression (gbm_tcga_pan_can_atlas_2018, RSEM)
  3. Stores JSON in the same format as before and merges into mrna_fetch.json

Usage:
  /tmp/tgvenv/bin/python scripts/fetch_tcga_genes.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

KIT = Path(__file__).resolve().parent.parent
TCGA = KIT / "runs_v3_pc2/tcga"
API = "https://www.cbioportal.org/api"
STUDY = "gbm_tcga_pan_can_atlas_2018"
PROFILE = f"{STUDY}_rna_seq_v2_mrna"


def get_entrez(symbols):
    """symbol -> entrez id (queried one by one; cBioPortal supports ?symbol=)."""
    out = {}
    for s in symbols:
        try:
            r = requests.get(f"{API}/genes/{s}", timeout=20)
            if r.status_code == 200:
                out[s] = int(r.json()["entrezGeneId"])
        except Exception:
            pass
        time.sleep(0.05)
    return out


def fetch_expression(entrez_ids, sample_ids=None):
    """Fetch mRNA expression. cBioPortal supports filtering by hugoGeneSymbol or entrez."""
    url = (f"{API}/molecular-profiles/{PROFILE}/molecular-data"
           f"/fetch?projection=SUMMARY")
    # must provide sampleListId (otherwise 400: eitherSampleListIdOrSampleIdsPresent)
    body = {"entrezGeneIds": list(entrez_ids), "sampleListId": PROFILE}
    r = requests.post(url, json=body, timeout=180)
    r.raise_for_status()
    return r.json()


def main():
    import os
    src = os.environ.get("GENES_JSON", "/tmp/_final_genes.json")
    genes = json.load(open(src))
    print(f"{len(genes)} target genes")

    # already have
    old = json.load(open(TCGA / "gene2entrez.json"))
    need = [g for g in genes if g not in old]
    print(f"have {len([g for g in genes if g in old])}, to fetch {len(need)}")

    if need:
        new = get_entrez(need)
        print(f"got entrez: {len(new)}/{len(need)}")
        miss = [g for g in need if g not in new]
        if miss:
            print(f"  not found: {miss}")
        old.update(new)
        json.dump(old, open(TCGA / "gene2entrez.json", "w"), indent=1)
        print(f"gene2entrez.json updated to {len(old)} entries")

    # fetch expression
    want = {g: old[g] for g in genes if g in old}
    eids = sorted(set(want.values()))
    print(f"\nfetching expression for {len(eids)} entrez ids...")
    recs = []
    for i in range(0, len(eids), 50):
        chunk = eids[i:i + 50]
        try:
            recs += fetch_expression(chunk)
            print(f"  {i+len(chunk)}/{len(eids)}")
        except Exception as e:
            print(f"  batch {i} failed: {e}")
        time.sleep(0.3)

    if not recs:
        print("no data fetched"); return 1

    d = pd.DataFrame(recs)
    print(f"\nfetched {len(d)} records, columns: {list(d.columns)}")
    inv = {v: k for k, v in old.items()}
    d["symbol"] = d.entrezGeneId.map(inv)
    got = sorted(set(d.symbol.dropna()))
    print(f"covered genes {len(got)}/{len(genes)}")
    print(f"missing: {sorted(set(genes) - set(got))}")

    # merge into mrna_fetch.json
    fp = TCGA / "mrna_fetch.json"
    oldd = pd.DataFrame(json.load(open(fp)))
    keep = oldd[~oldd.entrezGeneId.isin(set(eids))]
    merged = pd.concat([keep, d[d.columns.intersection(oldd.columns)]],
                       ignore_index=True)
    merged.to_json(fp, orient="records")
    print(f"\nmrna_fetch.json: {len(oldd)} -> {len(merged)} records")

    # save a dedicated copy (new gene set)
    d.to_json(TCGA / "mrna_final_geneset.json", orient="records")
    print(f"dedicated file: {TCGA / 'mrna_final_geneset.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
