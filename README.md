# Zero-shot scFM embeddings in human skin scRNA-seq

Analysis code for: "Zero-shot embeddings from single-cell foundation models recover coarse but not fine-grained cell types in human skin transcriptomes" (Brief Report, under review).

## Overview
Benchmark of zero-shot Geneformer embeddings (V1-10M, V2-104M; CLS and mean pooling) against a conventional PCA pipeline for cell-type recovery in three public human skin scRNA-seq datasets (CELLxGENE: `c240d5bc` healthy skin, `75eae05f` psoriasis, `e046218f` atopic dermatitis).

## Pipeline
1. `prep_data.py` / `prep_pso.py` / `prep_ad.py` — stratified subsampling (≤100 cells per author-annotated cell type)
2. `tokenize_any.py` — Geneformer rank-value tokenization (V1: gc30M dictionary, 2048 tokens; V2: gc104M, 4096 tokens with `<cls>`/`<eos>`)
3. `embed_any.py` — chunked CPU embedding extraction (resumable)
4. `seed_scan.py` — Leiden clustering (resolution 1.0, 5 seeds) vs author labels, ARI/NMI, fine-grained and coarse-lineage labels
5. `metrics_scan.py` — Leiden resolution scan (0.2–2.0) sensitivity analysis
6. `evaluate*.py`, `make_figure1_v2.py` — evaluation and figures

## Requirements
Python 3.10+, torch (CPU sufficient), transformers 4.46.x, scanpy, anndata, leidenalg, igraph, scikit-learn, pandas, numpy, matplotlib. Geneformer code and checkpoints: Hugging Face `ctheodoris/Geneformer`.

## Notes
- Geneformer V1 models use no special tokens; only mean pooling is available.
- The V2 series requires the official `config.json` (`hidden_act: relu`) — see repository issue note in our pilot report.
