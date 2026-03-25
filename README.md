# NLU Assignment 2

**Course:** Natural Language Understanding  
**Institute:** IIT Jodhpur  
**Date:** March 2026

---

## Overview

This repository contains two independent problems from NLU Assignment 2:

| Problem | Topic | Directory |
|:--------|:------|:----------|
| Problem 1 | Word2Vec from Scratch (PyTorch) on IIT Jodhpur Web Corpus | [`prob1/`](./prob1) |
| Problem 2 | Character-Level Indian Name Generation (RNNs from Scratch) | [`prob2/`](./prob2) |

---

## Problem 1 — Word2Vec from Scratch

> **Goal:** Train CBOW and Skip-gram Word2Vec models on a domain-specific corpus scraped from the IIT Jodhpur website. No Gensim — everything is built in pure PyTorch.

### Directory Structure

```
prob1/
├── config.py                   # Shared paths and hyperparameter grids
├── custom_word2vec.py           # Full Word2Vec implementation (Vocab, Dataset, CBOW, Skip-gram)
├── task1_dataset_preparation.py # Web scraping + preprocessing pipeline
├── task2_model_training.py      # Grid search training over 27 configs
├── task3_semantic_analysis.py   # Nearest neighbours + analogy evaluation
├── task4_visualization.py       # PCA and t-SNE embedding plots
├── data/                        # Raw and processed corpus files
├── models/                      # Saved model checkpoints (.pkl)
└── output/                      # Word cloud, PCA/t-SNE plots
```

### Dataset

- **Source:** 40 web pages scraped from [iitj.ac.in](https://iitj.ac.in) across five categories: About, Academics, Departments, Administration, and Research & Campus.
- **Preprocessing:** HTML stripping (BeautifulSoup), non-ASCII removal, lowercasing, punctuation removal, NLTK tokenization, stop-word filtering, min-length filter (≥ 2 chars).
- **Final vocabulary size:** 2,209 tokens

### Models

Both models are implemented from scratch in `custom_word2vec.py`:

| Component | Description |
|:----------|:------------|
| `Vocab` | Builds `word2idx`/`idx2word` mappings; unigram distribution (freq^0.75) for negative sampling |
| `Word2VecDataset` | Sliding-window dataset generating (context, target) / (center, context) pairs on-the-fly |
| `CBOWModel` | Mean context embedding → negative sampling BCELoss via logsigmoid |
| `SkipGramModel` | Center embedding dot-product → logsigmoid NCE loss |

**Training:** Adam (lr=0.005), 20 epochs, batch size 2048.

### Hyperparameter Grid Search

Each model was trained over **27 configurations** (3 × 3 × 3 grid):

| Hyperparameter | Values |
|:---------------|:-------|
| Embedding Dimension | 50, 100, 200 |
| Window Size | 3, 5, 7 |
| Negative Samples (k) | 5, 10, 15 |

**Best default config (used for downstream tasks):** `dim=100, window=5, neg=10`

### Results Summary

#### CBOW Training (selected configs)

| Dim | Window | Neg | Time | Loss | Coherence |
|----:|-------:|----:|-----:|-----:|----------:|
| 50 | 3 | 5 | 31.2s | 18.8 | 0.9135 |
| 50 | 3 | 15 | 32.0s | 39.6 | **0.9849** |
| 50 | 7 | 15 | 35.0s | 40.3 | **0.9933** |
| 100 | 5 | 10 | 33.7s | 28.1 | 0.9564 |

#### Skip-gram Training (selected configs)

| Dim | Window | Neg | Time | Loss | Coherence |
|----:|-------:|----:|-----:|-----:|----------:|
| 50 | 3 | 5 | 178.0s | 71.6 | 0.6173 |
| 50 | 3 | 15 | 179.8s | 119.4 | **0.6728** |
| 200 | 7 | 15 | 441.9s | 280.8 | 0.4614 |

> **Key finding:** CBOW consistently achieves ~0.80–0.99 coherence vs ~0.44–0.67 for Skip-gram, and trains **5–12× faster**. Increasing negative samples monotonically improves CBOW coherence.

### Semantic Analysis

**Nearest neighbours** (cosine similarity) for `engineering`:

| Rank | CBOW | Sim | Skip-gram | Sim |
|-----:|:-----|----:|:----------|----:|
| 1 | science | 0.9502 | electrical | 0.7194 |
| 2 | materials | 0.9256 | manuscript | 0.5979 |
| 3 | chemical | 0.9135 | chemical | 0.5895 |

**Analogy** (`professor : teaching :: student : ?`):

| Rank | CBOW | Sim | Skip-gram | Sim |
|-----:|:-----|----:|:----------|----:|
| 1 | credits | 0.9364 | assignments | 0.4213 |
| 2 | course | 0.9357 | chosen | 0.4161 |

### Running

```bash
cd prob1

# Step 1 – Scrape and preprocess corpus
python task1_dataset_preparation.py

# Step 2 – Train models (grid search)
python task2_model_training.py

# Step 3 – Semantic analysis (nearest neighbours + analogies)
python task3_semantic_analysis.py

# Step 4 – PCA and t-SNE visualizations
python task4_visualization.py
```

**Dependencies:** `torch`, `beautifulsoup4`, `requests`, `nltk`, `scikit-learn`, `matplotlib`, `wordcloud`

---

## Problem 2 — Character-Level Name Generation

> **Goal:** Implement and compare three RNN architectures (Vanilla RNN, BLSTM, Attention RNN) — all from scratch — for autoregressive character-level Indian name generation.

### Directory Structure

```
prob2/
├── config.py             # Shared constants and hyperparameters
├── task0_dataset.py      # Curated dataset of 1000 Indian names
├── task1_models.py       # Model definitions (Vanilla RNN, BLSTM, Attention RNN)
├── task1_train.py        # Training loop + vocab builder + model saver
├── task2_evaluation.py   # Novelty rate and diversity metrics
├── task3_analysis.py     # Qualitative analysis and failure mode study
├── data/
│   └── TrainingNames.txt # 1000 Indian names (one per line)
├── models/               # Saved .pt checkpoints + vocab.pkl
└── output/               # Evaluation and analysis text reports
```

### Dataset

- **1,000 Indian names** hand-curated in `data/TrainingNames.txt`, spanning Hindi, Tamil, Telugu, Kannada, Bengali, and Gujarati naming traditions.
- **Character vocabulary:** 59 tokens (26 lowercase letters + `<PAD>`, `<SOS>`, `<EOS>` + uppercase variants).
- Name lengths range from 2–3 chars (*Om*) to 15+ chars (*Bhagyashree*).

### Models

All gate logic and recurrence is hand-coded — no `nn.LSTM` or `nn.RNN` calls.

**Shared Hyperparameters:**

| Parameter | Value |
|:----------|------:|
| Embedding size | 32 |
| Hidden size | 128 |
| Layers | 2 |
| Optimizer | Adam (lr=0.003) |
| Batch size | 64 |
| Epochs | 50 |
| Temperature | 0.8 |
| LR Scheduler | StepLR (γ=0.5 every 20 epochs) |
| Dropout | 0.3 |
| Gradient clipping | norm 5.0 |

#### Model 1 — Vanilla RNN

Standard Elman cells stacked with dropout: `h_t = tanh(W_ih·x_t + W_hh·h_{t-1} + b)`

- **Parameters:** 61,393 | **Loss:** 1.5059 | **Time:** ~12.5s

#### Model 2 — BLSTM

Hand-coded four-gate LSTM with bidirectional training (forward + backward hidden states concatenated). At generation time, the backward half is zeroed — creating a train-test mismatch.

- **Parameters:** 442,193 | **Loss:** 0.0024 | **Time:** ~45.7s

#### Model 3 — Attention RNN

Vanilla RNN + Bahdanau-style additive attention over all previously generated hidden states. Output projection maps from `2H` (h_t ∥ context) to vocab size.

```
scores_t = v · tanh(W_attn · h_{1..t} + h_t)
context_t = Σ softmax(scores_t) * h_{1..t}
output_t  = FC([h_t || context_t])
```

- **Parameters:** 84,177 | **Loss:** 1.2728 | **Time:** ~24.8s

### Model Comparison

| Model | Params | Final Loss | Training Time |
|:------|-------:|-----------:|-------------:|
| Vanilla RNN | 61,393 | 1.5059 | 12.5s |
| BLSTM | 442,193 | **0.0024** | 45.7s |
| Attention RNN | 84,177 | 1.2728 | 24.8s |

### Quantitative Evaluation (Task 2)

200 names generated per model at temperature 0.8:

| Model | Generated | Unique | Novel | Novelty Rate | Diversity |
|:------|----------:|-------:|------:|:-------------|:----------|
| Vanilla RNN | 200 | 190 | 145 | 72.5% | 95.0% |
| BLSTM | 200 | 198 | 198 | **99.0%** | **99.0%** |
| Attention RNN | 200 | 190 | 116 | 58.0% | 95.0% |

> BLSTM's high novelty rate is **misleading** — it generates largely nonsensical names (e.g., *Zojem*, *Fwelu*, *Kwojw*) due to the train-test mismatch.

### Qualitative Evaluation (Task 3)

50 names generated per model, manually categorised:

| Model | Realistic | Too Short | Too Long | Repeated Chars |
|:------|----------:|----------:|---------:|---------------:|
| Vanilla RNN | 50 (100%) | 0 | 0 | 0 |
| BLSTM | 45 (90%) | 5 | 0 | 0 |
| Attention RNN | 50 (100%) | 0 | 0 | 0 |

**Sample outputs:**

- **Vanilla RNN:** *Sarind, Nimika, Bharati, Mahika, Chandrishri, Sitara, Jayashna*
- **BLSTM:** *Utw, Tibak, Zwalji, Eboci, Bobum, Gitej* — mostly non-Indian character sequences
- **Attention RNN:** *Rohit, Harish, Renuka, Devyani, Tarsha, Sakshi, Vanita* ✅ Best quality

### Key Findings

1. **Raw training loss ≠ generation quality.** BLSTM achieves loss 0.0024 but generates the worst names due to bidirectional train-test mismatch.
2. **Attention RNN is the clear winner** — realistic names, 100% phonotactic validity, sensible novelty (58%).
3. **Vanilla RNN** is a solid baseline — fast, compact, phonotactically valid, 72.5% novelty.
4. **BLSTM is architecturally ill-suited** for autoregressive generation in its current form.

### Running

```bash
cd prob2

# Step 0 – Verify dataset
python task0_dataset.py

# Step 1 – Train all three models
python task1_train.py

# Step 2 – Quantitative evaluation (novelty + diversity)
python task2_evaluation.py

# Step 3 – Qualitative analysis and failure modes
python task3_analysis.py
```

**Dependencies:** `torch`, `numpy`, `matplotlib`

---

## Requirements

```bash
pip install torch numpy matplotlib scikit-learn beautifulsoup4 requests nltk wordcloud
```

---

## Repository Layout

```
NLU_ass2/
├── prob1/    # Problem 1 – Word2Vec from Scratch
├── prob2/       # Problem 2 – Character-Level Name Generation
└── README.md       # This file
```
