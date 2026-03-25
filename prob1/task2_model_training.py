
import os, pickle, itertools, time
import numpy as np
from custom_word2vec import train_custom_word2vec, CustomWord2Vec
from tabulate import tabulate

from config import (
    TOKENIZED_CORPUS_PATH, MODEL_DIR, OUTPUT_DIR,
    EMBEDDING_DIMS, WINDOW_SIZES, NEGATIVE_SAMPLES,
    DEFAULT_DIM, DEFAULT_WINDOW, DEFAULT_NEG,
    TARGET_WORDS,
)


def compute_coherence(model, target_words, topn=5):
    """
    Coherence score: mean cosine similarity of each target word's
    top-N nearest neighbours.  Higher → tighter, more meaningful clusters.
    Words not in vocab are silently skipped.
    """
    sims = []
    for w in target_words:
        if w in model.wv:
            neighbours = model.wv.most_similar(w, topn=topn)
            sims.extend(score for _, score in neighbours)
    return float(np.mean(sims)) if sims else 0.0

def train_model(sentences, sg, vector_size, window, negative, epochs=20):
    """
    Train a Custom Word2Vec model and return the model, wall-clock time,
    final training loss, and coherence score.
    sg=0 → CBOW, sg=1 → Skip-gram
    """
    model, elapsed, final_loss = train_custom_word2vec(
        sentences, sg=sg, vector_size=vector_size, window=window, negative=negative, epochs=epochs
    )
    coherence = compute_coherence(model, TARGET_WORDS)
    return model, elapsed, final_loss, coherence


# Main
def main():
    print("=" * 60)
    print("TASK 2: Model Training")
    print("=" * 60)

    # Load corpus
    if not os.path.exists(TOKENIZED_CORPUS_PATH):
        print(f"ERROR: Tokenized corpus not found at {TOKENIZED_CORPUS_PATH}")
        print("       Please run task1_dataset_preparation.py first.")
        return

    with open(TOKENIZED_CORPUS_PATH, "rb") as f:
        sentences = pickle.load(f)

    total_tokens = sum(len(s) for s in sentences)
    print(f"\nLoaded {len(sentences)} documents, {total_tokens:,} tokens.\n")

    # Experiment grid
    grid = list(itertools.product(EMBEDDING_DIMS, WINDOW_SIZES, NEGATIVE_SAMPLES))
    modes = [("CBOW", 0), ("Skip-gram", 1)]

    results_table = []

    for mode_name, sg_flag in modes:
        print(f"\n{'─'*50}")
        print(f"  Training {mode_name} models  ({len(grid)} configurations)")
        print(f"{'─'*50}")

        for idx, (dim, win, neg) in enumerate(grid, 1):
            tag = f"{mode_name.lower().replace('-','')}_d{dim}_w{win}_n{neg}"
            print(f"  [{idx:02d}/{len(grid)}] dim={dim}, window={win}, neg={neg} … ", end="", flush=True)

            model, elapsed, loss, coherence = train_model(
                sentences, sg=sg_flag,
                vector_size=dim, window=win, negative=neg)

            model_path = os.path.join(MODEL_DIR, f"{tag}.model")
            model.save(model_path)

            vocab_size = len(model.wv)
            print(f"done ({elapsed:.1f}s, vocab={vocab_size:,}, "
                  f"loss={loss:.1f}, coherence={coherence:.4f})")

            results_table.append([
                mode_name, dim, win, neg, vocab_size,
                f"{elapsed:.1f}s", f"{loss:.1f}", f"{coherence:.4f}",
            ])

    # Save "best" default models (for downstream tasks)
    for mode_name, sg_flag in modes:
        tag = f"{mode_name.lower().replace('-','')}_d{DEFAULT_DIM}_w{DEFAULT_WINDOW}_n{DEFAULT_NEG}"
        best_path = os.path.join(MODEL_DIR, f"{tag}.model")
        alias = os.path.join(MODEL_DIR, f"best_{mode_name.lower().replace('-','')}.model")
        if os.path.exists(best_path):
            model = CustomWord2Vec.load(best_path)
            model.save(alias)
            print(f"\nBest {mode_name} saved as → {alias}")

    # Print results table
    print("\n" + "=" * 70)
    print("  TRAINING RESULTS SUMMARY")
    print("=" * 70)
    headers = ["Model", "Dim", "Window", "Neg Samples",
               "Vocab Size", "Time", "Loss", "Coherence"]
    print(tabulate(results_table, headers=headers, tablefmt="pretty"))

    # Also save to file
    table_path = os.path.join(OUTPUT_DIR, "training_results.txt")
    with open(table_path, "w") as f:
        f.write(tabulate(results_table, headers=headers, tablefmt="grid"))
    print(f"\nResults table saved → {table_path}")
    print("\n Task 2 complete.\n")


if __name__ == "__main__":
    main()
