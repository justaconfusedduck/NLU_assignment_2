

import os
from custom_word2vec import CustomWord2Vec
from tabulate import tabulate

from config import MODEL_DIR, OUTPUT_DIR, TARGET_WORDS


# Analogy definitions  (positive − negative ≈ result)
# Word2Vec analogy:  a is to b  as  c is to ?
#   → most_similar(positive=[b, c], negative=[a])
ANALOGIES = [
    {
        "description": "student : learning :: professor : ?",
        "positive": ["learning", "professor"],
        "negative": ["student"],
    },
    {
        "description": "director : institute :: dean : ?",
        "positive": ["institute", "dean"],
        "negative": ["director"],
    },
    {
        "description": "professor : teaching :: student : ?",
        "positive": ["teaching", "student"],
        "negative": ["professor"],
    },
    {
        "description": "department : faculty :: lab : ?",
        "positive": ["faculty", "lab"],
        "negative": ["department"],
    },
]


def load_best_models():
    """Load best CBOW and Skip-gram models saved by Task 2."""
    models = {}
    for name in ("cbow", "skipgram"):
        path = os.path.join(MODEL_DIR, f"best_{name}.model")
        if not os.path.exists(path):
            print(f"  [WARN] Best {name} model not found at {path}; skipping.")
            continue
        models[name.upper()] = CustomWord2Vec.load(path)
    return models


def nearest_neighbors(model, word, topn=5):
    """Return list of (neighbor, similarity) for *word*."""
    if word not in model.wv:
        return [(f"<'{word}' not in vocab>", "—")]
    return model.wv.most_similar(word, topn=topn)


def run_analogy(model, positive, negative, topn=5):
    """Run an analogy query and return the results."""
    try:
        results = model.wv.most_similar(positive=positive, negative=negative, topn=topn)
        if not results:
            return [(f"<words not in vocab>", "—")]
        return results
    except Exception as e:
        return [(f"<error: {e}>", "—")]


# Main
def main():
    print("=" * 60)
    print("TASK 3: Semantic Analysis")
    print("=" * 60)

    models = load_best_models()
    if not models:
        print("ERROR: No models found. Run task2_model_training.py first.")
        return

    output_lines = []

    # 1. Nearest Neighbors
    print("\n" + "─" * 55)
    print("  TOP-5 NEAREST NEIGHBORS  (Cosine Similarity)")
    print("─" * 55)

    for word in TARGET_WORDS:
        print(f"\n  Target word: '{word}'")
        header = ["Rank"]
        rows = [[] for _ in range(5)]

        for model_name, model in models.items():
            neighbors = nearest_neighbors(model, word)
            header.append(f"{model_name} Word")
            header.append(f"{model_name} Sim")
            for i, (nbr, sim) in enumerate(neighbors):
                rows[i].append(nbr)
                rows[i].append(f"{sim:.4f}" if isinstance(sim, float) else sim)

        for i in range(5):
            rows[i].insert(0, i + 1)

        table = tabulate(rows, headers=header, tablefmt="pretty")
        print(table)
        output_lines.append(f"\nTarget word: '{word}'\n{table}\n")

    # 2. Analogy Experiments
    print("\n" + "─" * 55)
    print("  ANALOGY EXPERIMENTS")
    print("─" * 55)

    for analogy in ANALOGIES:
        desc = analogy["description"]
        print(f"\n  Analogy: {desc}")
        output_lines.append(f"\nAnalogy: {desc}")

        for model_name, model in models.items():
            results = run_analogy(model, analogy["positive"], analogy["negative"])
            rows = []
            for rank, (w, sim) in enumerate(results, 1):
                rows.append([rank, w, f"{sim:.4f}" if isinstance(sim, float) else sim])
            table = tabulate(rows, headers=["Rank", f"{model_name} Answer", "Similarity"],
                             tablefmt="pretty")
            print(f"\n    {model_name}:")
            print(table)
            output_lines.append(f"\n  {model_name}:\n{table}")

    # Save
    out_path = os.path.join(OUTPUT_DIR, "semantic_analysis.txt")
    with open(out_path, "w") as f:
        f.write("TASK 3 – SEMANTIC ANALYSIS RESULTS\n")
        f.write("=" * 50 + "\n")
        f.write("\n".join(output_lines))
    print(f"\nResults saved → {out_path}")
    print("\nTask 3 complete.\n")


if __name__ == "__main__":
    main()
