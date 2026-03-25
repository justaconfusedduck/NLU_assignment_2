
import os, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from custom_word2vec import CustomWord2Vec

from config import MODEL_DIR, OUTPUT_DIR, WORD_CLUSTERS

warnings.filterwarnings("ignore", category=FutureWarning)


# Helpers
def gather_vectors(model, clusters: dict):
    """
    Return arrays and metadata for words present in the model's vocabulary.
    Returns: vectors (np.ndarray), words (list), labels (list of cluster names),
             colors (list of int cluster indices)
    """
    vectors, words, labels, colors = [], [], [], []
    color_idx = 0
    for cluster_name, word_list in clusters.items():
        for w in word_list:
            if w in model.wv:
                vectors.append(model.wv[w])
                words.append(w)
                labels.append(cluster_name)
                colors.append(color_idx)
        color_idx += 1

    return np.array(vectors), words, labels, colors


def plot_embeddings(coords_2d, words, labels, colors, title, save_path,
                    cluster_names):
    """Scatter plot with labeled points, color-coded by cluster."""
    plt.figure(figsize=(14, 10))
    cmap = matplotlib.colormaps.get_cmap("tab10").resampled(len(cluster_names))

    for idx, cname in enumerate(cluster_names):
        mask = [i for i, c in enumerate(colors) if c == idx]
        if not mask:
            continue
        xs = coords_2d[mask, 0]
        ys = coords_2d[mask, 1]
        plt.scatter(xs, ys, c=[cmap(idx)] * len(mask), label=cname,
                    s=80, edgecolors="white", linewidths=0.5, alpha=0.85)
        for i in mask:
            plt.annotate(
                words[i],
                (coords_2d[i, 0], coords_2d[i, 1]),
                fontsize=9, fontweight="bold",
                xytext=(5, 5), textcoords="offset points",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7),
            )

    plt.legend(fontsize=10, loc="best", framealpha=0.9)
    plt.title(title, fontsize=15, pad=12)
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved → {save_path}")


# Main
def main():
    print("=" * 60)
    print("TASK 4: Visualization")
    print("=" * 60)

    # Load models
    models = {}
    for name in ("cbow", "skipgram"):
        path = os.path.join(MODEL_DIR, f"best_{name}.model")
        if not os.path.exists(path):
            print(f"  [WARN] Best {name} model not found; skipping.")
            continue
        models[name.upper()] = CustomWord2Vec.load(path)

    if not models:
        print("ERROR: No models found. Run task2_model_training.py first.")
        return

    cluster_names = list(WORD_CLUSTERS.keys())

    for model_name, model in models.items():
        print(f"\n{'─'*50}")
        print(f"  {model_name}")
        print(f"{'─'*50}")

        vectors, words, labels, colors = gather_vectors(model, WORD_CLUSTERS)
        if len(vectors) < 5:
            print(f"  [WARN] Only {len(vectors)} words found in vocab; need ≥ 5. Skipping.")
            continue

        print(f"  {len(vectors)} words gathered from {len(cluster_names)} clusters.")

        # PCA
        pca = PCA(n_components=2, random_state=42)
        pca_coords = pca.fit_transform(vectors)
        pca_coords = StandardScaler().fit_transform(pca_coords)
        plot_embeddings(
            pca_coords, words, labels, colors,
            title=f"PCA – {model_name} Word Embeddings",
            save_path=os.path.join(OUTPUT_DIR, f"pca_{model_name.lower()}.png"),
            cluster_names=cluster_names,
        )

        # t-SNE
        perplexity = min(5, len(vectors) - 1)  # t-SNE needs perplexity < n_samples
        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity,
                     max_iter=1000, learning_rate="auto", init="pca")
        tsne_coords = tsne.fit_transform(vectors)
        tsne_coords = StandardScaler().fit_transform(tsne_coords)
        plot_embeddings(
            tsne_coords, words, labels, colors,
            title=f"t-SNE – {model_name} Word Embeddings",
            save_path=os.path.join(OUTPUT_DIR, f"tsne_{model_name.lower()}.png"),
            cluster_names=cluster_names,
        )

    # Side-by-side comparison figure
    # Collect PCA plots for both models into one figure
    pca_files  = [os.path.join(OUTPUT_DIR, f"pca_{n.lower()}.png")  for n in models]
    tsne_files = [os.path.join(OUTPUT_DIR, f"tsne_{n.lower()}.png") for n in models]

    def side_by_side(image_paths, suptitle, save_path):
        existing = [p for p in image_paths if os.path.exists(p)]
        if len(existing) < 2:
            return
        fig, axes = plt.subplots(1, 2, figsize=(26, 10))
        for ax, p in zip(axes, existing):
            img = plt.imread(p)
            ax.imshow(img)
            ax.axis("off")
        fig.suptitle(suptitle, fontsize=18, y=0.98)
        plt.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close()
        print(f"  Comparison saved → {save_path}")

    side_by_side(pca_files,  "PCA: CBOW vs Skip-gram",
                 os.path.join(OUTPUT_DIR, "comparison_pca.png"))
    side_by_side(tsne_files, "t-SNE: CBOW vs Skip-gram",
                 os.path.join(OUTPUT_DIR, "comparison_tsne.png"))

    print("\nTask 4 complete.\n")


if __name__ == "__main__":
    main()
