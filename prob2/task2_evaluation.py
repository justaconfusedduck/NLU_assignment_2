
import os, pickle, torch
from tabulate import tabulate

from config import (
    NAMES_FILE, MODEL_DIR, OUTPUT_DIR,
    SOS_TOKEN, EOS_TOKEN,
    EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS,
    TEMPERATURE, NUM_GENERATE,
)
from task1_models import VanillaRNN, BLSTMGenerator, AttentionRNN


def load_vocab():
    vocab_path = os.path.join(MODEL_DIR, "vocab.pkl")
    with open(vocab_path, "rb") as f:
        v = pickle.load(f)
    return v["char_to_idx"], v["idx_to_char"]


def load_model(cls, vocab_size, path, device):
    model = cls(vocab_size, EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model


def generate_names(model, n, sos_idx, eos_idx, char_to_idx, idx_to_char):
    names = []
    for _ in range(n):
        name = model.generate(sos_idx, eos_idx, char_to_idx, idx_to_char,
                              temperature=TEMPERATURE)
        if name:
            names.append(name)
    return names


def main():
    print("=" * 60)
    print("TASK 2: Quantitative Evaluation")
    print("=" * 60)

    # Load data
    with open(NAMES_FILE) as f:
        train_names = set(n.strip().lower() for n in f if n.strip())
    print(f"\nTraining set: {len(train_names)} names")

    char_to_idx, idx_to_char = load_vocab()
    vocab_size = len(char_to_idx)
    sos_idx = char_to_idx[SOS_TOKEN]
    eos_idx = char_to_idx[EOS_TOKEN]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Models to evaluate
    model_specs = [
        ("Vanilla RNN",   VanillaRNN,     "vanilla_rnn.pt"),
        ("BLSTM",         BLSTMGenerator, "blstm.pt"),
        ("Attention RNN", AttentionRNN,   "attention_rnn.pt"),
    ]

    results = []
    all_generated = {}

    for name, cls, fname in model_specs:
        path = os.path.join(MODEL_DIR, fname)
        if not os.path.exists(path):
            print(f"\n  [WARN] {path} not found, skipping {name}")
            continue

        print(f"\n  Generating {NUM_GENERATE} names with {name} …")
        model = load_model(cls, vocab_size, path, device)
        gen = generate_names(model, NUM_GENERATE, sos_idx, eos_idx,
                             char_to_idx, idx_to_char)

        # Metrics
        total     = len(gen)
        unique    = set(g.lower() for g in gen)
        novel     = unique - train_names
        novelty   = len(novel) / max(total, 1) * 100
        diversity = len(unique) / max(total, 1) * 100

        print(f"    Generated : {total}")
        print(f"    Unique    : {len(unique)}")
        print(f"    Novel     : {len(novel)}")
        print(f"    Novelty   : {novelty:.1f}%")
        print(f"    Diversity : {diversity:.1f}%")

        results.append([name, total, len(unique), len(novel),
                        f"{novelty:.1f}%", f"{diversity:.1f}%"])
        all_generated[name] = gen

    # Comparison table
    print("\n" + "=" * 70)
    print("  QUANTITATIVE COMPARISON")
    print("=" * 70)
    headers = ["Model", "Generated", "Unique", "Novel",
               "Novelty Rate", "Diversity"]
    print(tabulate(results, headers=headers, tablefmt="pretty"))

    # Save
    out_path = os.path.join(OUTPUT_DIR, "quantitative_evaluation.txt")
    with open(out_path, "w") as f:
        f.write("TASK 2 – QUANTITATIVE EVALUATION\n")
        f.write("=" * 50 + "\n\n")
        f.write(tabulate(results, headers=headers, tablefmt="grid"))
        f.write("\n\n")
        for name, gen_names in all_generated.items():
            f.write(f"\n{name} – All generated names:\n")
            for gn in gen_names:
                f.write(f"  {gn}\n")
    print(f"\nResults saved → {out_path}")
    print("\nTask 2 complete.\n")


if __name__ == "__main__":
    main()
