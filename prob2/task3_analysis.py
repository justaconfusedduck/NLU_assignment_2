
import os, pickle, torch
from tabulate import tabulate

from config import (
    NAMES_FILE, MODEL_DIR, OUTPUT_DIR,
    SOS_TOKEN, EOS_TOKEN,
    EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS,
    TEMPERATURE,
)
from task1_models import VanillaRNN, BLSTMGenerator, AttentionRNN


def load_vocab():
    with open(os.path.join(MODEL_DIR, "vocab.pkl"), "rb") as f:
        v = pickle.load(f)
    return v["char_to_idx"], v["idx_to_char"]


def load_model(cls, vocab_size, path, device):
    model = cls(vocab_size, EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model


def analyze_names(generated, train_set):
    """Return analysis dict for a list of generated names."""
    analysis = {
        "total": len(generated),
        "too_short": [],      # ≤ 2 chars
        "too_long": [],       # ≥ 15 chars
        "repeated_chars": [], # e.g. 'aaa' in name
        "non_alpha": [],      # contain non-letter characters
        "realistic": [],      # look like plausible Indian names (≥ 3 chars, all alpha)
        "duplicates_of_train": [],
    }
    for name in generated:
        if len(name) <= 2:
            analysis["too_short"].append(name)
        elif len(name) >= 15:
            analysis["too_long"].append(name)

        # Check triple repeated char
        has_repeat = False
        for i in range(len(name) - 2):
            if name[i] == name[i+1] == name[i+2]:
                has_repeat = True
                break
        if has_repeat:
            analysis["repeated_chars"].append(name)

        if not name.isalpha():
            analysis["non_alpha"].append(name)

        if name.lower() in train_set:
            analysis["duplicates_of_train"].append(name)

        if len(name) >= 3 and name.isalpha() and not has_repeat:
            analysis["realistic"].append(name)

    return analysis


def main():
    print("=" * 60)
    print("TASK 3: Qualitative Analysis")
    print("=" * 60)

    with open(NAMES_FILE) as f:
        train_set = set(n.strip().lower() for n in f if n.strip())

    char_to_idx, idx_to_char = load_vocab()
    vocab_size = len(char_to_idx)
    sos_idx = char_to_idx[SOS_TOKEN]
    eos_idx = char_to_idx[EOS_TOKEN]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_specs = [
        ("Vanilla RNN",   VanillaRNN,     "vanilla_rnn.pt"),
        ("BLSTM",         BLSTMGenerator, "blstm.pt"),
        ("Attention RNN", AttentionRNN,   "attention_rnn.pt"),
    ]

    report_lines = ["TASK 3 – QUALITATIVE ANALYSIS", "=" * 50, ""]
    num_samples = 50

    for mname, cls, fname in model_specs:
        path = os.path.join(MODEL_DIR, fname)
        if not os.path.exists(path):
            print(f"  [WARN] {path} not found, skipping.")
            continue

        model = load_model(cls, vocab_size, path, device)

        # Generate samples
        samples = []
        for _ in range(num_samples):
            name = model.generate(sos_idx, eos_idx, char_to_idx, idx_to_char,
                                  temperature=TEMPERATURE)
            if name:
                samples.append(name)

        analysis = analyze_names(samples, train_set)

        print(f"\n{'─'*55}")
        print(f"  {mname}")
        print(f"{'─'*55}")
        print(f"  Generated      : {analysis['total']}")
        print(f"  Realistic      : {len(analysis['realistic'])}")
        print(f"  Too short (≤2) : {len(analysis['too_short'])}")
        print(f"  Too long (≥15) : {len(analysis['too_long'])}")
        print(f"  Repeated chars : {len(analysis['repeated_chars'])}")
        print(f"  Train duplicates: {len(analysis['duplicates_of_train'])}")

        # Show representative samples
        print(f"\n  Representative samples:")
        for i, s in enumerate(samples[:20], 1):
            tag = ""
            if s.lower() in train_set:
                tag = " (in train)"
            print(f"    {i:2d}. {s}{tag}")

        # Failure examples
        failures = (analysis["too_short"] + analysis["too_long"] +
                    analysis["repeated_chars"])[:5]
        if failures:
            print(f"\n  Failure examples: {', '.join(failures)}")

        # Report
        report_lines.append(f"\n{'─'*50}")
        report_lines.append(f"MODEL: {mname}")
        report_lines.append(f"{'─'*50}")
        report_lines.append(f"Generated: {analysis['total']}")
        report_lines.append(f"Realistic: {len(analysis['realistic'])} "
                            f"({len(analysis['realistic'])/max(1,analysis['total'])*100:.1f}%)")
        report_lines.append(f"Too short: {len(analysis['too_short'])}")
        report_lines.append(f"Too long:  {len(analysis['too_long'])}")
        report_lines.append(f"Repeated chars: {len(analysis['repeated_chars'])}")
        report_lines.append(f"\nRepresentative samples:")
        for i, s in enumerate(samples[:20], 1):
            report_lines.append(f"  {i:2d}. {s}")
        if failures:
            report_lines.append(f"\nCommon failure modes:")
            for f_name in failures:
                reason = []
                if len(f_name) <= 2:
                    reason.append("too short")
                if len(f_name) >= 15:
                    reason.append("too long")
                for j in range(len(f_name)-2):
                    if f_name[j] == f_name[j+1] == f_name[j+2]:
                        reason.append("repeated chars")
                        break
                report_lines.append(f"  '{f_name}' → {', '.join(reason)}")

    # Discussion
    report_lines.append("\n" + "=" * 50)
    report_lines.append("DISCUSSION")
    report_lines.append("=" * 50)
    report_lines.append("""
Realism:
- All three models learn basic phonotactic patterns of Indian names
  (common syllable structures, typical character sequences).
- The Attention RNN tends to produce more diverse and coherent names
  because attention helps maintain consistency over longer sequences.
- BLSTM benefits from bidirectional context during training but uses
  only forward pass during generation, which can limit quality.

Common Failure Modes:
1. Too-short names: models sometimes emit EOS too early (1-2 chars).
2. Repeated characters: occasionally generates 'aaa' or similar runs.
3. Non-name strings: rare character combinations that don't resemble
   any real Indian name.
4. Memorization: some generated names are exact copies from training set
   (measured by novelty rate in Task 2).

The Vanilla RNN is simplest but can struggle with long-range dependencies.
The BLSTM has more parameters and richer training signal.
The Attention RNN explicitly models dependencies via attention and
typically produces the most coherent outputs.
""")

    # Save report
    out_path = os.path.join(OUTPUT_DIR, "qualitative_analysis.txt")
    with open(out_path, "w") as f:
        f.write("\n".join(report_lines))
    print(f"\nReport saved → {out_path}")
    print("\nTask 3 complete.\n")


if __name__ == "__main__":
    main()
