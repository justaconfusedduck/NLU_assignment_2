
import os, time, torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tabulate import tabulate

from config import (
    NAMES_FILE, MODEL_DIR, OUTPUT_DIR,
    PAD_TOKEN, SOS_TOKEN, EOS_TOKEN,
    EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS,
    LEARNING_RATE, BATCH_SIZE, NUM_EPOCHS,
)
from task1_models import VanillaRNN, BLSTMGenerator, AttentionRNN


# Character vocabulary

def build_vocab(names):
    chars = sorted(set("".join(names)))
    tokens = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN] + chars
    char_to_idx = {c: i for i, c in enumerate(tokens)}
    idx_to_char = {i: c for c, i in char_to_idx.items()}
    return char_to_idx, idx_to_char


# Dataset

class NamesDataset(Dataset):
    def __init__(self, names, char_to_idx):
        self.data = []
        sos = char_to_idx[SOS_TOKEN]
        eos = char_to_idx[EOS_TOKEN]
        for name in names:
            idxs = [sos] + [char_to_idx[c] for c in name] + [eos]
            self.data.append(torch.tensor(idxs, dtype=torch.long))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def collate_fn(batch):
    """Pad sequences to equal length in batch."""
    lengths = [len(seq) for seq in batch]
    max_len = max(lengths)
    padded = torch.zeros(len(batch), max_len, dtype=torch.long)
    for i, seq in enumerate(batch):
        padded[i, :len(seq)] = seq
    return padded


# Training loop

def train_model(model, dataloader, pad_idx, num_epochs, lr, device):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    t0 = time.time()
    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0
        n_batches = 0
        for batch in dataloader:
            batch = batch.to(device)
            inputs  = batch[:, :-1]        # everything except last
            targets = batch[:, 1:]         # everything except first

            logits, _ = model(inputs)
            loss = criterion(logits.reshape(-1, logits.size(-1)),
                             targets.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / n_batches

        if epoch % 10 == 0 or epoch == 1:
            print(f"    Epoch {epoch:3d}/{num_epochs}  loss={avg_loss:.4f}")

    elapsed = time.time() - t0
    return avg_loss, elapsed


# Main

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    print("=" * 60)
    print("TASK 1: Model Training")
    print("=" * 60)

    # Load names
    if not os.path.exists(NAMES_FILE):
        print(f"ERROR: {NAMES_FILE} not found. Run task0_dataset.py first.")
        return

    with open(NAMES_FILE, "r") as f:
        names = [line.strip() for line in f if line.strip()]
    print(f"\nLoaded {len(names)} training names.")

    # Build vocab
    char_to_idx, idx_to_char = build_vocab(names)
    vocab_size = len(char_to_idx)
    pad_idx = char_to_idx[PAD_TOKEN]
    print(f"Vocabulary size: {vocab_size} characters")

    # Save vocab for downstream tasks
    import pickle
    vocab_path = os.path.join(MODEL_DIR, "vocab.pkl")
    with open(vocab_path, "wb") as f:
        pickle.dump({"char_to_idx": char_to_idx, "idx_to_char": idx_to_char}, f)

    # Dataset & DataLoader
    dataset = NamesDataset(names, char_to_idx)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                         collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Define models
    models = [
        VanillaRNN(vocab_size, EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS),
        BLSTMGenerator(vocab_size, EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS),
        AttentionRNN(vocab_size, EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS),
    ]

    summary_rows = []

    for model in models:
        print("─" * 55)
        print(f"  Training: {model.name}")
        print("─" * 55)
        n_params = count_params(model)
        print(f"  Architecture  : {model.name}")
        print(f"  Embed size    : {EMBED_SIZE}")
        print(f"  Hidden size   : {HIDDEN_SIZE}")
        print(f"  Num layers    : {NUM_LAYERS}")
        print(f"  Learning rate : {LEARNING_RATE}")
        print(f"  Trainable params: {n_params:,}")
        print()

        final_loss, elapsed = train_model(
            model, loader, pad_idx, NUM_EPOCHS, LEARNING_RATE, device
        )

        # Save model
        tag = model.name.lower().replace(" ", "_")
        save_path = os.path.join(MODEL_DIR, f"{tag}.pt")
        torch.save(model.state_dict(), save_path)
        print(f"\n  Model saved → {save_path}")

        # Generate a few sample names
        sos_idx = char_to_idx[SOS_TOKEN]
        eos_idx = char_to_idx[EOS_TOKEN]
        model.to(device)
        samples = [model.generate(sos_idx, eos_idx, char_to_idx, idx_to_char)
                   for _ in range(5)]
        print(f"  Sample names : {', '.join(samples)}\n")

        summary_rows.append([
            model.name, f"{n_params:,}", HIDDEN_SIZE, NUM_LAYERS,
            LEARNING_RATE, f"{final_loss:.4f}", f"{elapsed:.1f}s"
        ])

    # Summary table
    print("\n" + "=" * 70)
    print("  MODEL COMPARISON")
    print("=" * 70)
    headers = ["Model", "Params", "Hidden", "Layers", "LR", "Final Loss", "Time"]
    print(tabulate(summary_rows, headers=headers, tablefmt="pretty"))

    table_path = os.path.join(OUTPUT_DIR, "model_summary.txt")
    with open(table_path, "w") as f:
        f.write(tabulate(summary_rows, headers=headers, tablefmt="grid"))
    print(f"\nSummary saved → {table_path}")
    print("\nTask 1 complete.\n")


if __name__ == "__main__":
    main()
