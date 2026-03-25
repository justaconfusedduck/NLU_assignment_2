
import torch
import torch.nn as nn
import torch.nn.functional as F


#  1. Vanilla RNN

class VanillaRNNCell(nn.Module):
    """Elman RNN cell: h_t = tanh(W_ih·x_t + W_hh·h_{t-1} + b)"""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.W_ih = nn.Linear(input_size, hidden_size)
        self.W_hh = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x, h):
        return torch.tanh(self.W_ih(x) + self.W_hh(h))


class VanillaRNN(nn.Module):
    """Multi-layer Vanilla RNN for character-level generation."""

    def __init__(self, vocab_size, embed_size, hidden_size, num_layers=2):
        super().__init__()
        self.name = "Vanilla RNN"
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.cells = nn.ModuleList()
        for i in range(num_layers):
            in_sz = embed_size if i == 0 else hidden_size
            self.cells.append(VanillaRNNCell(in_sz, hidden_size))
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        B, T = x.shape
        if hidden is None:
            hidden = self.init_hidden(B, x.device)

        emb = self.embedding(x)                     # (B, T, E)
        outputs = []
        for t in range(T):
            inp = emb[:, t, :]
            new_h = []
            for i, cell in enumerate(self.cells):
                h = cell(inp, hidden[i])
                inp = self.dropout(h)
                new_h.append(h)
            hidden = new_h
            outputs.append(inp)

        out = torch.stack(outputs, dim=1)            # (B, T, H)
        return self.fc(out), hidden

    def init_hidden(self, batch_size, device):
        return [torch.zeros(batch_size, self.hidden_size, device=device)
                for _ in range(self.num_layers)]

    def generate(self, sos_idx, eos_idx, char_to_idx, idx_to_char,
                 max_len=25, temperature=0.8):
        self.eval()
        device = next(self.parameters()).device
        hidden = self.init_hidden(1, device)
        inp = torch.tensor([[sos_idx]], device=device)
        result = []
        with torch.no_grad():
            for _ in range(max_len):
                logits, hidden = self.forward(inp, hidden)
                logits = logits[:, -1, :] / temperature
                probs = F.softmax(logits, dim=-1)
                idx = torch.multinomial(probs, 1).item()
                if idx == eos_idx:
                    break
                result.append(idx_to_char[idx])
                inp = torch.tensor([[idx]], device=device)
        return "".join(result)


#  2. BLSTM Generator

class LSTMCellScratch(nn.Module):
    """Hand-coded LSTM cell with forget / input / output gates."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        combined = input_size + hidden_size
        self.W = nn.Linear(combined, 4 * hidden_size)
        self.hidden_size = hidden_size

    def forward(self, x, h, c):
        combined = torch.cat([x, h], dim=-1)
        gates = self.W(combined)
        i, f, g, o = gates.chunk(4, dim=-1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c_new = f * c + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, c_new


class BLSTMGenerator(nn.Module):
    """
    Bidirectional LSTM for character-level generation.
    Training  : forward + backward LSTM, outputs concatenated (2H).
    Generation: forward LSTM only (backward zeroed out).
    """

    def __init__(self, vocab_size, embed_size, hidden_size, num_layers=2):
        super().__init__()
        self.name = "BLSTM"
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_size)

        # Each direction is independent: layer 0 takes embed, layer 1+ takes hidden
        self.fwd_cells = nn.ModuleList()
        self.bwd_cells = nn.ModuleList()
        for i in range(num_layers):
            in_sz = embed_size if i == 0 else hidden_size
            self.fwd_cells.append(LSTMCellScratch(in_sz, hidden_size))
            self.bwd_cells.append(LSTMCellScratch(in_sz, hidden_size))

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(2 * hidden_size, vocab_size)

    def _run_direction(self, cells, emb_seq, B, device):
        """Run one direction over a list of (B, E) tensors."""
        T = len(emb_seq)
        h_list = []
        h = [torch.zeros(B, self.hidden_size, device=device)
             for _ in range(self.num_layers)]
        c = [torch.zeros(B, self.hidden_size, device=device)
             for _ in range(self.num_layers)]
        for t in range(T):
            inp = emb_seq[t]
            for i, cell in enumerate(cells):
                h[i], c[i] = cell(inp, h[i], c[i])
                inp = self.dropout(h[i])
            h_list.append(h[-1])
        return h_list                                # list of (B, H)

    def forward(self, x, hidden=None):
        B, T = x.shape
        device = x.device
        emb = self.embedding(x)                      # (B, T, E)
        emb_list = [emb[:, t, :] for t in range(T)]

        fwd_hs = self._run_direction(self.fwd_cells, emb_list, B, device)
        bwd_hs = self._run_direction(self.bwd_cells, emb_list[::-1], B, device)
        bwd_hs = bwd_hs[::-1]

        combined = [torch.cat([fwd_hs[t], bwd_hs[t]], dim=-1) for t in range(T)]
        out = torch.stack(combined, dim=1)            # (B, T, 2H)
        return self.fc(out), None

    def init_hidden(self, batch_size, device):
        return None

    def generate(self, sos_idx, eos_idx, char_to_idx, idx_to_char,
                 max_len=25, temperature=0.8):
        self.eval()
        device = next(self.parameters()).device
        result = []
        h = [torch.zeros(1, self.hidden_size, device=device)
             for _ in range(self.num_layers)]
        c = [torch.zeros(1, self.hidden_size, device=device)
             for _ in range(self.num_layers)]
        inp_idx = sos_idx

        with torch.no_grad():
            for _ in range(max_len):
                emb = self.embedding(torch.tensor([[inp_idx]], device=device))
                inp = emb[:, 0, :]
                for i, cell in enumerate(self.fwd_cells):
                    h[i], c[i] = cell(inp, h[i], c[i])
                    inp = h[i]
                # backward part zeroed → concat with zeros
                combined = torch.cat([h[-1], torch.zeros_like(h[-1])], dim=-1)
                logits = self.fc(combined) / temperature
                probs = F.softmax(logits, dim=-1)
                idx = torch.multinomial(probs, 1).item()
                if idx == eos_idx:
                    break
                result.append(idx_to_char[idx])
                inp_idx = idx
        return "".join(result)


#  3. RNN with Attention

class AttentionRNN(nn.Module):
    """
    RNN with additive (Bahdanau-style) attention over all previous
    hidden states.  At time t, the model attends to h_1 … h_t to
    produce a context vector that is concatenated with h_t before
    the output projection.
    """

    def __init__(self, vocab_size, embed_size, hidden_size, num_layers=2):
        super().__init__()
        self.name = "Attention RNN"
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.cells = nn.ModuleList()
        for i in range(num_layers):
            in_sz = embed_size if i == 0 else hidden_size
            self.cells.append(VanillaRNNCell(in_sz, hidden_size))

        # Attention parameters
        self.W_attn = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_attn = nn.Linear(hidden_size, 1, bias=False)

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(2 * hidden_size, vocab_size)   # concat(h, ctx)

    def _attend(self, query, keys):
        """
        query : (B, H)
        keys  : (B, T, H)   all hidden states collected so far
        returns context (B, H) and attention weights (B, T)
        """
        # additive attention
        scores = self.v_attn(torch.tanh(
            self.W_attn(keys) + query.unsqueeze(1)
        )).squeeze(-1)                                 # (B, T)
        weights = F.softmax(scores, dim=-1)            # (B, T)
        ctx = (weights.unsqueeze(-1) * keys).sum(dim=1)  # (B, H)
        return ctx, weights

    def forward(self, x, hidden=None):
        B, T = x.shape
        device = x.device
        if hidden is None:
            hidden = [torch.zeros(B, self.hidden_size, device=device)
                      for _ in range(self.num_layers)]

        emb = self.embedding(x)
        all_h = []
        outputs = []

        for t in range(T):
            inp = emb[:, t, :]
            new_h = []
            for i, cell in enumerate(self.cells):
                h = cell(inp, hidden[i])
                inp = self.dropout(h)
                new_h.append(h)
            hidden = new_h
            top_h = hidden[-1]
            all_h.append(top_h)

            keys = torch.stack(all_h, dim=1)          # (B, t+1, H)
            ctx, _ = self._attend(top_h, keys)
            combined = torch.cat([top_h, ctx], dim=-1)  # (B, 2H)
            outputs.append(combined)

        out = torch.stack(outputs, dim=1)              # (B, T, 2H)
        return self.fc(out), hidden

    def init_hidden(self, batch_size, device):
        return [torch.zeros(batch_size, self.hidden_size, device=device)
                for _ in range(self.num_layers)]

    def generate(self, sos_idx, eos_idx, char_to_idx, idx_to_char,
                 max_len=25, temperature=0.8):
        self.eval()
        device = next(self.parameters()).device
        hidden = self.init_hidden(1, device)
        inp = torch.tensor([[sos_idx]], device=device)
        result = []
        all_h = []

        with torch.no_grad():
            for _ in range(max_len):
                emb = self.embedding(inp)[:, 0, :]
                new_h = []
                x = emb
                for i, cell in enumerate(self.cells):
                    h = cell(x, hidden[i])
                    x = h
                    new_h.append(h)
                hidden = new_h
                top_h = hidden[-1]
                all_h.append(top_h)

                keys = torch.stack(all_h, dim=1)
                ctx, _ = self._attend(top_h, keys)
                combined = torch.cat([top_h, ctx], dim=-1)
                logits = self.fc(combined) / temperature
                probs = F.softmax(logits, dim=-1)
                idx = torch.multinomial(probs, 1).item()
                if idx == eos_idx:
                    break
                result.append(idx_to_char[idx])
                inp = torch.tensor([[idx]], device=device)
        return "".join(result)
