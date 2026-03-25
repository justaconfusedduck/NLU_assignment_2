import os
import time
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import numpy as np

# Vocabulary & Negative Sampling
class Vocab:
    def __init__(self, sentences, min_count=2):
        self.word2idx = {}
        self.idx2word = {}
        self.word_freqs = Counter()
        self.total_words = 0
        
        # Count words
        for sentence in sentences:
            for word in sentence:
                self.word_freqs[word] += 1
                self.total_words += 1
                
        # Filter by min_count and build mappings
        idx = 0
        self.word_counts = []
        for word, count in self.word_freqs.most_common():
            if count >= min_count:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                self.word_counts.append(count)
                idx += 1
                
        self.vocab_size = len(self.word2idx)
        print(f"Vocab size (min_count={min_count}): {self.vocab_size:,}")

        # Negative sampling distribution (Unigram distribution raised to 3/4)
        counts = np.array(self.word_counts)
        freqs = counts ** 0.75
        self.unigram_dist = freqs / np.sum(freqs)

    def get_negative_samples(self, num_samples):
        # We use np.random.choice to sample from the unigram distribution
        return np.random.choice(self.vocab_size, size=num_samples, p=self.unigram_dist, replace=True)


# Dataset Preparation
class Word2VecDataset(Dataset):
    def __init__(self, sentences, vocab, window_size, sg, negative):
        """
        sg=0 for CBOW, sg=1 for Skip-gram.
        """
        self.vocab = vocab
        self.window_size = window_size
        self.sg = sg
        self.negative = negative
        self.data = []
        
        # Build context-target pairs
        # For CBOW: context = list of indices, target = single index
        # For Skip-gram: context = single index, target = single index
        
        for sentence in sentences:
            # Convert sentence to indices, skipping unknown words
            indices = [self.vocab.word2idx[w] for w in sentence if w in self.vocab.word2idx]
            n = len(indices)
            
            for i in range(n):
                target_word = indices[i]
                start = max(0, i - self.window_size)
                end = min(n, i + self.window_size + 1)
                context_words = [indices[j] for j in range(start, end) if j != i]
                
                if not context_words:
                    continue
                    
                if self.sg == 0:  # CBOW
                    # Pad context to fixed length 2*window_size for easier batching
                    # Since we average embeddings anyway, we can pad with 0s and keep track of valid length,
                    # but an easier approach is to pad identically, or just average manually.
                    # For simplicity, we can pad with a dummy index 0 (and handle it), but 
                    # let's just pad dynamically with indices and average in model.
                    # Or even simpler: keep context as list, pad with first context word (won't change average much).
                    # Actually, we can pad with a special index, but PyTorch embedding allows padding_idx.
                    # Let's pad with 0, and we will define our models properly. Wait, index 0 is a real word.
                    # Let's use `vocab_size` as padding_idx.
                    padded_ctx = context_words + [self.vocab.vocab_size] * (2 * self.window_size - len(context_words))
                    self.data.append((padded_ctx, target_word, len(context_words)))
                else:  # Skip-gram
                    for ctx_word in context_words:
                        self.data.append((target_word, ctx_word))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if self.sg == 0: # CBOW
            context, target, valid_len = self.data[idx]
            neg_samples = self.vocab.get_negative_samples(self.negative)
            return torch.tensor(target, dtype=torch.long), torch.tensor(context, dtype=torch.long), torch.tensor(valid_len, dtype=torch.float), torch.tensor(neg_samples, dtype=torch.long)
        else: # Skip-gram
            target, context = self.data[idx]
            neg_samples = self.vocab.get_negative_samples(self.negative)
            return torch.tensor(target, dtype=torch.long), torch.tensor(context, dtype=torch.long), torch.tensor(neg_samples, dtype=torch.long)


# Models
class CBOWModel(nn.Module):
    def __init__(self, vocab_size, embed_size):
        super(CBOWModel, self).__init__()
        # We add 1 to vocab_size for the padding token
        self.embeddings = nn.Embedding(vocab_size + 1, embed_size, padding_idx=vocab_size)
        self.context_embeddings = nn.Embedding(vocab_size + 1, embed_size, padding_idx=vocab_size)
        
        # Initialize
        init_range = 1.0 / embed_size
        nn.init.uniform_(self.embeddings.weight.data, -init_range, init_range)
        nn.init.uniform_(self.context_embeddings.weight.data, -init_range, init_range)
        # padding vector to zero
        self.embeddings.weight.data[vocab_size].zero_()
        self.context_embeddings.weight.data[vocab_size].zero_()

    def forward(self, target, context, valid_len, neg_samples):
        # context: (batch, seq_len)
        # target: (batch,)
        # valid_len: (batch,)
        # neg_samples: (batch, num_neg)
        
        # We look up context words and average them
        # context_embeds: (batch, seq_len, embed_size)
        c_embeds = self.context_embeddings(context) 
        # (batch, embed_size)
        c_embeds = torch.sum(c_embeds, dim=1) / valid_len.unsqueeze(1)
        
        # Target vectors (batch, embed_size)
        t_embeds = self.embeddings(target)
        
        # Negative samples vectors (batch, num_neg, embed_size)
        n_embeds = self.embeddings(neg_samples)
        
        # Positive score: dot product of context and target
        # (batch, 1)
        try:
            pos_score = torch.sum(c_embeds * t_embeds, dim=1)
        except RuntimeError as e:
            print(f"c_embeds shape: {c_embeds.shape}")
            print(f"t_embeds shape: {t_embeds.shape}")
            raise e
        pos_loss = -torch.nn.functional.logsigmoid(pos_score)
        
        # Negative score
        # (batch, num_neg)
        neg_score = torch.bmm(n_embeds, c_embeds.unsqueeze(2)).squeeze(2)
        neg_loss = -torch.sum(torch.nn.functional.logsigmoid(-neg_score), dim=1)
        
        return (pos_loss + neg_loss).mean()

        
class SkipGramModel(nn.Module):
    def __init__(self, vocab_size, embed_size):
        super(SkipGramModel, self).__init__()
        self.embeddings = nn.Embedding(vocab_size, embed_size)
        self.context_embeddings = nn.Embedding(vocab_size, embed_size)
        
        init_range = 1.0 / embed_size
        nn.init.uniform_(self.embeddings.weight.data, -init_range, init_range)
        nn.init.uniform_(self.context_embeddings.weight.data, -init_range, init_range)

    def forward(self, target, context, neg_samples):
        # target: (batch,) represents center word
        # context: (batch,) represents one context word
        # neg_samples: (batch, num_neg)
        
        t_embeds = self.embeddings(target) # (batch, embed_size)
        c_embeds = self.context_embeddings(context) # (batch, embed_size)
        n_embeds = self.context_embeddings(neg_samples) # (batch, num_neg, embed_size)
        
        # Positive score
        pos_score = torch.sum(t_embeds * c_embeds, dim=1)
        pos_loss = -torch.nn.functional.logsigmoid(pos_score)
        
        # Negative score
        neg_score = torch.bmm(n_embeds, t_embeds.unsqueeze(2)).squeeze(2)
        neg_loss = -torch.sum(torch.nn.functional.logsigmoid(-neg_score), dim=1)
        
        return (pos_loss + neg_loss).mean()

# Training Wrapper
def train_custom_word2vec(sentences, sg, vector_size, window, negative, epochs=20, min_count=2, batch_size=2048):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    
    vocab = Vocab(sentences, min_count=min_count)
    dataset = Word2VecDataset(sentences, vocab, window_size=window, sg=sg, negative=negative)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    if sg == 0:
        model = CBOWModel(vocab.vocab_size, vector_size).to(device)
    else:
        model = SkipGramModel(vocab.vocab_size, vector_size).to(device)
        
    optimizer = optim.SparseAdam(model.parameters(), lr=0.01) if not hasattr(model, 'padding_idx') else optim.Adam(model.parameters(), lr=0.01)
    # Actually wait, SparseAdam works with sparse gradients default. But standard Adam is fine (faster iteration but might be less memory efficient).
    # Since vocabulary is ~ few thousands, standard Adam is perfectly fine.
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    
    model.train()
    
    t0 = time.time()
    final_loss = 0.0
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch in dataloader:
            optimizer.zero_grad()
            batch = [b.to(device) for b in batch]
            if sg == 0: # CBOW
                loss = model(*batch)
            else: # Skip-gram
                loss = model(*batch)
                
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        # print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}")
        final_loss = epoch_loss

    elapsed = time.time() - t0
    
    # Extract learned embeddings. 
    # For Word2Vec, usually target embeddings are used as the final word vectors.
    embeddings = model.embeddings.weight.data.cpu().numpy()
    if sg == 0:
        # Remove padding embedding from CBOW
        embeddings = embeddings[:-1]
        
    custom_model = CustomWord2Vec(embeddings, vocab.word2idx, vocab.idx2word)
    return custom_model, elapsed, final_loss

# Custom Word2Vec Wrapper Class
class CustomWord2Vec:
    def __init__(self, embeddings, word2idx, idx2word):
        self.embeddings = embeddings
        self.word2idx = word2idx
        self.idx2word = idx2word
        
        # Mimic gensim's model.wv dictionary-like access
        class WV:
            def __init__(self, w2i, e):
                self.w2i = w2i
                self.e = e
            def __contains__(self, word):
                return word in self.w2i
            def __getitem__(self, word):
                return self.e[self.w2i[word]]
            def __len__(self):
                return len(self.w2i)
            
            def most_similar(self, positive, negative=None, topn=5):
                if isinstance(positive, str):
                    positive = [positive]
                negative = negative or []
                
                pos_idx = [self.w2i[w] for w in positive if w in self.w2i]
                neg_idx = [self.w2i[w] for w in negative if w in self.w2i]
                
                if not pos_idx and not neg_idx:
                    return []
                    
                # Calculate query vector
                vec = np.zeros_like(self.e[0])
                for idx in pos_idx:
                    vec += self.e[idx]
                for idx in neg_idx:
                    vec -= self.e[idx]
                    
                # Normalize query vector
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                    
                # Calculate cosine similarity with all words
                norms = np.linalg.norm(self.e, axis=1)
                sims = np.dot(self.e, vec) / (norms + 1e-10)
                
                # Sort and get topn
                sorted_idx = np.argsort(sims)[::-1]
                
                results = []
                for idx in sorted_idx:
                    word = list(self.w2i.keys())[list(self.w2i.values()).index(idx)]
                    if word not in positive and word not in negative:
                        results.append((word, float(sims[idx])))
                        if len(results) == topn:
                            break
                return results

        self.wv = WV(word2idx, embeddings)

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump({
                "embeddings": self.embeddings,
                "word2idx": self.word2idx,
                "idx2word": self.idx2word
            }, f)
            
    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        return cls(data["embeddings"], data["word2idx"], data["idx2word"])

