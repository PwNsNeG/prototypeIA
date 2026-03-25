import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ── Hyperparameters ───────────────────────────────────────────────
# These match your dataset exactly — don't change VOCAB_SIZE or BLOCK_SIZE
VOCAB_SIZE  = 91    # from your vocab.json
BLOCK_SIZE  = 128   # must match batcher.py
N_EMBD      = 128   # embedding dimension
N_HEAD      = 4     # attention heads (N_EMBD must be divisible by N_HEAD)
N_LAYER     = 4     # number of transformer blocks
DROPOUT     = 0.1   # regularization — prevents overfitting on small data

# ── 1. Self-Attention Head ────────────────────────────────────────
class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(N_EMBD, head_size, bias=False)
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)
        self.dropout = nn.Dropout(DROPOUT)
        # causal mask: position i can only attend to positions <= i
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE))
        )

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)

        # Scaled dot-product attention
        scale = k.shape[-1] ** -0.5
        wei = q @ k.transpose(-2, -1) * scale   # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        return wei @ v   # (B, T, head_size)


# ── 2. Multi-Head Attention ───────────────────────────────────────
class MultiHeadAttention(nn.Module):
    """N_HEAD attention heads running in parallel, then projected."""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads   = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj    = nn.Linear(N_EMBD, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


# ── 3. Feed-Forward Block ─────────────────────────────────────────
class FeedForward(nn.Module):
    """Simple MLP: expand to 4× width, ReLU, project back."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_EMBD, 4 * N_EMBD),
            nn.ReLU(),
            nn.Linear(4 * N_EMBD, N_EMBD),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        return self.net(x)


# ── 4. Transformer Block ──────────────────────────────────────────
class Block(nn.Module):
    """One full transformer block: attention + feed-forward, with residuals."""

    def __init__(self):
        super().__init__()
        head_size = N_EMBD // N_HEAD
        self.sa   = MultiHeadAttention(N_HEAD, head_size)
        self.ff   = FeedForward()
        self.ln1  = nn.LayerNorm(N_EMBD)
        self.ln2  = nn.LayerNorm(N_EMBD)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))   # residual + attention
        x = x + self.ff(self.ln2(x))   # residual + feed-forward
        return x


# ── 5. Full Language Model ────────────────────────────────────────
class MoliereGPT(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding    = nn.Embedding(VOCAB_SIZE, N_EMBD)
        self.position_embedding = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks  = nn.Sequential(*[Block() for _ in range(N_LAYER)])
        self.ln_final = nn.LayerNorm(N_EMBD)
        self.lm_head  = nn.Linear(N_EMBD, VOCAB_SIZE)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        device = idx.device

        # Token + position embeddings
        tok_emb = self.token_embedding(idx)                              # (B, T, N_EMBD)
        pos_emb = self.position_embedding(torch.arange(T, device=device))  # (T, N_EMBD)
        x = tok_emb + pos_emb                                           # (B, T, N_EMBD)

        # Transformer blocks
        x = self.blocks(x)
        x = self.ln_final(x)

        # Project to vocab
        logits = self.lm_head(x)   # (B, T, VOCAB_SIZE)

        # Loss (only computed during training)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40):
        """Autoregressively generate text given a starting context."""
        for _ in range(max_new_tokens):
            # Crop context to BLOCK_SIZE
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature   # (B, VOCAB_SIZE)

            # Top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat([idx, idx_next], dim=1)

        return idx


# ── 6. Model summary ──────────────────────────────────────────────
if __name__ == "__main__":
    import json

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = MoliereGPT().to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Device           : {device}")
    print(f"Vocab size       : {VOCAB_SIZE}")
    print(f"Embedding dim    : {N_EMBD}")
    print(f"Attention heads  : {N_HEAD}")
    print(f"Layers           : {N_LAYER}")
    print(f"Block size       : {BLOCK_SIZE}")
    print(f"Total params     : {total_params:,}")
    print(f"Trainable params : {trainable:,}")

    # Forward pass test
    x = torch.randint(0, VOCAB_SIZE, (4, BLOCK_SIZE), device=device)
    y = torch.randint(0, VOCAB_SIZE, (4, BLOCK_SIZE), device=device)
    logits, loss = model(x, y)

    print(f"\nForward pass test:")
    print(f"  Input shape  : {tuple(x.shape)}")
    print(f"  Logits shape : {tuple(logits.shape)}")
    print(f"  Loss         : {loss.item():.4f}  (expect ~{math.log(VOCAB_SIZE):.2f} at random init)")

    # Generation test (untrained — will be gibberish)
    with open("dataset/data/vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
    itos = {int(k): v for k, v in vocab["itos"].items()}
    stoi = vocab["stoi"]

    prompt = "VALERE\n"
    ctx = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long, device=device)
    out = model.generate(ctx, max_new_tokens=80)
    generated = "".join(itos[i] for i in out[0].tolist())
    print(f"\nGeneration test (untrained gibberish):")
    print(f"  {repr(generated)}")

    print("\nModel ready for training.")
