import torch
import json
import os
import math
from model import MoliereGPT, VOCAB_SIZE, BLOCK_SIZE, N_EMBD, N_HEAD, N_LAYER

# ── Config ────────────────────────────────────────────────────────
DATA_DIR  = "dataset/data"
CKPT_PATH = "checkpoints/best.pt"
EXPORT_DIR = "export"
os.makedirs(EXPORT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Load vocab ────────────────────────────────────────────────────
with open(os.path.join(DATA_DIR, "vocab.json"), encoding="utf-8") as f:
    vocab = json.load(f)

# ── Load checkpoint ───────────────────────────────────────────────
ckpt  = torch.load(CKPT_PATH, map_location=DEVICE)
model = MoliereGPT().to(DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()

total_params = sum(p.numel() for p in model.parameters())

# ── 1. Full bundle (.pt) ─────────────────────────────────────────
# Everything needed to reload and run the model in one file
bundle = {
    "model_state":  ckpt["model"],
    "vocab":        vocab,
    "config": {
        "vocab_size":  VOCAB_SIZE,
        "block_size":  BLOCK_SIZE,
        "n_embd":      N_EMBD,
        "n_head":      N_HEAD,
        "n_layer":     N_LAYER,
        "total_params": total_params,
    },
    "training": {
        "step":        ckpt["step"],
        "val_loss":    ckpt["val_loss"],
        "perplexity":  math.exp(ckpt["val_loss"]),
        "dataset":     "grlll/tiny-moliere",
        "language":    "French classical theatre",
    }
}
bundle_path = os.path.join(EXPORT_DIR, "molieregpt.pt")
torch.save(bundle, bundle_path)
print(f"Bundle saved   : {bundle_path}")
print(f"  Size         : {os.path.getsize(bundle_path) / 1024 / 1024:.2f} MB")

# ── 2. Weights only (.bin) ────────────────────────────────────────
# Minimal file — just the weights, no metadata
weights_path = os.path.join(EXPORT_DIR, "molieregpt_weights.bin")
torch.save(model.state_dict(), weights_path)
print(f"Weights saved  : {weights_path}")
print(f"  Size         : {os.path.getsize(weights_path) / 1024 / 1024:.2f} MB")

# ── 3. Config + vocab JSON ────────────────────────────────────────
# Human-readable metadata
meta = {
    "model_name":   "MoliereGPT",
    "architecture": "character-level transformer",
    "config": {
        "vocab_size":  VOCAB_SIZE,
        "block_size":  BLOCK_SIZE,
        "n_embd":      N_EMBD,
        "n_head":      N_HEAD,
        "n_layer":     N_LAYER,
        "total_params": total_params,
    },
    "training": {
        "dataset":     "grlll/tiny-moliere",
        "language":    "French classical theatre",
        "train_tokens": 2094088,
        "val_tokens":   232677,
        "steps":       ckpt["step"],
        "val_loss":    round(ckpt["val_loss"], 4),
        "perplexity":  round(math.exp(ckpt["val_loss"]), 2),
    },
    "vocab": vocab,
    "weights_file": "molieregpt_weights.bin",
    "usage": {
        "load":     "bundle = torch.load('molieregpt.pt')",
        "generate": "model.generate(ctx, max_new_tokens=200, temperature=0.8)"
    }
}
meta_path = os.path.join(EXPORT_DIR, "molieregpt_meta.json")
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print(f"Metadata saved : {meta_path}")

# ── 4. Self-contained loader (no model.py needed) ────────────────
# Anyone can load and run this with just PyTorch installed
loader_code = '''import torch
import torch.nn as nn
import torch.nn.functional as F

def load_molieregpt(bundle_path="molieregpt.pt", device="cpu"):
    bundle = torch.load(bundle_path, map_location=device)
    cfg    = bundle["config"]
    vocab  = bundle["vocab"]

    class Head(nn.Module):
        def __init__(self, n_embd, head_size, block_size, dropout=0.1):
            super().__init__()
            self.key   = nn.Linear(n_embd, head_size, bias=False)
            self.query = nn.Linear(n_embd, head_size, bias=False)
            self.value = nn.Linear(n_embd, head_size, bias=False)
            self.dropout = nn.Dropout(dropout)
            self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        def forward(self, x):
            B, T, C = x.shape
            k, q, v = self.key(x), self.query(x), self.value(x)
            wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5
            wei = wei.masked_fill(self.tril[:T,:T]==0, float("-inf"))
            wei = self.dropout(F.softmax(wei, dim=-1))
            return wei @ v

    class MultiHeadAttention(nn.Module):
        def __init__(self, n_embd, n_head, block_size, dropout=0.1):
            super().__init__()
            hs = n_embd // n_head
            self.heads   = nn.ModuleList([Head(n_embd, hs, block_size, dropout) for _ in range(n_head)])
            self.proj    = nn.Linear(n_embd, n_embd)
            self.dropout = nn.Dropout(dropout)
        def forward(self, x):
            return self.dropout(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))

    class FeedForward(nn.Module):
        def __init__(self, n_embd, dropout=0.1):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_embd, 4*n_embd), nn.ReLU(),
                nn.Linear(4*n_embd, n_embd), nn.Dropout(dropout))
        def forward(self, x): return self.net(x)

    class Block(nn.Module):
        def __init__(self, n_embd, n_head, block_size, dropout=0.1):
            super().__init__()
            hs = n_embd // n_head
            self.sa  = MultiHeadAttention(n_embd, n_head, block_size, dropout)
            self.ff  = FeedForward(n_embd, dropout)
            self.ln1 = nn.LayerNorm(n_embd)
            self.ln2 = nn.LayerNorm(n_embd)
        def forward(self, x):
            return x + self.ff(self.ln2(x + self.sa(self.ln1(x))))

    class MoliereGPT(nn.Module):
        def __init__(self, vocab_size, block_size, n_embd, n_head, n_layer):
            super().__init__()
            self.block_size = block_size
            self.tok_emb = nn.Embedding(vocab_size, n_embd)
            self.pos_emb = nn.Embedding(block_size, n_embd)
            self.blocks  = nn.Sequential(*[Block(n_embd, n_head, block_size) for _ in range(n_layer)])
            self.ln      = nn.LayerNorm(n_embd)
            self.head    = nn.Linear(n_embd, vocab_size)
        def forward(self, idx):
            B, T = idx.shape
            x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
            return self.head(self.ln(self.blocks(x)))
        @torch.no_grad()
        def generate(self, idx, max_new_tokens=200, temperature=0.8, top_k=40):
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.block_size:]
                logits   = self(idx_cond)[:, -1, :] / temperature
                v, _     = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
                idx = torch.cat([idx, torch.multinomial(F.softmax(logits, dim=-1), 1)], dim=1)
            return idx

    model = MoliereGPT(**{k: cfg[k] for k in ["vocab_size","block_size","n_embd","n_head","n_layer"]})
    model.load_state_dict(bundle["model_state"])
    model.eval()

    stoi  = vocab["stoi"]
    itos  = {int(k): v for k, v in vocab["itos"].items()}
    valid = set(stoi.keys())

    def generate(prompt, max_new=200, temperature=0.8, top_k=40):
        prompt = "".join(c for c in prompt if c in valid) or "Le "
        ctx = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long)
        out = model.generate(ctx, max_new, temperature, top_k)
        return "".join(itos[i] for i in out[0].tolist())

    return model, generate, bundle["training"]

if __name__ == "__main__":
    model, generate, info = load_molieregpt()
    print(f"Loaded MoliereGPT — val loss {info[\'val_loss\']:.4f} · perplexity {info[\'perplexity\']:.2f}")
    print()
    print(generate("VALERE\\nJe veux "))
'''

loader_path = os.path.join(EXPORT_DIR, "load_molieregpt.py")
with open(loader_path, "w", encoding="utf-8") as f:
    f.write(loader_code)
print(f"Loader saved   : {loader_path}")

# ── Summary ───────────────────────────────────────────────────────
print(f"\n{'='*50}")
print(f"Export complete. Your export/ folder contains:")
print(f"")
print(f"  molieregpt.pt            full bundle (model+vocab+config)")
print(f"  molieregpt_weights.bin   weights only")
print(f"  molieregpt_meta.json     human-readable metadata")
print(f"  load_molieregpt.py       self-contained loader")
print(f"")
print(f"To share your model, copy the export/ folder.")
print(f"Anyone with PyTorch can run load_molieregpt.py directly.")
print(f"{'='*50}")
