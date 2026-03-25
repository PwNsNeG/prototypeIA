import torch
import json
import numpy as np
import os
import math
from model import MoliereGPT, BLOCK_SIZE

# ── Config ────────────────────────────────────────────────────────
DATA_DIR   = "dataset/data"
CKPT_PATH  = "checkpoints/best.pt"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
EVAL_ITERS = 200   # more batches = more stable perplexity estimate

# ── Load vocab ────────────────────────────────────────────────────
with open(os.path.join(DATA_DIR, "vocab.json"), encoding="utf-8") as f:
    vocab = json.load(f)
itos = {int(k): v for k, v in vocab["itos"].items()}
stoi = vocab["stoi"]
def decode(ids): return "".join(itos[i] for i in ids)

# ── Load model from checkpoint ────────────────────────────────────
ckpt  = torch.load(CKPT_PATH, map_location=DEVICE)
model = MoliereGPT().to(DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()

print(f"Checkpoint step : {ckpt['step']}")
print(f"Saved val loss  : {ckpt['val_loss']:.4f}")
print(f"Perplexity      : {math.exp(ckpt['val_loss']):.2f}")

# ── Recompute loss over full val set ──────────────────────────────
val_data = np.memmap(os.path.join(DATA_DIR, "val.bin"), dtype=np.int64, mode="r")

def get_batch():
    ix = torch.randint(len(val_data) - BLOCK_SIZE, (32,))
    x  = torch.stack([torch.from_numpy(val_data[i  :i+BLOCK_SIZE  ].copy()) for i in ix])
    y  = torch.stack([torch.from_numpy(val_data[i+1:i+BLOCK_SIZE+1].copy()) for i in ix])
    return x.to(DEVICE), y.to(DEVICE)

print(f"\nEvaluating over {EVAL_ITERS} batches...")
losses = torch.zeros(EVAL_ITERS)
with torch.no_grad():
    for k in range(EVAL_ITERS):
        x, y = get_batch()
        _, loss = model(x, y)
        losses[k] = loss.item()

mean_loss   = losses.mean().item()
perplexity  = math.exp(mean_loss)
print(f"Val loss        : {mean_loss:.4f}")
print(f"Perplexity      : {perplexity:.2f}")

# ── What perplexity means at character level ──────────────────────
print(f"\nPerplexity interpretation:")
print(f"  Random model    : {math.exp(math.log(91)):.0f}  (= vocab size, 91)")
print(f"  Your model      : {perplexity:.1f}")
print(f"  Improvement     : {91 / perplexity:.1f}x better than random")

# ── Per-character accuracy ────────────────────────────────────────
print(f"\nPer-character accuracy:")
correct = 0
total   = 0
with torch.no_grad():
    for k in range(50):
        x, y    = get_batch()
        logits, _ = model(x, y)
        preds   = logits.argmax(dim=-1)
        correct += (preds == y).sum().item()
        total   += y.numel()
print(f"  Top-1 accuracy : {100 * correct / total:.1f}%")
print(f"  (predicting exact next character)")

# ── Qualitative samples at different temperatures ─────────────────
print(f"\n--- Samples at different temperatures ---\n")
prompts = ["VALERE\n", "Le Docteur\n", "Je ne sais pas "]

@torch.no_grad()
def sample(prompt, max_new=150, temperature=0.8, top_k=40):
    ctx = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long, device=DEVICE)
    out = model.generate(ctx, max_new_tokens=max_new, temperature=temperature, top_k=top_k)
    return decode(out[0].tolist())

for temp in [0.5, 0.8, 1.0]:
    print(f"Temperature {temp}:")
    for prompt in prompts:
        print(f"  Prompt: {repr(prompt)}")
        print(f"  Output: {repr(sample(prompt, temperature=temp))}")
    print()
