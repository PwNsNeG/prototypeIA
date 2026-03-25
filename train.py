import torch
import json
import os
import numpy as np
import time
from model import MoliereGPT, VOCAB_SIZE, BLOCK_SIZE, N_EMBD, N_HEAD, N_LAYER



# Tell PyTorch to use all available CPU threads
torch.set_num_threads(os.cpu_count())
torch.set_num_interop_threads(os.cpu_count())
print(f"CPU cores        : {os.cpu_count()}")
print(f"Torch threads    : {torch.get_num_threads()}")
# ── Config ────────────────────────────────────────────────────────
DATA_DIR        = "dataset/data"
CHECKPOINT_DIR  = "checkpoints"
BATCH_SIZE      = 32
MAX_ITERS       = 36000      # total training steps
EVAL_INTERVAL   = 250       # evaluate on val set every N steps
EVAL_ITERS      = 50        # how many val batches to average for eval loss
LEARNING_RATE   = 3e-4
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ── Load vocab + data ─────────────────────────────────────────────
with open(os.path.join(DATA_DIR, "vocab.json"), encoding="utf-8") as f:
    vocab = json.load(f)
itos = {int(k): v for k, v in vocab["itos"].items()}
stoi = vocab["stoi"]

def decode(ids): return "".join(itos[i] for i in ids)

train_data = np.memmap(os.path.join(DATA_DIR, "train.bin"), dtype=np.int64, mode="r")
val_data   = np.memmap(os.path.join(DATA_DIR, "val.bin"),   dtype=np.int64, mode="r")

# ── Batch sampler ─────────────────────────────────────────────────
def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([torch.from_numpy(data[i    :i+BLOCK_SIZE  ].copy()) for i in ix])
    y = torch.stack([torch.from_numpy(data[i+1  :i+BLOCK_SIZE+1].copy()) for i in ix])
    return x.to(DEVICE), y.to(DEVICE)

# ── Eval loss (averaged over EVAL_ITERS batches) ──────────────────
@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = get_batch(split)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

# ── Sample helper (quick peek at quality during training) ─────────
@torch.no_grad()
def sample(prompt="Le ", max_new=120, temperature=0.8, top_k=40):
    model.eval()
    ctx = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long, device=DEVICE)
    out = model.generate(ctx, max_new_tokens=max_new, temperature=temperature, top_k=top_k)
    model.train()
    return decode(out[0].tolist())

# ── Model + optimizer ─────────────────────────────────────────────
model     = MoliereGPT().to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

total_params = sum(p.numel() for p in model.parameters())
print(f"Device     : {DEVICE}")
print(f"Parameters : {total_params:,}")
print(f"Training for {MAX_ITERS} steps  |  eval every {EVAL_INTERVAL} steps")
print("-" * 60)

# ── Training loop ─────────────────────────────────────────────────
best_val_loss = float("inf")
t0 = time.time()

for step in range(MAX_ITERS + 1):

    # ── Evaluate + sample periodically ──────────────────────────
    if step % EVAL_INTERVAL == 0:
        losses = estimate_loss()
        elapsed = time.time() - t0
        print(f"step {step:5d} | train loss {losses['train']:.4f} "
              f"| val loss {losses['val']:.4f} | {elapsed:.1f}s")

        # Save best checkpoint
        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]
            ckpt = {
                "step":       step,
                "val_loss":   best_val_loss,
                "model":      model.state_dict(),
                "optimizer":  optimizer.state_dict(),
                "config": {
                    "vocab_size": VOCAB_SIZE,
                    "block_size": BLOCK_SIZE,
                    "n_embd":     N_EMBD,
                    "n_head":     N_HEAD,
                    "n_layer":    N_LAYER,
                }
            }
            torch.save(ckpt, os.path.join(CHECKPOINT_DIR, "best.pt"))
            print(f"         → checkpoint saved (val loss {best_val_loss:.4f})")

        # Quick generation sample
        print(f"         → {repr(sample('Le '))}")
        print()

    if step == MAX_ITERS:
        break

    # ── Forward + backward + update ─────────────────────────────
    x, y    = get_batch("train")
    logits, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

# ── Final summary ─────────────────────────────────────────────────
total_time = time.time() - t0
print("-" * 60)
print(f"Training complete in {total_time/60:.1f} minutes")
print(f"Best val loss : {best_val_loss:.4f}")
print(f"Checkpoint    : checkpoints/best.pt")
print(f"\nFinal sample:")
print(sample("VALERE\nIl faut ", max_new=200, temperature=0.9))
