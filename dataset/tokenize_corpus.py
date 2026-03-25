import sys
import os
import json
import numpy as np

def main():
    if len(sys.argv) < 3:
        print("Usage: python3 tokenize_corpus.py <corpus_path> <data_dir>")
        sys.exit(1)

    corpus_path = sys.argv[1]
    data_dir    = sys.argv[2]
    os.makedirs(data_dir, exist_ok=True)

    # ── Load corpus ───────────────────────────────────────────────
    print(f"Loading  : {corpus_path}")
    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"Chars    : {len(text):,}")

    # ── Build vocabulary ──────────────────────────────────────────
    chars      = sorted(set(text))
    vocab_size = len(chars)
    printable  = [c for c in chars if c.isprintable()]

    print(f"Vocab    : {vocab_size} unique characters")
    print(f"Sample   : {''.join(printable[:60])}")

    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    # ── Sanity check ──────────────────────────────────────────────
    sample = text[100:150]
    assert "".join(itos[stoi[c]] for c in sample) == sample, \
        "Encode/decode roundtrip failed!"
    print(f"Encode   : roundtrip OK")

    # ── Encode full corpus ────────────────────────────────────────
    print(f"Encoding full corpus...")
    data  = np.array([stoi[c] for c in text], dtype=np.int64)
    split = int(0.9 * len(data))

    train = data[:split]
    val   = data[split:]

    train.tofile(os.path.join(data_dir, "train.bin"))
    val.tofile(os.path.join(data_dir, "val.bin"))

    # ── Save vocab ────────────────────────────────────────────────
    vocab = {
        "vocab_size": vocab_size,
        "stoi":       stoi,
        "itos":       {str(k): v for k, v in itos.items()}
    }
    with open(os.path.join(data_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    # ── Summary ───────────────────────────────────────────────────
    train_mb = len(train) * 8 // 1024 // 1024
    print(f"Train    : {len(train):,} tokens → train.bin ({train_mb} MB)")
    print(f"Val      : {len(val):,} tokens → val.bin")
    print(f"Vocab    : {vocab_size} chars → vocab.json")
    print(f"Done.")

if __name__ == "__main__":
    main()
