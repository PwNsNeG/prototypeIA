# Run this on your machine to confirm token count and file health
with open("tinymoliere.txt", "r", encoding="utf-8") as f:
    text = f.read()

print(f"File size:       {len(text):,} characters")
print(f"~Char-level tok: {len(text):,} tokens")       # 1 char = 1 token
print(f"~BPE tokens:     {len(text) // 4:,} tokens")  # rough estimate
print(f"Unique chars:    {len(set(text))}")
print(f"Sample:\n{text[:300]}")
