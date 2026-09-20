import torch
from miniGPT import MinitGPT
from tokenizer_bpe import train_bpe, encode, decode

batch_size = 32
block_size = 16
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
eval_iters = 200
d_model = 384
n_heads = 8
n_kv_heads = 2
n_layer = 6
dropout = 0.2


torch.manual_seed(13)

with open('assommoir.txt', 'r', encoding='utf-8') as f:
    text = f.read()

split_idx = int(0.9 * len(text))
train_text = text[:split_idx]
val_text = text[split_idx:]

merges, vocab, train_ids = train_bpe(train_text, target_vocab_size=512)
val_ids = encode(val_text, merges)

vocab_size = len(vocab)
train_data = torch.tensor(train_ids, dtype=torch.long)
val_data = torch.tensor(val_ids, dtype=torch.long)


def get_batch(split):
    data = train_data if split=="train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+1+block_size] for i in ix])
    x, y = x.to(device), y.to(device)

    return x, y


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


model = MinitGPT(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads, n_layers=n_layer, max_seq_len=block_size, dropout=dropout)
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Number of trainable parameters: {trainable_params}")
model = model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for step in range(max_iters):

    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss()
        print(f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
    print(f"step {step}")

    xb, yb = get_batch('train')

    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


model.eval()

prompt = "Gervaise "
context = torch.tensor(
    [encode(prompt, merges)],
    dtype=torch.long,
    device=device,
)

generated = model.generate(context, max_new_tokens=500)
print(decode(generated[0].tolist(), vocab))

generated_long = model.generate(context, max_new_tokens=10000)
with open("more.txt", "w", encoding="utf-8") as f:
    f.write(decode(generated_long[0].tolist(), vocab))