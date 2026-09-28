import argparse
import json
from pathlib import Path

import numpy as np
import torch
import math

from miniGPT import MinitGPT
from tokenizer_bpe import encode, decode


batch_size = 8
block_size = 256
eval_interval = 500
d_model = 320
n_heads = 8
n_kv_heads = 2
n_layer = 8
dropout = 0.05

max_iters = 25000
eval_iters = 50
learning_rate = 3e-4
min_learning_rate = 3e-5
warmup_steps = 500
grad_accum_steps = 2


# Device
parser = argparse.ArgumentParser()
parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
parser.add_argument("--smoke-test", action="store_true")
parser.add_argument("--run-dir", type=Path)
parser.add_argument("--resume", action="store_true", help="Resume from last.pt in the run directory.")
parser.add_argument("--stop-after", type=int, help="Save and stop after this update without changing the schedule.")
args = parser.parse_args()
if args.smoke_test:
    batch_size = 2
    max_iters = 2
    eval_iters = 2
    warmup_steps = 0

stop_update = max_iters if args.stop_after is None else args.stop_after
if not 1 <= stop_update <= max_iters:
    parser.error(f"--stop-after must be between 1 and {max_iters}.")

device_name = args.device
if device_name == "auto":
    if torch.cuda.is_available():
        device_name = "cuda"
    elif torch.backends.mps.is_available():
        device_name = "mps"
    else:
        device_name = "cpu"

if device_name == "cuda" and not torch.cuda.is_available():
    parser.error("CUDA was requested, but PyTorch could not detect a CUDA device.")
if device_name == "mps" and not torch.backends.mps.is_available():
    parser.error("MPS was requested, but PyTorch could not detect an MPS device.")

device = torch.device(device_name)
print(f"Using device: {device}")


torch.manual_seed(13)

data_name = "prepared-smoke" if args.smoke_test else "prepared"
data_dir = Path(__file__).resolve().parent / "data" / data_name

with (data_dir / "tokenizer.json").open(encoding="utf-8") as f:
    tokenizer = json.load(f)

merges = {(left, right): idx for left, right, idx in tokenizer["merges"]}
vocab = {idx: bytes.fromhex(value) for idx, value in enumerate(tokenizer["vocab"])}
vocab_size = len(vocab)

# Keep token files on disk and convert only the sampled batch to int64.
train_data = np.memmap(data_dir / "train.bin", dtype="<u2", mode="r")
val_data = np.memmap(data_dir / "val.bin", dtype="<u2", mode="r")
if min(len(train_data), len(val_data)) <= block_size:
    parser.error(f"Each split needs at least {block_size + 1} tokens.")

print(f"Train tokens: {len(train_data):,} | Validation tokens: {len(val_data):,}")


def get_batch(split):
    data = train_data if split == "train" else val_data
    starts = torch.randint(len(data) - block_size, (batch_size,)).numpy()
    positions = starts[:, None] + np.arange(block_size + 1)
    tokens = torch.from_numpy(data[positions].astype(np.int64)).to(device)
    return tokens[:, :-1], tokens[:, 1:]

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


model_config = {
    "vocab_size": vocab_size,
    "d_model": d_model,
    "n_heads": n_heads,
    "n_kv_heads": n_kv_heads,
    "n_layers": n_layer,
    "max_seq_len": block_size,
    "dropout": dropout,
}
model = MinitGPT(**model_config)
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Number of trainable parameters: {trainable_params}")
model = model.to(device)

# Apply weight decay to weight matrices, excluding biases and norm scales.
decay_params = [p for p in model.parameters() if p.ndim >= 2]
no_decay_params = [p for p in model.parameters() if p.ndim < 2]
optimizer = torch.optim.AdamW(
    [
        {"params": decay_params, "weight_decay": 0.1},
        {"params": no_decay_params, "weight_decay": 0.0},
    ],
    lr=learning_rate,
    betas=(0.9, 0.95),
)


def lr_multiplier(step):
    if step < warmup_steps:
        return (step + 1) / warmup_steps

    decay_steps = max(1, max_iters - warmup_steps - 1)
    progress = min(1.0, (step - warmup_steps) / decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_factor = min_learning_rate / learning_rate
    return min_factor + (1.0 - min_factor) * cosine


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
use_bf16 = device.type == "cuda"

run_name = "tinystories-smoke" if args.smoke_test else "tinystories-10m"
run_dir = args.run_dir or Path(__file__).resolve().parent / "runs" / run_name
best_path = run_dir / "best.pt"
last_path = run_dir / "last.pt"

train_config = {
    "max_iters": max_iters,
    "batch_size": batch_size,
    "grad_accum_steps": grad_accum_steps,
    "learning_rate": learning_rate,
    "min_learning_rate": min_learning_rate,
    "warmup_steps": warmup_steps,
    "eval_interval": eval_interval,
    "eval_iters": eval_iters,
}
start_update = 0
best_val_loss = float("inf")

if args.resume:
    if not last_path.is_file():
        parser.error(f"Checkpoint not found: {last_path}")

    checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
    if checkpoint["model_config"] != model_config or checkpoint["train_config"] != train_config:
        parser.error("Checkpoint configuration does not match this run.")
    if checkpoint["tokenizer"] != tokenizer:
        parser.error("Checkpoint tokenizer does not match the prepared data.")

    start_update = checkpoint["update"]
    if stop_update <= start_update:
        parser.error(f"The checkpoint has already reached update {start_update}.")

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    best_val_loss = checkpoint["best_val_loss"]
    if best_path.is_file():
        # A newer best.pt may have been saved before a write to last.pt was interrupted.
        best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
        best_val_loss = min(best_val_loss, best_checkpoint["val_loss"])
        del best_checkpoint

    rng_state = checkpoint["rng_state"]
    torch.set_rng_state(rng_state["cpu"])
    if device.type == "cuda" and "cuda" in rng_state:
        torch.cuda.set_rng_state(rng_state["cuda"], device)
    elif device.type == "mps" and "mps" in rng_state:
        torch.mps.set_rng_state(rng_state["mps"])
    del checkpoint
    print(f"Resuming from update {start_update}: {last_path}", flush=True)
elif best_path.exists() or last_path.exists():
    parser.error("Checkpoints already exist. Use --resume or choose a new --run-dir.")

run_dir.mkdir(parents=True, exist_ok=True)


def save_checkpoint(checkpoint, path):
    # Replace the previous file only after the new checkpoint is written.
    temporary_path = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


for step in range(start_update, stop_update):
    optimizer.zero_grad(set_to_none=True)
    lr = optimizer.param_groups[0]["lr"]

    # Average gradients across all micro-batches before updating the weights.
    for _ in range(grad_accum_steps):
        xb, yb = get_batch("train")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _, loss = model(xb, yb)
        (loss / grad_accum_steps).backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()

    update = step + 1
    should_evaluate = update == 1 or update % eval_interval == 0 or update == max_iters
    if not should_evaluate and update != stop_update:
        continue

    val_loss = None
    if should_evaluate:
        losses = estimate_loss()
        val_loss = float(losses["val"])
        print(
            f"update {update}/{max_iters} | lr {lr:.2e} | "
            f"train loss {losses['train']:.4f} | val loss {losses['val']:.4f}",
            flush=True,
        )

    snapshot = {
        "update": update,
        "val_loss": val_loss,
        "model": model.state_dict(),
        "model_config": model_config,
        "tokenizer": tokenizer,
    }
    if val_loss is not None and val_loss < best_val_loss:
        save_checkpoint(snapshot, best_path)
        best_val_loss = val_loss

    rng_state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        rng_state["cuda"] = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        rng_state["mps"] = torch.mps.get_rng_state()

    last_checkpoint = {
        **snapshot,
        "best_val_loss": best_val_loss,
        "train_config": train_config,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng_state": rng_state,
    }
    save_checkpoint(last_checkpoint, last_path)


if stop_update < max_iters:
    print(f"Stopped after update {stop_update}. Resume with --resume.")
    raise SystemExit(0)


if args.smoke_test:
    print("Smoke test passed.")
    raise SystemExit(0)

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
