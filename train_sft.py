import argparse
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from miniGPT import MinitGPT
from prepare_sft import BASE_CHECKPOINT, SFT_DATA, SFT_RUN, encode_pair, tokenizer_parts


def available_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_examples(path, merges, eos_id, max_seq_len):
    examples = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            record = json.loads(line)
            if not record["prompt"].strip() or not record["story"].strip():
                raise ValueError(f"{path}:{line_number}: expected a prompt and a story.")
            x, y = encode_pair(record["prompt"], record["story"], merges, eos_id)
            if len(x) > max_seq_len:
                raise ValueError(f"{path}:{line_number}: {len(x)} tokens exceed context {max_seq_len}.")
            examples.append((torch.tensor(x), torch.tensor(y)))
    if not examples:
        raise ValueError(f"No examples in {path}.")
    return examples


def collate_examples(examples, pad_id):
    inputs, targets = zip(*examples)
    return (
        pad_sequence(inputs, batch_first=True, padding_value=pad_id),
        pad_sequence(targets, batch_first=True, padding_value=-100),
    )


@torch.no_grad()
def validation_loss(model, batches, device):
    model.eval()
    loss_sum = 0.0
    token_count = 0
    for x, y in batches:
        supervised = int((y != -100).sum())
        _, loss = model(x.to(device), y.to(device))
        loss_sum += loss.item() * supervised
        token_count += supervised
    return loss_sum / token_count


def main():
    parser = argparse.ArgumentParser(description="Fine-tune all miniGPT weights on story instruction pairs.")
    parser.add_argument("--checkpoint", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--data-dir", type=Path, default=SFT_DATA)
    parser.add_argument("--run-dir", type=Path, default=SFT_RUN)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.learning_rate) <= 0:
        parser.error("Epochs, batch size and learning rate must be positive.")
    destination = args.run_dir / "best.pt"
    if destination.resolve() == args.checkpoint.resolve():
        parser.error("The output checkpoint must differ from the input checkpoint.")

    torch.manual_seed(args.seed)
    device = available_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model_config = checkpoint["model_config"]
    tokenizer = checkpoint["tokenizer"]
    merges, _, eos_id = tokenizer_parts(tokenizer)
    model = MinitGPT(**model_config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    del checkpoint
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    def collate(examples):
        return collate_examples(examples, eos_id)

    print(f"Encoding training and validation examples from {args.data_dir}", flush=True)
    train_examples = load_examples(args.data_dir / "train.jsonl", merges, eos_id, model.max_seq_len)
    val_examples = load_examples(args.data_dir / "val.jsonl", merges, eos_id, model.max_seq_len)
    train_batches = DataLoader(train_examples, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_batches = DataLoader(val_examples, batch_size=args.batch_size, collate_fn=collate)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training on {device} with {len(train_batches)} batches per epoch", flush=True)
    base_loss = validation_loss(model, val_batches, device)
    print(f"Base validation loss: {base_loss:.4f}", flush=True)
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        for step, (x, y) in enumerate(train_batches, start=1):
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(x.to(device), y.to(device))
            loss.backward()
            optimizer.step()
            if step == 1 or step % 50 == 0 or step == len(train_batches):
                print(f"epoch {epoch}, batch {step}/{len(train_batches)}, loss {loss.item():.4f}", flush=True)
        val_loss = validation_loss(model, val_batches, device)
        print(f"Epoch {epoch} validation loss: {val_loss:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            temporary = destination.with_suffix(".pt.tmp")
            torch.save({
                "model": model.state_dict(),
                "model_config": model_config,
                "tokenizer": tokenizer,
                "epoch": epoch,
                "val_loss": val_loss,
                "base_val_loss": base_loss,
            }, temporary)
            temporary.replace(destination)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
