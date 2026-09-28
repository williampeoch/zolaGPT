import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np

from tokenizer_bpe import encode, train_bpe

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "tinystories"
EOS = "<|endoftext|>"
VOCAB_SIZE = 2_048


def read_stories(path):
    # TinyStories separates documents with a standalone EOS marker.
    lines = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip() == EOS:
                story = "".join(lines).strip()
                if story:
                    yield story
                lines.clear()
            else:
                lines.append(line)

    story = "".join(lines).strip()
    if story:
        yield story


def write_split(source_path, output_path, merges, eos_id, limit):
    count = 0
    next_report = 5_000_000

    with output_path.open("wb") as output:
        for story in read_stories(source_path):
            ids = encode(story, merges)
            ids.append(eos_id)
            chunk = np.asarray(ids[:limit - count], dtype="<u2")
            chunk.tofile(output)
            count += chunk.size

            if count >= next_report:
                print(f"{output_path.name}: {count:,} tokens", flush=True)
                next_report += 5_000_000
            if count == limit:
                break

    print(f"{output_path.name}: {count:,} tokens written")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-tokens", type=int, default=100_000_000)
    parser.add_argument("--val-tokens", type=int, default=1_000_000)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "prepared")
    args = parser.parse_args()
    if min(args.train_tokens, args.val_tokens) <= 256:
        parser.error("Token limits must be greater than the context length (256).")

    train_path = RAW_DIR / "TinyStories-train.txt"
    val_path = RAW_DIR / "TinyStories-valid.txt"

    # Fit the project's BPE on training stories and reserve one ID for EOS.
    print("Training BPE on 600 stories...", flush=True)
    sample = "\n\n".join(islice(read_stories(train_path), 600))
    merges, vocab, _ = train_bpe(sample, target_vocab_size=VOCAB_SIZE - 1)
    if len(vocab) != VOCAB_SIZE - 1:
        raise ValueError("BPE training did not reach the requested vocabulary size.")
    eos_id = len(vocab)
    vocab[eos_id] = EOS.encode("utf-8")
    print(f"Vocabulary: {len(vocab):,} tokens", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_split(train_path, args.out_dir / "train.bin", merges, eos_id, args.train_tokens)
    write_split(val_path, args.out_dir / "val.bin", merges, eos_id, args.val_tokens)

    # Store merge pairs as triples and byte sequences as hexadecimal strings.
    tokenizer = {
        "merges": [[left, right, idx] for (left, right), idx in merges.items()],
        "vocab": [vocab[idx].hex() for idx in range(len(vocab))],
        "eos_id": eos_id,
    }
    with (args.out_dir / "tokenizer.json").open("w", encoding="utf-8") as f:
        json.dump(tokenizer, f)


if __name__ == "__main__":
    main()