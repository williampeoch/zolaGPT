import argparse
from collections import Counter
from itertools import combinations
import json
from math import ceil
from pathlib import Path
import random
import re

import torch

from prepare_data import RAW_DIR, ROOT, read_stories
from tokenizer_bpe import encode


BASE_CHECKPOINT = ROOT / "runs" / "tinystories-10m" / "best.pt"
SFT_DATA = ROOT / "data" / "sft-words"
SFT_RUN = ROOT / "runs" / "tinystories-sft-words"
PLAYABLE_WORDS = ("bird", "boat", "box", "cake", "door", "frog", "key", "moon", "rain", "tree")
WORD_PATTERN = re.compile(r"\b[a-z]+\b", re.IGNORECASE | re.ASCII)


def words_in(text):
    return set(WORD_PATTERN.findall(text.lower()))


def story_prompt(words):
    return f"Words: {', '.join(words)}\nStory:\n"


def tokenizer_parts(tokenizer):
    merges = {(left, right): idx for left, right, idx in tokenizer["merges"]}
    vocab = dict(enumerate(bytes.fromhex(value) for value in tokenizer["vocab"]))
    return merges, vocab, tokenizer["eos_id"]


def encode_pair(prompt, story, merges, eos_id):
    prompt_ids = encode(prompt, merges)
    story_ids = encode(story, merges)
    tokens = prompt_ids + story_ids + [eos_id]
    x = tokens[:-1]
    y = [-100] * (len(prompt_ids) - 1) + story_ids + [eos_id]
    return x, y


def collect_pairs(path, count, allowed, merges, eos_id, max_seq_len, rng, seen, pair_limit):
    examples = []
    pair_counts = Counter()
    for story in read_stories(path):
        if story in seen:
            continue
        candidates = [
            pair for pair in combinations(sorted(words_in(story).intersection(PLAYABLE_WORDS)), 2)
            if pair in allowed and pair_counts[pair] < pair_limit
        ]
        if not candidates:
            continue
        rng.shuffle(candidates)
        pair = min(candidates, key=pair_counts.__getitem__)
        words = list(pair)
        rng.shuffle(words)
        prompt = story_prompt(words)
        x, _ = encode_pair(prompt, story, merges, eos_id)
        if len(x) > max_seq_len:
            continue
        examples.append({"prompt": prompt, "story": story, "words": words})
        pair_counts[pair] += 1
        seen.add(story)
        if len(examples) % 500 == 0:
            print(f"{path.name}: {len(examples):,}/{count:,} examples", flush=True)
        if len(examples) == count:
            return examples
    raise ValueError(f"Found only {len(examples)} of {count} requested examples in {path} "
                     f"with a maximum of {pair_limit} per word pair.")


def main():
    parser = argparse.ArgumentParser(description="Build TinyStories examples for the two-word challenge.")
    parser.add_argument("--checkpoint", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=SFT_DATA)
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--val-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if min(args.train_size, args.val_size) <= 0:
        parser.error("Dataset sizes must be positive.")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    merges, _, eos_id = tokenizer_parts(checkpoint["tokenizer"])
    max_seq_len = checkpoint["model_config"]["max_seq_len"]

    rng = random.Random(args.seed)
    pairs = list(combinations(sorted(PLAYABLE_WORDS), 2))
    rng.shuffle(pairs)
    test_pairs = pairs[:20]
    allowed = set(pairs[20:])
    seen = set()
    splits = {}
    for split, source, count, cap_multiplier in (
        ("train", "TinyStories-train.txt", args.train_size, 2),
        ("val", "TinyStories-valid.txt", args.val_size, 4),
    ):
        pair_limit = cap_multiplier * ceil(count / len(allowed))
        splits[split] = collect_pairs(
            args.raw_dir / source, count, allowed, merges, eos_id, max_seq_len, rng, seen, pair_limit
        )

    word_counts = Counter(word for row in splits["train"] for word in row["words"])
    missing = set(PLAYABLE_WORDS) - word_counts.keys()
    if missing:
        parser.error(f"Increase --train-size to cover these test words: {', '.join(sorted(missing))}.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        with (args.out_dir / f"{split}.jsonl").open("w", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows):,} examples")
    with (args.out_dir / "test_pairs.json").open("w", encoding="utf-8") as output:
        json.dump(test_pairs, output, indent=2)
    print(f"test: {len(test_pairs)} held-out word pairs")
    print("Training examples per word:", dict(sorted(word_counts.items())))


if __name__ == "__main__":
    main()
