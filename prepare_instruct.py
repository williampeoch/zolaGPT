import argparse
from contextlib import closing
import io
import json
from pathlib import Path
import random
import re
from urllib.request import Request, urlopen

import torch

from prepare_data import EOS, ROOT
from prepare_sft import BASE_CHECKPOINT, encode_pair, tokenizer_parts


INSTRUCT_DATA = ROOT / "data" / "sft-instruct"
INSTRUCT_RUN = ROOT / "runs" / "tinystories-sft-instruct"
SOURCE = "https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct/resolve/ee050ed"
NAME = re.compile(r"\b(?:Lily|Timmy|Tommy|Lucy|Mia|Emma|Ben|Sam|Anna|Jack|Tom|Sarah|Sara|Max)\b")
TEMPLATES = (
    "Tell me a story about this: {}",
    "Write a short story based on this idea: {}",
    "Make up a little story about this: {}",
    "Turn this idea into a story: {}",
    "Write a story about this: {}",
)


def instruction_prompt(instruction):
    return f"{instruction.strip()}\nStory:\n"


def read_source(split):
    # Only read the initial section and yield complete stories.
    url = f"{SOURCE}/TinyStories-Instruct-{split}.txt"
    request = Request(url, headers={"Range": "bytes=0-67108863"})
    with urlopen(request, timeout=45) as response:
        with io.TextIOWrapper(response, encoding="utf-8", errors="replace") as source:
            lines = []
            for line in source:
                if line.strip() == EOS:
                    yield "".join(lines)
                    lines.clear()
                else:
                    lines.append(line)


def collect(split, count, merges, eos_id, max_seq_len, rng, seen):
    examples = []
    rename_count = 0
    beginnings = ("Bem", "Foz", "Glim", "Rav", "Tow", "Zep")
    if split == "valid":
        beginnings = ("Dez", "Kiv", "Pym", "Vem")
    with closing(read_source(split)) as records:
        for block in records:
            header, marker, original_story = block.partition("\nStory:")
            original_story = original_story.strip()
            if not marker or not original_story or original_story in seen:
                continue
            summary = next((line[9:].strip() for line in header.splitlines() if line.startswith("Summary: ")), "")
            if not summary:
                continue

            # Some instructions describe just the setup, rather than the entire plot.
            if rng.random() < 0.5:
                summary = re.split(r"(?<=[.!?])\s+", summary, maxsplit=1)[0]
            story = original_story
            common_names = sorted(set(NAME.findall(summary)).intersection(NAME.findall(story)))
            new_name = None
            if common_names and rng.random() < 0.65:
                old_name = rng.choice(common_names)
                new_name = rng.choice(beginnings) + rng.choice(("ali", "ble", "fin", "ilo", "ora", "wick"))
                pattern = rf"\b{old_name}\b"
                summary = re.sub(pattern, new_name, summary)
                story = re.sub(pattern, new_name, story)

            instruction = rng.choice(TEMPLATES).format(summary)
            # Also expose the model to bare story ideas and varied wording.
            if rng.random() < 0.15:
                instruction = summary
            prompt = instruction_prompt(instruction)
            x, y = encode_pair(prompt, story, merges, eos_id)
            if len(x) > max_seq_len or sum(token != -100 for token in y) < 45:
                continue
            seen.add(original_story)
            examples.append({"prompt": prompt, "story": story})
            rename_count += new_name is not None
            if len(examples) % 1000 == 0:
                print(f"{split}: {len(examples):,}/{count:,} examples", flush=True)
            if len(examples) == count:
                print(f"{split}: {count:,} examples, {rename_count:,} with invented names", flush=True)
                return examples
    raise ValueError(f"TinyStoriesInstruct {split}: only {len(examples):,} examples fit the context.")


def main():
    parser = argparse.ArgumentParser(description="Prepare English story instructions from TinyStoriesInstruct.")
    parser.add_argument("--checkpoint", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=INSTRUCT_DATA)
    parser.add_argument("--train-size", type=int, default=6000)
    parser.add_argument("--val-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if min(args.train_size, args.val_size) <= 0:
        parser.error("Dataset sizes must be positive.")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    merges, _, eos_id = tokenizer_parts(checkpoint["tokenizer"])
    limit = checkpoint["model_config"]["max_seq_len"]
    rng = random.Random(args.seed)
    seen = set()
    train = collect("train", args.train_size, merges, eos_id, limit, rng, seen)
    val = collect("valid", args.val_size, merges, eos_id, limit, rng, seen)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("train.jsonl", train), ("val.jsonl", val)):
        with (args.out_dir / filename).open("w", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
