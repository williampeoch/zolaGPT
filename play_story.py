import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from miniGPT import MinitGPT
from prepare_instruct import INSTRUCT_RUN, instruction_prompt
from prepare_sft import (
    BASE_CHECKPOINT, SFT_DATA, SFT_RUN, WORD_PATTERN,
    story_prompt, tokenizer_parts, words_in,
)
from tokenizer_bpe import decode, encode
from train_sft import available_device


def generate_completions(path, prompts, device, temperature, seed):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    merges, vocab, eos_id = tokenizer_parts(checkpoint["tokenizer"])
    model = MinitGPT(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    del checkpoint

    # Batch prompts of the same length so no padding enters the sampling context.
    groups = defaultdict(list)
    for index, prompt in enumerate(prompts):
        prompt_ids = encode(prompt, merges)
        if len(prompt_ids) > model.max_seq_len:
            raise ValueError(f"Prompt has {len(prompt_ids)} tokens and the model context holds {model.max_seq_len}.")
        groups[len(prompt_ids)].append((index, prompt_ids))

    torch.manual_seed(seed)
    stories = [None] * len(prompts)
    for length, group in groups.items():
        context = torch.tensor([ids for _, ids in group], dtype=torch.long, device=device)
        generations = model.generate(
            context, model.max_seq_len - length + 1, temperature=temperature, eos_id=eos_id
        )
        for (index, _), ids in zip(group, generations[:, length:].tolist()):
            ended = eos_id in ids
            if ended:
                ids = ids[:ids.index(eos_id)]
            stories[index] = {"ended": ended, "story": decode(ids, vocab)}
    return stories


def generate_stories(path, pairs, device, temperature, seed):
    prompts = [story_prompt(pair) for pair in pairs]
    stories = generate_completions(path, prompts, device, temperature, seed)
    for pair, row in zip(pairs, stories):
        row["story"] = row["story"].strip()
        present = words_in(row["story"])
        row["words"] = pair
        row["hits"] = [word for word in pair if word in present]
    return stories


def summary(stories):
    both = sum(len(row["hits"]) == 2 for row in stories)
    words = sum(len(row["hits"]) for row in stories)
    ended = sum(row["ended"] for row in stories)
    return f"{both}/{len(stories)} both words, {words}/{2 * len(stories)} individual words, {ended}/{len(stories)} EOS"


def main():
    parser = argparse.ArgumentParser(description="Write a story with miniGPT.")
    parser.add_argument("words", nargs="*", help="Two distinct English words for the scored challenge")
    parser.add_argument("--prompt", help="A free-form story instruction, preferably in English")
    parser.add_argument("--start", help="Opening sentence to keep verbatim and continue")
    parser.add_argument("--checkpoint", type=Path, help="Override the checkpoint for the selected mode")
    parser.add_argument("--compare", action="store_true", help="Run the held-out challenges against both checkpoints")
    parser.add_argument("--base", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--test-pairs", type=Path, default=SFT_DATA / "test_pairs.json")
    parser.add_argument("--report", type=Path, help="Save both sets of test generations as JSON")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if args.temperature <= 0:
        parser.error("Temperature must be positive.")
    if sum((bool(args.words), args.prompt is not None, args.compare)) > 1:
        parser.error("Choose two words, --prompt, or --compare.")
    if args.start is not None and (args.words or args.compare):
        parser.error("--start is only available for free-form stories.")
    if args.start is not None and not args.start.strip():
        parser.error("--start needs a non-empty opening.")
    if args.report and not args.compare:
        parser.error("--report requires --compare.")
    device = available_device(args.device)
    words_checkpoint = SFT_RUN / "best.pt"

    if args.compare:
        with args.test_pairs.open(encoding="utf-8") as source:
            pairs = json.load(source)
        results = {}
        for name, checkpoint in (("base", args.base), ("sft", args.checkpoint or words_checkpoint)):
            print(f"Generating {len(pairs)} stories with {name} on {device}...", flush=True)
            results[name] = generate_stories(checkpoint, pairs, device, args.temperature, args.seed)
            print(f"{name}: {summary(results[name])}", flush=True)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("w", encoding="utf-8") as output:
                json.dump({
                    "seed": args.seed, "temperature": args.temperature, **results,
                }, output, indent=2, ensure_ascii=False)
        return

    words = args.words
    if not words:
        prompt = args.prompt
        opening = args.start or ""
        if opening and not opening[-1].isspace():
            opening += " "
        if prompt is None and opening:
            prompt = "Continue this story."
        if prompt is None:
            try:
                prompt = input("Your story prompt (in English): ")
            except EOFError:
                parser.error("Enter a story prompt or pass it with --prompt.")
        prompt = prompt.strip()
        if not prompt:
            parser.error("Enter a non-empty story prompt.")
        instruct_checkpoint = INSTRUCT_RUN / "best.pt"
        checkpoint = args.checkpoint
        if checkpoint is None:
            checkpoint = instruct_checkpoint if instruct_checkpoint.is_file() else words_checkpoint
        try:
            result, = generate_completions(
                checkpoint, [instruction_prompt(prompt) + opening], device, args.temperature, args.seed
            )
        except ValueError as error:
            parser.error(str(error))
        story = opening + result["story"].rstrip() if opening else result["story"].strip()
        print(f"\n{story}")
        return

    words = [word.lower() for word in words]
    if len(set(words)) != 2 or len(words) != 2 or not all(WORD_PATTERN.fullmatch(word) for word in words):
        parser.error("Supply two distinct words using only letters A–Z.")
    result, = generate_stories(args.checkpoint or words_checkpoint, [words], device, args.temperature, args.seed)
    print(f"\n{result['story']}\n")
    print(f"Score: {len(result['hits'])}/2")
    print(", ".join(f"{word}: {'found' if word in result['hits'] else 'missing'}" for word in words))


if __name__ == "__main__":
    main()
