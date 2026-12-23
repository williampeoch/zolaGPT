import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import torch

from miniGPT import MinitGPT
from prepare_sft import SFT_DATA, SFT_RUN, story_prompt, tokenizer_parts, words_in
from tokenizer_bpe import decode, encode
from train_sft import available_device


DEFAULT_OUTPUT = SFT_RUN.parent / "tinystories-grpo-words" / "last.pt"
CLIP_EPSILON = 0.2


def load_word_pairs(path):
    with path.open(encoding="utf-8") as source:
        pairs = {tuple(sorted(json.loads(line)["words"])) for line in source if line.strip()}
    if not pairs or any(len(pair) != 2 or pair[0] == pair[1] for pair in pairs):
        raise ValueError(f"{path}: expected pairs of two distinct words.")
    return sorted(pairs)


def completion_mask(completions, eos_id):
    # Keep the first EOS as an action and ignore EOS padding added by generate().
    is_eos = completions.eq(eos_id).long()
    return (is_eos.cumsum(dim=1) - is_eos).eq(0)


def reward_stories(completions, pair, vocab, eos_id):
    rewards = []
    for token_ids in completions.tolist():
        if eos_id in token_ids:
            token_ids = token_ids[:token_ids.index(eos_id)]
        story_words = words_in(decode(token_ids, vocab))
        rewards.append(sum(word in story_words for word in pair))
    return torch.tensor(rewards, dtype=torch.float32, device=completions.device)


def completion_log_probs(model, sequences, prompt_length):
    logits, _ = model(sequences[:, :-1])
    # The last prompt position predicts the first completion token.
    logits = logits[:, prompt_length - 1:].float()
    targets = sequences[:, prompt_length:].unsqueeze(-1)
    return logits.log_softmax(dim=-1).gather(dim=-1, index=targets).squeeze(-1)


def grpo_loss(log_probs, old_log_probs, reference_log_probs, advantages, mask, beta):
    log_ratio = (log_probs - old_log_probs).masked_fill(~mask, 0)
    ratio = log_ratio.exp()
    clipped_ratio = ratio.clamp(1 - CLIP_EPSILON, 1 + CLIP_EPSILON)
    advantages = advantages.unsqueeze(1)
    objective = torch.minimum(ratio * advantages, clipped_ratio * advantages)

    # Sampled per-token KL penalty against the frozen SFT model.
    reference_log_ratio = (reference_log_probs - log_probs).masked_fill(~mask, 0)
    kl = reference_log_ratio.expm1() - reference_log_ratio
    token_loss = (beta * kl - objective).masked_fill(~mask, 0)
    return (token_loss.sum(dim=1) / mask.sum(dim=1)).mean()


def save_checkpoint(path, model, model_config, tokenizer, updates):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        torch.save({
            "model": model.state_dict(),
            "model_config": model_config,
            "tokenizer": tokenizer,
            "optimizer_updates": updates,
        }, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Train miniGPT with GRPO on the two-word story game.")
    parser.add_argument("--checkpoint", type=Path, default=SFT_RUN / "best.pt")
    parser.add_argument("--data", type=Path, default=SFT_DATA / "train.jsonl", help="JSONL source of training word pairs.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--steps", type=int, default=100, help="Number of prompt groups to sample.")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--updates-per-group", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.04, help="Weight of the KL penalty.")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if args.group_size < 2 or min(args.steps, args.max_new_tokens, args.updates_per_group) < 1:
        parser.error("Use at least two stories per group and positive step, token and update counts.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive.")
    if not math.isfinite(args.beta) or args.beta < 0:
        parser.error("Beta must be finite and nonnegative.")
    if args.output.resolve() == args.checkpoint.resolve():
        parser.error("The output checkpoint must differ from the input checkpoint.")

    pairs = load_word_pairs(args.data)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = available_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model_config = checkpoint["model_config"]
    tokenizer = checkpoint["tokenizer"]
    merges, vocab, eos_id = tokenizer_parts(tokenizer)
    policy = MinitGPT(**model_config)
    policy.load_state_dict(checkpoint["model"])
    del checkpoint
    # Disable dropout for consistent sampling and scoring while keeping policy gradients.
    policy.eval()
    reference = deepcopy(policy).requires_grad_(False).to(device)
    policy.to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=0)

    print(f"Training on {device} with {len(pairs)} word pairs", flush=True)
    informative_groups = 0
    updates = 0
    for step in range(1, args.steps + 1):
        pair = rng.sample(rng.choice(pairs), k=2)
        prompt_ids = encode(story_prompt(pair), merges)
        prompt_length = len(prompt_ids)
        max_new_tokens = min(args.max_new_tokens, policy.max_seq_len - prompt_length + 1)
        if max_new_tokens < 1:
            raise ValueError(f"Prompt for {pair} exceeds the model context.")
        prompt = torch.tensor(prompt_ids, device=device).repeat(args.group_size, 1)
        sequences = policy.generate(prompt, max_new_tokens, eos_id=eos_id)
        completions = sequences[:, prompt_length:]
        rewards = reward_stories(completions, pair, vocab, eos_id)
        reward_std = rewards.std(unbiased=False)
        if reward_std.item() == 0:
            print(f"Group {step}/{args.steps} {tuple(pair)}: rewards={rewards.int().tolist()}, skipped", flush=True)
            continue

        informative_groups += 1
        advantages = (rewards - rewards.mean()) / reward_std
        mask = completion_mask(completions, eos_id)
        with torch.no_grad():
            old_log_probs = completion_log_probs(policy, sequences, prompt_length)
            reference_log_probs = completion_log_probs(reference, sequences, prompt_length)

        for _ in range(args.updates_per_group):
            optimizer.zero_grad(set_to_none=True)
            log_probs = completion_log_probs(policy, sequences, prompt_length)
            loss = grpo_loss(log_probs, old_log_probs, reference_log_probs, advantages, mask, args.beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            updates += 1

        print(
            f"Group {step}/{args.steps} {tuple(pair)}: "
            f"rewards={rewards.int().tolist()}, loss={loss.item():.4f}",
            flush=True,
        )

    print(f"{informative_groups}/{args.steps} groups with different rewards, {updates} optimizer updates")
    if updates:
        save_checkpoint(args.output, policy, model_config, tokenizer, updates)
        print(f"Saved {args.output}")
    else:
        print("No checkpoint saved because all groups had identical rewards within the group.")


if __name__ == "__main__":
    main()
