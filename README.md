# ZolaGPT

<p align="center">
  <img src="assets/zola.jpeg" width="350" alt="Portrait of Emile Zola">
</p>

ZolaGPT started as a character-level Transformer trained on *L'Assommoir* by Émile Zola. The current miniGPT pipeline trains a byte-level BPE model on TinyStories and fine-tunes it to write stories from prompts.

The goal of this project is educational: understand each part of a causal language model by implementing the architecture, training loop, evaluation, and autoregressive sampling directly in PyTorch.

## What is implemented

- Byte-level BPE trained on TinyStories
- Grouped Query Attention and rotary position embeddings (RoPE)
- RMSNorm
- Pre-normalization Transformer blocks with residual connections
- SwiGLU feed-forward layers
- Training and validation loss estimation
- Temperature-controlled autoregressive sampling
- Supervised fine-tuning (SFT) and GRPO for the two-word story challenge

## Repository structure

- `miniGPT.py` contains the attention layer, Transformer blocks, model, and generation method
- `tokenizer_bpe.py` and `prepare_data.py` build the tokenizer and prepare TinyStories for pretraining
- `train.py` pretrains miniGPT and saves the best validation checkpoint
- `prepare_sft.py` and `prepare_instruct.py` build datasets for `train_sft.py`
- `train_grpo.py` fine-tunes the two-word SFT model using rewards from generated stories
- `play_story.py` generates stories and scores the two-word challenge
- `miniGPT_original.py` and `train_original.py` contain the original character-level model for `assommoir.txt`

## Pretrain on TinyStories

Install PyTorch and NumPy. Put `TinyStories-train.txt` and `TinyStories-valid.txt`
in `data/tinystories/`, then run:

```bash
python prepare_data.py
python train.py
```

Pretraining writes the best validation checkpoint to `runs/tinystories-10m/best.pt`.
Device selection tries CUDA first, then Apple MPS, then CPU.

## TinyStories two-word challenge

Give miniGPT two English words and see whether it uses both in a short story.
The SFT scripts use the raw TinyStories train and validation files in
`data/tinystories/` and the pretrained checkpoint in `runs/tinystories-10m/best.pt`.

```bash
python prepare_sft.py
python train_sft.py
python play_story.py frog key
python play_story.py --prompt "Tell me a story about a frog who finds a key."
python play_story.py --compare --report runs/tinystories-sft-words/comparison.json
```

Preparation saves 2,000 training examples, 200 validation examples and 20 held-out
word pairs in `data/sft-words/`. A cap on each word pair keeps frequent combinations
from dominating either split. Training uses the pretrained tokenizer, learns
from story and end-of-story targets, and saves the best validation checkpoint in
`runs/tinystories-sft-words/best.pt`. The comparison gives both models the
same held-out prompts and scores whole-word matches in the generated stories.

## GRPO for the two-word challenge

`train_grpo.py` starts from `runs/tinystories-sft-words/best.pt` and
samples word pairs from `data/sft-words/train.jsonl`. For each prompt it
generates eight stories by default and gives one point for each requested word
found in the generated text. It normalizes rewards within the group and skips
groups where every story gets the same score. The loss applies a KL penalty
against the frozen starting checkpoint.

```bash
python train_grpo.py
python play_story.py frog key --checkpoint runs/tinystories-grpo-words/last.pt
```

By default, training samples 100 groups and saves `runs/tinystories-grpo-words/last.pt`
if at least one group produced an update. Use `--steps` for a shorter run and
`--output` to save a separate checkpoint.

To compare SFT and GRPO on the same 20 held-out word pairs, run:

```bash
python play_story.py --compare \
  --base runs/tinystories-sft-words/best.pt \
  --checkpoint runs/tinystories-grpo-words/last.pt
```

The comparison reports the SFT scores on the `base` line and the GRPO scores on
the `sft` line.

## Free-form story prompts

The free-form mode uses a separate checkpoint trained on [TinyStoriesInstruct](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct).
Its training prompts include story ideas in everyday English and invented names.
The byte-level BPE can encode unfamiliar spellings. Reproducing a name or using
an unfamiliar word appropriately is a learned behavior.

```bash
python prepare_instruct.py
python train_sft.py --data-dir data/sft-instruct --run-dir runs/tinystories-sft-instruct --batch-size 8 --epochs 2 --learning-rate 1e-4
python play_story.py --prompt "Tell me a story about a fox named Zorple who finds a bell."
```

Run `python play_story.py` for interactive entry. If the instruction checkpoint
is unavailable, free-form mode uses the original two-word SFT checkpoint.

Use `--start` to keep an invented word exactly as written and have the model
continue the opening. You can combine it with `--prompt` for extra direction.

```bash
python play_story.py --start "A little fox named Zorple found a mosswhistle under a tree."
```
