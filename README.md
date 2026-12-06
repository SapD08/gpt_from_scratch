# GPT from Scratch

A small character-level GPT (decoder-only Transformer) written in PyTorch and trained on the Tiny Shakespeare text in `input.txt`.

## Files

| File | Purpose |
|---|---|
| `gpt.py` | Model, training loop, and sample generation |
| `sample.py` | Loads `gpt.pt` and generates text from a prompt |
| `gpt_dev.ipynb` | Step-by-step development notebook (batching, attention, bigram baseline) |
| `input.txt` | Training corpus |
| `train.log` | Output of the training run below |

## Model

- Token and learned positional embeddings
- 4 Transformer blocks, each with 6-head causal self-attention and a feed-forward layer, with pre-LayerNorm and residual connections
- Embedding size 192, context length 128, dropout 0.2
- 1.83M parameters
- AdamW, learning rate 3e-4, batch size 32, 5000 steps
- 90/10 train/validation split

All hyperparameters are at the top of `gpt.py`.

## Usage

```bash
pip install torch

# Train (saves weights to gpt.pt and prints a sample at the end)
python gpt.py

# Generate from a prompt (edit `prompt` in sample.py)
python sample.py
```

The device is picked automatically: CUDA, then Apple MPS, then CPU. `sample.py` must use the same hyperparameters as the run that produced `gpt.pt`.

Training took about 10 minutes on an Apple M2 (MPS). The larger configuration (batch 64, context 256, embedding 384, 6 layers) took about 1.1 s per step in a timing test, roughly 95 minutes for 5000 steps.

## Results

| Step | Train loss | Val loss |
|---|---|---|
| 0 | 4.227 | 4.226 |
| 1000 | 1.720 | 1.883 |
| 2500 | 1.468 | 1.665 |
| 4999 | 1.344 | 1.568 |

Sample output:

```
ROMEO:
My tress, stand'stall friar, you courter'st male:
He wench'd for run; bear thy teffects he srape
Wild not at hound to notht her o''s with dound,
```

The model learns the play format (speaker names, line breaks, verse rhythm). Many words are still invented, which is expected at this size and for character-level modelling.

## Notes

- Sampling is unconditioned apart from the prompt and uses plain multinomial sampling, with no temperature or top-k.
- `encode` raises a `KeyError` for characters that do not appear in `input.txt`.
- The trained weights (`gpt.pt`) are not committed; run `python gpt.py` to regenerate them.
