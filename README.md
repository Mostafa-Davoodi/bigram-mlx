# bigram-mlx

A small [MLX](https://github.com/ml-explore/mlx) port of the character-level bigram language model from Andrej Karpathy’s *Neural Networks: Zero to Hero* walkthrough ([lecture code](https://github.com/karpathy/ng-video-lecture), [video](https://youtu.be/kCc8FmEb1nY)). Same idea as the original PyTorch script, aimed at Apple Silicon.

## Setup

- Python 3.10+
- Apple Silicon Mac (MLX targets Metal)

Install MLX, then place `input.txt` in this directory (e.g. Tiny Shakespeare from the comment in `bigram_mlx.py`, or copy from [ng-video-lecture](https://github.com/karpathy/ng-video-lecture)).

## Run

```bash
python bigram_mlx.py
```

Training prints train/val loss periodically, then samples ~500 new characters from the model.
