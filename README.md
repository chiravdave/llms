# LLMs From Scratch [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/chiravdave/llms)

This repository provides a from-scratch implementation, training, and testing setup for state-of-the-art Large Language 
Models (LLMs), including LLaMA-2 and Mistral (Base + Mixture of Experts). It also explores advanced optimization and distributed training techniques used in modern LLM pipelines.


## Implemented Models

* Llama-2
* Mistral
* DeepSeek-V2
* Mamba-1

## Optimization Techniques Used

* Model Compilation: For improved runtime performance.
* Mixed Precision Training: Reduces memory usage and increases speed using `torch.float16/bfloat16`.
* Flash Attention: High-performance attention mechanism for transformer models.

## Distributed Training
* DDP: Leveraged for efficient multi-GPU training with PyTorch

## Project Structure

```
llms/
├── configs/               # Per-model training and completion settings
├── data/
│   └── input.txt          # Training dataset
├── results/               # Training results
├── src/
│   ├── layers/            # Attention, Mamba mixer, and normalization
│   ├── models/            # Language-model implementations
│   └── train/             # Model-specific training and shared trainer code
│       ├── dataloader.py  # Dataset and next-token batch preparation
│       └── utils.py       # Shared utilities
├── test/                  # Mamba and Transformer completion entry points
└── train.py               # Training entry point
```

## Running and Testing

### Training

`train.py` loads `configs/<model>.yaml`. Set the dataset path, device, model size, and training parameters there. The launcher accepts `llama2`, 
`mistral`, `deepseek`, `mamba1`, and `mamba2`.

```bash
uv run --no-project --offline .venv/bin/python train.py --model llama2
```

### Testing

```bash
# Mamba Models
uv run --no-project --offline .venv/bin/python -m test.mamba --cache
uv run --no-project --offline .venv/bin/python -m test.mamba --model mamba2 --no-cache
# Transformer Models
uv run --no-project --offline .venv/bin/python -m test.transformer --model llama2 --cache
uv run --no-project --offline .venv/bin/python -m test.transformer --model llama2 --no-cache
```

The completion commands read the same model YAML used by training. They load the saved tokenizer and checkpoint, then prompt for text interactively. Pass `--prompt` to generate once. Caching is enabled by default for both commands. Pass `--no-cache` to use full-prefix decoding. Set `device: "cpu"` in the model YAML to run on a Mac CPU.

### Distributed training

Set `ddp: true` in the YAML for Llama 2, Mistral, or DeepSeek. Launch one process per GPU on a single node.

```bash
uv run --no-project --offline .venv/bin/python torchrun --standalone --nproc-per-node=2 train.py --model llama2
```
