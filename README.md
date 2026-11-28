# Textor Minor

> *Textor Minor* — Latin for "the little weaver."
> A *textor* weaves threads into cloth, and a language model weaves tokens into text (*textus*, "that which is woven").

**Textor Minor** is a project to build a small **decoder-only GPT** from scratch. The goal is to understand every part of a modern language model by writing it myself, training it on modest hardware, and documenting what I learn along the way.

> **First milestone complete.** The [NumPy next-token baseline](next_token.py) trains and evaluates a three-token predictor. The transformer is the next stage.

---

## Table of Contents

- [Goals](#goals)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Training](#training)
- [Sampling](#sampling)
- [Results](#results)
- [Roadmap](#roadmap)
- [References](#references)
- [License](#license)

---

## Goals

- **Understand, don't import.** Implement the core pieces (tokenization, causal self-attention, the transformer block, the training loop) by hand instead of calling a ready-made model class.
- **Stay small.** Keep the model small enough to train on a single consumer GPU, or even a CPU, in a reasonable amount of time.
- **Keep it readable.** Clear code and comments matter more than squeezing out performance.
- **Record the process.** Keep notes on experiments, bugs and lessons learned.

## Architecture

The planned decoder has the following architecture.

```
input tokens
    │
    ▼
Token Embedding + Positional Embedding
    │
    ▼
┌───────────────────────────────┐
│  Transformer Block  × N       │
│   ├─ LayerNorm                │
│   ├─ Masked Multi-Head        │
│   │   Self-Attention  (+res)  │
│   ├─ LayerNorm                │
│   └─ Feed-Forward MLP (+res)  │
└───────────────────────────────┘
    │
    ▼
Final LayerNorm
    │
    ▼
Linear (LM head) → softmax → next-token probabilities
```

- **Decoder-only:** a causal mask stops each position from attending to future tokens, so the model learns next-token prediction.
- **Pre-LayerNorm** blocks with residual connections, as in GPT-2.

### Default configuration (TBD)

| Hyperparameter        | Value |
|-----------------------|-------|
| Layers (`n_layer`)    | TBD   |
| Attention heads (`n_head`) | TBD |
| Embedding dim (`n_embd`) | TBD |
| Context length (`block_size`) | TBD |
| Vocabulary size       | TBD   |
| Parameters            | TBD   |
| Tokenizer             | TBD (character-level / BPE) |

## Project Structure

[next_token.py](next_token.py) contains the sequence generator, predictor, gradient checks, and evaluation.

## Getting Started

From a terminal with Python 3.11, run

```bash
git clone https://github.com/Evaristesgun/Textor_Minor.git
cd Textor_Minor
python3 -m pip install numpy
python3 next_token.py
```

The script generates its own data and runs the checks and experiment in one command.

## Training

Each example is a five-token sequence from a three-state Markov chain. For the sequence `[0, 2, 1, 0]`, the inputs are `[0, 2, 1]` and the targets are `[2, 1, 0]`. The current token selects a row of the weight matrix. Adding the bias gives three scores for the next token.

The script fits two Softmax models on the same 20 training sequences. Both start at zero and take 100 full-batch gradient steps of size 0.5. The penalty applies to the weights. Mean negative log-likelihood (NLL) on 10 validation sequences selects the fit, with an exact tie going to the larger penalty.

## Sampling

Text generation from a trained decoder is planned. The baseline generates synthetic Markov sequences for training and evaluation.

## Results

| Weight penalty | Training NLL per token | Validation NLL per token |
| ---: | ---: | ---: |
| 0.0 | 0.84085915 | 1.01855905 |
| 0.1 | 0.90268804 | 1.00369224 |

The selected fit (λ = 0.1) scored **0.90972933 test NLL per token** and missed **21 of 64 predictions (32.8125%)**. Those predictions come from 16 independent test sequences, with four successive targets per sequence.

The script also checks token alignment and a hand-computed loss, compares both gradients with centered finite differences, and tests class relabeling, batch duplication, and exact ties in model selection. The largest scaled gradient errors in this run were 1.1 × 10⁻¹⁰ for the weights and 1.2 × 10⁻¹⁰ for the bias.

## Roadmap

- [x] NumPy next-token baseline with gradient checks and held-out evaluation
- [ ] Tokenizer (character-level first, then BPE)
- [ ] Text corpus loading and train/validation split
- [ ] Causal self-attention
- [ ] Transformer block and full GPT model
- [ ] Training loop with evaluation
- [ ] Text sampling (temperature, top-k)
- [ ] Checkpoint save/load
- [ ] Loss curves and experiment logs
- [ ] *Stretch:* RoPE, KV-cache, mixed-precision training

## References

- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017)
- Radford et al., [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2, 2019)
- Andrej Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT) and *Let's build GPT: from scratch, in code, spelled out*

## License

This project is licensed under the [Apache License 2.0](LICENSE).
