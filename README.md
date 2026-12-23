# Textor Minor
 
> *Textor Minor* — Latin for "the little weaver."
> A *textor* weaves threads into cloth, and a language model weaves tokens into text (*textus*, "that which is woven").
 
**Textor Minor** is a project to build a small **decoder-only GPT** from scratch. The goal is to understand every part of a modern language model by writing it myself, training it on modest hardware, and documenting what I learn along the way.
 
> **Token and position embedding in place.** [`next_token.py`](next_token.py) holds a next-token baseline and a one-hidden-layer tanh predictor with analytic gradients. [`test.py`](test.py) checks both and reproduces the baseline experiment. Porting to PyTorch is the next stage.
 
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
 
| File | Contents |
|------|----------|
| [`next_token.py`](next_token.py) | Core functions only, NumPy only: `shift_tokens`, `position_nll`, `log_prob`, `loss_grad`, `full_gradD`, `choose_fit` and `tanh_loss_grad`. |
| [`test.py`](test.py) | Checks for every function, plus the baseline experiment: data generation, training, model selection and test evaluation. |
 
## Getting Started
 
From a terminal with Python 3.11 or 3.12, run
 
```bash
git clone https://github.com/Evaristesgun/Textor_Minor.git
cd Textor_Minor
python3 -m pip install numpy
python3 test.py
```
 
`test.py` generates its own data and runs every check and the experiment in one command. It prints each measured value, ends with a summary, and exits with status 1 if any check fails. In Jupyter, use `%run test.py`.
 
## Training
 
Each example is a five-token sequence from a three-state Markov chain. For the sequence `[0, 2, 1, 0]`, the inputs are `[0, 2, 1]` and the targets are `[2, 1, 0]`. The current token selects a row of the weight matrix. Adding the bias gives three scores for the next token.
 
`test.py` fits two Softmax models on the same 20 training sequences. Both start at zero and take 100 full-batch gradient steps of size 0.5. The penalty applies to the weights. Mean negative log-likelihood (NLL) on 10 validation sequences selects the fit, with an exact tie going to the larger penalty.
 
### Hidden layer
 
`tanh_loss_grad` adds one tanh hidden layer: for inputs $X$, the hidden activations are $A = \tanh(XU + \mathbf{1}a^\top)$ and the logits are $Z = AW + \mathbf{1}b^\top$. It returns the logits, the mean NLL, and analytic gradients for $U$, $a$, $W$ and $b$. It has not been trained on the Markov data yet; it is checked on fixed inputs (see Results).
 
## Sampling
 
Text generation from a trained decoder is planned. For now, `test.py` generates synthetic Markov sequences for training and evaluation.
 
## Results
 
| Weight penalty | Training NLL per token | Validation NLL per token |
| ---: | ---: | ---: |
| 0.0 | 0.84085915 | 1.01855905 |
| 0.1 | 0.90268804 | 1.00369224 |
 
The selected fit (λ = 0.1) scored **0.90972933 test NLL per token** and missed **21 of 64 predictions (32.8125%)**. Those predictions come from 16 independent test sequences, with four successive targets per sequence.
 
Run `python3 test.py` to reproduce every number in this section.
 
`test.py` also checks:
 
- **Token alignment and losses.** Shifted targets, a hand-computed loss, and a loss that stays exact when all logits share an offset as large as 10²⁰.
- **Baseline gradients.** Both gradients are compared with centered finite differences. The largest scaled errors were 1.1 × 10⁻¹⁰ for the weights and 1.2 × 10⁻¹⁰ for the bias. The checks also cover class relabeling, batch duplication and exact ties in model selection.
- **Hidden-layer gradients.** All four gradient blocks of `tanh_loss_grad` are compared with centered finite differences on a fixed example; every block stays below 10⁻⁷, with the largest errors around 10⁻¹⁰.
- **A saturated hidden unit.** With a pre-activation of 800, the incoming-weight and hidden-bias gradients are zero.
- **Invalid inputs.** An out-of-range label and a mismatched hidden dimension both raise `ValueError`.
 
## Roadmap
 
- [x] NumPy next-token baseline with gradient checks and held-out evaluation
- [x] NumPy tanh hidden layer with analytic gradients and finite-difference checks
- [x] PyTorch port that matches the NumPy logits, loss and gradients
- [ ] Token and position embeddings
- [ ] Tokenizer (character-level first, then BPE)
- [ ] Text corpus loading and train/validation split
- [ ] Causal self-attention
- [ ] Transformer block and full GPT model
- [ ] Training loop with evaluation
- [ ] Text sampling (temperature, top-k)
- [ ] Checkpoint save/load
- [ ] Loss curves and experiment logs
- [ ] Optimizer study: Muon vs AdamW, preregistered, after the decoder block works
- [ ] *Stretch:* RoPE, KV-cache, mixed-precision training

## Technique integration log
### TI-TM-20261206-1 · Document-masked attention for packed sequences

- Status: recommended  
- Source: intra-document attention masking for packed training sequences. Sunny Guha, *Critical Sequence Length: A Note on How Document Structure Bounds Gradient-Noise Reduction*, [arXiv:2612.03183](https://arxiv.org/abs/2612.03183) (submitted 2 Dec 2026); code in [nanoScaling](https://github.com/sol0invictus/nanoScaling/tree/main/experiments/sequence_scaling).  
- Change: When several short documents are packed into one context window, the plain causal mask lets a token attend to every earlier token, including tokens of unrelated earlier documents. The document mask also blocks attention across document boundaries: position $i$ may attend to position $j$ only if $j\leq i$ and both positions lie in the same document, so the $T\times T$ mask becomes block-diagonal, with one lower-triangular block per document. Why it works (as reported): tokens from unrelated documents add noise to each gradient without adding signal; in 350M-parameter runs at 40 tokens per parameter, the paper reports that masking kept the critical sequence length near 1,000 tokens instead of letting it grow with the number of packed documents, and lowered the loss at every training length, by up to 0.17 nats where packing mixes the most documents. Most of its runs use one seed, and nothing below 350M was tested with the mask, so the effect at Textor's size is an open question; this entry tests it. Cost: two small functions and one boolean mask per batch; no new parameters. Masked scores are still computed and then discarded, so compute does not change at this size. Any run used for the equivalence test must pack and mask exactly as the reference implementation does.  
- Work:  
  - `document_ids(tokens, sep_id)`: input a length\-$T$ token sequence and the token id that ends a document; output a length\-$T$ integer array giving the document index of every position. The separator belongs to the document it ends.  
  - `document_causal_mask(doc_ids)`: input the length\-$T$ document-index array; output a $T\times T$ boolean array that is true exactly where $j\leq i$ and `doc_ids[j] == doc_ids[i]`.  
  - The attention forward pass takes an optional mask; without one it keeps the plain causal mask, so existing checks are unchanged.  
  - Checks in `test.py`: with a single document the mask equals the plain causal mask; changing tokens in an earlier document leaves every logit of a later document unchanged, the same pattern as the check that changing future tokens leaves earlier logits unchanged.  
- Preregistration:  
  - H1: on held-out Variatio integer-set sequences, the document-masked model reaches a lower mean negative log-likelihood per post-separator token than the plain-causal model trained on the same packed batches.  
  - Arms: A (control) plain causal mask; B document-causal mask. Model configuration, initial weights, data order, packing rule, token budget, optimizer and learning-rate schedule are identical.  
  - Seeds: 8\. For each seed, A and B share the initial weights and the data order, so the design is paired.  
  - Primary metric: held-out mean NLL per post-separator token, scored with one sequence per context (no packing), so both arms are scored on identical inputs. Secondary: the same metric scored on packed contexts.  
  - Test: two-sided paired t-test on the 8 per-seed differences B − A at α \= 0.05; report the mean difference in nats with its 95% CI and Cohen's ${d}_{z}$; exact Wilcoxon signed-rank test as a robustness check. The result is reported whatever its sign.  
  - Fixed before any run: packing rule, context length, token budget, seed list and held-out set.  
- Estimate: about 30 minutes for the functions and checks, about 30 minutes of unattended training (16 short runs of the 1–5M model on the M5 Pro), and 15 minutes for the analysis.  
- Checkpoint: Textor reads Variatio integer-set sequences with the loss only on tokens after the separator, and `python test.py` passes at that checkpoint (planned for the week of Dec 28).  
- Worksheet scheduling: Problem 5 (Textor implementation), inside the protected 60–75 ML minutes; the main sequence comes first, and if the edition is full, defer to the next edition. Do not schedule it before the checkpoint. The checkpoint is verified with `python test.py`.

## References
 
- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017)
- Radford et al., [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2, 2019)
- Andrej Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT) and *Let's build GPT: from scratch, in code, spelled out*
 
## License
 
This project is licensed under the [Apache License 2.0](LICENSE).
 
