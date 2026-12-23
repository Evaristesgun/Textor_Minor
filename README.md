# Textor Minor
 
> *Textor Minor* — Latin for "the little weaver."
> A *textor* weaves threads into cloth, and a language model weaves tokens into text (*textus*, "that which is woven").
 
**Textor Minor** is a project to build a small **decoder-only GPT** from scratch. The goal is to understand every part of a modern language model by writing it myself, training it on modest hardware, and documenting what I learn along the way.
 
> **Token and position embeddings in place.** The PyTorch tanh predictor in [`next_token.py`](next_token.py) matches the NumPy reference on fixed inputs. [`test.py`](test.py) checks the embedding forward pass and gradient accumulation across repeated tokens.
 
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
| [`next_token.py`](next_token.py) | Core functions in NumPy and PyTorch, including `shift_tokens`, `position_nll`, `log_prob`, `loss_grad`, `full_gradD`, `choose_fit`, `tanh_loss_grad`, `torch_tanh_loss_grad` and `embed_inputs`. |
| [`test.py`](test.py) | Checks for every function, plus the baseline experiment: data generation, training, model selection and test evaluation. |
 
## Getting Started
 
From a terminal with Python 3.11 or 3.12, run
 
```bash
git clone https://github.com/Evaristesgun/Textor_Minor.git
cd Textor_Minor
python3 -m pip install numpy torch
python3 test.py
```
 
`test.py` generates its own data and runs every check and the experiment in one command. It prints the results of each section, ends with a summary, and exits with status 1 if any check fails. In Jupyter, use `%run test.py`.
 
## Training
 
The baseline experiment uses five-token sequences from a three-state Markov chain. In the shorter alignment test with `[0, 2, 1, 0]`, the inputs are `[0, 2, 1]` and the targets are `[2, 1, 0]`. The current token selects a row of the weight matrix. Adding the bias gives three scores for the next token.
 
`test.py` fits two Softmax models on the same 20 training sequences. Both start at zero and take 100 full-batch gradient steps of size 0.5. The penalty applies to the weights. Mean negative log-likelihood (NLL) on 10 validation sequences selects the fit, with an exact tie going to the larger penalty.
 
### Hidden layer
 
`tanh_loss_grad` adds one tanh hidden layer: for inputs $X$, the hidden activations are $A = \tanh(XU + \mathbf{1}a^\top)$ and the logits are $Z = AW + \mathbf{1}b^\top$. It returns the logits, the mean NLL, and analytic gradients for $U$, $a$, $W$ and $b$. It has not been trained on the Markov data yet; it is checked on fixed inputs (see Results).

### Token and position embeddings

`embed_inputs` adds token and position embeddings. Let $X$ be a $B\times T$ matrix of token IDs, $E$ the $V\times d$ token embedding table and $P$ the $L\times d$ position embedding table, with $T\leq L$. The function takes `int64` IDs and `float64` tables on the CPU. The initial hidden state $H$ has shape $(B,T,d)$, with entries

$$
H_{btj} = E_{X_{bt},j} + P_{tj}.
$$
 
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
 
- **Token alignment and losses.** Shifted targets, a hand-computed loss, and a check that three equal logits give a loss within $10^{-12}$ of $\log 3$ both at zero and at $10^{20}$.
- **Baseline gradients.** Both gradients are compared with centered finite differences. The largest scaled errors were 1.1 × 10⁻¹⁰ for the weights and 1.2 × 10⁻¹⁰ for the bias. The checks also cover class relabeling, batch duplication and exact ties in model selection.
- **Hidden-layer gradients.** All four gradient blocks of `tanh_loss_grad` are compared with centered finite differences on a fixed example; every block stays below 10⁻⁷, with the largest errors around 10⁻¹⁰.
- **A saturated hidden unit.** With a pre-activation of 800, the incoming-weight and hidden-bias gradients are zero.
- **Invalid inputs.** An out-of-range label and a mismatched hidden dimension both raise `ValueError`.

### The increment experiment of gradient
[`test_embedding_grad`](test.py#L657-L691) runs the backward pass through `embed_inputs` and checks that repeated token IDs accumulate gradients in the same row of $E$ and that gradients for each position in $P$ sum across the batch.
 
## Roadmap
 
- [x] NumPy next-token baseline with gradient checks and held-out evaluation
- [x] NumPy tanh hidden layer with analytic gradients and finite-difference checks
- [x] PyTorch port that matches the NumPy logits, loss and gradients
- [x] Token and position embeddings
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

### TI-TM-20261218-1 · Clearing Muon's matrix momentum at a planned corpus switch

- Status: adopted 2026-12-22. Pending the checkpoint below.
- Source: Yanxi Xu and Geng-Ming Jiang, [*When Momentum Becomes Stale*](https://arxiv.org/abs/2612.10927) (2026), §4.2, Algorithm 1 and Tables 1–3.
- Change: At a known switch from corpus A to corpus B, compare keeping Muon's matrix momentum with clearing it once. Xu and Jiang found that ten updates after a web-to-Python switch, the norm of the stale component was 31–38% of the input norm at width 2048. Removing that component changed the five-step Newton–Schulz update by 94–100% of its norm. Clearing at the switch reduced final web loss by about 0.13 nats per token in their main setting. Textor will test whether the effect carries over to a smaller decoder and different corpora. The paper's automatic switch detectors failed, so the experiment uses a predetermined boundary.
- Work:
  - `clear_matrix_momentum(optimizer)` zeros the buffers of Muon-managed matrices and returns the number cleared. Preserve weights, AdamW state, step counters and the learning-rate schedule.
  - `two_phase_train(..., clear_at_switch)` trains on text (A), then on Variatio integer-set sequences (B), with loss on B restricted to targets after the answer separator. Record held-out mean NLL per scored token on both corpora at the switch and at the end. Use the same vocabulary and model throughout.
  - `excess_forgetting(nll_a_at_switch, nll_a_final)` returns final minus switch NLL on A for one arm. Subtract the A0 change from the A1 change to measure excess forgetting relative to AdamW.
  - In [test.py](test.py), check that only the intended buffers change, that keeping momentum reproduces uninterrupted training on the same batches and that a zero-length phase B leaves the state unchanged.
- Preregistration:
  - Compare A0 (AdamW), A1 (hybrid Muon, keep momentum) and A2 (hybrid Muon, clear matrix momentum). Pair eight seeds across arms by initialization and data order. For each seed, fork A1 and A2 from the same complete switch checkpoint, including random-number generator state.
  - H1 predicts lower final NLL on A for A2. For the eight paired differences A2 − A1, report the mean in nats per token, a 95% confidence interval, Cohen's $d_z$ and a two-sided paired $t$-test at $\alpha=0.05$. Check sensitivity with an exact paired Wilcoxon signed-rank test when applicable. Support for H1 requires a negative difference and a significant test.
  - H2 requires the upper endpoint of the paired 95% confidence interval for A2 − A1 on B to be below 0.01 nats per scored token. Report both outcomes. Report excess forgetting relative to A0 descriptively.
  - Fix the corpora, splits, scoring masks, model, seeds, switch step, training budgets, schedules and handling of failed runs before training. Keep this experiment separate from the main optimizer comparison.
- Estimate: about 25 minutes for the buffer check and 45 minutes for the training and evaluation code. Budget unattended training for 24 arm–seed combinations and analysis separately.
- Checkpoint: the Muon versus AdamW study is complete, Muon stores per-parameter momentum, and Textor can train on B with the answer mask. Require a passing `python test.py` at that revision, including a bitwise check that restoring a checkpoint reproduces the next update.
- Worksheet scheduling: Problem 5, after all checkpoint conditions hold. Split the buffer check and the two-phase experiment across editions as needed within the existing ML allocation.

### TI-TM-20261222-1 · Checking Muon updates on small matrix blocks

- Status: adopted 2026-12-22. Pending the checkpoint below.
- Source: Jinhua Wang, Leo Brunswic and Biswa Sengupta, [*Muon can fail silently on small blocks*](https://arxiv.org/abs/2612.08388) (2026), §§4–5 and Appendix E.
- Change: Check the final orthogonalization iterate before any learning-rate or shape scaling. In the authors' eight preregistered, unguarded per-head bfloat16 runs, six had an orthogonalization failure and three of those still finished with ordinary loss curves. A block is the matrix passed to one orthogonalization call. Record its actual shape so that a whole projection and a single head can be distinguished.
- Work:
  - `inspect_muon_block(iterate, limit)` reports finiteness, the largest absolute entry and a flag for any non-finite value or magnitude above the limit. Log the step, parameter, block index, shape, precision and iteration settings. Leave the update and optimizer state untouched.
  - Replay the same saved pre-normalization inputs in the pilot precision and in higher precision, keeping the block partition, normalization, coefficients and iteration count fixed. Record both outcomes. Keep the original failure in the log even if replay succeeds.
  - In [test.py](test.py), cover a finite block exactly at the limit, a finite outlier of either sign, NaN and infinity. Check that enabling logging leaves a deterministic step bitwise unchanged.
- Preregistration:
  - The diagnostic asks whether any block crosses the declared bound while training loss remains finite. Compare paired replays on a fixed set of pilot inputs. Use bfloat16 versus float32 where supported, and record the actual matrix-multiply precision.
  - Fix the input selection, seeds, block shapes, iteration and flag rule before replay. The paper used 1.5 for its polynomial schedule. For a different iteration, establish its own bound first. Until then report finite maxima and flag non-finite values only.
  - Report flagged blocks over all inspected blocks by shape and precision, the number of affected runs, and whether loss remained finite through the end of each run. List unavailable replays. Treat repeated blocks from a run as dependent and report counts descriptively.
- Estimate: about 30 minutes for the monitor and tests, plus 15 minutes for replay and reporting. Reuse pilot inputs.
- Checkpoint: Textor has a working Muon matrix update with access to the input and final iterate, and `python test.py` passes its deterministic update checks. The training-loss comparison also needs a pilot trace with step IDs and losses.
- Worksheet scheduling: Problem 5 at the Muon implementation checkpoint. Integrate the checks into the optimizer pilot and use its first available trace for the loss comparison. Keep the main Muon versus AdamW protocol unchanged.

## References
 
- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017)
- Radford et al., [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2, 2019)
- Andrej Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT) and *Let's build GPT: from scratch, in code, spelled out*
- Xu and Jiang, [*When Momentum Becomes Stale: Avoidable Forgetting in Muon at Language Model Data Switches*](https://arxiv.org/abs/2612.10927) (2026)
- Wang, Brunswic and Sengupta, [*Muon can fail silently on small blocks*](https://arxiv.org/abs/2612.08388) (2026)
 
## License
 
This project is licensed under the [Apache License 2.0](LICENSE).
 
