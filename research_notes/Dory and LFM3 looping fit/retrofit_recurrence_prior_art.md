# Retrofitting Recurrence / Looping onto Pretrained LMs: Prior Art

Research date: 2026-11-06. Budget: about 15 tool calls. Ouro's full paper was not readable (HTML 404), so its details come from search snippets. Items marked UNVERIFIED were not checked against a primary source.

## Which layers get looped, and how the prelude/recurrent/coda split is chosen

### Takeaway
McLeish et al. (arXiv 2511.07384) keep early layers as the prelude and later layers as the recurrent block plus coda, and delete the middle. For TinyLlama, the kept stack is 4 prelude, 8 recurrent, 4 coda from a 22-layer parent. The paper reports early-prelude / late-recurrent selection beats ShortGPT-style pruning for recurrent post-training. Huginn (from-scratch, not retrofit) uses a 2/4/2 split.

### Cited Findings
- TinyLlama (22 layers) becomes (4,8,4): prelude = layers 0-3, recurrent block = layers 10-17, coda = layers 18-21; layers 4-9 removed; about 700M params, 72.7% of parent — [McLeish et al., arXiv 2511.07384 HTML v1](https://arxiv.org/html/2511.07384v1)
- OLMo-2-0425-1B and Llama-3.2-1B use (4,6,4), removing layers 4 and 5 (0-indexed); OLMo result is about 900M params, 87.5% of parent. Full kept-layer maps for these two are not stated in the text read — [same source](https://arxiv.org/html/2511.07384v1)
- Early layers for prelude and later layers for recurrent block/coda performed best; selection beats ShortGPT pruning for recurrent post-training (Figure 13) — [same source](https://arxiv.org/html/2511.07384v1)
- Huginn-0125 (from scratch) uses prelude 2, recurrent core 4 (weight-tied, repeated r times), coda 2 — [Geiping et al., arXiv 2502.05171 v2](https://arxiv.org/html/2502.05171v2)
- Huginn scale: 3.5B params, 800B tokens (abstract); parameter counts in secondary sources vary (3.5B, 3.6B, 3.91B) — [arXiv abstract](https://arxiv.org/abs/2502.05171); [Huginn checkpoint page](https://huggingface.co/tomg-group-umd/huginn-0125) (linked from search results, not fetched directly)
- Relaxed Recursive Transformers (Bae et al., arXiv 2410.20672) take a pretrained model, share one block across loops (initialized from the pretrained layers), and add per-loop LoRA to relax the sharing. Recursive Gemma 1B beats TinyLlama 1.1B and Pythia 1B at similar size per the authors — [arXiv 2410.20672 HTML](https://arxiv.org/html/2410.20672v2); [ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/54d6a55225cebbdc16fbb0e45c5bdf2b-Abstract-Conference.html)

### Inferences
- The "keep first few, loop a middle block, keep last few" template generalizes across families (Llama, OLMo, TinyLlama), so it is a reasonable default for a hybrid model with a short prelude/coda.
- For a LFM2 model, the 6 attention blocks out of 16 are the natural things to be cautious with when choosing what to loop. The layer positions of attention blocks in LFM2-1.2B were not resolved (see Gaps).

### Gaps
- Exact kept-layer maps for OLMo and Llama in McLeish et al. are not in the text read (appendix truncated).
- No source found on which layers in a hybrid conv/attention model are best to loop.

---

## Training recipe: adapter, curriculum on loop count, data, tokens

### Takeaway
The retrofit recipe in McLeish et al.: a linear adapter over concat(prelude output, previous state), a Poisson-lognormal sampled recurrence count with mean ramped up over training (linear or 1-sqrt schedule), truncated backprop through the last 8 passes, a healing phase on FineWeb-Edu, then math data. Muon (lr 1e-3) was reported stable where AdamW spiked/NaN'd. Scale is 1B params and about 50B tokens, on AMD MI300A. The curriculum ablation was 4 GPUs for 48 hours (about 1e20 FLOPs). Huginn (from scratch) used a log-normal Poisson recurrence sampler with mean 32 and 800B tokens on 4096 MI250X GPUs.

### Cited Findings
- Adapter: linear layer maps 2h to h over concat(s_i, e), where e is prelude output and s_i is the previous recurrent state (random noise at t=0). An additive adapter gave higher training loss with roughly the same eval accuracy — [McLeish et al., arXiv 2511.07384 HTML v1](https://arxiv.org/html/2511.07384v1)
- Recurrence count sampled per step from Poisson-Lognormal with mean = the curriculum value; truncated backprop through the last 8 recurrent passes — [same source](https://arxiv.org/html/2511.07384v1)
- Curriculum: linear schedule (Sec 4.2) and 1-sqrt schedule. The 1-sqrt schedule ran for the first 75% of training in the Nemotron-CC-Math runs, then constant mean. 1-sqrt matched linear for TinyLlama — [same source](https://arxiv.org/html/2511.07384v1)
- Two-phase data: 26B tokens FineWeb-Edu (healing) then 26B tokens mix, 52B total; single-phase is 26B on an even mix of FineWeb-Edu, Nemotron SFT-General, Nemotron SFT-Math. Main math data: about 50B tokens Nemotron-CC-Math-v1-4plus (TinyLlama, OLMo runs; Llama token count not stated) — [same source](https://arxiv.org/html/2511.07384v1)
- Optimizer: Muon lr 0.001 chosen after comparison; AdamW lr 5e-5 had loss spikes and one NaN run; WSD scheduler, context 1024 — [same source](https://arxiv.org/html/2511.07384v1)
- Compute: the curriculum ablation ran on 4 MI300A GPUs for 48h, about 1e20 FLOPs; main-run GPU hours not reported. FLOPs for recurrent model (6N1 + 2N2)D — [same source](https://arxiv.org/html/2511.07384v1)
- Huginn recurrence: log-normal Poisson, mean 32, backprop truncated to last 8 iterations; 800B tokens; 4096 AMD MI250X GPUs on Frontier in 21 segments of up to 12 hours (paper gives no total day count) — [Geiping et al., arXiv 2502.05171 v2](https://arxiv.org/html/2502.05171v2)
- Ouro (LoopLM, ByteDance/UCSC): 1.4B and 2.6B models, 7.7T tokens, entropy-regularized learned depth allocation, claims parity with up to 12B models. Specific recurrence count R and per-stage details not obtained — [arXiv 2510.25741 abstract](https://arxiv.org/abs/2510.25741); [Ouro-1.4B model card](https://huggingface.co/ByteDance/Ouro-1.4B)

### Inferences
- A retrofit scale study (~50B tokens, ~1e20 FLOPs for the curriculum ablation) is roughly 1-3 orders of magnitude above a laptop budget in tokens. A 1B model at 50B tokens is a multi-GPU job; the ablation-sized run (1e20 FLOPs) is already larger than a single M4 can do in any reasonable time (M4 GPU is roughly 10 TFLOPS-class in bf16 in practice, so 1e20 is on the order of 10^5-10^6 seconds, i.e., days to weeks; this is an estimate, not sourced).
- The Muon-over-AdamW stability finding is a single-run observation at this scale and should be treated as a hypothesis for the plan.

### Gaps
- No source found on how Ouro's depth-allocation objective is implemented in detail (fetch failed).
- Main-run GPU-hours for McLeish et al. not reported in the text read.

---

## Results (what gains look like)

### Takeaway
At 1B scale, retrofitted recurrent TinyLlama (4,8,4) beats the static same-token baseline on GSM8K (52.0 vs 46.2 single-phase; 51.2 vs 45.2 two-phase), with roughly flat MATH and mixed Arc-C. Huginn-0125 reports gains on reasoning benchmarks that grow with test-time recurrence, but the model is a proof of concept. Ouro claims strong results; the numbers were not verified here.

### Cited Findings
- McLeish et al. Table 1 (test recurrence 32):
  - Recurrent (4,8,4), single phase: GSM8K 52.0, MATH 14.5, Arc-C 32.7
  - Recurrent (4,8,4), two phase: GSM8K 51.2, MATH 14.2, Arc-C 37.7
  - TinyLlama static, single phase: GSM8K 46.2, MATH 14.4, Arc-C 35.2
  - TinyLlama static, two phase: GSM8K 45.2, MATH 12.8, Arc-C 36.5
  - At test recurrence 1, recurrent GSM8K is 25.6 (single) and 26.5 (two-phase) — [McLeish et al., arXiv 2511.07384 HTML v1](https://arxiv.org/html/2511.07384v1)
- Training strictly on math slightly degrades Hellaswag, Arc, and OpenbookQA; recurrent model slightly underperforms the non-recurrent one on MMLU, within one standard error — [same source](https://arxiv.org/html/2511.07384v1)
- Scale limitations stated by authors: 1B params, 50B tokens; unsolved: recurring deeper at test time than seen in training, and native adaptive stopping — [same source](https://arxiv.org/html/2511.07384v1)
- Huginn-0125 (abstract): reasoning benchmark performance can improve, sometimes dramatically, up to test-time compute equivalent to 50B params; supports per-token adaptive compute and KV sharing — [arXiv 2502.05171](https://arxiv.org/abs/2502.05171)
- Huginn checkpoint is an intermediate proof of concept: trained 47,000 steps on an untested mixture, LR never cooled down — [Huginn HTML v2, Sec 5.1](https://arxiv.org/html/2502.05171v2)
- Huginn GSM8K at r=32: 28.05 (flexible) / 28.20 (strict), no system prompt; MMLU 31.38; ARC-E 69.91; ARC-C 38.23 — [Huginn HTML v2, Tables 1-2](https://arxiv.org/html/2502.05171v2)
- Relaxed Recursive Transformers: recursive Gemma 1B beats TinyLlama 1.1B and Pythia 1B on the authors' benchmarks; claims 2-3x theoretical throughput from Continuous Depth-wise Batching (theoretical only) — [arXiv 2410.20672](https://arxiv.org/html/2410.20672v2)
- Mixture-of-Recursions (Bae et al., arXiv 2507.10524, NeurIPS 2025): 135M to 1.7B params; routers assign per-token recursion depth; up to 2.18x inference throughput at equal training FLOPs (v2 abstract); KV stored only for tokens active at a depth — [arXiv 2507.10524](https://arxiv.org/abs/2507.10524); [NeurIPS abstract](https://papers.neurips.cc/paper_files/paper/2025/hash/8b08bbf8b420faa6eeb4020720582ec7-Abstract-Conference.html); [HF papers](https://huggingface.co/papers/2507.10524)
- Ouro: authors say 1.4B and 2.6B match up to 12B SOTA models across benchmarks; a secondary summary gives Ouro-2.6B 55.73 vs Qwen3-8B 53.72 on MMLU-Pro (UNVERIFIED, not checked against paper) — [arXiv 2510.25741](https://arxiv.org/abs/2510.25741); [Ouro-1.4B model card](https://huggingface.co/ByteDance/Ouro-1.4B). The model card is for research use only and asks for transformers <= 4.54.1 or <4.56.0.

### Inferences
- The retrofit gains at 1B are real but modest on GSM8K (~5-6 points) and do not clearly move MATH or ARC; a plan should not expect large general-capability gains from a small retrofit budget.
- The Huginn result that matters for a looped LFM is "gains scale with test-time recurrence," which requires the recurrence to be trained over a range.

### Gaps
- Full Appendix tables for Figures 5-7 (GSM8K/MATH vs recurrence and token count) were truncated in the fetch.
- No independent replication of McLeish et al. found.

---

## Other approaches, and do any work on hybrid (conv/SSM + attention) models?

### Takeaway
Pure-transformer retrofits are well documented (McLeish, Relaxed Recursive, MoR). Hybrid-model looping is an early area. Search surfaced 2026 papers on looped Mamba-2 / GDN and hybrid Mamba-Transformer backbones (CHASE, LT2), which suggest recurrence over hybrid blocks is workable, but the snippets were not verified. No retrofit of a LFM/LFM2-style conv+attention model was found.

### Cited Findings
- CHASE (Cache-Hole-Adapted Skip Exit): looped Mamba-2 and hybrid Mamba-Transformer backbones; one shared backbone across recurrent steps; effective depth = layers x recurrences — [arXiv 2607.10110](https://arxiv.org/pdf/2607.10110) (search snippet only, not fetched)
- LT2 (Linear-Time Looped Transformers), reported May 2026: replaces softmax attention in looped models with linear-time attention; LT2-hybrid (GDN + sparse or a small fraction of full attention); describes converting a pretrained looped model into an LT2-hybrid — source: search snippet and blog summary, not fetched; treat as UNVERIFIED
- A May 2026 "training-free looped transformers" preprint retrofits recurrence at test time (no training); details not verified — UNVERIFIED, source found only in search summary
- Mamba-attention hybrid speech synthesis paper (arXiv 2603.12342) transfers attention Q/K/V weights to Mamba layers at init, a precedent for cross-architecture weight transfer; not a looping paper — [arXiv 2603.12342](https://arxiv.org/pdf/2603.12342)
- LFM2 (Liquid AI): hybrid of gated short convolutions (LIV blocks, kernel size 3) and a minority of GQA blocks, chosen via hardware-in-the-loop architecture search. Table 1: LFM2-1.2B has 16 layers, 6 attention blocks, 32 Q heads, 8 KV groups, head size 64; LFM2-700M has 16 layers, 6 attention blocks; LFM2-2.6B has 30 layers, 8 attention blocks; LFM2-350M 16 layers, 6 attention blocks — [LFM2 Technical Report, arXiv 2511.23404 HTML v1](https://arxiv.org/html/2511.23404v1)
- The LFM2 search reportedly found cheap gated short convolutions match or beat linear attention, SSMs, or long convolutions when a few GQA blocks are present — [LFM2 Technical Report](https://arxiv.org/html/2511.23404v1)
- Note on LFM2 placement: the fetched table gives attention block counts but not which depths carry them (the text read did not specify). A search summary gave a different 24B split (30 conv / 10 GQA); this does not match the paper's table and was not used.

### Inferences
- For a looped LFM2-1.2B, a plausible design is to loop a contiguous middle block that contains a mix of conv and attention blocks, and keep the first and last few layers as prelude/coda. This is an inference, not a published result.
- Looping a short-conv block adds no cross-token state beyond its kernel window, so conv layers should loop without a KV-style cache problem. Attention layers in the loop do add KV per iteration unless shared (see below).
- Relevant to the Dory question: Huginn's KV-sharing (fixed budget k, cache index = iteration mod k) is the simplest way to bound KV growth in a looped attention block.

### Gaps
- No peer-reviewed or preprint result found that loops a LFM/LFM2 model specifically.
- LFM2 attention-layer depths not resolved from the fetched text.

---

## Compute floor and pitfalls: minimum compute for gains, instability, capability loss, KV growth

### Takeaway
Gains reported at the smallest scale (McLeish, 1B) used about 50B tokens, roughly 1e20 FLOPs for the curriculum ablation alone. A single M4 with 24GB cannot match that in a reasonable time; a token-scaled-down pilot (a few billion tokens, short context, few recurrences) would be a feasibility test rather than a reproduction. Pitfalls documented: AdamW instability (Muon fixed it in their runs), math-only data hurts general benchmarks, KV cache grows with loops unless shared, and test-time recurrence beyond training range is unsolved.

### Cited Findings
- AdamW loss spikes and NaN in one run; Muon stable — [McLeish et al., arXiv 2511.07384 HTML v1](https://arxiv.org/html/2511.07384v1)
- Math-only training slightly degrades Hellaswag/Arc/OBQA — [same source](https://arxiv.org/html/2511.07384v1)
- Unsolved: recurring deeper at test time than trained; native adaptive stopping — [same source](https://arxiv.org/html/2511.07384v1)
- Huginn KV-cache budget: each token gets fixed budget k; step i writes cache entry i mod k, so step 17 overwrites step 1 at k=16; the MT-Bench figure for budget 4 is garbled in the extracted text ("44"), so no number is reported here — [Huginn HTML v2, Sec 6.2](https://arxiv.org/html/2502.05171v2)
- MoR KV cache stores only tokens active at each depth — [arXiv 2507.10524](https://arxiv.org/abs/2507.10524)
- Ouro model card: research use only, with a transformers version pin — [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B)

### Inferences
- A laptop-scale pilot can test (a) that the adapter and curriculum do not diverge on a 1-2B LFM, and (b) whether GSM8K moves at all. It cannot reproduce the 50B-token gains.
- KV growth with loops is the main memory risk: for a 24GB M4, bound it with a KV-sharing budget or only loop a small number of attention blocks.
- Huginn-style training of recurrence depth at test time beyond training range is a known open issue; plan to keep test recurrence within the trained range.

### Gaps
- No documented GPU-hour or wall-clock numbers for a laptop-class (Apple silicon) looping run found.
- No reported loss-of-base-capability measurement for a retrofit on a hybrid model.
- Ouro training details (R, stages) not extracted.

---

## Key sources
- McLeish et al., "Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence," arXiv 2511.07384, NeurIPS 2025 — https://arxiv.org/html/2511.07384v1 ; code/models at tomg-group-umd (GitHub/HF)
- Geiping et al., "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach," arXiv 2502.05171 — https://arxiv.org/abs/2502.05171 ; https://arxiv.org/html/2502.05171v2
- Bae et al., "Relaxed Recursive Transformers," arXiv 2410.20672 (ICLR 2025) — https://arxiv.org/abs/2410.20672
- Bae et al., "Mixture-of-Recursions," arXiv 2507.10524 (NeurIPS 2025) — https://arxiv.org/abs/2507.10524 ; code https://github.com/raymin0223/mixture_of_recursions
- Zhu et al., "Scaling Latent Reasoning via Looped Language Models" (Ouro), arXiv 2510.25741 — https://arxiv.org/abs/2510.25741
- LFM2 Technical Report, arXiv 2511.23404 — https://arxiv.org/html/2511.23404v1
- CHASE, arXiv 2607.10110 (search snippet) — https://arxiv.org/pdf/2607.10110
