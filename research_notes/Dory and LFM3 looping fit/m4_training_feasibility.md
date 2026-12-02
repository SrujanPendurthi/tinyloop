# MLX fine-tuning feasibility for Liquid AI LFM2 / LFM2.5 / LFM3 on M4 (24 GB)

Research date: 2026-11-06. Scope: whether mlx-lm, mlx-rs, and community tooling can fine-tune LFM-family models on an M4 with 24 GB unified memory, with memory and throughput numbers and a sizing rule of thumb for full fine-tuning vs LoRA with looped layers.

Headline: LFM2 / LFM2.5 inference and LoRA are supported in mlx-lm and community tooling. LFM3 MLX status in mainline mlx-lm is unverified. No measured LFM-specific MLX training memory or throughput was found, so all 24 GB sizing below is derived arithmetic, not measurement. mlx-rs has no LFM support and would need a port.

---

## 1. Does MLX / mlx-lm support LFM2 / LFM3?

### Takeaway
LFM2 is supported in mlx-lm (model files exist; release notes mention LFM2 fixes from Feb–Mar 2026). LFM2.5 loads through the same path. For LFM3, I found no evidence of mainline mlx-lm support in release notes through v0.32.2, but Liquid publishes LFM3 MLX checkpoints. Whether mlx-lm loads them is unverified.

### Cited Findings
- mlx-lm's `mlx_lm/models/` directory contains `lfm2.py`, `lfm2_moe.py`, and `lfm2-vl.py`. The listing was truncated, so it is not exhaustive, and no `lfm3` file appeared in the visible part. — [mlx-lm models dir](https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models)
- mlx-lm release notes: v0.30.7 (12 Feb, per the page's date format without year) "Pythonic tool calling for LFM2 models"; v0.31.0 (07 Mar) "Allow reading LFM2 models nested rope params." The page only covers v0.30.4 onward. No release note in that range mentions LFM2.5, LFM2-MoE, LFM3, or tri-hybrid. — [mlx-lm releases](https://github.com/ml-explore/mlx-lm/releases)
- Latest mlx-lm release shown: v0.32.2 (16 Oct). The LFM3 release (27 Oct 2026 per [MarkTechPost-linked coverage](https://www.marktechpost.com/2026/10/27/liquid-ai-lfm3-open-weight-2b-multimodal-models/) and [AF.NET](https://af.net/realtime/liquid-ai-releases-six-model-lfm3-open-weight-family-with-256k-context-for-edge-devices/)) came after that. No mlx-lm release after 16 Oct appeared in the fetched page. Gap: the page may be stale, so this is not conclusive.
- LiquidAI's official MLX repos exist for LFM2.5 (350M, 230M, 1.2B Instruct/Thinking, 8B-A1B, 24B-A2B) and for LFM3-1.7B (`LiquidAI/LFM3-1.7B-MLX-4bit`). Context: 32K for most LFM2.5 text models, 256K for LFM3-1.7B. — [Liquid complete library](https://docs.liquid.ai/lfm/models/complete-library)
- Liquid's LFM2.5-2.6B MLX card: "builds on the LFM2 architecture," license tag "lfm1.0," install via `pip install mlx-lm`. It reports on-disk sizes only: bf16 5.02 GB, 4-bit 1.47 GB. — [LiquidAI/LFM2.5-2.6B-MLX](https://huggingface.co/LiquidAI/LFM2.5-2.6B-MLX)
- Community mlx-community conversions: `LFM2-350M-4bit` (converted with mlx-lm 0.26.0; loads with `from mlx_lm import load`) — [mlx-community/LFM2-350M-4bit](https://huggingface.co/mlx-community/LFM2-350M-4bit). Also `LFM2-1.2B-4bit/6bit/8bit` ([LFM2-1.2B-4bit](https://huggingface.co/mlx-community/LFM2-1.2B-4bit)), `LFM2.5-2.6B-4bit` ([mlx-community/LFM2.5-2.6B-4bit](https://huggingface.co/mlx-community/LFM2.5-2.6B-4bit)), and `LFM2-2.6B-Transcript-8bit` (per the [complete library](https://docs.liquid.ai/lfm/models/complete-library)).
- LFM3 architecture (per Liquid's launch post): 24 layers; 13 gated short-conv layers (kernel 7), 5 sliding-window attention layers (256-token window), 6 global attention layers; head-wise gated attention; partial RoPE on global layers; sandwich norm; 128K vocab; 256K context. Parameter counts: LFM3-1.7B; the other five models are "around 2B." — [liquid.ai/blog/lfm3](https://liquid.ai/blog/lfm3)
- The LFM3 blog lists runtimes llama.cpp, SGLang, and Ryzen AI / Snapdragon / Ambarella. It does not mention MLX. — [liquid.ai/blog/lfm3](https://liquid.ai/blog/lfm3)
- LFM3 launch coverage: six open-weight models of roughly 2B parameters, all branching from LFM3-1.7B-Base. These are secondary reports. — [MarkTechPost](https://www.marktechpost.com/2026/10/27/liquid-ai-lfm3-open-weight-2b-multimodal-models/)
- Official LFM3 MLX artifacts: `LiquidAI/LFM3-Audio-2B-MLX-bf16`, which is an audio model, and `LiquidAI/LFM3-1.7B-MLX-4bit` per the complete library. Third-party `brainworkup/LFM3-1.7B-MLX-oQ8e` exists, with a Core ML variant at `mashbox-labs/LFM3-1.7B-CoreML`. The conversion toolchain for these is not documented in what I fetched. — [LFM3-Audio-2B-MLX-bf16 discussions](https://huggingface.co/LiquidAI/LFM3-Audio-2B-MLX-bf16/discussions), [brainworkup/LFM3-1.7B-MLX-oQ8e](https://huggingface.co/brainworkup/LFM3-1.7B-MLX-oQ8e/discussions)

### Inferences
- LFM2 / LFM2.5 is in mainline mlx-lm, so loading and generation should work with a current mlx-lm install.
- LFM3 uses a different layer mix (SWA + global attention + conv) and new gating. Official MLX artifacts exist, which suggests Liquid has an MLX path, but I could not confirm that it is in mlx-lm mainline. Before planning around LFM3, run `python -c "from mlx_lm import load; load('LiquidAI/LFM3-1.7B-MLX-4bit')"` on the target mlx-lm version.

### Gaps
- Exact version in which `lfm2.py` was first added: not found. Release pages were only checked back to v0.30.4.
- Whether mlx-lm v0.32.x loads LFM3: not verified; no release note found.
- Models at 700M and 2.6B: LFM2-700M is not in the complete library I fetched, so I could not confirm it exists. The 2.6B size is covered by LFM2.5-2.6B.

---

## 2. Does mlx-rs support LFM?

### Takeaway
No. The mlx-rs README lists only MNIST and Mistral examples, does not mention LoRA or gradient checkpointing, and I found no LFM work. An LFM port would be required to use it.

### Cited Findings
- mlx-rs README examples: "mnist" and "mistral." No LFM, Liquid, LLaMA, or Qwen architectures named. LoRA: not mentioned. Gradient checkpointing: not mentioned. Latest version in the install snippet: `mlx-rs = "0.34.0"`, mapped to MLX 0.32.2. — [oxideai/mlx-rs](https://github.com/oxideai/mlx-rs)
- A search for "mlx-rs LFM2" returned only mlx-community and Liquid pages, not an mlx-rs port. — [search results](https://huggingface.co/collections/LiquidAI/lfm2)

### Inferences
- mlx-rs is a lower-level binding. Training LFM means porting the model (conv + attention hybrid, gated short-conv kernels) and the optimizer/loop. Python mlx-lm is the realistic path for now.

### Gaps
- The `mlx-lm` subdirectory in mlx-rs was not inspected in detail.

---

## 3. Memory and throughput numbers

### Takeaway
No LFM2 or LFM3 MLX training memory or throughput numbers were found in any source. The closest data are generic 7B LoRA figures on M4 Pro / Max machines. None is for 24 GB. Treat all 24 GB sizing as a first estimate that needs a measured run.

### Cited Findings
- Training throughput (MLX LoRA, 10k examples, 512 avg tokens, 3 epochs; figures marked "M4-era and not re-measured," no test dates or versions):
  - Mac Mini M4 Max 128 GB: 700–900 tok/s
  - Mac Mini M4 Pro 64 GB: 450–600 tok/s
  - MacBook Pro M4 Max 128 GB: 600–800 tok/s
  - MacBook Pro M3 Pro 36 GB: 250–350 tok/s
  - Longer sequences (1024–2048) "roughly halve throughput," with no measured numbers. — [jaredwatkins.com](https://www.jaredwatkins.com/research/local-llm-finetuning/compute-options/apple-silicon/)
- Memory rule of thumb, labelled as estimates: 7B 4-bit ~5 GB base + ~2 GB training overhead; 7B 16-bit ~16 GB + ~8 GB; 13B 4-bit ~8 GB + ~3 GB; 13B 16-bit ~28 GB + ~14 GB. The same page's Key Facts list "M4 Pro (24 GB)" as a minimum config, though its table uses 64 GB for M4 Pro. Internal inconsistency noted. — [jaredwatkins.com](https://www.jaredwatkins.com/research/local-llm-finetuning/compute-options/apple-silicon/)
- mlx-lm LoRA example on an M1 Max 32 GB: "runs at about 250 tokens-per-second" for a 7B model (wikisql). — [mlx-lm LORA.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)
- A secondary source states that a 24 GB Mac Mini M4 Pro can handle 7B 4-bit training. Unverified. — [search results, levelup.gitconnected](https://levelup.gitconnected.com/fine-tuning-llms-locally-using-mlx-lm-a-comprehensive-guide-6049fd3014bb)
- Batch-size guidance by RAM (community rule, not tested for LFM): 2 for 16 GB, 4 for 32 GB, 8 for 64 GB. — [search results, dzone/gitconnected guides](https://dzone.com/articles/fine-tuning-llms-locally-using-mlx-lm-guide)
- Community M1 16 GB QLoRA run: 15–20 min, peak ~13–14 GB (7B model, anecdotal). — [search results, Towards Data Science](https://towardsdatascience.com/local-llm-fine-tuning-on-mac-m1-16gb-f59f4f598be7/)

### Inferences (derived arithmetic, not sourced measurements)
- Full fine-tune, mixed precision (bf16 weights + fp32 master + fp32 grads + fp32 AdamW m and v): roughly 16 to 18 bytes per parameter before activations. Pure bf16 weights, grads, and AdamW states: roughly 8 bytes per parameter. Under a 24 GB budget, minus ~3–4 GB for macOS and other processes, the working budget is ~19–20 GB.
  - ~350M: ~3 GB (bf16 pure) to ~6 GB (mixed). Comfortable, with room for activations.
  - ~700M: ~6 GB to ~12 GB. Feasible.
  - ~1.2B: ~10 GB to ~20 GB. Borderline in mixed precision; feasible in pure bf16 with checkpointing.
  - ~2.6B: ~21 GB to ~45 GB. Full fine-tune does not fit in 24 GB. Use LoRA.
- LoRA on 2.6B: bf16 weights ~5 GB (matches the 5.02 GB bf16 card). Adapters are small. Remaining budget goes to activations, which dominate with loops.
- Looped layers: activations scale roughly with the number of loop passes if each pass stores activations for backprop. Gradient checkpointing per loop body trades recomputation for memory. Expect the 2.6B LoRA case to need checkpointing or short sequences if loop count is high.

### Gaps
- No LFM2 / LFM3 MLX fine-tune benchmark was found in primary sources or r/LocalLLaMA searches. The r/LocalLLaMA search returned no LFM2 MLX fine-tune threads.
- No measured peak-memory figures for any full fine-tune on a 24 GB Mac.
- No measured tokens/s for LFM models on MLX training.

---

## 4. Rules of thumb and gradient checkpointing

### Takeaway
mlx-lm `mlx_lm.lora` supports `--fine-tune-type lora | dora | full` and `--grad-checkpoint`. Its defaults are `--num-layers 16` and `--batch-size 4`. Checkpointing trades compute for memory, but I found no measured savings.

### Cited Findings
- Supported fine-tune types: `lora` (default), `dora`, `full`. Full: `--fine-tune-type full`. — [mlx-lm LORA.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)
- `--grad-checkpoint`: "trade-off memory use (less) for computation (more)." Most helpful with larger batch sizes or sequence lengths, and with smaller or quantized models. — [mlx-lm LORA.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)
- Defaults: `--num-layers` 16 (try 8 or 4 to reduce memory); `--batch-size` 4 (lower to 1–2 to reduce memory; use `--grad-accumulation-steps` to keep effective batch size). — [mlx-lm LORA.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)
- Secondary (mlx-vlm guide, not mlx-lm): checkpointing "recomputes activations during the backward pass." — [mintlify mlx-vlm guide](https://www.mintlify.com/yocxy2/mlx-vlm/fine-tuning/overview)
- mlx-tune (a third-party Unsloth-style wrapper on MLX): lists LFM2 / LFM2.5 as "Stable" (350M–24B, hybrid conv+GQA); supports LoRA, full-weight CPT, and CPTTrainer. Requirements: Apple Silicon, macOS 13.0+, 8 GB+ RAM (16 GB+ recommended). Gradient checkpointing not mentioned. Warning: recent installs pull `mlx-lm>=0.31`, which requires `transformers>=5.0`. — [mlx-tune on PyPI](https://pypi.org/project/mlx-tune/)
- Unsloth's LFM2.5 page: LoRA notebooks for LFM2.5-1.2B-Instruct (SFT/GRPO), LFM2.5-1.2B-Base (continued pretraining), and LFM2.5-VL-1.6B. LoRA config: r=16, alpha=16, targets q/k/v/out_proj, in_proj, w1/w2/w3, max_seq_length 4096, batch 2, grad accum 4, lr 2e-4, adamw_8bit. "Fits comfortably on a free Colab T4"; no VRAM figure given. Full fine-tuning is not covered. — [unsloth.ai/docs/models/lfm2.5](https://unsloth.ai/docs/models/lfm2.5)
- A secondary source states Unsloth relies on Triton, which does not support macOS, so mlx-tune is the Mac route. — [search results, besthub](https://www.besthub.dev/articles/fine-tune-any-large-model-on-apple-silicon-with-mlx-tune-a0c769042057)

### Inferences
- Checkpointing per loop body is the lever for looped layers. mlx-lm has a single model-level flag; per-block checkpointing for a custom looped LFM would need code changes (`mx.checkpoint`-style wrapping). Verify that MLX exposes this, since I did not confirm it.
- For full fine-tune, the optimizer state is the largest fixed cost. Using 8-bit AdamW (as Unsloth does) would cut it roughly in half, but MLX optimizer support for that was not verified.

### Gaps
- Exact MLX checkpoint API name and per-block granularity: not verified.
- Measured memory savings from `--grad-checkpoint`: none found.

---

## 5. Other options

### Takeaway
Liquid's LEAP fine-tuning path was not verifiable: the docs redirect returned 404. PyTorch MPS and Unsloth are not practical on Mac for this use case based on sources found. No PyTorch MPS LFM benchmarks were found.

### Cited Findings
- Unsloth requires Triton, which does not run on macOS. — [besthub](https://www.besthub.dev/articles/fine-tune-any-large-model-on-apple-silicon-with-mlx-tune-a0c769042057) (secondary)
- LEAP docs: `leap.liquid.ai/docs` redirects to `docs.liquid.ai/leap/`, which returned 404 when fetched. Not verified. — [docs.liquid.ai](https://docs.liquid.ai/leap/)
- Liquid's LFM3 page says "every model can be fine-tuned on a single GPU," and does not mention Apple devices. — [liquid.ai/blog/lfm3](https://liquid.ai/blog/lfm3)

### Gaps
- PyTorch MPS: not researched in depth. No LFM-on-MPS training numbers found.
- LEAP fine-tuning offering: not verified.

---

## Summary table (what can be concluded)

| Model | Inference on M4 24 GB | LoRA on M4 24 GB | Full FT on M4 24 GB | Basis |
|---|---|---|---|---|
| LFM2.5-350M / LFM2-350M | Yes | Yes | Likely (~3–6 GB) | Derived; MLX loads verified |
| ~700M | Not verified (no LFM2-700M in library) | — | Derived ~6–12 GB | Gap |
| LFM2.5-1.2B | Yes | Yes (Unsloth recipe exists; MLX via mlx-tune) | Borderline (~10–20 GB) | Derived; no measurement |
| LFM2.5-2.6B | Yes (4-bit ~1.5 GB, bf16 5 GB) | Likely | No (~21–45 GB) | Derived; no measurement |
| LFM3-1.7B | Unverified in mlx-lm mainline | Unverified | Unverified | Gap |

Bottom line for the looped-layers question: plan on LoRA for anything over ~1B. For 1.2B full fine-tune, expect to need short sequences, gradient checkpointing, and pure-bf16 states. Looped layers will multiply activation memory; this needs a measured test on the actual loop count before committing.

## Next steps to close gaps
1. Run `mlx_lm.lora --model LiquidAI/LFM2.5-1.2B-Instruct-MLX-8bit --fine-tune-type full --grad-checkpoint --batch-size 1` on the target machine and record peak memory (`mx.metal.get_peak_memory()`) and tokens/s.
2. Confirm LFM3 loading with the current mlx-lm version (see the command in section 1).
3. Check LiquidAI's LFM3 model card for the license, which was not stated on the blog.
