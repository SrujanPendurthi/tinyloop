# NVIDIA Dory (Dory1.0-4B): Looped Transformer Research Notes

Research date: 2026-11-06. Primary sources are the arXiv technical report and the Hugging Face model card. Secondary blog posts were used only where flagged.

## Identity and Key Question 0: What is Dory?

### Takeaway
"Dory" is NVIDIA's name for the Dory1.0-4B model family, a 4B-parameter looped (latent-recurrent) normalized-GPT language model released by NVIDIA's Nemotron Labs group. It is the first open looped LM in that family. The name is not ambiguous in the sense of multiple NVIDIA works; the other "Dory" hits in search were unrelated.

### Cited Findings
- Paper: "Dory1.0-4B: A Looped Normalized-GPT", arXiv:2611.03998, submitted 2 Nov 2026. Authors: Maxim Fishman, Simeng Sun, Shantanu Acharya, Faisal Ladhak, Brian Chmiel, Santiago Akle Serano, Ron Banner, Boris Ginsburg, Krishna C. Puvvada — [arXiv HTML](https://arxiv.org/html/2611.03998v1); [arXiv PDF](https://arxiv.org/pdf/2611.03998)
- Paper page on Hugging Face — [HF papers](https://huggingface.co/papers/2611.03998)
- Model card (BF16): 4B params, "GA (10/16/2026)", English, context up to 256K, license OpenMDW-1.1 — [HF model card BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)
- Released checkpoints: BF16, MXFP8, NVFP4, GGUF Q5_K_M — [HF collection](https://huggingface.co/collections/nvidia/nemotron-labs-dory); [NVFP4 card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4)
- Base model: none external. The paper pretrains NVIDIA's own model with Megatron-LM and NVIDIA Transformer Engine's NVFP4 recipe, then converts it to looped during continued training (see Key Question 2) — [arXiv HTML](https://arxiv.org/html/2611.03998v1)
- Code: the paper links no Dory-specific repo. It cites NVIDIA Megatron-LM, NeMo RL, NeMo Gym, and Model Optimizer — [arXiv HTML](https://arxiv.org/html/2611.03998v1)

### Inferences
- The release date is inconsistent across sources. The model card says 10/16/2026, while the arXiv listing is dated 2 Nov 2026. The model card date may be the checkpoint GA date and the arXiv date the paper posting. This is my reading, not stated by either source.

### Gaps
- A Megatron-LM GitHub issue (https://github.com/NVIDIA/Megatron-LM/issues/8576) links Dory to arXiv 2610.12582. That ID does not match the Dory report. I did not check what 2610.12582 is, so I treat 2611.03998 as the Dory paper.
- No code repository specific to the looping method was found.

## Key Question 1: Which layers get looped, and how are they selected?

### Takeaway
Dory uses a fixed Prelude/Recurrent/Coda-style partition: an input block, one shared recurrent block that is re-applied, and an output block. The split is 16/40/16 physical layers in the paper (72 total), or 8/20/8 in the model card. The paper gives no selection criterion or ablation; the split appears to be a design choice applied to the model's own stack.

### Cited Findings
- Paper, Section 1: "Its 72 layers are partitioned into a 16-layer input block, a 40-layer shared recurrent block, and a 16-layer output block." — [arXiv HTML](https://arxiv.org/html/2611.03998v1)
- Paper, Section 3.2: "We partition the pretrained stack into a 16-layer input block, a shared 40-layer recurrent block..." — [arXiv HTML](https://arxiv.org/html/2611.03998v1)
- Paper, Section 2: the 72 physical layers are "36 MLP-only layers interleaved with 27 sliding-window and 9 full-attention layers." Attention is gated grouped-query with 16 query heads and 4 KV groups; SWA window 1024; 3:1 SWA-to-full pattern — [arXiv HTML](https://arxiv.org/html/2611.03998v1)
- Model card: "Input (I) and Output (O) blocks have 8 layers each. The shared Recurrent (R) block has 20 layers. The input is reinjected into every loop." — [HF model card BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)
- Secondary: a DataStudios post gives the 8/20/8 split and a layer-execution table (36 layers at one loop, 96 at four). — [DataStudios](https://www.datastudios.org/post/nvidia-dory-4b-looped-reasoning-256k-context-elastic-inference-benchmarks)
- Secondary: a MindStudio post gives the 16/40/16 split with effective depths of 72, 112, and 192 at 1, 2, and 4 loops. — [MindStudio](https://www.mindstudio.ai/blog/nvidia-dory-looped-transformer/)

### Inferences
- The two layer counts are probably the same architecture counted differently. 8+20+8 = 36 and 16+40+16 = 72, so the paper appears to count physical sublayers (attention+MLP pairs split apart, plus MLP-only layers), while the model card counts 36 blocks. The paper's own text supports this: its block-count sentence and 72-physical-layer count are consistent with 36 logical blocks. This is an inference, not stated in the sources.
- The paper's wording "partition the pretrained stack" suggests the recurrent block is a contiguous middle slice of an existing 72-layer stack, but the paper does not say whether the choice of boundaries was searched or fixed.

### Gaps
- No criteria for choosing the boundaries (fixed middle block, learned, heuristic, or ablated) appear in the paper's text that was retrieved. I could not find an ablation over block boundaries.
- The paper's term for the blocks is Input/Recurrent/Output, not Prelude/Core/Coda.

## Key Question 2: How is the looped block trained?

### Takeaway
Dory is not a retrofit of an external pretrained transformer. It is pretrained as a standard non-looped model (k=1) for about 4.5T tokens in NVFP4, then continued for about 1.5T tokens in BF16 with loop counts sampled from {1,2,3,4} per step and microbatch, using truncated backpropagation (depth one) and input re-injection with L2 normalization. No adapters, halting, or distillation are used for looping. Long-context extension follows.

### Cited Findings
- Pretraining: "about 4.535T tokens with k=1 in NVFP4, then about 1.465T tokens of BF16 continuation with looping to reach 6T." — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Sections 3.1–3.2)
- Phase 1 is "pretrained with k=1 on ∼4.5T tokens as a standard, non-looped model in NVFP4." — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Section 1)
- Phase 1 uses Megatron-LM with NVIDIA Transformer Engine's NVFP4 block-scaling recipe. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Section 3.1)
- Looped phase continues from the NVFP4 checkpoint in BF16. The paper does not describe a separate initialization for looping. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Section 3.2)
- Loop count: "sampling the loop count from {1,2,3,4}"; base distribution is 0.25 per value. A rank-level override forces about 10% of replicas (a rotating subset) to one loop, so the realized mixture is not uniform. Draws are deterministic in optimizer step and microbatch index. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Sections 1, 3.2)
- Input injection: the input block output x is added to the state before every recurrent pass, with L2 normalization at both boundaries. No adapters or halting mechanism. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Section 3.2)
- Backprop: truncated backpropagation through loops with depth one; only the final recurrent invocation carries gradients. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Section 3.3)
- Distillation: not used for looping. Quantization-aware distillation (QAD) is used only for NVFP4 and Q5_K_M. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Section 5.3)
- Long-context extension: about 300B tokens to 262,144 context; full-attention RoPE base changed from 500,000 to 10,000,000. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Section 3.4)
- Post-training: SFT for nine epochs over packed 262,144-token sequences with random loop sampling kept; checkpoint at iteration 32,400 starts RLVR. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Section 4.1)
- RLVR: 200 steps of asynchronous GRPO across 23 environments, 384 prompts × 16 responses per step. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Section 4.2)
- Difficulty-aware loop curriculum: each prompt gets routing score s_i = α·q_i + (1−α)·u_i, where q_i is the midpoint quantile of its profiled pass rate and u_i is uniform random. Lower-scoring (harder) prompts fill deeper-loop slots first; α = 0.3; quota 4:1:1:1 for k = 1–4. Each prompt uses one loop count for all 16 rollouts in its group. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Section 4.2)
- Model card pretraining summary: 6T tokens, NVFP4 for the first ~4.5T, then BF16; Megatron-LM; data from 2013 to December 2025, English plus 43 programming languages. — [HF model card BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)
- Compute: BF16 loop continuation and long-context extension each used 192 GPUs across 48 nodes. NVFP4 pretraining GPU count not stated. SFT used 32 nodes with 128 GB300 GPUs. QAD used 128 GB300 GPUs for 12 hours per candidate. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Section 3 and 5)

### Inferences
- Because loop count is sampled during training (not fixed), the model is trained to work across depths 1–4. The base model was also evaluated at 1–8 loops and the authors say performance "tends to saturate after four loops," which is why post-training stops at four. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Table 1 caption)
- The "retrofit" framing in the question is only partly right: the looped conversion happens during the last ~25% of pretraining from the model's own checkpoint, not as a post-hoc modification of a third-party model.

### Gaps
- The paper does not give the learning-rate schedule or loss details for the looped phase in the retrieved text.
- Hidden size and exact parameter breakdown were not retrieved.
- Whether the 0.25 sampling weights were tuned was not stated.

## Key Question 3: Inference: loop count, halting, KV cache

### Takeaway
Loop count is a user-set deployment knob from 1 to 4, with two as the recommended default. There is no adaptive halting. The KV cache has two modes: per-loop (memory grows with loops) and last-loop (memory stays at one-loop size, with a small accuracy cost). The paper also reports a self-speculative decoding variant.

### Cited Findings
- Loop count is set with `n_recurrent_loops` (vLLM) or `dory.num_loops` (llama.cpp), accepting 1 to 4. Recommended default: two loops. "Most of the accuracy gain from looping comes from the second loop." — [HF model card BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)
- No adaptive exit mentioned on the model card. — [HF model card BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)
- KV modes: `per_loop` (default in the examples; separate cache per loop, memory grows with k) and `last_loop` (single cache per recurrent attention layer). Last-loop accuracy "stays close to the per-loop mode with nearly unchanged output lengths." — [HF model card BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)
- Last-loop KV: at k=4, score changes range from −2.12 (AA-LCR) to +0.42 (AA-Omniscience accuracy) versus per-loop. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Section 6.1, Table 6)
- Self-speculative decoding: k=1 drafting, k=4 verification with per-loop caches, reported at 1.11–1.53× prefill-plus-decode speedup. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Table 7)
- Recommended sampling: temperature 1.0, top_p 0.95. — [HF model card BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)
- Quantized variants: MXFP8 (W8A16), NVFP4 (W4A16), GGUF Q5_K_M. — [HF model card BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)

### Inferences
- The "last-loop KV" claim that memory stays flat (from secondary blogs) matches the paper's description, but the accuracy cost is nonzero on some tasks.

### Gaps
- Whether the per-loop memory growth is quantified in the paper beyond the mode description was not retrieved.

## Key Question 4: Reported results and what improves with loops

### Takeaway
Accuracy rises with loops mostly from one to two, and gains are task-dependent: large on coding (SWE-bench), agentic, and long-context tasks; flat on GPQA and AA-Omniscience. Token output drops with more loops. All numbers are NVIDIA-reported.

### Cited Findings
- Average over 12 benchmarks (equal weights): Dory 35.17 (1 loop), 39.67 (2 loops), 40.60 (4 loops). Comparisons: Qwen3.5-4B 28.53; Qwen3.5-9B 32.21; Gemma 4 12B 32.59; Gemma 4 26B-A4B 36.73; Qwen3.6-35B-A3B 42.30. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Table 2)
- SWE-bench Verified: 50.3 / 59.5 / 61.8 (1/2/4 loops); Qwen3.5-9B 61. — [arXiv HTML](https://arxiv.org/html/2611.03998v1); [HF model card BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)
- Terminal-Bench 2.1: 12.5 / 18.1 / 22.2. — [HF model card BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)
- GDPval-AA v2 (Elo): 815 / 946 / 967. — [arXiv HTML](https://arxiv.org/html/2611.03998v1)
- GPQA Diamond: 69.19 / 72.41 / 72.16 (Qwen3.5-4B 77.71; Qwen3.5-9B 80.93). Dory is behind on this knowledge/reasoning benchmark. — [HF model card BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)
- AA-LCR: 63 / 71 / 73 (long context). — [arXiv HTML](https://arxiv.org/html/2611.03998v1)
- AA-Omniscience accuracy is essentially flat: 10.03 / 10.08 / 10.03. — [HF model card BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)
- Token efficiency: output tokens per attempt fall 1.3–2.5× from one to four loops; GDPval-AA v2 turns per attempt drop from 116 to 49. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Section 4.4, Table 3)
- Authors: two loops recover most of the four-loop accuracy gain at lower compute; k=2 is a suggested default. — [arXiv HTML](https://arxiv.org/html/2611.03998v1)
- Authors note: "Gains are task-dependent"; their numbers may differ from Artificial Analysis-published numbers. — [arXiv HTML](https://arxiv.org/html/2611.03998v1) (Section 4.3)

### Inferences
- The model is positioned for agentic coding and long-context workloads rather than pure knowledge recall. HLE (no tools) is 8.25 / 10.89 / 10.43, which is below Qwen3.5-9B's 15.43.

### Gaps
- The paper gives no independent reproduction. Secondary blogs repeat the vendor numbers and add no new measurements.
- Per-token latency at each loop count (beyond the DGX Spark speedups below) was not retrieved.

## Key Question 5: Hardware and speedups

### Cited Findings
- Inference speed was measured on NVIDIA H100, B200, B300, and DGX Spark. — [HF model card BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)
- DGX Spark speedups vs BF16: MXFP8 1.69× (ISL 2560, OSL 300) and 1.84× (ISL 128, OSL 1024); NVFP4 2.17× and 2.44× at the same settings, batch 1. — [HF model card BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)
- Training hardware: see Key Question 2 (192 GPUs for the looped phase; 128 GB300 for QAD and SFT, 32 nodes). — [arXiv HTML](https://arxiv.org/html/2611.03998v1)

## Related Work (not verified)
- Search surfaced "Loop the Loopies!" (arXiv 2607.16051) and the recurrent-depth paper "Scaling up Test-Time Compute with Latent Reasoning" (arXiv 2502.05171). I did not fetch these, so I make no claims about their content. They may be useful background for comparing looping methods.

## Open Questions for Follow-up
- The layer-count discrepancy (16/40/16 vs 8/20/8) should be checked against the model's config.json on Hugging Face.
- Whether the looped block was selected by ablation is not answered by the paper text retrieved here.
- Learning-rate and loss details for the looped phase are not in the retrieved text; the full PDF should be read directly.
