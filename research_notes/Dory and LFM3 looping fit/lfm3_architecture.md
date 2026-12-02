# LFM3 Architecture, Sizes, Context, License (research notes)

Research date: 2026-11-06. LFM3 exists and is released, so no LFM2 fallback is needed. Every fact below is cited. Items marked **[inference]** are my own reasoning, not sourced.

Caveat on method: the config.json values were obtained through a WebFetch that runs a small model over the raw file, not a verbatim byte copy. The `layer_types` array was returned explicitly and its counts (13 conv / 5 sliding / 6 full) match the model card, so I trust it, but a `curl` of the raw file is the final check before relying on it.

---

## Q1. Which LFM3 variants exist, sizes, dense vs MoE, release date

### Takeaway
LFM3 is a dense (non-MoE) family released 2026-10-27. Six models share one backbone, LFM3-1.7B-Base: a 1.7B text model, a vision model, an audio model, an omni model, and two decision models. Only the text model's exact size is published; the others are described as "around 2B."

### Cited Findings
- Release date "OCT 27, 2026" on the launch post — [Liquid AI blog](https://www.liquid.ai/blog/lfm3)
- Six models, all branched from LFM3-1.7B-Base; exact parameter count only given for the text model; others "around 2B parameters." Lineup: text LFM3-1.7B, vision, audio, omni, and two decision models specialized from the vision and omni models — [Liquid AI blog](https://www.liquid.ai/blog/lfm3)
- Named HF repos: LFM3-1.7B, LFM3-1.7B-Base — [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B), [LFM3-1.7B-Base](https://huggingface.co/LiquidAI/LFM3-1.7B-Base)
- Text model parameter count: "1.73B" in the model details table; HF header shows "2B params" — [LFM3-1.7B card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- Base model: "1.73B" in model details; Hub metadata "2B params" — [LFM3-1.7B-Base card](https://huggingface.co/LiquidAI/LFM3-1.7B-Base)
- Secondary-source names for the other models (LFM3-VL-2B, LFM3-Audio-2B, LFM3-Omni-2B, d1-2B) appear in third-party coverage only and I did not verify them against an official page; the Liquid blog text I fetched did not list those exact names. Treat as unverified: [MindStudio tag page](https://www.mindstudio.ai/blog/tag/liquidai-lfm3), [horadecodar.com.br](https://horadecodar.com.br/lfm3-liquid-ai/)
- No MoE, no active-vs-total split was reported for any LFM3 model in the sources I read. The config has no expert fields (see Q2).

### Inferences
- Dense: the config has `intermediate_size` and no MoE/expert keys, and the 1.73B figure equals total params. **[inference]**

### Gaps
- Exact param counts for the VL, audio, omni, and decision models: not on sources I could fetch.
- Whether LFM3 has any larger (>2B) sibling: none reported.

---

## Q2. Layer-by-layer pattern, hidden size, heads, FFN, vocab, tokenizer

### Takeaway
LFM3-1.7B has 24 layers: 13 gated short-convolution, 5 sliding-window attention (window 256), 6 global attention. Attention layers use GQA (16 query heads, 4 KV heads, head dim 128). Hidden 2048, FFN 7680, vocab 128,000, tied embeddings. The exact ordering is given by `layer_types`, which I recorded below.

### Cited Findings
- Layer mix: "24 layers: 13 gated short convolutions, 5 sliding-window attention, 6 global attention." — [LFM3-1.7B card](https://huggingface.co/LiquidAI/LFM3-1.7B); same text on [LFM3-1.7B-Base card](https://huggingface.co/LiquidAI/LFM3-1.7B-Base)
- Liquid blog: "Of its 24 layers, 13 are convolutions, 5 are SWA with a 256-token window, and 6 are global attention. The convolution kernel size is 7, up from 3 in LFM2." Also: head-wise sigmoid gate on attention output; partial RoPE on global layers (high-frequency half of each head) with SWA layers using full RoPE; sandwich norm (normalize block input and output); vocabulary 128K, "the same as LFM2.5-8B-A1B." — [Liquid AI blog](https://www.liquid.ai/blog/lfm3)
- config.json (values returned by fetch of `https://huggingface.co/LiquidAI/LFM3-1.7B/raw/main/config.json`):
  - `model_type`: lfm3; `architectures`: Lfm3ForCausalLM
  - `num_hidden_layers`: 24; `hidden_size`: 2048; `intermediate_size`: 7680
  - `num_attention_heads`: 16; `num_key_value_heads`: 4; `head_dim`: 128
  - `vocab_size`: 128000; `max_position_embeddings`: 262144
  - `sliding_window`: 256; `conv_L_cache`: 7; `partial_rotary_factor`: 0.5
  - `rope_theta`: 1000000.0 (full_attention), 10000 (sliding_attention)
  - Tied input/output embeddings; `dtype` bfloat16; sandwich norm on; norm eps 1e-5 (per a config summary; re-verify)
  - Token IDs (per config summary): BOS 124894, EOS 124900, PAD 124893
  - `layer_types` (verbatim order from the fetch, 0-indexed):
    `conv, conv, full_attention, conv, sliding_attention, conv, full_attention, conv, sliding_attention, conv, full_attention, conv, sliding_attention, conv, full_attention, conv, sliding_attention, conv, full_attention, conv, sliding_attention, conv, full_attention, conv`
    - Full attention (global) at 0-indexed 2, 6, 10, 14, 18, 22 (1-based 3, 7, 11, 15, 19, 23).
    - Sliding at 0-indexed 4, 8, 12, 16, 20 (1-based 5, 9, 13, 17, 21).
    - Every attention layer is preceded by a conv layer. The last layer (index 23) is conv.
    - Pattern is a period-4 repeat: conv, conv, attn, conv, attn, conv, attn... i.e., conv-conv-(full|sliding) alternating with conv between attentions. Attention layers are interleaved so that the first 3 are conv-conv-full, then conv-slide, conv-full, etc.
  - Source: [config.json](https://huggingface.co/LiquidAI/LFM3-1.7B/raw/main/config.json)
  - Note: an earlier summary of the same config reported full-attention at "layers 3, 7, 11, 15, 19, 24" (1-based), which disagrees on the last one. The explicit array above has 24 entries with the final one = conv, so the summary was wrong on that point. Re-check with `curl` before using.
- Sliding attention: 256-token window; global layers rope theta 1e6 with partial rotary 0.5; SWA rope theta 1e4 — [config.json](https://huggingface.co/LiquidAI/LFM3-1.7B/raw/main/config.json)
- Conv: "gated short convolutions," kernel 7 — [LFM3-1.7B card](https://huggingface.co/LiquidAI/LFM3-1.7B), [blog](https://www.liquid.ai/blog/lfm3)
- LFM2 baseline for comparison: conv kernel 3 (per the blog above). Earlier LFM2 config examples used a `layer_types` array in Transformers docs format — [Transformers LFM2 docs](https://huggingface.co/docs/transformers/main/model_doc/lfm2.md).

### Inferences
- The conv layers carry no KV cache; only the 11 attention layers (5 SWA + 6 global) need KV cache. **[inference]**
- Global-attention layers are the only ones that scale with full context; SWA layers are bounded at 256 tokens. **[inference]**
- Looping candidates: conv blocks are the cheapest and most local, so they are the natural first candidates for weight-tied looping; attention blocks change the KV-cache layout if looped, so they need care (each loop iteration would add KV entries unless the cache is reused). **[inference]**

### Gaps
- Per-layer FFN and attention param counts (not published).
- Exact tokenizer name/file (only the vocab size 128K is confirmed). Not verified.

---

## Q3. Context length and positional encoding

### Takeaway
256K tokens (input+output) for the text model, reached via a mid-training stage. Positional encoding is RoPE, split by layer type: partial RoPE (factor 0.5, theta 1e6) on global layers, full RoPE (theta 1e4) on sliding-window layers.

### Cited Findings
- "256K tokens (input + output)"; mid-training "extends the context window to 256K tokens" — [LFM3-1.7B-Base card](https://huggingface.co/LiquidAI/LFM3-1.7B-Base), [LFM3-1.7B card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- `max_position_embeddings`: 262144 — [config.json](https://huggingface.co/LiquidAI/LFM3-1.7B/raw/main/config.json)
- 128K KV cache needs 1.6 GB (vendor claim) — [Liquid AI blog](https://www.liquid.ai/blog/lfm3)
- RULER 128K: 65.56 (vendor-reported) — [LFM3-1.7B card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- RoPE details: [config.json](https://huggingface.co/LiquidAI/LFM3-1.7B/raw/main/config.json), [blog](https://www.liquid.ai/blog/lfm3)

### Gaps
- Independent long-context evaluation: none found.

---

## Q4. License terms

### Takeaway
LFM Open License v1.0. Free commercial use for entities under $10M annual revenue; above the threshold, commercial use is not licensed. Derivative works and fine-tuned weights are allowed under the general "Derivative Work" grant, with attribution/notice obligations, and the license auto-terminates on non-compliance.

### Cited Findings
- License name "lfm1.0" / "LFM Open License v1.0," linked to a LICENSE file — [LFM3-1.7B card](https://huggingface.co/LiquidAI/LFM3-1.7B); base card states LFM Open License v1.0 — [LFM3-1.7B-Base](https://huggingface.co/LiquidAI/LFM3-1.7B-Base)
- Threshold definition (Section 1): "annual revenue of 10 million United States dollars ($10,000,000) or more." — [LICENSE](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE)
- Section 5(a): use "conditioned upon You or Your Legal Entity not exceeding the Threshold." — [LICENSE](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE)
- Section 5(b): commercial use by an entity over the threshold "is not licensed under this Agreement." — [LICENSE](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE)
- Section 5(c): threshold does not apply to a Qualified Non-Profit's non-commercial or research use. — [LICENSE](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE)
- Derivative Works (Section 1): "any work ... that is based on (or derived from) the Work"; Section 2 grants the right to prepare them. The license does not name fine-tuned weights explicitly. — [LICENSE](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE)
- Section 4: recipients must receive a copy of the License; modified files need "prominent notices" that they were changed; retain copyright/attribution notices; distribution of modifications may use "additional or different license terms." — [LICENSE](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE)
- Section 11: terminates "automatically and immediately" on non-compliance; must then "cease all use ... and delete all copies." — [LICENSE](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE)
- Secondary coverage: [FourWeekMBA](https://fourweekmba.com/ai-liquid-ai-opens-lfm3-free-to-firms-under-10m-in-revenue/) — its threshold and section quotes match the LICENSE text, so I treat the LICENSE as primary.

### Inferences
- Ownership test for a 24 GB Mac fine-tune used internally: a fine-tune for your own use or a non-commercial project is unaffected by the revenue threshold; a commercial product by an entity at $10M+ revenue is not licensed. **[inference]** Get legal review before any commercial redistribution.

### Gaps
- Whether "Legal Entity" revenue is measured by the Liquid definition of "annual revenue" in full (I only read the summary definition).
- Whether a fine-tuned checkpoint may be sold/licensed on terms different from LFM Open License. Section 4 allows "different license terms" for distributed modifications, but this has not been tested in the sources.

---

## Q5. Weights availability and formats

### Takeaway
Weights are public on Hugging Face under the LiquidAI org. BF16 safetensors for base and chat; GGUF, MLX 4-bit, ONNX, FP8 and NVFP4 variants also exist.

### Cited Findings
- BF16 checkpoint runs on vLLM, SGLang, Transformers; FP8/NVFP4 on SGLang; GGUF on llama.cpp, Ollama, LM Studio; MLX 4-bit on Apple Silicon; ONNX Runtime; Docker Model Runner — [LFM3-1.7B card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- Named quantized repos: LiquidAI/LFM3-1.7B-GGUF, LiquidAI/LFM3-1.7B-MLX-4bit — [LFM3-1.7B card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- Weights are BF16 — [LFM3-1.7B-Base card](https://huggingface.co/LiquidAI/LFM3-1.7B-Base)
- Size at 4-bit: about 1 GB — [LFM3-1.7B card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- Requires `trust_remote_code=True` in the Base card example — [LFM3-1.7B-Base card](https://huggingface.co/LiquidAI/LFM3-1.7B-Base)

### Gaps
- Whether the `Lfm3ForCausalLM` class is in upstream Transformers mainline or only in the custom remote code: not checked.
- Whether MLX training (mlx-lm LoRA) supports the `lfm3` model type: not checked. Relevant to the 24 GB Mac question.

---

## Q6. Published fine-tuning / continued pretraining guidance

### Takeaway
The model card points to TRL for customization and links Colab notebooks for SFT, DPO, GRPO and CPT. The base model is recommended for heavy fine-tuning. The blog says every model "can be fine-tuned on a single GPU."

### Cited Findings
- "designed for easy customization" through TRL; notebooks for SFT (structured JSON extraction), DPO (answering from retrieved docs or declining), GRPO (tool calling in a 108-tool phone app), CPT (Turkish from raw text) — [LFM3-1.7B card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- Base model recommended for "heavy fine-tuning, such as domain- or language-specific assistants"; for chat/tool use point to LFM3-1.7B — [LFM3-1.7B-Base card](https://huggingface.co/LiquidAI/LFM3-1.7B-Base)
- "every model can be fine-tuned on a single GPU"; text model adaptable "with a short fine-tuning run on a single GPU" — [Liquid AI blog](https://www.liquid.ai/blog/lfm3)
- Pretraining: 22T tokens; last 3.5T is "curated mid-training data with agentic traces and tool calls." Post-training: SFT (1.75T tokens), mixed RL, multi-domain on-policy distillation from six specialist teachers, agentic RL — [LFM3-1.7B-Base card](https://huggingface.co/LiquidAI/LFM3-1.7B-Base), [LFM3-1.7B card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- Recommended sampling for general use: temperature 0.1, top_k 50, repetition_penalty 1.1 — [LFM3-1.7B card](https://huggingface.co/LiquidAI/LFM3-1.7B)

### Inferences
- Full fine-tune memory estimate on 24 GB unified memory: 1.73B params in BF16 is about 3.5 GB of weights, but full fine-tuning with fp32 Adam states is roughly 16 bytes/param (~28 GB), which exceeds 24 GB. LoRA/QLoRA or a partial-layer update is the realistic option on this hardware. **[inference, my arithmetic, not sourced]**

### Gaps
- No published Apple-silicon/MLX fine-tune guide found in the sources I read.
- Continued-pretraining hyperparameters: not published beyond "CPT notebook exists."

---

## Other notes
- Vendor-reported benchmarks (not independent): BFCL V4 71.39; ToolSandbox 80.36; IFEval 96.66; LiveCodeBench v6 73.46; GPQA Diamond 63.37; SWE-bench Verified 43.40; average 49.37 vs 31.55 for LFM2.5-2.6B and 47.24 for Qwen3.5-9B — [LFM3-1.7B card](https://huggingface.co/LiquidAI/LFM3-1.7B), [blog](https://www.liquid.ai/blog/lfm3)
- The card warns: "not recommended for agentic coding or complex multi-step reasoning due to its small size." — [LFM3-1.7B card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- Vendor claim: at 4-bit, about 1 GB memory; NVIDIA B300 throughput 3.6B tokens/day at 1,024 concurrency — [blog](https://www.liquid.ai/blog/lfm3)
- Languages: 16 listed, including English, Chinese, Japanese, Hindi, Russian — [LFM3-1.7B card](https://huggingface.co/LiquidAI/LFM3-1.7B)

## Source list
- https://www.liquid.ai/blog/lfm3
- https://huggingface.co/LiquidAI/LFM3-1.7B
- https://huggingface.co/LiquidAI/LFM3-1.7B-Base
- https://huggingface.co/LiquidAI/LFM3-1.7B/raw/main/config.json
- https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE
- https://fourweekmba.com/ai-liquid-ai-opens-lfm3-free-to-firms-under-10m-in-revenue/ (secondary)
- https://huggingface.co/docs/transformers/main/model_doc/lfm2.md (LFM2 layer_types reference)
