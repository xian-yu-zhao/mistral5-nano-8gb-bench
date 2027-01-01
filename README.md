# Mistral 5 Nano on an 8 GB RTX 5060 Laptop: Strata 0.2.47 vs llama.cpp b13815 at 32K→256K

A data/recipe package for running and measuring **Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)** on **8 GB VRAM + 32 GB RAM** — the same laptop class as the [qwen4-8gb-bench](https://github.com/xian-yu-zhao/qwen4-8gb-bench) package. It compares **Strata 0.2.47** (with `GSQ-RCO-IQ2_XS`, 28.95 GiB) against **llama.cpp b13815** (with `UD-Q2_K_XL`, 38.33 GB; and same-weights `IQ2_XS`, 32K only), across 32K→256K context, plus a KV-quantization ablation and a four-point long-context recall test. Raw per-trial JSONL, benchmark scripts, sanitized key engine logs and two charts are included.

Detailed report: [REPORT.md](REPORT.md) · 中文详细报告: [REPORT.zh-CN.md](REPORT.zh-CN.md) · 中文入口: [README.zh-CN.md](README.zh-CN.md)

## Headline results (steady state, counting task, 256 output tokens)

| Configuration | Prompt tokens | n | Prefill tok/s | Decode tok/s | expert_hit_rate | VRAM peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Strata int8, 32K ctx | 30,012 | 3 | **1139.7 ± 1.0** | **35.17 ± 0.29** | 0.27 | 7556 |
| Strata int8, 64K ctx | 60,028 | 3 | 1171.2 ± 24.7 | 34.17 ± 0.81 | 0.20 | 7702 |
| Strata int8, 128K ctx | 120,005 | 3 | 1095.7 ± 8.0 | 34.13 ± 0.60 | 0.12 | 7696 |
| Strata int8, 256K ctx | 239,998 | 2 | 992.2 ± 2.8 | 28.15 ± 0.49 | 0.10 | 7150 |
| Strata **q4_0 KV**, 256K ctx | 239,999 | 2 | 804.5 ± 12.2 | **32.75 ± 1.06** | 0.06 | 7720 |
| llama.cpp b13815 + UD-Q2_K_XL, 32K ctx | 30,021 | 3 | 581.1 ± 53.4 | 24.04 ± 0.58 | – | 7522 |
| llama.cpp + UD-Q2_K_XL, 256K ctx | 240,008 | 2 | 162.6 ± 18.2 | 15.67 ± 1.05 | – | 7702 |
| llama.cpp + **same-weights IQ2_XS**, 32K ctx, conservative fit | 30,022 | 2 | 217.5 ± 1.3 | 30.36 ± 0.81 | – | 4421 |

- **256K context works on 8 GB + 32 GB, with 5.6–7× headroom on the 5 tok/s target.** Strata decodes at 28.15 tok/s (int8 KV) / 32.75 tok/s (q4_0 KV) on a ~240K prompt; a 240K prompt prefills in ~4.2 minutes (int8).
- **KV ablation**: q4_0 KV trades −19% prefill for +16% decode and a longer wall clock (306 vs 251 s per 240K+256 trial). int8 at 256K switches to *streamed DSA KV* (262144 cells in pinned host RAM, max 1.56 GiB + 8192 VRAM hot-page cells); q4_0 keeps the whole KV in VRAM (elastic) and keeps the larger expert pool (1281 vs 963 VRAM slots; 16.85 vs 12.57 GiB pinned-RAM experts).
- **Long-context recall**: at ~120K and ~240K prompts, 4 seeds each, Strata passed **4/4 literal hits + all functional checks in 8/8 runs** (four scattered exact code details, graded by executing the generated module). Well-cued task, n=4 — not a general long-context quality verdict.
- **llama.cpp**: UD-Q2_K_XL at 256K needs 23–27 minutes per 240K prefill (162.6 tok/s) and 15.67 tok/s decode; `--moe-cache-cpu-share 0.5` drops decode to 13.08. The same `GSQ-RCO-IQ2_XS` file *does* load in llama.cpp b13815 (short-prompt steady decode 38.2–39.7 tok/s with auto fit — faster than Strata on short prompts), but auto-fit (`--moe-cache-mib 1786`, `-ub 4096`) **crashes with CUDA OOM at a 30K prompt**; a conservative fit (`--moe-cache-mib 512 --moe-cache-host-mib 17000 -ub 512 -b 512 -fitt 256`) runs at 217.5 prefill / 30.36 decode tok/s.
- **Same weights, 32K, ~30K prompt**: Strata prefill 1139.7 vs llama.cpp 217.5 (**5.24×**), decode 35.17 vs 30.36 (**1.16×**). Plan-level ratios (Strata IQ2_XS vs llama UD-Q2_K_XL): 32K 1.96× / 1.46×; 256K 6.10× / 1.80×.

![Strata context ladder](figures/strata_context_ladder.png)

![Engine comparison](figures/engine_comparison.png)

## Read this before quoting the numbers

1. **llama.cpp reasoning caveat.** Strata ran with `--effort off` and produced direct answers (`reasoning_chars=0`). llama.cpp was started with `--reasoning off`, yet **every run still emitted `reasoning_content`** (`reasoning_chars` 778–1147; with the 256-token budget the 256 tokens are all reasoning and `content_chars` is mostly 0). Its tok/s is therefore **token-throughput only**; the two arms are not equivalent "thinking-off answer" modes, and content/quality are not comparable. See [REPORT.md §2.2](REPORT.md#2-measurement-caveats-read-first).
2. **Cold vs steady.** The first request after each service restart is cold (it is `short` trial 1; the `short` mean/sd over n=3 includes it, the text quotes the last two trials as steady). `count` runs happen after `short` and are steady, but every prompt has a unique run id and does a full prefill.
3. **Plan-level vs same-weights.** IQ2_XS (28.95 GiB) and UD-Q2_K_XL (38.33 GB) differ by ~25% in size; only the 32K pure-engine comparison holds weights constant.
4. **Small n, one machine, one session.** count n=2–3; recall n=4 seeds per length; llama.cpp 256K n=2. One Lecoo Bellator, RTX 5060 Laptop 8 GB, 32 GB DDR5-5600, Windows 11; measured 2026-12-31 once, not rerun.
5. **`expert_hit_rate`** is engine-reported (`/metrics`, hits/lookups); its exact semantics were not confirmed at source level. Treat it as an engine-reported indicator only.
6. **Scope**: single-turn, greedy, `temperature=0`; recall only on Strata + IQ2_XS + int8 KV; q4_0 KV recall and llama.cpp recall were not tested; ssdamn was not tested (its docs say 8 GB cards are too small).

## Hardware and software

| Item | Value |
|---|---|
| Laptop | Lecoo Bellator |
| CPU | Core Ultra 7 251HX (18C/18T) |
| GPU | RTX 5060 Laptop 8 GB (sm_120), driver 621.47, `nvidia-smi` reports 8151 MiB |
| RAM | 32 GB DDR5-5600 (31.7 GiB usable) |
| OS | Windows 11 build 26300 |
| Model | NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano), 95B total / 7B active MoE |
| Strata | release 0.2.47 (engine 0.1.99, Windows x86_64 CUDA 13.5) |
| Strata weights | [ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) → `GSQ-RCO-IQ2_XS` (28.95 GiB) |
| llama.cpp | build b13815 (Windows CUDA 13.5), `-cmoe --moe-cache-fit` flags |
| llama.cpp weights | `UD-Q2_K_XL` (38.33 GB, 38,325,811,744 bytes, Unsloth dynamic quant) and the same `GSQ-RCO-IQ2_XS.gguf` for the pure-engine 32K run |
| Prompt / sampling | own `/tokenize`-calibrated hex-dump counting task (~30K/60K/120K/240K prompt tokens), `max_tokens=256`, `temperature=0`, `stream=false`; every prompt starts with a unique `Run id` |
| Cleanup | stopped 2 idle local model services (8081/8083) → 24.21 GiB RAM available, ~1 GiB VRAM used before each run; restored afterwards |

Reference links: Strata releases — https://github.com/Niko1221/Strata/releases/tag/v0.2.47 ; NemoChonk architecture note — https://github.com/turbo-tan/tqllm/blob/main/docs/models/nemochonk.md ; previous package on the same machine — https://github.com/xian-yu-zhao/qwen4-8gb-bench

## What is in this repository

| Path | What |
|---|---|
| `REPORT.md`, `REPORT.zh-CN.md` | Full report: method, all tables, log evidence, reproduction commands, limitations |
| `bench_mistral5.py` | Strata / llama.cpp benchmark (count & short tasks, tokenizer calibration, VRAM/RAM sampling, Strata `/metrics`) — stdlib only |
| `bench_mistral5_recall.py` | Four-point exact-detail recall benchmark (adapted from the Qwen4 budget-recall bench; adds Strata support and `--target-tokens`) |
| `summarize.py` | Recomputes `data/summary.csv` + `data/recall_summary.csv` and asserts the headline numbers (`--check`) |
| `make_figures.py` | Regenerates `figures/*.png` (needs matplotlib; the other scripts are stdlib-only) |
| `run_all.ps1` | Convenience orchestrator for the **Strata** ladder (+ optional `-IncludeKVQ4` / `-IncludeRecall`): `-CheckOnly`, `-DryRun` (prints commands), or a real rerun (validated with CheckOnly/DryRun only; llama.cpp is not automated — see REPORT §11.4) |
| `data/*.jsonl` | Raw per-trial data: 52 performance rows in 19 groups (3 error rows from the llama.cpp auto-fit OOM) + 8 recall runs |
| `data/engine_logs/*.log` | Sanitized key-line excerpts: Strata placement/KV/plan lines, llama.cpp fit/pin/load/OOM lines |
| `data/summary.csv`, `data/recall_summary.csv` | Generated aggregates |
| `data/README.md` | Data dictionary and sanitization notes |
| `figures/*.png` | Strata context ladder; engine comparison |
| `LICENSE` | MIT for code; CC BY 4.0 for data/docs |

## Validate / reproduce

```powershell
# no model needed: recompute the headline numbers from data/*.jsonl
python summarize.py --check

# optional: re-draw the charts (needs matplotlib)
python make_figures.py
```

To rerun the benchmark, follow [REPORT.md §11](REPORT.md#11-reproduction) (or the Chinese version §11): start Strata (`strata launch ...`), run `bench_mistral5.py`, swap `--context` 32768/65536/131072/262144, optionally `--kv q4_0`, then run `bench_mistral5_recall.py`; for llama.cpp start `llama-server.exe` with `-cmoe --moe-cache-fit` and run the same client script with `--engine llamacpp`. `run_all.ps1` wraps the Strata steps (llama.cpp stays manual).

## License and citation

- Code: MIT (`LICENSE`). Data, logs excerpts, figures and docs: CC BY 4.0.
- Suggested citation: "Mistral 5 Nano 8GB+32GB Strata vs llama.cpp benchmark (2026-12-31), https://github.com/xian-yu-zhao/mistral5-nano-8gb-bench, CC BY 4.0."
- This is an independent measurement on one machine. Engine/model names and versions are the property of their respective authors; this repository redistributes no model weights or engine binaries.
