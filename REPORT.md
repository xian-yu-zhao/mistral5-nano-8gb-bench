# Mistral 5 Nano (NemoChonk 95B-A7B) on 8 GB VRAM + 32 GB RAM: Strata 0.2.47 vs llama.cpp b13815

> Measured 2026-12-31 (10:18–12:50 Asia/Shanghai). One machine, one session, no reruns.
> Machine: Lecoo Bellator, RTX 5060 Laptop 8 GB (driver 621.47; `nvidia-smi` reports 8151 MiB), Core Ultra 7 251HX (18C/18T), 32 GB DDR5-5600, Windows 11 build 26300.
> Raw per-trial data: `data/*.jsonl`; engine/server log excerpts: `data/engine_logs/*.log` (sanitized); scripts: `bench_mistral5.py`, `bench_mistral5_recall.py`, `summarize.py`, `make_figures.py`. Every headline number in this report is re-computable with `python summarize.py --check`.

## 0. Bottom line

**On this 8 GB VRAM + 32 GB RAM laptop, Mistral 5 Nano at 256K context is feasible, with a lot of headroom on decode.** Strata 0.2.47 + GSQ-RCO-IQ2_XS at a ~240K-token prompt decodes at 28.15 +/- 0.49 tok/s (int8 KV) or 32.75 +/- 1.06 tok/s (q4_0 KV), with prefill 992.2 +/- 2.8 / 804.5 +/- 12.2 tok/s. A four-point exact-detail recall task at ~120K and ~240K prompts passed 4/4 literal hits and all functional checks for every seed (8/8 runs). llama.cpp b13815 is much slower (UD-Q2_K_XL at 256K: decode 15.67, prefill 162.6 tok/s, 23–27 minutes per ~240K-prompt trial), and loading the same GSQ-RCO-IQ2_XS file with auto-fit crashed with CUDA OOM at a 30K prompt.

| Scenario (steady, count task, 256 output tokens) | Strata int8 | Strata q4_0 KV | llama.cpp + UD-Q2_K_XL |
|---|---:|---:|---:|
| 32K: prefill / decode tok/s | **1139.7 / 35.17** | — | 581.1 / 24.04 |
| 256K (~240K prompt): prefill / decode tok/s | 992.2 / 28.15 | **32.75** decode / 804.5 prefill | 162.6 / 15.67 |
| 256K wall clock (240K prompt + 256 output) | ~251 s | ~306 s | ~1502 s (23–27 min) |

## 1. What this is / is not

- **It is** a reproducible throughput + objective-recall data/recipe package on one 8 GB laptop: Strata 0.2.47 vs llama.cpp b13815, 32K→256K context, prefill/decode, VRAM/RAM, and Strata long-context recall quality; includes per-trial JSONL, benchmark scripts, sanitized key engine logs.
- **It is not** a model-quality/subjective evaluation, multi-turn evaluation, or a claim that generalizes across hardware. All quality results are for Strata + IQ2_XS + int8 KV only, on a well-cued four-point recall task, n=4 seeds per length.
- The plan-level comparison (Strata+IQ2_XS vs llama.cpp+UD-Q2_K_XL) mixes quantization sizes; the same-weights comparison (both on GSQ-RCO-IQ2_XS) was only done at 32K.

## 2. Measurement caveats (read first)

1. **Cold vs steady**: the first request after each service restart (`short` trial 1) is cold and includes warm-up/graph-compile overhead. The `short` group mean/SD over n=3 includes it; text quotes steady state as the last two trials only. `count` groups ran after `short`, so they are steady requests, but each prompt carries a unique `Run id` and is a full prefill (no prefix-cache reuse). All successful requests: `finish_reason=length`, 256 generated tokens.
2. **Reasoning-suppression caveat (important)**:
   - Strata rows: `--drafting off --vision off --effort off`; JSONL shows `reasoning_chars=0` and normal `content` (counting output visible as `1\n2\n3...`). `--thinking off` is ignored for NemoChonk (with a warning); use `--effort off` to turn thinking off.
   - llama.cpp rows: even though `--reasoning off` was passed (b13815 help: `on|off|auto`), **every run still emitted `reasoning_content`** (`reasoning_chars` 778–1147; with the 256-token budget, `content_chars` is mostly 0 and the 256 tokens are all reasoning). The server log also warns `chat template supports preserving reasoning, it is enabled by default ... disable via --no-reasoning-preserve`. **So llama.cpp tok/s here is token-generation throughput only, not an equivalent "thinking-off answer" mode; content/quality are not comparable between the two groups.** No rerun was done; when reproducing, inspect `reasoning_chars` in the JSONL, or try `--no-reasoning-preserve` / `--reasoning-budget 0` before aligning the two arms.
3. **`expert_hit_rate`**: taken from Strata `/metrics` `nemochonk.last_request.expert_hit_rate` (hits/lookups, engine-reported). Startup logs also report `experts in VRAM 7–9%, expected hit mass 31–37%`; measured short-prompt values 0.33–0.40 are close to expected hit mass, suggesting it reflects the VRAM expert pool. Its exact semantics were not confirmed at source level; it is reported here only as an engine-reported figure.
4. **Sources of numbers**: prefill/decode are engine-reported `timings.prompt_per_second` / `timings.predicted_per_second` (same field names in Strata and llama.cpp); client wall clock `wall_s` is recorded too. VRAM is the 0.5 s peak sample of `nvidia-smi memory.used`; available RAM is the 0.5 s minimum sample of `GlobalMemoryStatusEx.ullAvailPhys` (MiB).
5. **Prompt length**: calibrated with each engine's own `/tokenize` to the target token count (<1% error); actual counts are in the tables. Qwen4's fixed hex-block counts do not transfer (different tokenizer; NemoChonk vocab 262144).

## 3. Clearing the machine before measuring

- Before starting, ports 8081 (Qwen3-Embedding-0.6B-Q8_0) and 8083 (Ling-3.0-tiny) were online but asleep (`--sleep-idle-seconds 300`): VRAM 4155 MiB used, 15.96 GiB RAM available of 31.7 GiB total.
- Stopping both services freed memory: **24.21 GiB RAM available, ~1000 MiB VRAM used**; both were restored with their original arguments afterwards (`/health` 200).
- Only the engine under test ran during measurements (Strata on 8080 or llama.cpp on 8085). **On a 32 GB machine, clear the machine the same way before running 25–39 GiB models** — otherwise a low number may be a paging artifact.

## 4. Method

- Tasks:
  - `count`: the same hex-dump counting task as the Qwen4 A/B (block count calibrated to the tokenizer) + "list the integers from 1 to 400, one per line"; `max_tokens=256`, `temperature=0`, `stream=false`.
  - `short`: a minimal ~35–48-token instruction (also asks to list 1..400), measuring the decode baseline of a given configuration; `max_tokens=256`.
  - `recall`: four exact scattered code details (`SIGNING_SALT`, `DEFAULT_TIMEOUT_MS`, `TRACE_HEADER`, `BODY_TAG`) embedded at ~10/30/50/70% of a synthetic repo snapshot, asking for an executable Python module; graded by 4 case-sensitive literal hits + subprocess `exec` functional checks; `max_tokens=1024`, `temperature=0`, seeds 1–4 per length.
- **Engine settings**:
  - Strata: 0.2.47, `strata launch ... --context {32768,65536,131072,262144} --kv int8 --vision off --drafting off --effort off --port 8080 --no-tui`; the KV ablation swaps `--kv` to `q4_0`. Model: `GSQ-RCO-IQ2_XS.gguf` (28.95 GiB).
  - llama.cpp: build b13815 (Windows CUDA 13.5), `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -np 1 --jinja -cmoe --moe-cache-fit -fitt 256 -cram 1024 -t 12 -tb 12 --reasoning off --temp 0`, `-c 32768` or `262144`. Plan-level model: `UD-Q2_K_XL.gguf` (38.33 GB); same-weights runs use the same `GSQ-RCO-IQ2_XS.gguf`.
- **Anti-cache**: every prompt starts with `Run id <unique 12 hex>`; checked `cached_tokens` / `cache_n` are 0 or absent and Strata `/metrics` `reused`.
- Scripts: `bench_mistral5.py` (both engines, count/short, tokenizer calibration, VRAM/RAM sampling, Strata `/metrics`); `bench_mistral5_recall.py` (adapted from the Qwen4 budget-recall bench with Strata support and `--target-tokens` calibration).

## 5. Result 1: Strata context ladder (int8 KV, effort off)

![Strata context ladder](figures/strata_context_ladder.png)

| Config (context) | prompt tokens (mean) | n | prefill tok/s (mean +/- SD [min,max]) | decode tok/s (mean +/- SD [min,max]) | expert_hit_rate | wall s | VRAM peak MiB | RAM avail min MiB |
|---|---:|---:|---|---|---:|---:|---:|---:|
| 32K / count | 30,012 | 3 | 1139.7 +/- 1.0 [1138.6, 1140.6] | 35.17 +/- 0.29 [35.00, 35.50] | 0.27 | 33.7 | 7556 | 4597 |
| 64K / count | 60,028 | 3 | 1171.2 +/- 24.7 [1152.9, 1199.3] | 34.17 +/- 0.81 [33.60, 35.10] | 0.20 | 58.9 | 7702 | 4319 |
| 128K / count | 120,005 | 3 | 1095.7 +/- 8.0 [1090.8, 1104.9] | 34.13 +/- 0.60 [33.50, 34.70] | 0.12 | 117.2 | 7696 | 4579 |
| 256K / count (int8, streamed KV) | 239,998 | 2 | 992.2 +/- 2.8 [990.3, 994.2] | 28.15 +/- 0.49 [27.80, 28.50] | 0.10 | 251.2 | 7150 | 6202 |

`short` (~35 tokens), steady decode: 32K 34.6–34.8; 64K 34.6–35.1; 128K 35.9–36.4; 256K 32.8–32.9; cold first trials: 30.9 / 31.3 / 32.9 / 29.6.

Placement evidence (`data/engine_logs/strata_*.log`):

| Config | load time | GPU budget use | VRAM expert pool | pinned RAM experts | pageable RAM | KV mode |
|---|---:|---|---:|---:|---:|---|
| 32K int8 | 23.2 s (first) | 7.25 / 7.93 GiB | 1289 slots (2.49 GiB) | 15.40 GiB (tried 20.53 GiB first, failed) | 0.13 GiB | elastic KV (`--kv-grow`, granule 2 MiB) |
| 64K int8 | 13.7 s | 7.28 / 7.93 GiB | 1287 slots | 16.04 GiB (tried 21.39, failed) | 0.29 GiB | elastic KV |
| 128K int8 | 13.3 s | 7.16 / 7.93 GiB | 1282 slots | 16.39 GiB (tried 21.86, failed) | 0.15 GiB | elastic KV |
| 256K int8 | 11.2 s | 7.23 / 7.93 GiB | 963 slots (1.90 GiB) | 12.57 GiB (tried 22.35 and 16.76, both failed) | 0.90 GiB | **streamed DSA KV**: all 262144 cells in pinned host RAM (max 1.56 GiB, lazy) + 8192 VRAM hot-page cells (50 MiB) + bulk prompt DMA; conversation cache 1792 MiB |

Shared observations: all configs log `host link 27.8–28.5 GB/s (pinned H2D): CPU experts off (off at >= 18 GB/s)` — Strata turns CPU-local expert compute off because the measured H2D bandwidth is above its threshold; `pinned RAM tier` requests of 20.5–22.4 GiB fail and back off automatically; startup logs `serve: speculative decode on (experts in VRAM 7–9%, expected hit mass 31–37%)` with `--drafting off` and MTP off (it is the engine's own label, not MTP drafting).

Reading: prefill is flat (~1.1k tok/s) from 32K to 128K and decode eases from 35.2 to 34.1; at 256K the KV switches to streamed DSA KV (the VRAM expert pool yields room), and decode drops to 28.15 — still 5.6× the 5 tok/s target.

## 6. Result 2: KV quantization ablation (ctx 262144)

| Config | prompt tokens | n | prefill tok/s | decode tok/s | expert_hit_rate | wall s | VRAM peak MiB | RAM avail min MiB |
|---|---:|---:|---|---|---:|---:|---:|---:|
| 256K int8 (streamed) | 239,998 | 2 | 992.2 +/- 2.8 | 28.15 +/- 0.49 | 0.096–0.097 | 251.2 +/- 0.8 | 7150 | 6202 |
| 256K **q4_0** (elastic, whole KV in VRAM) | 239,999 | 2 | 804.5 +/- 12.2 [795.9, 813.2] | **32.75 +/- 1.06 [32.00, 33.50]** | 0.054–0.059 | 306.4 +/- 4.8 | 7720 | 4628 |

- Short-prompt steady decode: q4_0 34.9–35.5 (int8 32.8–32.9); q4_0 cold first trial 32.4 (int8 29.6).
- Mechanism: with q4_0 the engine does not enable streamed DSA KV; instead `elastic KV (--kv-grow) ON (granule 2.0 MiB, ctx=262144, kv=q4_0)`, PLAN `state 0.06 (kv_max 1.06 GiB elastic)`; the VRAM expert pool returns to 1281 slots (2.48 GiB), pinned RAM 16.85 GiB, pageable 0.30 GiB. int8's streamed mode keeps only 963 slots / 12.57 GiB pinned RAM.
- Conclusion: q4_0 decodes ~16% faster but prefills ~19% slower, so total wall time is longer (306 vs 251 s; prefill dominates). For one-shot 240K-prompt ingest pick int8; for token-by-token interaction pick q4_0. **Recall quality with q4_0 KV was not tested.**

## 7. Result 3: long-context four-point recall (Strata, 256K config, int8 KV, effort off, temp 0, max_tokens 1024)

| Target length | prompt tokens (actual range) | seeds | literal 4/4 | functional all | completion tokens (range) | wall s (mean / range) |
|---|---:|---:|---:|---:|---:|---|
| ~120K | 119,775–120,012 | 4 (1–4) | **4/4** | **4/4** | 244–308 | 152.2 / 143.7–169.7 |
| ~240K | 240,266–240,634 | 4 (1–4) | **4/4** | **4/4** | 283–382 | 369.0 / 359.4–374.0 |

- Task and grading: four random exact details (a salt, a non-round timeout, a custom header, BODY_TAG + uppercase-hex rule) buried at 10/30/50/70% of the snapshot; the model writes a self-contained Python module; graded by 4 case-sensitive literal hits + subprocess `exec` functional checks (HMAC-SHA256, body encoding, `build_request` dict, etc.).
- Conclusion: **no mid-context detail loss was observed at 120K/240K on this well-cued task** (8/8 runs, `finish_reason=stop`, no truncation). n=4 seeds per length; this does not generalize to all long-context tasks.

## 8. Result 4: llama.cpp b13815 plan-level comparison (UD-Q2_K_XL, 38.33 GB, `-cmoe --moe-cache-fit`)

![Strata vs llama.cpp](figures/engine_comparison.png)

| Config | prompt tokens | n | prefill tok/s | decode tok/s | wall s | VRAM peak MiB | RAM avail min MiB |
|---|---:|---:|---|---|---:|---:|---:|
| llama.cpp 32K / count | 30,021 | 3 | 581.1 +/- 53.4 [519.6, 615.7] | 24.04 +/- 0.58 [23.38, 24.49] | 62.7 +/- 4.9 | 7522 | 305 (min 30) |
| llama.cpp 32K / `--moe-cache-cpu-share 0.5` | 30,022 | 2 | 505.4 +/- 60.8 | 13.08 +/- 2.36 [11.41, 14.75] | 79.8 | 7402 | 57 |
| llama.cpp 256K / count | 240,008 | 2 | 162.6 +/- 18.2 [149.7, 175.5] | 15.67 +/- 1.05 [14.93, 16.42] | 1501.7 +/- 165.1 (1385–1618) | 7702 | 291 (min 151) |

- `short` steady decode: 32K 25.56/26.69 (first 17.01); 256K 28.50/28.37 (first 17.72).
- 32K fit log: `--moe-cache-mib 1042 --moe-cache-host-mib 21013 --moe-cache-cpu-share 0.00 -lm auto -t 12 -tb 12 -ub 2048`; warnings `tensor overrides to CPU are used with mmap enabled` and `failed to pin the MoE host cache, the rest of it is in pageable memory`. Load ~14 s.
- 256K fit log: `--moe-cache-mib 306 --moe-cache-host-mib 21447 --moe-cache-cpu-share 0.00 -lm auto -t 12 -tb 12 -ub 512`; also `MoE cache budget is too small for 1/2 layers, they are not cached`. Load ~12.5 s.
- At 256K the host cache cannot be pinned, the loader falls back to mmap, and the VRAM expert cache is only 306 MiB: a ~240K prompt prefills at ~163 tok/s and takes 23–27 minutes; available RAM stays at 151–431 MiB (as low as 30 MiB at 32K).
- **Caveat**: in this table all 256 tokens on the llama.cpp side are `reasoning_content` (see §2.2) while Strata is direct answering. Speed is a token-throughput comparison; quality is not comparable.
- Plan-level ratios (Strata IQ2_XS int8 ÷ llama UD-Q2_K_XL): 32K prefill 1.96× / decode 1.46×; 256K prefill 6.10× / decode 1.80×. Weights differ (28.95 GiB vs 38.33 GB), so this is not a pure-engine difference.

## 9. Result 5: same-weights pure-engine comparison (llama.cpp b13815 loading GSQ-RCO-IQ2_XS, 32K ctx)

llama.cpp b13815 **can load** the same `GSQ-RCO-IQ2_XS.gguf` file as Strata; ready in 11.6 s.

| Config | prompt tokens | n | prefill tok/s | decode tok/s | VRAM peak MiB | Notes |
|---|---:|---:|---|---:|---:|---|
| llama.cpp + IQ2_XS, auto fit (moe-cache 1786 / host 19525 / ub 4096) | short ~46 | 3 | – | steady 38.18 / 39.69 (first 22.68) | 7385 | short prompt faster than Strata; but all 256 tokens are reasoning |
| same | ~30K | 1 (+2 retries) | – | – | 7725 | **CUDA OOM crash**: `CUDA error: out of memory ... cuMemSetAccess(start_ptr, reserve_size, &access, 1)`; process exited, later requests got connection reset/refused (3 error rows in JSONL) |
| llama.cpp + IQ2_XS, conservative (`--moe-cache-mib 512 --moe-cache-host-mib 17000 -ub 512 -b 512 -fitt 256`) | 30,022 | 2 | 217.5 +/- 1.3 [216.6, 218.4] | 30.36 +/- 0.81 [29.79, 30.93] | 4421 | runs to completion; short steady 33.56/35.69 (first 20.88); wall 146.4 s |

- Same weights at 32K (both ~30K prompts): Strata prefill 1139.7 vs llama.cpp 217.5 (**5.24×**), decode 35.17 vs 30.36 (**1.16×**).
- Notes: auto-fit llama.cpp decodes at 38–40 tok/s on a short prompt (so generation is not slow per se when VRAM is plentiful), but at a real 30K prompt that auto configuration (`-ub 4096` + 1786 MiB MoE cache) OOMs. The conservative configuration trades UB parallelism and VRAM cache for stability and drops prefill to 217 tok/s. **This is an observation on this machine, this build, with these flags — not a general defect claim about llama.cpp.**
- The 256K pure-engine arm (llama.cpp + IQ2_XS) was not run (time and OOM risk).

## 10. Conclusion and recommendation

1. **256K target met with wide margin**: Strata + IQ2_XS decodes at 28–35 tok/s across the ladder (5.6–7× the 5 tok/s target); a 240K prompt prefills in ~4.2 minutes (int8 KV).
2. **Default recommendation**: Strata 0.2.47 + `GSQ-RCO-IQ2_XS` + `--kv int8` + `--effort off` + `--drafting off --vision off`.
3. **For decode-first use `--kv q4_0`** (+16% decode) at the cost of −19% prefill and longer wall clock; its recall quality is untested.
4. **Strata's advantage grows with context** (plan-level 1.96×/1.46× → 6.10×/1.80×; same-weights 32K 5.24×/1.16×): Strata places the 25.25 GiB of experts across a VRAM pool (963–1289 slots) + pinned RAM (12.6–16.9 GiB), and switches to host-RAM streamed DSA KV at 256K; llama.cpp's MoE host cache cannot be pinned and its VRAM expert cache shrinks to 306 MiB at 256K.
5. **Not recommended**: llama.cpp + UD-Q2_K_XL as the 256K daily driver (23–27 minutes per 240K prefill); `--moe-cache-cpu-share 0.5` (−46% decode); ssdamn (officially says 8 GB cards are too small; untested).

## 11. Reproduction

> Commands were used on Windows; replace paths with yours. `python` is your Python 3 (scripts use only the standard library; `make_figures.py` additionally needs matplotlib).

### 11.1 Validate this package (no model needed)

```powershell
cd <this repo>
python summarize.py --check     # recompute and assert the headline numbers in README/REPORT
python make_figures.py          # optional: regenerate figures/*.png (needs matplotlib)
```

### 11.2 Strata ladder (example: 32K)

```powershell
<strata-home>\terminal-0.1.99\bin\strata.cmd launch `
  --model-path "<models>\mistral5-nano\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf" `
  --context 32768 --kv int8 --vision off --drafting off --effort off --port 8080 --no-tui
# ladder: --context 65536 / 131072 / 262144; KV ablation: --kv q4_0; stop: strata.cmd launch --stop

python bench_mistral5.py --engine strata --base-url http://127.0.0.1:8080 `
  --model nemochonk-custom-nemochonk-nano-95b-a7b-preview-gsq-rco `
  --task short --trials 3 --max-tokens 256 --label strata_32k_short --out data\rerun\strata_32k.jsonl
python bench_mistral5.py --engine strata --base-url http://127.0.0.1:8080 `
  --model nemochonk-custom-nemochonk-nano-95b-a7b-preview-gsq-rco `
  --task count --target-tokens 30000 --trials 3 --max-tokens 256 --label strata_32k_count --out data\rerun\strata_32k.jsonl
```

Target tokens: 32K→30000, 64K→60000, 128K→120000, 256K→240000. The model id returned by `/v1/models` may differ by version/alias; use the real one for `--model` (omitting `--model` makes the script take the first id from `/v1/models`).

### 11.3 Four-point recall (on the 256K int8 server)

```powershell
python bench_mistral5_recall.py --engine strata --base-url http://127.0.0.1:8080 `
  --model nemochonk-custom-nemochonk-nano-95b-a7b-preview-gsq-rco `
  --arm strata_256kctx_120k --seeds 1-4 --target-tokens 120000 `
  --max-tokens 1024 --timeout 1800 --out data\rerun\mistral5_recall_strata.jsonl
# 240K: --arm strata_256kctx_240k --target-tokens 240000 --timeout 2400
```

### 11.4 llama.cpp b13815

```powershell
<llama.cpp-build>\llama-server.exe `
  -m "<models>\mistral5-nano\NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf" `
  --host 127.0.0.1 --port 8085 --alias mistral5 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -np 1 --jinja `
  -c 32768 -cmoe --moe-cache-fit -fitt 256 -cram 1024 `
  -cdisk "<cache-dir>" --cache-disk-max-size 20480 -t 12 -tb 12 --reasoning off --temp 0
# 256K: -c 262144; cpu-share ablation: add --moe-cache-cpu-share 0.5
# same weights: -m ...GSQ-RCO-IQ2_XS.gguf (auto fit = --moe-cache-fit above);
# conservative: replace --moe-cache-fit with --moe-cache-mib 512 --moe-cache-host-mib 17000 -ub 512 -b 512 -fitt 256

python bench_mistral5.py --engine llamacpp --base-url http://127.0.0.1:8085 --model mistral5 `
  --task count --target-tokens 30000 --trials 3 --max-tokens 256 --label llama_32k_count --out data\rerun\llama_32k.jsonl
```

**Note**: in this run `--reasoning off` did not stop llama.cpp from emitting reasoning content (see §2.2). For an aligned rerun, first send a small request and check whether the response contains `reasoning_content`; if so try `--no-reasoning-preserve` or `--reasoning-budget 0`, and state the actual mode in any comparison table.

### 11.5 Convenience script

`run_all.ps1` is a convenience orchestrator for the **Strata** side only (start/stop Strata, run short/count, optional recall and the 256K q4_0 KV ablation); llama.cpp is not automated — follow §11.4 manually. The script was validated with `-CheckOnly` and `-DryRun` only and was **not** run end-to-end in this session; `-DryRun` prints commands, `-CheckOnly` runs `python summarize.py --check` plus script syntax checks. For manual reproduction follow §11.1–11.4.

## 12. File map

```
README.md / README.zh-CN.md      entry point and headline results
REPORT.md / REPORT.zh-CN.md      full report (English / Chinese)
bench_mistral5.py                count/short benchmark, Strata + llama.cpp
bench_mistral5_recall.py         four-point exact-detail recall benchmark (adapted from Qwen4 budget-recall)
summarize.py                     recompute tables from data/*.jsonl; --check asserts headline numbers
make_figures.py                  regenerate figures/*.png (needs matplotlib)
run_all.ps1                      convenience orchestrator (DryRun / CheckOnly / run)
data/*.jsonl                     raw per-trial data (11 files)
data/summary.csv                 summary table (generated by summarize.py)
data/recall_summary.csv          recall summary
data/engine_logs/*.log           key engine log excerpts (sanitized: %USERPROFILE%, GPU UUID redacted)
data/README.md                   data dictionary
figures/*.png                    2 charts
```

## 13. Limitations

- **Small n**: 2–3 trials per count group; 4 seeds per recall length; llama.cpp 256K only 2 trials of 23–27 minutes each. No generalizability claim.
- **One machine, one session**: one Lecoo Bellator, measured then stopped; thermals, background load, driver version can all shift numbers.
- **Reasoning caveat**: see §2.2; llama.cpp rows are reasoning-token throughput, not a thinking-off answer comparison. Strata rows are direct answering.
- **Weight difference**: plan-level IQ2_XS (28.95 GiB) vs UD-Q2_K_XL (38.33 GB); same-weights runs only at 32K with the conservative fit, and still reasoning output on the llama.cpp side.
- **Recall scope**: only Strata + IQ2_XS + int8 KV, 120K/240K, well-cued task, greedy, n=4. No q4_0 KV recall, no llama.cpp recall, no indirect-reference/multi-hop tasks, no multi-turn.
- **`expert_hit_rate`**: engine-reported, semantics not confirmed at source level.
- **Cold/steady**: cold means "first request after service restart"; no separate cold-disk vs warm-disk tiering.
- **llama.cpp auto-fit OOM**: observed on this machine, this build (b13815), with these flags; the conservative fit runs. Not a general defect claim.
- Not tested: smaller quants such as IQ2_XXS, MTP/DMTP draft heads, `--drafting on`, Strata `--tune`, reasoning-on mode.
