# Follow-up datasets — 2027-01-02

Two follow-ups to the original package, both on the same machine (RTX 5060 Laptop 8GB, Core Ultra 7 251HX, 32GB DDR5, Windows 11). The local DSH helper services on ports 8081 (embedding) and 8083 (small LLM) were stopped before each run to free VRAM. All runs use `bench_mistral5.py --task count --max-tokens 256`, `temperature=0`, two trials per data point; every row has `finish_reason=length`, 256 completion tokens, `error=null`.

These files are **not** part of `data/summary.csv`: `summarize.py` only reads the top-level `data/*.jsonl` from the 2026-12-31 run. Fields are the same as described in `data/README.md` (`mistral5_ab_*.jsonl` fields).

## A. llama.cpp #36504 — original command + `-ub 512 -b 512`

Requested by carmenlok in https://github.com/ggml-org/llama.cpp/issues/36504: run the original issue command with only `-ub 512 -b 512` added on the real 8GB card.

- Binary: llama.cpp `b13815` (`1.2.0-dev`, commit 68ce80193), Windows CUDA build, `D:\llama-b13815\llama-server.exe`.
- Command: the original issue command (`-m NemoChonk-...-GSQ-RCO-IQ2_XS.gguf --host 127.0.0.1 --port 8085 --alias mistral5-iq2xs -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -np 1 --jinja -c 32768 -cmoe --moe-cache-fit -fitt 256 -cram 1024 -t 12 -tb 12 --reasoning off --temp 0`) **plus `-ub 512 -b 512`**.
- Auto-fit picked: `--ubatch-size 512` (kept as given), `--moe-cache-mib 3404` (7043 free − 2231 model − 226 context − 851 compute − 256 margin − 72), `--moe-cache-host-mib 17408`, `--moe-cache-cpu-share 0.00`, `-lm auto -t 12 -tb 12 -ub 512`. Load 13.1 s.

| trial | prompt tokens | prefill tok/s | decode tok/s | wall s | VRAM peak MiB | RAM avail min MiB |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 30,021 | 393.2 | 29.94 | 84.91 | 7,685 | 3,006 |
| 2 | 30,023 | 412.4 | 32.41 | 80.74 | 7,683 | 2,573 |

Both prompts completed; no OOM; `/health` still ok afterwards. (The original auto-fit without the extra flags crashed with `-ub 4096` / cache 1786 MiB; see `data/mistral5_ab_llamacpp_iq2xs_32k.jsonl`.)

Files: `issue36504_ub512_30k.jsonl`, `engine_logs/llamacpp_issue36504_ub512.log`.

### A2 — PR #36561 follow-up: original command, no `-ub` override

After the `-ub 512 -b 512` run above, the upstream PR for the fit accounting was tested: https://github.com/ggml-org/llama.cpp/pull/36561, head `c302e2a30e1fd92436ffb13c32464276cbc17588` (open at the time of testing). This Windows machine has no CUDA/MSVC toolchain, so the PR head was built in **WSL2 Ubuntu 24.04** with CUDA 12.9.1 (nvcc 12.9.86, `sm_120a`, gcc 13.3; `-DGGML_CUDA=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_CUDA_ARCHITECTURES=120`). Windows-side services on 8081/8083 were stopped; the server ran in WSL and the Windows-side bench reached it on `localhost:8085`.

- Command: the original issue command, unmodified (`-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -np 1 --jinja -c 32768 -cmoe --moe-cache-fit -fitt 256 -cram 1024 -t 12 -tb 12 --reasoning off --temp 0`); no `-ub`/`-b` on the command line.
- Auto-fit picked: `--ubatch-size 2048` (1789 MiB compute buffers), `--moe-cache-mib 2456` (`7033 free − 2231 model − 226 context − 1789 compute − 256 margin − 72`), `--moe-cache-host-mib 15937` (`22817 MiB` RAM available in WSL), `cpu-share 0.00`, `-lm auto -t 12 -tb 12`. Load 32.0 s.
- Results (same bench script, `--target-tokens 30000 --trials 2`):

| trial | prompt tokens | completion | finish | prefill tok/s | decode tok/s | wall s | VRAM peak MiB | RAM avail min MiB | cache_n |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 30,022 | 256 | length | 301.9 | 13.72 | 115.94 | 7,628 | 1,324 | 0 |
| 2 | 30,022 | 256 | length | 462.0 | 14.70 | 80.97 | 7,630 | 1,585 | 13 |

Both prompts completed with no CUDA errors and the server stayed healthy; the log has no `failed to pin` warning. This is consistent with the PR's diagnosis: the fit now counts the scratch and picks a smaller ubatch (`-ub 2048` vs `-ub 4096` on b13815 / master).

Caveat: WSL2/Linux + CUDA 12.9.1 self-build, and WSL exposes 24 GB RAM (→ `--moe-cache-host-mib 15937`), so decode (13.7–14.7 tok/s) and prefill (302–462 tok/s) are **not comparable** with the Windows b13815 numbers above. This run only tests whether the original command completes on the PR build.

Files: `issue36504_pr36561_original_30k.jsonl`, `engine_logs/llamacpp_pr36561_original.log`.

## B. HF #14 — KV page-miss check (E1–E4)

Context: comment on https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/discussions/14 suggested the 128K→256K decode drop (34→28 tok/s) could be KV page misses: with int8 KV at 256K only 8192 hot cells stay in VRAM, the rest lives in pinned host RAM.

Setup: Strata 0.2.47 (terminal build 0.1.99, Windows CUDA engine 0.1.99), GSQ-RCO-IQ2_XS, `--kv int8` (`q8_0`), `--vision off --drafting off --no-tui`. Count task, `--target-tokens` 120000 / 150000 / 180000 / 210000 / 240000 for ctx 128K / 160K / 192K / 224K / 256K. n=2 per point. The launch stops `strata.cmd launch --stop`, which makes the engine print its shutdown statistics to the engine log.

### E1 — hot-page VRAM cache stats (engine log, at shutdown)

| run | hot-page cells | hits | misses | VRAM hit rate |
|---|---:|---:|---:|---:|
| 256K int8, `--kv-resident 8192` | 8,192 | 3,567,475 | 643,213 | 84.72% |
| 256K int8, `--kv-resident 16384` | 16,384 | 3,798,885 | 411,803 | 90.22% |
| 256K int8, `--kv-resident 32768` | 32,768 | 3,909,171 | 301,517 | 92.84% |
| 256K int8, `--kv-resident 65536` | 65,536 | 3,969,197 | 241,491 | 94.26% |
| 224K ctx int8, auto streamed | 8,192 | 3,920,414 | 339,426 | 92.03% |

(For reference, re-reading the 2026-12-31 256K int8 log gives 5,456,088 hits / 589,608 misses = 90.25%.)

### E2 — 256K int8, sweep `--kv-resident` (prompt ≈ 239,997–239,999 tokens)

| kv-resident | expert pool (exact slots) | pinned / pageable RAM GiB | prefill tok/s mean [min,max] | decode tok/s mean [min,max] | wall s mean | hot-page hit |
|---:|---:|---|---|---|---:|---:|
| 8192 | 963 (+112 scratch) | 15.29 / 0.00 | 1034.6 [1013.2, 1055.9] | **29.00** [27.6, 30.4] | 241.2 | 84.72% |
| 16384 | 946 (+111) | 12.59 / 3.09 | 1055.4 [1036.1, 1074.8] | **28.25** [27.5, 29.0] | 236.8 | 90.22% |
| 32768 | 914 (+107) | 12.57 / 3.58 | 1035.3 [1026.6, 1044.1] | **28.85** [27.3, 30.4] | 240.9 | 92.84% |
| 65536 | 849 (+99) | 12.67 / 3.35 | 1045.1 [1042.3, 1047.9] | **27.05** [26.7, 27.4] | 239.3 | 94.26% |

Note: the `expert_hit_rate` field in the JSONL is a different metric (0.072–0.085); the table above uses the engine's shutdown hot-page stats. Higher `--kv-resident` also shrank the expert pool and moved experts to pageable RAM (the pinned-RAM tier allocation fell back differently across launches).

Files: `hf14_e2_kvres*.jsonl`, `engine_logs/strata_256k_kvres*.log`.

### E3 — 128K int8, shrink the expert pool to ~963 slots (prompt ≈ 120,006–120,008 tokens)

| config | expert pool | pinned / pageable GiB | prefill tok/s mean [min,max] | decode tok/s mean [min,max] | wall s mean |
|---|---:|---|---|---|---:|
| 128K default (same day) | 1282 (+128) | 17.05 / 0.31 | 932.0 [901.6, 962.3] | **31.85** [30.9, 32.8] | 137.1 |
| 128K `--vram-reserve-mib 1376` | **966 (+113)** | 17.14 / 0.34 | 885.6 [818.5, 952.7] | **32.75** [32.3, 33.2] | 144.2 |

Both use elastic KV (whole KV in VRAM, no streaming). The reserve setting changes the CUDA headroom the launcher gives the engine (`--vram-gib 6.62`); matching the 256K pool (963) does not reproduce the ~6 tok/s drop. Note: the reserve run's engine log has no `[pp-pool]` borrow lines (the default run does), so the prefill path differs slightly; decode is what E3 compares.

Files: `hf14_e3_128k_default.jsonl`, `hf14_e3_128k_res1376.jsonl`, `engine_logs/strata_128k_default.log`, `engine_logs/strata_128k_res1376.log`.

### E4 — context sweep, auto KV mode (no explicit `--kv-resident`)

| ctx config | prompt tokens | KV mode | expert pool | pinned / pageable GiB | prefill tok/s mean [min,max] | decode tok/s mean [min,max] | wall s mean |
|---:|---|---|---:|---|---|---|---:|
| 160K (163840), first run | 150,022–150,023 | elastic | 1280 (+128) | 17.20 / 0.47 | 557.4 [534.1, 580.6] | 27.20 [26.5, 27.9] | 279.3 |
| 160K (163840), retry | 150,021–150,022 | elastic | 1280 (+128) | 17.20 / 0.43 | 970.5 [963.6, 977.5] | **36.45** [35.1, 37.8] | 161.8 |
| 192K (196608) | 180,046–180,050 | elastic | 1278 (+128) | 17.03 / 0.35 | 1228.9 [1154.3, 1303.6] | **32.25** [32.2, 32.3] | 155.3 |
| 224K (229376) | 210,016 | **streamed DSA KV auto** (8192 cells) | 990 (+116) | 12.81 / 2.49 | 1107.6 [1105.6, 1109.6] | **30.00** [29.0, 31.0] | 198.4 |
| 256K (262144) | 239,998–239,999 | streamed DSA KV | 963 (+112) | 15.29 / 0.00 | 1034.6 [1013.2, 1055.9] | **29.00** [27.6, 30.4] | 241.2 |

The switch from elastic KV to streamed DSA KV happens between ctx 192K and 224K (the launcher passes `--kv-resident 8192` automatically once int8 KV ≥ 1.25 GiB). The 160K first run is an anomaly: same config retried gives 36.45 vs 27.20 tok/s decode and 970.5 vs 557.4 tok/s prefill; its engine log shows `[pp-pool] PCIe during the prefill` at 1.63–1.77 GiB/s versus ~2.3–2.6 GiB/s in other runs. Both runs are included.

Files: `hf14_e4_*.jsonl`, `engine_logs/strata_160k_first.log`, `strata_160k_retry.log`, `strata_192k.log`, `strata_224k.log`.

### Reading (cautious)

- Raising the VRAM hot-page hit rate from 84.7% to 94.3% (misses 643k → 241k) did **not** speed up decode (29.0 → 27.1–28.9 tok/s, flat/slightly down).
- Matching the 256K expert pool (963 slots) at 128K did **not** reproduce the drop (32.75 vs 31.85 tok/s for the 1282-slot default on the same day).
- Decode falls gradually with context (32K 35.2 / 64K 34.2 / 128K 31.9–34.1 / 160K 36.45 retry / 192K 32.25 / 224K 30.0 / 256K 28.2–29.0); there is no cliff at the 192K→224K streamed-KV switch.
- So the page-miss counters do not support page misses as the main cause of the 128K→256K drop on this laptop. Caveats: n=2 per point; one quant (GSQ-RCO-IQ2_XS); single machine; in E2 higher residency trades away expert pool and pinned-RAM placement, which could mask a small page-miss effect; no per-op profiling.
- Run-to-run variance is large on this laptop (160K 27.20 vs 36.45); treat differences under a few tok/s as noise.

## Sanitization

`engine_logs/*.log` are filtered key-line excerpts, not full logs. The Windows user-profile path was replaced by `%USERPROFILE%` and the GPU UUID by `GPU-<redacted>`. No credentials or API keys are present. Local model paths (`D:\models\...`) are kept as-is, like in the original package.
