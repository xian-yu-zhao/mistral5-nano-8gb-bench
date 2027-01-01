# Mistral 5 Nano（NemoChonk 95B-A7B）在 8GB 显存 + 32GB 内存上的实测：Strata 0.2.47 vs llama.cpp b13815

> 实测日期：2026-12-31（10:18–12:50，Asia/Shanghai）。单机、单次会话、未重跑。
> 机器：Lecoo Bellator，RTX 5060 Laptop 8GB（驱动 621.47，`nvidia-smi` 报 8151 MiB）、Core Ultra 7 251HX（18C/18T）、32GB DDR5-5600、Windows 11 build 26300。
> 原始逐轮数据：`data/*.jsonl`；引擎/服务日志摘录：`data/engine_logs/*.log`（已脱敏）；脚本：`bench_mistral5.py`、`bench_mistral5_recall.py`、`summarize.py`、`make_figures.py`。本报告全部数字可用 `python summarize.py --check` 从 JSONL 重算校验。

## 0. 一句话结论

**在 8GB 显存 + 32GB 内存的笔记本上，Mistral 5 Nano 跑 256K 上下文是可行的，而且 decode 余量很大**：Strata 0.2.47 + GSQ-RCO-IQ2_XS 在约 240K token 的 prompt 下 decode 为 28.15 ± 0.49 tok/s（int8 KV）或 32.75 ± 1.06 tok/s（q4_0 KV），prefill 为 992.2 ± 2.8 / 804.5 ± 12.2 tok/s；约 120K 与约 240K 的四点精确细节召回（4 seeds/档）全部 4/4 字面命中且功能测试全过（8/8）。llama.cpp b13815 明显更慢（UD-Q2_K_XL：256K 时 decode 15.67、prefill 162.6，每轮 23–27 分钟），同权重直载 GSQ-RCO-IQ2_XS 在自动 fit 下还会在 30K prompt 时 CUDA OOM。

| 场景（steady，count 任务 256 output） | Strata int8 | Strata q4_0 KV | llama.cpp + UD-Q2_K_XL |
|---|---:|---:|---:|
| 32K：prefill / decode tok/s | **1139.7 / 35.17** | — | 581.1 / 24.04 |
| 256K（~240K prompt）：prefill / decode tok/s | 992.2 / 28.15 | **32.75** decode / 804.5 prefill | 162.6 / 15.67 |
| 256K 单轮墙钟（240K prompt + 256 output） | ~251 s | ~306 s | ~1502 s（23–27 分钟） |

## 1. 这是什么 / 不是什么

- **是**：一套可复现的吞吐 + 客观召回测试数据与配方——同一台 8GB 笔记本上，比较两个引擎（Strata 0.2.47、llama.cpp b13815）在 32K→256K 上下文下的 prefill/decode、显存/RAM 占用、以及 Strata 的长文召回质量；附带完整逐轮 JSONL、基准脚本、脱敏的引擎关键日志。
- **不是**：模型质量/主观评测、多轮对话评测、多机种普适结论。所有质量结论仅限 Strata + IQ2_XS + int8 KV 的 well-cued 四点召回任务，每档 n=4。
- 方案级对比（Strata+IQ2_XS vs llama.cpp+UD-Q2_K_XL）混有量化差异；同权重（都用 GSQ-RCO-IQ2_XS）纯引擎对照只在 32K 做了。

## 2. 口径与已知偏差（先读）

1. **冷/稳态**：每个配置重启服务后的第一个请求（`short` 的 trial 1）为冷，含预热/图编译开销；`short` 组 n=3 的均值/±SD 含这一轮冷请求，正文引用稳态时只取后两轮。`count` 组都在 `short` 之后执行，均属稳态请求，但每轮都带唯一 `Run id`、全量 prefill（无前缀缓存复用）。所有成功请求 `finish_reason=length`、生成 256 tokens。
2. **思考关闭口径偏差（重要）**：
   - Strata 组启动参数 `--drafting off --vision off --effort off`，JSONL 里 `reasoning_chars=0`、`content` 正常（计数输出可见 `1\n2\n3...`）。注意 `--thinking off` 对 NemoChonk 无效（会被警告忽略），关思考要用 `--effort off`。
   - llama.cpp 组虽然传了 `--reasoning off`（b13815 帮助：`on|off|auto`），但**每轮仍输出 `reasoning_content`**（`reasoning_chars` 778–1147；256 tokens 全为思考内容，`content_chars` 多为 0），服务日志也有 `chat template supports preserving reasoning, it is enabled by default ... disable via --no-reasoning-preserve` 警告。**因此 llama.cpp 的 tok/s 只应理解为 token 生成吞吐，不是与 Strata 等价的「关思考作答」口径；两组的内容/质量不可比。** 本轮未重跑；复现时请检查 JSONL 的 `reasoning_chars`，或尝试 `--no-reasoning-preserve` / `--reasoning-budget 0` 后再做对齐。
3. **`expert_hit_rate`**：取自 Strata `/metrics` 的 `nemochonk.last_request.expert_hit_rate`（hits/lookups，引擎自报）。引擎启动日志同时给 `experts in VRAM 7–9%, expected hit mass 31–37%`；实测短 prompt 0.33–0.40 与之接近，推断它反映显存专家池命中，但语义未在源码级确认，本文只按「引擎自报」呈现，不据此推断 RAM 层行为。
4. **prefill/decode 来源**：引擎自报 `timings.prompt_per_second` / `timings.predicted_per_second`（Strata 与 llama.cpp 同名），同时记录客户端墙钟 `wall_s`；VRAM 为 `nvidia-smi memory.used` 0.5 s 采样峰值，可用 RAM 为 `GlobalMemoryStatusEx.ullAvailPhys` 0.5 s 采样最小值（MiB）。
5. **prompt 长度**：按被测引擎自己的 `/tokenize` 校准到目标 token 数（误差 <1%），实际值见表格；不能用 Qwen4 的固定 hex 块数（词表不同：NemoChonk 262144）。

## 3. 环境清场

- 开跑前 8081（Qwen3-Embedding-0.6B-Q8_0）与 8083（Ling-3.0-tiny）在线但处于睡眠（`--sleep-idle-seconds 300`）：显存占 4155 MiB、可用 RAM 15.96 GiB（总 31.7 GiB）。
- 停掉两个服务后：**可用 RAM 24.21 GiB，显存约 1000 MiB**；测完按原参数恢复（`/health` 200）。
- 测试期间只运行被测服务（Strata 8080 或 llama.cpp 8085），无其他模型常驻。**在 32GB 机器上跑 25–39 GiB 的模型前，请先做同样的清场**——否则测到的低速度可能是换页假象。

## 4. 方法

- 任务：
  - `count`：与 Qwen4 A/B 相同的 hex dump 计数任务（按 tokenizer 校准块数）+「把整数 1..400 每行一个列出来」，`max_tokens=256`、`temperature=0`、`stream=false`。
  - `short`：约 35–48 tokens 的最小指令（同样要求列 1..400），测给定配置下的纯 decode 基线，`max_tokens=256`。
  - `recall`：四点精确细节编码（`SIGNING_SALT` / `DEFAULT_TIMEOUT_MS` / `TRACE_HEADER` / `BODY_TAG`，埋在约 10/30/50/70% 位置，要求写出可执行 Python 模块；4 个字面命中 + 子进程 exec 功能验证），`max_tokens=1024`、`temperature=0`，seeds 1–4，每档 4 seeds。
- **引擎配置**：
  - Strata：0.2.47，`strata launch ... --context {32768,65536,131072,262144} --kv int8 --vision off --drafting off --effort off --port 8080 --no-tui`；KV 消融把 `--kv` 换 `q4_0`。模型：`GSQ-RCO-IQ2_XS.gguf`（28.95 GiB）。
  - llama.cpp：build b13815（Windows CUDA 13.5），`-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -np 1 --jinja -cmoe --moe-cache-fit -fitt 256 -cram 1024 -t 12 -tb 12 --reasoning off --temp 0`，`-c 32768` 或 `262144`。方案级模型：`UD-Q2_K_XL.gguf`（38.33 GB）；纯引擎用同一 `GSQ-RCO-IQ2_XS.gguf`。
- **防缓存**：每轮 prompt 首行 `Run id <唯一 12 hex>`；检查 `cached_tokens`/`cache_n` 为 0 或缺失、Strata `/metrics` 的 `reused`。
- 脚本：`bench_mistral5.py`（Strata/llama.cpp 双引擎，count/short，tokenize 校准，VM 采样，Strata `/metrics` 采集）；`bench_mistral5_recall.py`（由 Qwen4 budget-recall 基准改造，加 Strata engine 支持与 `--target-tokens` 校准）。

## 5. 结果 1：Strata 上下文阶梯（int8 KV，effort off）

![Strata context ladder](figures/strata_context_ladder.png)

| 配置（context） | prompt tokens（均值） | n | prefill tok/s（均值±SD [min,max]） | decode tok/s（均值±SD [min,max]） | expert_hit_rate | 墙钟 s | 显存峰值 MiB | 可用 RAM 最小 MiB |
|---|---:|---:|---|---|---:|---:|---:|---:|
| 32K / count | 30,012 | 3 | 1139.7 ± 1.0 [1138.6, 1140.6] | 35.17 ± 0.29 [35.00, 35.50] | 0.27 | 33.7 | 7556 | 4597 |
| 64K / count | 60,028 | 3 | 1171.2 ± 24.7 [1152.9, 1199.3] | 34.17 ± 0.81 [33.60, 35.10] | 0.20 | 58.9 | 7702 | 4319 |
| 128K / count | 120,005 | 3 | 1095.7 ± 8.0 [1090.8, 1104.9] | 34.13 ± 0.60 [33.50, 34.70] | 0.12 | 117.2 | 7696 | 4579 |
| 256K / count（int8，streamed KV） | 239,998 | 2 | 992.2 ± 2.8 [990.3, 994.2] | 28.15 ± 0.49 [27.80, 28.50] | 0.10 | 251.2 | 7150 | 6202 |

`short`（约 35 tokens），稳态 decode：32K 34.6–34.8；64K 34.6–35.1；128K 35.9–36.4；256K 32.8–32.9；冷首轮（trial 1）分别 30.9 / 31.3 / 32.9 / 29.6。

装载/放置证据（来自 `data/engine_logs/strata_*.log`）：

| 配置 | 加载耗时 | GPU 预算占用 | 显存专家池 | pinned RAM 专家 | pageable RAM | KV 模式 |
|---|---:|---|---:|---:|---:|---|
| 32K int8 | 23.2 s（首次） | 7.25 / 7.93 GiB | 1289 槽（2.49 GiB） | 15.40 GiB（先试 20.53 GiB 失败） | 0.13 GiB | elastic KV（`--kv-grow`，granule 2 MiB） |
| 64K int8 | 13.7 s | 7.28 / 7.93 GiB | 1287 槽 | 16.04 GiB（先试 21.39 GiB 失败） | 0.29 GiB | elastic KV |
| 128K int8 | 13.3 s | 7.16 / 7.93 GiB | 1282 槽 | 16.39 GiB（先试 21.86 GiB 失败） | 0.15 GiB | elastic KV |
| 256K int8 | 11.2 s | 7.23 / 7.93 GiB | 963 槽（1.90 GiB） | 12.57 GiB（22.35 与 16.76 GiB 均失败） | 0.90 GiB | **streamed DSA KV**：262144 cells 全部在 pinned host RAM（最大 1.56 GiB，lazy）+ 8192 个 VRAM 热页 cells（50 MiB）+ bulk prompt DMA；会话缓存 1792 MiB |

共同点：各档实测 `host link 27.8–28.5 GB/s (pinned H2D): CPU experts off (off at >= 18 GB/s)`，即 Strata 因本机 H2D 带宽高于阈值而关闭了 CPU 就地算专家；`pinned RAM tier` 的 20.5–22.4 GiB 申请均失败后自动阶梯回退；引擎日志 `serve: speculative decode on (experts in VRAM 7–9%, expected hit mass 31–37%)`（`--drafting off`、`mtp 0` 已确认，非 MTP 草稿）。

解读：32K→128K prefill 基本持平（~1.1k tok/s），decode 从 35.2 缓降到 34.1；到 256K，KV 切换为 streamed DSA KV（VRAM 专家池/框架让出一部分），decode 降到 28.15 但仍远高于 5 tok/s 目标。

## 6. 结果 2：KV 量化消融（ctx 262144）

| 配置 | prompt tokens | n | prefill tok/s | decode tok/s | expert_hit_rate | 墙钟 s | 显存峰值 MiB | 可用 RAM 最小 MiB |
|---|---:|---:|---|---|---:|---:|---:|---:|
| 256K int8（streamed） | 239,998 | 2 | 992.2 ± 2.8 | 28.15 ± 0.49 | 0.096–0.097 | 251.2 ± 0.8 | 7150 | 6202 |
| 256K **q4_0**（elastic，全 VRAM KV） | 239,999 | 2 | 804.5 ± 12.2 [795.9, 813.2] | **32.75 ± 1.06 [32.00, 33.50]** | 0.054–0.059 | 306.4 ± 4.8 | 7720 | 4628 |

- 短 prompt 稳态 decode：q4_0 34.9–35.5（int8 32.8–32.9）；q4_0 冷首轮 32.4（int8 29.6）。
- 机制：q4_0 下引擎没有启用 streamed DSA KV，而是 `elastic KV (--kv-grow) ON (granule 2.0 MiB, ctx=262144, kv=q4_0)`，PLAN `state 0.06 (kv_max 1.06 GiB elastic)`；VRAM 专家池回到 1281 槽（2.48 GiB）、pinned RAM 16.85 GiB、pageable 0.30 GiB。int8 的 streamed 模式只留 963 槽 / 12.57 GiB pinned RAM。
- 结论：q4_0 的 decode 快约 16%，但 prefill 慢约 19%，整轮墙钟因此更长（306 vs 251 s，prefill 占大头）。要 240K 一次性读入快选 int8；要逐 token 交互快选 q4_0。**q4_0 KV 的召回质量未测。**

## 7. 结果 3：长文四点召回（Strata，256K 配置，int8 KV，effort off，temp 0，max_tokens 1024）

| 目标长度 | prompt tokens（实际范围） | seeds | 字面 4/4 | 功能全过 | completion tokens（范围） | 墙钟 s（均值/范围） |
|---|---:|---:|---:|---:|---:|---|
| ~120K | 119,775–120,012 | 4（1–4） | **4/4** | **4/4** | 244–308 | 152.2 / 143.7–169.7 |
| ~240K | 240,266–240,634 | 4（1–4） | **4/4** | **4/4** | 283–382 | 369.0 / 359.4–374.0 |

- 任务与判分：把 4 个随机精确细节（盐值、非整千超时、自定义 header、BODY_TAG + 大写 hex 规则）埋在 10/30/50/70% 位置，要求写出自包含 Python 模块；判 4 个字面命中（大小写敏感）+ 子进程 exec 后逐函数验证（HMAC-SHA256、body 编码、build_request 返回字典等）。
- 结论：**well-cued 任务下，未观察到 120K/240K 的中段细节遗忘**（8/8 runs，`finish_reason=stop`，无截断）。n=4 seeds/档，不能外推为对所有长文任务都成立。

## 8. 结果 4：llama.cpp b13815 方案级对照（UD-Q2_K_XL，38.33 GB，`-cmoe --moe-cache-fit`）

![Strata vs llama.cpp](figures/engine_comparison.png)

| 配置 | prompt tokens | n | prefill tok/s | decode tok/s | 墙钟 s | 显存峰值 MiB | 可用 RAM 最小 MiB |
|---|---:|---:|---|---|---:|---:|---:|
| llama.cpp 32K / count | 30,021 | 3 | 581.1 ± 53.4 [519.6, 615.7] | 24.04 ± 0.58 [23.38, 24.49] | 62.7 ± 4.9 | 7522 | 305（min 30） |
| llama.cpp 32K / `--moe-cache-cpu-share 0.5` | 30,022 | 2 | 505.4 ± 60.8 | 13.08 ± 2.36 [11.41, 14.75] | 79.8 | 7402 | 57 |
| llama.cpp 256K / count | 240,008 | 2 | 162.6 ± 18.2 [149.7, 175.5] | 15.67 ± 1.05 [14.93, 16.42] | 1501.7 ± 165.1（1385–1618） | 7702 | 291（min 151） |

- `short` 稳态 decode：32K 25.56/26.69（首轮 17.01）；256K 28.50/28.37（首轮 17.72）。
- 32K fit 日志：`--moe-cache-mib 1042 --moe-cache-host-mib 21013 --moe-cache-cpu-share 0.00 -lm auto -t 12 -tb 12 -ub 2048`；警告 `tensor overrides to CPU are used with mmap enabled`、`failed to pin the MoE host cache, the rest of it is in pageable memory`。加载约 14 s。
- 256K fit 日志：`--moe-cache-mib 306 --moe-cache-host-mib 21447 --moe-cache-cpu-share 0.00 -lm auto -t 12 -tb 12 -ub 512`；另有 `MoE cache budget is too small for 1/2 layers, they are not cached` 警告。加载约 12.5 s。
- 256K 时 host cache 无法 pin、mmap 回退、显存专家 cache 只剩 306 MiB：~240K prompt 预填仅 ~163 tok/s，单轮 23–27 分钟，运行期间可用 RAM 只剩 151–431 MiB（32K 时最低 30 MiB）。
- **口径提醒**：本表 llama.cpp 行的 256 tokens 实际全是 `reasoning_content`（见 §2.2）；Strata 组是直接回答。速度是 token 吞吐比较，质量不可比。
- 方案级差距（Strata IQ2_XS int8 ÷ llama UD-Q2_K_XL）：32K prefill 1.96× / decode 1.46×；256K prefill 6.10× / decode 1.80×。权重体积不同（28.95 GiB vs 38.33 GB），不能当作纯引擎差异。

## 9. 结果 5：同权重纯引擎对照（llama.cpp b13815 直载 GSQ-RCO-IQ2_XS，32K ctx）

llama.cpp b13815 **可以加载**与 Strata 相同的 `GSQ-RCO-IQ2_XS.gguf` 文件，11.6 s 就绪。

| 配置 | prompt tokens | n | prefill tok/s | decode tok/s | 显存峰值 MiB | 备注 |
|---|---:|---:|---|---:|---:|---|
| llama.cpp + IQ2_XS，自动 fit（moe-cache 1786 / host 19525 / ub 4096） | short ~46 | 3 | – | 稳态 38.18 / 39.69（首轮 22.68） | 7385 | 短 prompt 比 Strata 还快；但 256 tokens 全是 reasoning |
| 同上 | ~30K | 1（+2 次重试） | – | – | 7725 | **CUDA OOM 崩溃**：`CUDA error: out of memory ... cuMemSetAccess(start_ptr, reserve_size, &access, 1)`；进程退出，后续请求 connection reset/refused（JSONL 记录 3 条错误行） |
| llama.cpp + IQ2_XS，保守参数（`--moe-cache-mib 512 --moe-cache-host-mib 17000 -ub 512 -b 512 -fitt 256`） | 30,022 | 2 | 217.5 ± 1.3 [216.6, 218.4] | 30.36 ± 0.81 [29.79, 30.93] | 4421 | 可跑完；short 稳态 33.56/35.69（首轮 20.88）；墙钟 146.4 s |

- 同权重 32K（均 ~30K prompt）：Strata prefill 1139.7 vs llama.cpp 217.5（**5.24×**），decode 35.17 vs 30.36（**1.16×**）。
- 说明：llama.cpp 自动 fit 在短 prompt 上 decode 38–40 tok/s，说明其显存充足时生成并不慢；但在 30K prompt 的真实显存需求下该自动配置 OOM（`-ub 4096` + `moe-cache 1786 MiB`）。保守配置牺牲 UB 并行度与显存 cache 换取稳定性，prefill 降到 217 tok/s。**这是本机、该 build、该参数下的观察，不是对 llama.cpp 的一般性缺陷断言。**
- 未做 llama.cpp+IQ2_XS 的 256K 纯引擎组（时间与 OOM 风险）。

## 10. 结论与选型

1. **256K 达标且余量很大**：Strata + IQ2_XS 全阶梯 decode 28–35 tok/s（目标 5 tok/s 的 5.6–7 倍）；240K prompt 一次 prefill 约 4.2 分钟（int8 KV）。
2. **默认推荐**：Strata 0.2.47 + `GSQ-RCO-IQ2_XS` + `--kv int8` + `--effort off` + `--drafting off --vision off`。
3. **decode 优先可选 `--kv q4_0`**（+16% decode），代价是 prefill −19%、整轮更久；其召回质量未测。
4. **Strata 的优势随上下文增长放大**（方案级 1.96×/1.46× → 6.10×/1.80×；同权重 32K 5.24×/1.16×）：机制上 Strata 把 25.25 GiB 专家按显存池（963–1289 槽）+ pinned RAM（12.6–16.9 GiB）分层放置，并在 256K 时以 host-RAM streamed DSA KV 运行；llama.cpp 的 MoE host cache 无法 pin、256K 时显存专家 cache 仅 306 MiB。
5. **不推荐**：llama.cpp + UD-Q2_K_XL 作为 256K 主力（23–27 分钟/240K 预填）；`--moe-cache-cpu-share 0.5`（decode −46%）；ssdamn（8GB 官方标注 too small，未测）。

## 11. 复现

> 以下命令在 Windows 上测试；路径请换成本机路径。`python` 指你的 Python 3（本项目脚本只用标准库；`make_figures.py` 额外需要 matplotlib）。

### 11.1 校验本包（不需要模型）

```powershell
cd <this repo>
python summarize.py --check     # 重算并断言 README/REPORT 引用的关键数字
python make_figures.py          # 可选：重画 figures/*.png（需要 matplotlib）
```

### 11.2 Strata 阶梯（示例：32K）

```powershell
<strata-home>\terminal-0.1.99\bin\strata.cmd launch `
  --model-path "<models>\mistral5-nano\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf" `
  --context 32768 --kv int8 --vision off --drafting off --effort off --port 8080 --no-tui
# 阶梯: --context 65536 / 131072 / 262144；KV 消融: --kv q4_0；停止: strata.cmd launch --stop

python bench_mistral5.py --engine strata --base-url http://127.0.0.1:8080 `
  --model nemochonk-custom-nemochonk-nano-95b-a7b-preview-gsq-rco `
  --task short --trials 3 --max-tokens 256 --label strata_32k_short --out data\rerun\strata_32k.jsonl
python bench_mistral5.py --engine strata --base-url http://127.0.0.1:8080 `
  --model nemochonk-custom-nemochonk-nano-95b-a7b-preview-gsq-rco `
  --task count --target-tokens 30000 --trials 3 --max-tokens 256 --label strata_32k_count --out data\rerun\strata_32k.jsonl
```

目标 token：32K→30000、64K→60000、128K→120000、256K→240000。`/v1/models` 返回的 model id 可能随版本/别名不同，用 `--base-url ...` 与 `--model` 以实际为准（省略 `--model` 时脚本会取 `/v1/models` 的第一个 id）。

### 11.3 四点召回（在 256K int8 服务上）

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
# 256K: -c 262144；cpu-share 消融: 加 --moe-cache-cpu-share 0.5
# 同权重: -m ...GSQ-RCO-IQ2_XS.gguf；自动 fit 即上面的 --moe-cache-fit；
# 保守组: 用 --moe-cache-mib 512 --moe-cache-host-mib 17000 -ub 512 -b 512 -fitt 256 替换 --moe-cache-fit

python bench_mistral5.py --engine llamacpp --base-url http://127.0.0.1:8085 --model mistral5 `
  --task count --target-tokens 30000 --trials 3 --max-tokens 256 --label llama_32k_count --out data\rerun\llama_32k.jsonl
```

**注意**：本次 llama.cpp 运行中 `--reasoning off` 未能阻止 reasoning 输出（见 §2.2）。做对齐复现时，先发一条小请求检查响应里是否有 `reasoning_content`，必要时加 `--no-reasoning-preserve` 或 `--reasoning-budget 0`，并在比对表中如实标注。

### 11.5 一键脚本

`run_all.ps1` 是 Strata 侧的便利编排脚本（启动/停止 Strata、跑 short/count、可选 recall 与 256K q4_0 KV 消融）；llama.cpp 不在自动化内，按 §11.4 手工执行。该脚本本次只用 `-CheckOnly` 与 `-DryRun` 验证过，没有端到端实跑；`-DryRun` 只打印命令，`-CheckOnly` 等价于 `python summarize.py --check` + 脚本语法检查。手工复现请以 §11.1–11.4 为准。

## 12. 文件清单

```
README.md / README.zh-CN.md      本包的入口与头条结果
REPORT.md / REPORT.zh-CN.md      完整报告（英文 / 中文）
bench_mistral5.py                Strata / llama.cpp 双引擎 count & short 基准
bench_mistral5_recall.py         四点精确细节召回基准（改造自 Qwen4 budget-recall）
summarize.py                     从 data/*.jsonl 重算表格；--check 断言头条数字
make_figures.py                  重画 figures/*.png（需要 matplotlib）
run_all.ps1                      便利编排（DryRun / CheckOnly / 实跑）
data/*.jsonl                     原始逐轮数据（11 个文件）
data/summary.csv                 汇总表（由 summarize.py 生成）
data/recall_summary.csv          召回归总表
data/engine_logs/*.log           引擎关键日志摘录（已脱敏：%USERPROFILE%、GPU UUID 已隐去）
data/README.md                   数据字典
figures/*.png                    2 张图
```

## 13. 局限

- **样本小**：count 主对比每档 2–3 轮；recall 每档 4 seeds；llama.cpp 256K 仅 2 轮且单轮 23–27 分钟。没有置信区间意义上的普适结论。
- **单机单次**：Lecoo Bellator 一台机器、一次会话、测完即停；温控/后台负载/驱动版本都可能影响数字。
- **思考口径**：见 §2.2；llama.cpp 组是 reasoning token 吞吐，不能当作关思考作答的质量或内容比较。Strata 组为直接回答。
- **权重差异**：方案级对比 IQ2_XS（28.95 GiB）vs UD-Q2_K_XL（38.33 GB）；同权重对照只做了 32K 的保守 fit，且在 llama.cpp 上仍是 reasoning 输出。
- **召回范围**：只测了 Strata + IQ2_XS + int8 KV，120K/240K，well-cued 任务、贪心、n=4。未测 q4_0 KV、未测 llama.cpp、未测间接引用/多跳任务、未测多轮对话。
- **`expert_hit_rate`**：引擎自报，语义未源码级确认。
- **冷/稳态**：冷仅指「服务重启后第一个请求」；没有做「首次冷盘 / 二次热盘」独立分档。
- **llama.cpp 自动 fit OOM**：本机该 build（b13815）、该组参数下的现象；保守参数可运行。不应外推为一般缺陷。
- 未测试：IQ2_XXS 等更小量化、MTP/DMTP 草稿头、`--drafting on`、`--tune` 自动调优、reasoning on 模式。
