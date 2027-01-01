# 8GB 显存笔记本上的 Mistral 5 Nano：Strata 0.2.47 vs llama.cpp b13815（32K→256K 实测）

这是一个数据 + 配方型仓库：在 **RTX 5060 Laptop 8GB + 32GB RAM** 上运行并实测 **Mistral 5 Nano（NemoChonk-Nano-95B-A7B-Preview）**，对比 **Strata 0.2.47**（IQ2_XS，28.95 GiB）与 **llama.cpp b13815**（UD-Q2_K_XL，38.33 GB；另做同权重 IQ2_XS 的 32K 纯引擎对照），覆盖 32K→256K 上下文、KV 量化消融、长文四点召回；附逐轮原始 JSONL、基准脚本、脱敏引擎关键日志和 2 张图表。与同机型的 [qwen4-8gb-bench](https://github.com/xian-yu-zhao/qwen4-8gb-bench) 为同一系列。

详细报告：[REPORT.zh-CN.md](REPORT.zh-CN.md) · English report: [REPORT.md](REPORT.md) · English README: [README.md](README.md)

## 头条结果（稳态，计数任务，256 output tokens）

| 配置 | prompt tokens | n | prefill tok/s | decode tok/s | expert_hit_rate | 显存峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|
| Strata int8，32K ctx | 30,012 | 3 | **1139.7 ± 1.0** | **35.17 ± 0.29** | 0.27 | 7556 |
| Strata int8，64K ctx | 60,028 | 3 | 1171.2 ± 24.7 | 34.17 ± 0.81 | 0.20 | 7702 |
| Strata int8，128K ctx | 120,005 | 3 | 1095.7 ± 8.0 | 34.13 ± 0.60 | 0.12 | 7696 |
| Strata int8，256K ctx | 239,998 | 2 | 992.2 ± 2.8 | 28.15 ± 0.49 | 0.10 | 7150 |
| Strata **q4_0 KV**，256K ctx | 239,999 | 2 | 804.5 ± 12.2 | **32.75 ± 1.06** | 0.06 | 7720 |
| llama.cpp b13815 + UD-Q2_K_XL，32K ctx | 30,021 | 3 | 581.1 ± 53.4 | 24.04 ± 0.58 | – | 7522 |
| llama.cpp + UD-Q2_K_XL，256K ctx | 240,008 | 2 | 162.6 ± 18.2 | 15.67 ± 1.05 | – | 7702 |
| llama.cpp + **同权重 IQ2_XS**，32K ctx，保守 fit | 30,022 | 2 | 217.5 ± 1.3 | 30.36 ± 0.81 | – | 4421 |

- **256K 上下文在 8GB+32GB 上可跑，decode 远高于 5 tok/s 目标**：Strata 在约 240K prompt 下 decode 28.15 tok/s（int8 KV）/ 32.75 tok/s（q4_0 KV），240K prompt 一次 prefill 约 4.2 分钟（int8）。
- **KV 消融**：q4_0 KV 用 prefill −19% 换 decode +16%，整轮墙钟更长（306 vs 251 s）。256K int8 会触发 **streamed DSA KV**（262144 cells 放 pinned host RAM，最大 1.56 GiB + 8192 个 VRAM 热页 cells）；q4_0 则全 KV 弹性放显存，专家池更大（VRAM 1281 vs 963 槽；pinned RAM 16.85 vs 12.57 GiB）。
- **长文召回**：约 120K 与约 240K prompt、各 4 seeds，Strata **8/8 runs 全部 4/4 字面命中 + 功能测试全过**（4 个散落的精确代码细节，执行生成模块验证）。well-cued 任务、n=4，不是一般性的长上下文质量结论。
- **llama.cpp**：UD-Q2_K_XL 在 256K 时每 240K prompt prefill 需 23–27 分钟（162.6 tok/s），decode 15.67 tok/s；`--moe-cache-cpu-share 0.5` 让 decode 降到 13.08。**同一个 `GSQ-RCO-IQ2_XS` 文件也能被 llama.cpp b13815 加载**（自动 fit 下短 prompt 稳态 decode 38.2–39.7 tok/s，甚至快过 Strata），但自动 fit（`--moe-cache-mib 1786`、`-ub 4096`）在 30K prompt 时 **CUDA OOM 崩溃**；保守参数（`--moe-cache-mib 512 --moe-cache-host-mib 17000 -ub 512 -b 512 -fitt 256`）可跑，prefill 217.5 / decode 30.36 tok/s。
- **同权重 32K（~30K prompt）**：Strata prefill 1139.7 vs llama.cpp 217.5（**5.24×**），decode 35.17 vs 30.36（**1.16×**）。方案级（Strata IQ2_XS vs llama UD-Q2_K_XL）：32K 1.96× / 1.46×；256K 6.10× / 1.80×。

![Strata context ladder](figures/strata_context_ladder.png)

![Engine comparison](figures/engine_comparison.png)

## 引用数字前请先读

1. **llama.cpp 思考口径偏差**：Strata 用 `--effort off`，输出为直接回答（`reasoning_chars=0`）。llama.cpp 虽传了 `--reasoning off`，但**每轮仍输出 `reasoning_content`**（`reasoning_chars` 778–1147；256-token 预算下 256 tokens 全是思考，`content_chars` 多为 0）。所以它的 tok/s 只是**token 生成吞吐**，两组不是等价的「关思考作答」模式，内容/质量不可比。详见 [REPORT.zh-CN.md §2.2](REPORT.zh-CN.md#2-口径与已知偏差先读)。
2. **冷/稳态**：每次服务重启后的第一个请求为冷（`short` 的 trial 1；`short` 的 3 轮均值/±SD 含这一轮，正文引用的稳态只取后两轮）。`count` 组在 `short` 之后执行，属稳态，但每轮带唯一 run id、全量 prefill。
3. **方案级 vs 同权重**：IQ2_XS（28.95 GiB）与 UD-Q2_K_XL（38.33 GB）体积差约 25%；只有 32K 纯引擎组做到同权重。
4. **样本小、单机、单次**：count n=2–3；recall 每档 4 seeds；llama.cpp 256K n=2；一台 Lecoo Bellator（RTX 5060 Laptop 8GB、32GB DDR5-5600、Windows 11）；2026-12-31 测一次，未重跑。
5. **`expert_hit_rate`** 为引擎 `/metrics` 自报（hits/lookups），语义未在源码级确认；只作引擎自报指标看。
6. **范围**：单轮、贪心、`temperature=0`；召回只在 Strata + IQ2_XS + int8 KV 上测；q4_0 KV 与 llama.cpp 的召回未测；ssdamn 未测（官方文档称 8GB 卡太小）。

## 硬件与软件

| 项目 | 值 |
|---|---|
| 笔记本 | Lecoo Bellator |
| CPU | Core Ultra 7 251HX（18C/18T） |
| GPU | RTX 5060 Laptop 8 GB（sm_120），驱动 621.47，`nvidia-smi` 报 8151 MiB |
| 内存 | 32 GB DDR5-5600（可用 31.7 GiB） |
| 系统 | Windows 11 build 26300 |
| 模型 | NemoChonk-Nano-95B-A7B-Preview（Mistral 5 Nano），95B 总参 / 7B 激活 MoE |
| Strata | release 0.2.47（engine 0.1.99，Windows x86_64 CUDA 13.5） |
| Strata 权重 | [ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) → `GSQ-RCO-IQ2_XS`（28.95 GiB） |
| llama.cpp | build b13815（Windows CUDA 13.5），`-cmoe --moe-cache-fit` 系列参数 |
| llama.cpp 权重 | `UD-Q2_K_XL`（38.33 GB，38,325,811,744 字节，Unsloth 动态量化）与同一份 `GSQ-RCO-IQ2_XS.gguf`（纯引擎 32K 组） |
| Prompt / 采样 | 用各自 `/tokenize` 校准的 hex-dump 计数任务（约 30K/60K/120K/240K prompt tokens）、`max_tokens=256`、`temperature=0`、`stream=false`；每条 prompt 以唯一 `Run id` 开头 |
| 清场 | 测前停掉两个空闲本地模型服务（8081/8083）→ 可用 RAM 24.21 GiB、显存约 1 GiB；测后已恢复 |

参考链接：Strata release — https://github.com/Niko1221/Strata/releases/tag/v0.2.47 ；NemoChonk 架构说明 — https://github.com/turbo-tan/tqllm/blob/main/docs/models/nemochonk.md ；同机上一组实验 — https://github.com/xian-yu-zhao/qwen4-8gb-bench

## 仓库内容

| 路径 | 内容 |
|---|---|
| `REPORT.zh-CN.md`、`REPORT.md` | 完整报告：方法、全部表格、日志证据、复现命令、局限（中文 / 英文） |
| `bench_mistral5.py` | Strata / llama.cpp 双引擎基准（count & short、tokenize 校准、显存/RAM 采样、Strata `/metrics`），仅标准库 |
| `bench_mistral5_recall.py` | 四点精确细节召回基准（改造自 Qwen4 budget-recall，增加 Strata 支持与 `--target-tokens`） |
| `summarize.py` | 重算 `data/summary.csv` 与 `data/recall_summary.csv`，`--check` 断言头条数字 |
| `make_figures.py` | 重画 `figures/*.png`（需要 matplotlib；其他脚本仅标准库） |
| `run_all.ps1` | **Strata** 阶梯的便利编排（可选 `-IncludeKVQ4` / `-IncludeRecall`）：`-CheckOnly`、`-DryRun`（只打印命令）或实跑（本次只验证了 CheckOnly/DryRun；llama.cpp 未纳入自动化，见报告 §11.4） |
| `data/*.jsonl` | 逐轮原始数据：19 组共 52 条性能行（其中 3 条为 llama.cpp 自动 fit OOM 错误行）+ 8 条召回行 |
| `data/engine_logs/*.log` | 脱敏关键日志摘录：Strata 放置/KV/PLAN 行，llama.cpp fit/pin/加载/OOM 行 |
| `data/summary.csv`、`data/recall_summary.csv` | 生成的汇总表 |
| `data/README.md` | 数据字典与脱敏说明 |
| `figures/*.png` | 2 张图：Strata 上下文阶梯、引擎对比 |
| `LICENSE` | 代码 MIT；数据/文档 CC BY 4.0 |

## 校验 / 复现

```powershell
# 不需要模型：从 data/*.jsonl 重算并断言头条数字
python summarize.py --check

# 可选：重画图表（需要 matplotlib）
python make_figures.py
```

重跑基准请按 [REPORT.zh-CN.md §11](REPORT.zh-CN.md#11-复现)（或英文版 §11）：启动 Strata（`strata launch ...`）→ 跑 `bench_mistral5.py`，`--context` 依次 32768/65536/131072/262144，KV 消融改 `--kv q4_0`；再跑 `bench_mistral5_recall.py`。llama.cpp 侧以 `-cmoe --moe-cache-fit` 启动 `llama-server.exe`，客户端用同一脚本加 `--engine llamacpp`。`run_all.ps1` 把 Strata 侧的步骤包成了编排脚本（llama.cpp 仍需手工按 §11.4 执行）。

## 许可与引用

- 代码 MIT（`LICENSE`）；数据、日志摘录、图表与文档 CC BY 4.0。
- 建议引用："Mistral 5 Nano 8GB+32GB Strata vs llama.cpp benchmark (2026-12-31), https://github.com/xian-yu-zhao/mistral5-nano-8gb-bench, CC BY 4.0."
- 这是单机独立实测；引擎/模型名称与版本归各自作者所有，本仓库不再分发任何模型权重或引擎二进制。
