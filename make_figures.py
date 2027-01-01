#!/usr/bin/env python3
"""Regenerate the PNG figures from data/*.jsonl (requires matplotlib).

Usage: python make_figures.py
"""
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from summarize import load_rows  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def mean_of(rows, label, key):
    vals = [r[key] for r in rows if r.get("label") == label and not r.get("error") and r.get(key) is not None]
    return st.mean(vals)


def main():
    data_dir = os.path.join(HERE, "data")
    fig_dir = os.path.join(HERE, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    rows = load_rows(data_dir)

    # --- Figure 1: Strata context ladder ---
    labels = ["strata_32k_count", "strata_64k_count", "strata_128k_count", "strata_256k_count"]
    xt = ["30K", "60K", "120K", "240K"]
    dec = [mean_of(rows, l, "decode_tps") for l in labels]
    pre = [mean_of(rows, l, "prefill_tps") for l in labels]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), dpi=150)
    ax = axes[0]
    ax.plot(xt, dec, marker="o", color="#2563eb", linewidth=2.2)
    for x, y in zip(xt, dec):
        ax.annotate("%.2f" % y, (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_ylim(0, 42)
    ax.set_xlabel("prompt tokens (hex-dump counting task)")
    ax.set_ylabel("decode tok/s")
    ax.set_title("Strata 0.2.47 + GSQ-RCO-IQ2_XS (int8 KV)\ndecode vs context")
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(xt, pre, marker="s", color="#059669", linewidth=2.2)
    for x, y in zip(xt, pre):
        ax.annotate("%.0f" % y, (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_ylim(0, 1300)
    ax.set_xlabel("prompt tokens (hex-dump counting task)")
    ax.set_ylabel("prefill tok/s")
    ax.set_title("Strata 0.2.47 + GSQ-RCO-IQ2_XS (int8 KV)\nprefill vs prompt length")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(fig_dir, "strata_context_ladder.png")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)

    # --- Figure 2: engine comparison ---
    clusters = [
        ("32K\n(plan level:\nIQ2_XS vs UD-Q2_K_XL)", [
            ("Strata int8", mean_of(rows, "strata_32k_count", "decode_tps"), mean_of(rows, "strata_32k_count", "prefill_tps"), "#2563eb"),
            ("llama.cpp UD-Q2_K_XL", mean_of(rows, "llama_32k_count", "decode_tps"), mean_of(rows, "llama_32k_count", "prefill_tps"), "#f59e0b"),
        ]),
        ("256K\n(plan level)", [
            ("Strata int8", mean_of(rows, "strata_256k_count", "decode_tps"), mean_of(rows, "strata_256k_count", "prefill_tps"), "#2563eb"),
            ("Strata q4_0 KV", mean_of(rows, "strata_256k_kvq4_count", "decode_tps"), mean_of(rows, "strata_256k_kvq4_count", "prefill_tps"), "#60a5fa"),
            ("llama.cpp UD-Q2_K_XL", mean_of(rows, "llama_256k_count", "decode_tps"), mean_of(rows, "llama_256k_count", "prefill_tps"), "#f59e0b"),
        ]),
        ("32K same weights\n(GSQ-RCO-IQ2_XS)", [
            ("Strata int8", mean_of(rows, "strata_32k_count", "decode_tps"), mean_of(rows, "strata_32k_count", "prefill_tps"), "#2563eb"),
            ("llama.cpp IQ2_XS\n(safe fit)", mean_of(rows, "llama_iq2xs_32k_safe_count", "decode_tps"), mean_of(rows, "llama_iq2xs_32k_safe_count", "prefill_tps"), "#ef4444"),
        ]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), dpi=150)
    for ax, metric_idx, ylabel, ymin, ylim in ((axes[0], 1, "decode tok/s", 0, 42), (axes[1], 2, "prefill tok/s", 0, 1300)):
        x = 0
        xticks, xticklabels = [], []
        for ci, (cname, bars) in enumerate(clusters):
            start = x
            for name, dec_v, pre_v, color in bars:
                v = dec_v if metric_idx == 1 else pre_v
                ax.bar(x, v, width=0.78, color=color)
                ax.annotate("%.1f" % v if metric_idx == 2 and v >= 100 else "%.2f" % v if metric_idx == 1 else "%.1f" % v,
                            (x, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.5)
                x += 1
            xticks.append((start + x - 1) / 2.0)
            xticklabels.append(cname)
            x += 0.8
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels, fontsize=8)
        ax.set_ylim(ymin, ylim)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
    from matplotlib.patches import Patch
    handles = [Patch(color="#2563eb", label="Strata int8 KV"), Patch(color="#60a5fa", label="Strata q4_0 KV"),
               Patch(color="#f59e0b", label="llama.cpp + UD-Q2_K_XL"), Patch(color="#ef4444", label="llama.cpp + IQ2_XS (safe fit)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Strata 0.2.47 vs llama.cpp b13815: counting task, 256 generated tokens, effort off, temp 0", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = os.path.join(fig_dir, "engine_comparison.png")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
