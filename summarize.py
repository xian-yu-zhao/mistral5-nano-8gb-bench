#!/usr/bin/env python3
"""Recompute summary tables for the Mistral 5 Nano 8GB benchmark from data/*.jsonl.

Usage:
  python summarize.py                 # print markdown tables, write data/summary.csv + data/recall_summary.csv
  python summarize.py --check         # verify the numbers quoted in README/REPORT (exit 1 on mismatch)

Stdlib only.
"""
import argparse
import csv
import glob
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

ORDER = [
    "strata_32k_short", "strata_32k_count",
    "strata_64k_short", "strata_64k_count",
    "strata_128k_short", "strata_128k_count",
    "strata_256k_short", "strata_256k_count",
    "strata_256k_kvq4_short", "strata_256k_kvq4_count",
    "llama_32k_short", "llama_32k_count", "llama_32k_cs05_count",
    "llama_256k_short", "llama_256k_count",
    "llama_iq2xs_32k_short", "llama_iq2xs_32k_count",
    "llama_iq2xs_32k_safe_short", "llama_iq2xs_32k_safe_count",
]


def load_rows(data_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.jsonl"))):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                r = json.loads(line)
                r["_file"] = os.path.basename(path)
                rows.append(r)
    return rows


def mean_sd(vals):
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return None, None, None, None
    m = st.mean(vals)
    sd = st.stdev(vals) if len(vals) > 1 else 0.0
    return m, sd, min(vals), max(vals)


def fmt(m, sd, nd=2):
    if m is None:
        return "-"
    return ("%." + str(nd) + "f +/- %." + str(nd) + "f") % (m, sd)


def perf_groups(rows):
    groups = {}
    for r in rows:
        if "seed" in r and "arm" in r:
            continue
        key = (r.get("label"), r.get("task"))
        groups.setdefault(key, []).append(r)
    def sort_key(k):
        lab = k[0] or ""
        if lab in ORDER:
            return (0, ORDER.index(lab))
        return (1, lab)
    return sorted(groups.items(), key=lambda kv: sort_key(kv[0]))


def summarize_perf(rows):
    out = []
    for (label, task), g in perf_groups(rows):
        ok = [r for r in g if not r.get("error")]
        err = len(g) - len(ok)
        pm, ps, pmin, pmax = mean_sd(r.get("prefill_tps") for r in ok)
        dm, ds, dmin, dmax = mean_sd(r.get("decode_tps") for r in ok)
        hm, _, _, _ = mean_sd(r.get("expert_hit_rate") for r in ok)
        wm, _, _, _ = mean_sd(r.get("wall_s") for r in ok)
        vm, _, _, _ = mean_sd(r.get("vram_peak_mib") for r in ok)
        rm, _, _, _ = mean_sd(r.get("ram_avail_min_mib") for r in ok)
        ptm, _, _, _ = mean_sd(r.get("prompt_tokens") for r in ok)
        out.append({
            "label": label, "engine": g[0].get("engine"), "task": task,
            "n_total": len(g), "n_ok": len(ok), "n_err": err,
            "prompt_tokens_mean": None if ptm is None else round(ptm, 1),
            "prefill_mean": pm, "prefill_sd": ps, "prefill_min": pmin, "prefill_max": pmax,
            "decode_mean": dm, "decode_sd": ds, "decode_min": dmin, "decode_max": dmax,
            "expert_hit_mean": hm,
            "wall_mean": wm,
            "vram_peak_mean": vm,
            "ram_avail_min_min": rm,
            "labels_label": label, "task_label": task,
        })
    return out


def recall_rows(rows):
    return [r for r in rows if "seed" in r and "arm" in r]


def summarize_recall(rows):
    rrows = recall_rows(rows)
    arms = {}
    for r in rrows:
        arms.setdefault(r.get("arm"), []).append(r)
    out = []
    for arm in ("strata_256kctx_120k", "strata_256kctx_240k"):
        g = arms.get(arm, [])
        if not g:
            continue
        ok = [r for r in g if not r.get("error")]
        pm, _, pmin, pmax = mean_sd(r.get("prompt_tokens") for r in ok)
        cm, _, cmin, cmax = mean_sd(r.get("completion_tokens") for r in ok)
        wm, _, wmin, wmax = mean_sd(r.get("wall_s") for r in ok)
        out.append({
            "arm": arm, "seeds": len(g), "n_ok": len(ok),
            "literal_all": sum(1 for r in ok if r.get("n_hits") == 4),
            "functional_all": sum(1 for r in ok if r.get("functional_all")),
            "prompt_tokens_mean": pm, "prompt_tokens_min": pmin, "prompt_tokens_max": pmax,
            "completion_tokens_mean": cm, "completion_tokens_min": cmin, "completion_tokens_max": cmax,
            "wall_mean": wm, "wall_min": wmin, "wall_max": wmax,
        })
    return out


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def print_markdown(perf, recall):
    print("| label | task | n_ok | prompt tokens | prefill tok/s | decode tok/s | expert_hit | wall s | VRAM peak MiB | RAM avail min MiB |")
    print("|---|---|---:|---:|---|---|---:|---:|---:|---:|")
    for r in perf:
        print("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (
            r["label"], r["task"], r["n_ok"],
            "-" if r["prompt_tokens_mean"] is None else "%.0f" % r["prompt_tokens_mean"],
            fmt(r["prefill_mean"], r["prefill_sd"], 1) if r["task"] != "short" else "-",
            fmt(r["decode_mean"], r["decode_sd"], 2),
            "-" if r["expert_hit_mean"] is None else "%.2f" % r["expert_hit_mean"],
            "-" if r["wall_mean"] is None else "%.1f" % r["wall_mean"],
            "-" if r["vram_peak_mean"] is None else "%.0f" % r["vram_peak_mean"],
            "-" if r["ram_avail_min_min"] is None else "%.0f" % r["ram_avail_min_min"],
        ))
    print()
    print("| recall arm | seeds | literal 4/4 | functional all | prompt tokens (mean/min/max) | completion tokens (mean/min/max) | wall s (mean/min/max) |")
    print("|---|---:|---:|---:|---|---|---|")
    for r in recall:
        print("| %s | %d | %d/%d | %d/%d | %.0f / %.0f / %.0f | %.0f / %.0f / %.0f | %.1f / %.1f / %.1f |" % (
            r["arm"], r["seeds"], r["literal_all"], r["n_ok"], r["functional_all"], r["n_ok"],
            r["prompt_tokens_mean"], r["prompt_tokens_min"], r["prompt_tokens_max"],
            r["completion_tokens_mean"], r["completion_tokens_min"], r["completion_tokens_max"],
            r["wall_mean"], r["wall_min"], r["wall_max"]))


def run_checks(rows, perf, recall):
    """Assert the headline numbers quoted in README/REPORT."""
    by_label = {r["label"]: r for r in perf}
    failures = []

    def expect(label, field, want, tol):
        r = by_label.get(label)
        if r is None:
            failures.append("%s: missing" % label)
            return
        got = r[field]
        if got is None or abs(got - want) > tol:
            failures.append("%s.%s = %s, expected %s +/- %s" % (label, field, got, want, tol))

    expect("strata_32k_count", "decode_mean", 35.17, 0.01)
    expect("strata_32k_count", "prefill_mean", 1139.7, 0.1)
    expect("strata_64k_count", "decode_mean", 34.17, 0.01)
    expect("strata_64k_count", "prefill_mean", 1171.2, 0.1)
    expect("strata_128k_count", "decode_mean", 34.13, 0.01)
    expect("strata_128k_count", "prefill_mean", 1095.7, 0.1)
    expect("strata_256k_count", "decode_mean", 28.15, 0.01)
    expect("strata_256k_count", "prefill_mean", 992.2, 0.1)
    expect("strata_256k_kvq4_count", "decode_mean", 32.75, 0.01)
    expect("strata_256k_kvq4_count", "prefill_mean", 804.5, 0.1)
    expect("llama_32k_count", "decode_mean", 24.04, 0.01)
    expect("llama_32k_count", "prefill_mean", 581.1, 0.1)
    expect("llama_32k_cs05_count", "decode_mean", 13.08, 0.01)
    expect("llama_256k_count", "decode_mean", 15.67, 0.01)
    expect("llama_256k_count", "prefill_mean", 162.6, 0.1)
    expect("llama_iq2xs_32k_safe_count", "decode_mean", 30.36, 0.01)
    expect("llama_iq2xs_32k_safe_count", "prefill_mean", 217.5, 0.1)
    # the auto-fit IQ2_XS count attempt must be recorded as failed (CUDA OOM)
    auto = by_label.get("llama_iq2xs_32k_count")
    if auto is None or auto["n_ok"] != 0 or auto["n_err"] < 1:
        failures.append("llama_iq2xs_32k_count: expected all-error (CUDA OOM), got %s" % (auto,))
    # recall: 4 seeds at 120K and 4 seeds at 240K, every run 4/4 literal + functional
    rec = {r["arm"]: r for r in recall}
    for arm in ("strata_256kctx_120k", "strata_256kctx_240k"):
        r = rec.get(arm)
        if r is None:
            failures.append("recall %s: missing" % arm)
            continue
        if (r["seeds"], r["n_ok"], r["literal_all"], r["functional_all"]) != (4, 4, 4, 4):
            failures.append("recall %s: got %s" % (arm, r))
    n_rec = len(recall_rows(rows))
    if n_rec != 8:
        failures.append("recall rows: expected 8, got %d" % n_rec)
    return failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    data_dir = os.path.abspath(args.data_dir)
    rows = load_rows(data_dir)
    if not rows:
        print("no JSONL rows found under %s" % data_dir)
        return 1
    perf = summarize_perf(rows)
    recall = summarize_recall(rows)
    print_markdown(perf, recall)

    if not args.check:
        write_csv(os.path.join(data_dir, "summary.csv"), perf, list(perf[0].keys()))
        write_csv(os.path.join(data_dir, "recall_summary.csv"), recall, list(recall[0].keys()))
        print("\nwrote data/summary.csv, data/recall_summary.csv")
        return 0

    failures = run_checks(rows, perf, recall)
    if failures:
        print("\nCHECK FAILED (%d):" % len(failures))
        for f in failures:
            print("  - " + f)
        return 1
    print("\nCHECK OK: %d performance rows in %d groups, %d recall runs, %d error rows recorded" % (
        sum(r["n_total"] for r in perf), len(perf), len(recall_rows(rows)),
        sum(r["n_err"] for r in perf)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
