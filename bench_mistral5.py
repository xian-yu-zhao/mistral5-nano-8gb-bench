r"""Controlled Mistral 5 Nano (NemoChonk 95B-A7B) benchmark: Strata vs llama.cpp.

Stdlib only. Same idea as bench_qwen4_ab.py but with tokenizer-calibrated prompt
lengths (NemoChonk has a 262K vocab; fixed hex-block counts do not transfer).

Usage (see REPORT.md section 11 for the full command set):
  python bench_mistral5.py --engine strata --base-url http://127.0.0.1:8080 \
      --model nemochonk-custom-nemochonk-nano-95b-a7b-preview-gsq-rco \
      --task count --target-tokens 30000 --trials 3 --max-tokens 256 \
      --out data\mistral5_ab_strata_32k.jsonl --label strata_32k_count

Prompts:
  count : hex dump + "list integers 1..400"  (same task as Qwen4 A/B)
  short : minimal instruction (~25 tokens), measures pure decode speed
"""
import argparse
import ctypes
import json
import os
import random
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid

HEADERS = {
    "count": (
        "Read the following hex dump carefully, then list the integers from 1 to 400, "
        "one per line, with no other text.\n\n"
    ),
    "code": (
        "Read the following hex dump, then write a complete Python program that "
        "implements a command-line calculator with add, subtract, multiply and divide, "
        "including input validation and a main loop. Output only code.\n\n"
    ),
    "short": "Reply with the integers from 1 to 400, one per line, with no other text.\n\n",
}


class MemStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def avail_ram_mib():
    try:
        m = MemStatus()
        m.dwLength = ctypes.sizeof(MemStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return int(m.ullAvailPhys // (1024 * 1024))
    except Exception:
        pass
    return None


def vram_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            timeout=5,
        )
        return int(out.decode().strip().splitlines()[0])
    except Exception:
        return None


class Sampler(threading.Thread):
    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval = interval
        self.vram = []
        self.ram = []
        self.stop_event = threading.Event()

    def run(self):
        while not self.stop_event.is_set():
            v = vram_used_mib()
            if v is not None:
                self.vram.append(v)
            r = avail_ram_mib()
            if r is not None:
                self.ram.append(r)
            self.stop_event.wait(self.interval)


def post_json(url, payload, timeout):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def count_tokens(base_url, engine, text):
    """Return token count for text using the engine's own tokenizer."""
    base = base_url.rstrip("/")
    if engine == "strata":
        r = post_json(base + "/tokenize", {"prompt": text, "add_special_tokens": False}, 300)
        if r.get("count") is not None:
            return int(r["count"])
        return len(r.get("tokens") or [])
    # llama.cpp: /tokenize expects {"content": ...}
    r = post_json(base + "/tokenize", {"content": text}, 300)
    return len(r.get("tokens") or [])


def hex_body(n_blocks):
    rnd = random.Random(7)
    return " ".join("%08x" % rnd.getrandbits(32) for _ in range(n_blocks))


def build_prompt(run_id, task, n_blocks, body):
    head = "Run id %s. %s" % (run_id, HEADERS[task])
    if task == "short":
        return head
    return head + body(n_blocks)


def calibrate_blocks(base_url, engine, task, target_tokens):
    """Pick hex block count so the tokenized prompt is close to target_tokens."""
    probe_blocks = 200
    run_id = "calib0000000"
    t0 = count_tokens(base_url, engine, build_prompt(run_id, task, 0, hex_body))
    t1 = count_tokens(base_url, engine, build_prompt(run_id, task, probe_blocks, hex_body))
    tpb = (t1 - t0) / float(probe_blocks)
    if tpb <= 0:
        raise SystemExit("tokenizer returned non-positive tokens/block: t0=%s t1=%s" % (t0, t1))
    n = int(round((target_tokens - t0) / tpb))
    n = max(1, n)
    # one refinement if linear estimate is off
    actual = count_tokens(base_url, engine, build_prompt(run_id, task, n, hex_body))
    if abs(actual - target_tokens) > 0.01 * target_tokens and actual > t0:
        n = int(round((target_tokens - t0) / ((actual - t0) / float(n))))
        n = max(1, n)
    return n


def fetch_strata_request(base_url, seen_ids, start_wall):
    """Find the newest finished request in /metrics that started during this trial."""
    metrics_url = base_url.rstrip("/") + "/metrics"
    for _ in range(12):
        try:
            m = get_json(metrics_url, 30)
        except Exception:
            time.sleep(0.5)
            continue
        reqs = m.get("requests") or []
        cands = [
            r for r in reqs
            if r.get("id") not in seen_ids and (r.get("time") or 0) >= start_wall - 5
        ]
        if cands:
            r = max(cands, key=lambda x: x.get("time") or 0)
            seen_ids.add(r.get("id"))
            return r, m
        time.sleep(0.5)
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["strata", "llamacpp"], required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--task", choices=sorted(HEADERS), default="count")
    ap.add_argument("--target-tokens", type=int, default=30000)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--fixed-run-id", default="", help="reuse a fixed run id (prefix-cache probe)")
    ap.add_argument("--dump-prompt", default="", help="optional path to write the (first) prompt")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.model:
        model = args.model
    else:
        try:
            models = get_json(args.base_url.rstrip("/") + "/v1/models")
            model = models["data"][0]["id"]
        except Exception:
            model = "mistral5"

    n_blocks = 0
    if args.task != "short":
        n_blocks = calibrate_blocks(args.base_url, args.engine, args.task, args.target_tokens)
        cal = count_tokens(
            args.base_url, args.engine,
            build_prompt("calib0000000", args.task, n_blocks, hex_body),
        )
        print(json.dumps({"calibration": {"task": args.task, "blocks": n_blocks,
                                          "tokens": cal, "target": args.target_tokens}}), flush=True)
        if args.dump_prompt:
            with open(args.dump_prompt, "w", encoding="utf-8") as f:
                f.write(build_prompt("calib0000000", args.task, n_blocks, hex_body))

    body = hex_body
    seen_ids = set()
    rows = []
    for trial in range(1, args.trials + 1):
        run_id = args.fixed_run_id or uuid.uuid4().hex[:12]
        prompt = build_prompt(run_id, args.task, n_blocks, body)
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "stream": False,
        }
        if args.engine == "llamacpp":
            payload["ignore_eos"] = True

        sampler = Sampler()
        sampler.start()
        start_wall = time.time()
        t0 = time.time()
        err = None
        resp = None
        try:
            try:
                resp = post_json(args.base_url.rstrip("/") + "/v1/chat/completions", payload, args.timeout)
            except urllib.error.HTTPError as e:
                detail = ""
                try:
                    detail = e.read().decode("utf-8", "replace")[:500]
                except Exception:
                    pass
                # strata may reject unknown fields; retry once without ignore_eos variants
                if e.code == 400 and "ignore_eos" in detail:
                    resp = post_json(args.base_url.rstrip("/") + "/v1/chat/completions", payload, args.timeout)
                else:
                    raise RuntimeError("HTTP %s: %s" % (e.code, detail))
        except Exception as e:
            err = repr(e)
        wall = time.time() - t0
        sampler.stop_event.set()
        sampler.join(timeout=3)

        row = {
            "engine": args.engine,
            "label": args.label,
            "task": args.task,
            "trial": trial,
            "run_id": run_id,
            "wall_s": round(wall, 2),
            "vram_peak_mib": max(sampler.vram) if sampler.vram else None,
            "vram_min_mib": min(sampler.vram) if sampler.vram else None,
            "ram_avail_min_mib": min(sampler.ram) if sampler.ram else None,
            "ram_avail_last_mib": sampler.ram[-1] if sampler.ram else None,
            "target_tokens": args.target_tokens,
            "hex_blocks": n_blocks,
            "error": err,
        }
        if resp is not None:
            usage = resp.get("usage") or {}
            timings = resp.get("timings") or {}
            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            row["finish_reason"] = choice.get("finish_reason")
            row["prompt_tokens"] = usage.get("prompt_tokens")
            row["completion_tokens"] = usage.get("completion_tokens")
            row["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            row["content_chars"] = len(msg.get("content") or "")
            row["reasoning_chars"] = len(msg.get("reasoning_content") or "")
            row["content_head"] = (msg.get("content") or "")[:200]
            row["timings"] = {
                k: timings.get(k) for k in (
                    "cache_n", "prompt_n", "prompt_ms", "prompt_per_second",
                    "predicted_n", "predicted_ms", "predicted_per_second",
                    "draft_n", "draft_n_accepted")
            }
            row["prefill_tps"] = timings.get("prompt_per_second")
            row["decode_tps"] = timings.get("predicted_per_second")
            if args.engine == "strata":
                mreq, metrics = fetch_strata_request(args.base_url, seen_ids, start_wall)
                if mreq:
                    row["strata"] = {
                        k: mreq.get(k) for k in (
                            "id", "time", "duration_s", "finish", "prompt_tokens", "reused",
                            "output_tokens", "prompt_ms", "decode_ms", "decode_tok_s",
                            "hit_rate", "pcie_share", "drafts_offered", "drafts_accepted")
                    }
                    nm = mreq.get("nemochonk") or {}
                    row["strata"]["nemochonk"] = nm
                    row["expert_hit_rate"] = nm.get("expert_hit_rate")
                if metrics:
                    hw = metrics.get("hardware") or {}
                    row["strata_hw"] = {
                        k: hw.get(k) for k in ("gpu_mem_used", "ram_used", "ram_total", "gpu_util", "gpu_temp")
                    }
                    eng = metrics.get("engine") or {}
                    row["strata_engine"] = {
                        k: eng.get(k) for k in ("expert_slots", "experts", "expert_cache_mib", "mtp", "prefix_cache", "drafting")
                    }
        rows.append(row)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({
            "label": args.label, "task": args.task, "trial": trial,
            "prompt_tokens": row.get("prompt_tokens"),
            "completion_tokens": row.get("completion_tokens"),
            "finish_reason": row.get("finish_reason"),
            "prefill_tps": row.get("prefill_tps"),
            "decode_tps": row.get("decode_tps"),
            "expert_hit_rate": row.get("expert_hit_rate"),
            "wall_s": row["wall_s"],
            "vram_peak_mib": row["vram_peak_mib"],
            "ram_avail_min_mib": row["ram_avail_min_mib"],
            "error": err,
        }, ensure_ascii=False), flush=True)

    print("\n=== summary (%s / %s / %s) ===" % (args.label, args.task, args.engine))
    for key in ("prompt_tokens", "completion_tokens", "prefill_tps", "decode_tps",
                "expert_hit_rate", "wall_s", "vram_peak_mib", "ram_avail_min_mib"):
        vals = [r.get(key) for r in rows if r.get(key) is not None]
        if vals:
            import statistics
            print("%-18s n=%d mean=%.2f min=%.2f max=%.2f" % (
                key, len(vals), statistics.mean(vals), min(vals), max(vals)))


if __name__ == "__main__":
    main()
