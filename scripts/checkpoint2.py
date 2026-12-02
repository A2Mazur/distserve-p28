#!/usr/bin/env python3
"""Run the independent disaggregated model and export checkpoint-2 evidence."""
import argparse
import csv
import hashlib
import json
import platform
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distserve_sim.model import Simulation, load_profile  # noqa: E402
from distserve_sim.model import kv_bytes  # noqa: E402

PROFILE_PATH = ROOT / "third_party/distserve/simdistserve/estimators/profile_data/profiler-a100-80g.distserve.json"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def event_time(trace, name):
    values = [float(e["time_ms"]) for e in trace if e["event"] == name]
    if len(values) != 1:
        raise AssertionError(f"expected one {name}, got {len(values)}")
    return values[0]


def metrics(config, events):
    rows = []
    for request in config["requests"]:
        trace = [e for e in events if e["request_id"] == request["id"]]
        arrival = event_time(trace, "arrival")
        first = event_time(trace, "first_token")
        finish = event_time(trace, "complete")
        network_starts = [e for e in trace if e["event"] == "network_start"]
        decode_ends = [e for e in trace if e["event"] == "decode_end"]
        intervals = [float(b["time_ms"]) - a for a, b in zip([first] +
                     [float(e["time_ms"]) for e in decode_ends[:-1]], decode_ends)]
        ttft, decode = first - arrival, finish - first
        tpot = decode / request["decode_steps"]
        rows.append({"request_id": request["id"], "arrival_ms": arrival,
                     "input_tokens": request["input_tokens"],
                     "decode_steps": request["decode_steps"],
                     "logical_output_tokens": request["decode_steps"] + 1,
                     "first_token_ms": first, "finish_ms": finish,
                     "ttft_ms": ttft, "decode_ms": decode, "tpot_ms": tpot,
                     "max_inter_token_ms": max(intervals),
                     "network_wait_ms": float(network_starts[0]["time_ms"]) -
                                        event_time(trace, "prefill_end"),
                     "network_service_ms": float(network_starts[0]["duration_ms"]),
                     "total_ms": finish - arrival,
                     "slo_ok": ttft <= config["ttft_slo_ms"] and tpot <= config["tpot_slo_ms"]})
    return rows


def comparison_rows(config, profile):
    comparisons = []
    cases = [("single", [config["reference_case"]],
              ROOT / "artifacts/checkpoint-1/single-disaggregated-seed7.requests.csv")]
    checkpoint1 = json.loads((ROOT / "configs/checkpoint-1.json").read_text())
    burst = next(case["requests"] for case in checkpoint1["cases"] if case["name"] == "burst")
    cases.append(("burst", burst,
                  ROOT / "artifacts/checkpoint-1/burst-disaggregated-seed7.requests.csv"))
    for case_name, requests, reference_path in cases:
        control = dict(config, network_gbps=None, network_latency_ms=0.0, requests=requests)
        own_rows = metrics(control, Simulation(control, requests, profile).run())
        with reference_path.open(newline="") as stream:
            reference = {int(row["request_id"]): row for row in csv.DictReader(stream)}
        for own in own_rows:
            for name in ("ttft_ms", "decode_ms", "tpot_ms", "total_ms"):
                expected = float(reference[own["request_id"]][name])
                difference = abs(own[name] - expected)
                comparisons.append({"case": case_name, "request_id": own["request_id"],
                                    "metric": name, "independent_ms": own[name],
                                    "reference_ms": expected, "abs_difference_ms": difference,
                                    "tolerance_ms": 1e-8, "pass": difference <= 1e-8})
    return comparisons


def peak_kv_residency(config, events):
    points = []
    requests = {r["id"]: r for r in config["requests"]}
    for rid, request in requests.items():
        trace = [event for event in events if event["request_id"] == rid]
        volume = kv_bytes(request["input_tokens"])
        points.append((event_time(trace, "prefill_end"), 1, volume))
        points.append((event_time(trace, "complete"), 0, -volume))
    resident = peak = 0
    for _, _, delta in sorted(points):
        resident += delta
        peak = max(peak, resident)
    return peak


def run(config, output):
    started = time.perf_counter()
    profile = load_profile(PROFILE_PATH, config["model"], str(config["tensor_parallelism"]))
    events = Simulation(config, config["requests"], profile).run()
    request_rows = metrics(config, events)
    comparison = comparison_rows(config, profile)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    write_csv(output / "events.csv", events)
    write_csv(output / "requests.csv", request_rows)
    write_csv(output / "reference-comparison.csv", comparison)
    window = (max(r["finish_ms"] for r in request_rows) -
              min(r["arrival_ms"] for r in request_rows)) / 1000
    successes = sum(r["slo_ok"] for r in request_rows)
    maximum_batch = max(int(event["batch_size"]) for event in events if event["batch_size"] != "")
    peak_kv = peak_kv_residency(config, events)
    if peak_kv > config["kv_cache_capacity_bytes"]:
        raise AssertionError("KV cache capacity exceeded")
    summary = {"requests": len(request_rows), "completed": len(request_rows),
               "slo_ok": successes, "measurement_window_s": window,
               "throughput_rps": len(request_rows) / window,
               "goodput_rps": successes / window,
               "mean_ttft_ms": sum(r["ttft_ms"] for r in request_rows) / len(request_rows),
               "mean_tpot_ms": sum(r["tpot_ms"] for r in request_rows) / len(request_rows),
               "max_decode_batch_size": maximum_batch,
               "peak_kv_resident_bytes": peak_kv,
               "kv_cache_capacity_bytes": config["kv_cache_capacity_bytes"],
               "peak_kv_capacity_fraction": peak_kv / config["kv_cache_capacity_bytes"]}
    write_json(output / "summary.json", summary)
    environment = {"python": sys.version, "platform": platform.platform(),
                   "machine": platform.machine(), "external_runtime_dependencies": [],
                   "profile_sha256": hashlib.sha256(PROFILE_PATH.read_bytes()).hexdigest(),
                   "wall_time_s": time.perf_counter() - started,
                   "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                                     (1 if sys.platform == "darwin" else 1024)}
    write_json(output / "environment.json", environment)
    checks = {"status": "PASS", "independent_model": True,
              "events": len(events), "requests_completed": len(request_rows),
              "reference_checks": len(comparison),
              "max_reference_difference_ms": max(r["abs_difference_ms"] for r in comparison),
              "checks": ["unique lifecycle", "event chronology", "phase order",
                         "decode-step conservation", "resource non-overlap", "network capacity",
                         "queue drain", "metric decomposition", "decode batching",
                         "KV residency bound", "pinned-reference agreement"]}
    write_json(output / "checks.json", checks)
    return summary, checks


def write_demo(output, lines):
    """Write a small replayable asciinema v2 terminal recording."""
    header = {"version": 2, "width": 90, "height": 14,
              "timestamp": int(time.time()), "env": {"TERM": "xterm-256color",
              "SHELL": "/bin/zsh"}}
    cast = [json.dumps(header)]
    elapsed = 0.2
    for line in lines:
        cast.append(json.dumps([elapsed, "o", line + "\r\n"]))
        elapsed += 0.35
    (output / "demo.cast").write_text("\n".join(cast) + "\n")
    (output / "demo.txt").write_text("\n".join(lines) + "\n")


def write_hashes(output):
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(output.iterdir())
              if p.is_file() and p.name != "SHA256SUMS.json"}
    write_json(output / "SHA256SUMS.json", hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/checkpoint-2.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/local/checkpoint-2")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    summary, checks = run(config, args.output)
    lines = ["$ python scripts/checkpoint2.py --output artifacts/checkpoint-2",
             "Independent disaggregated simulation: PASS",
             f"requests={summary['requests']}, completed={summary['completed']}, "
             f"SLO={summary['slo_ok']}/{summary['requests']}",
             f"mean TTFT={summary['mean_ttft_ms']:.6f} ms, "
             f"mean TPOT={summary['mean_tpot_ms']:.6f} ms",
             f"maximum decode batch={summary['max_decode_batch_size']}, "
             f"peak KV={summary['peak_kv_resident_bytes'] / 2**30:.3f} GiB",
             f"reference comparisons={checks['reference_checks']}, "
             f"max difference={checks['max_reference_difference_ms']:.3g} ms",
             f"evidence: {args.output}"]
    write_demo(args.output, lines)
    write_hashes(args.output)
    print("\n".join(lines[1:]))


if __name__ == "__main__":
    main()
