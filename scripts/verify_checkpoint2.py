#!/usr/bin/env python3
"""Independently verify checkpoint-2 evidence using the standard library."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def require(value, message):
    if not value:
        raise AssertionError(message)


def close(actual, expected, message, tolerance=1e-8):
    require(math.isclose(float(actual), float(expected), rel_tol=1e-10,
                         abs_tol=tolerance), f"{message}: {actual} != {expected}")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def one(trace, event):
    values = [float(row["time_ms"]) for row in trace if row["event"] == event]
    require(len(values) == 1, f"expected one {event}")
    return values[0]


def verify(directory):
    hashes = json.loads((directory / "SHA256SUMS.json").read_text())
    for name, expected in hashes.items():
        require(Path(name).name == name, "nested evidence path")
        actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        require(actual == expected, f"checksum mismatch: {name}")
    config = json.loads((directory / "config.json").read_text())
    checks = json.loads((directory / "checks.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    events, metrics = read_csv(directory / "events.csv"), read_csv(directory / "requests.csv")
    require(checks["status"] == "PASS" and checks["independent_model"], "run did not pass")
    require(len(metrics) == len(config["requests"]), "missing request metrics")
    expected_ids = {r["id"] for r in config["requests"]}
    require({int(r["request_id"]) for r in metrics} == expected_ids, "changed metric IDs")
    require({int(e["request_id"]) for e in events} == expected_ids, "changed event IDs")
    require([int(e["sequence"]) for e in events] == list(range(len(events))), "bad event sequence")
    by_request = defaultdict(list)
    for event in events:
        require(math.isfinite(float(event["time_ms"])), "non-finite event time")
        by_request[int(event["request_id"])].append(event)
    metric_by_id = {int(row["request_id"]): row for row in metrics}
    completed = successes = 0
    for spec in config["requests"]:
        rid, steps = spec["id"], spec["decode_steps"]
        trace, metric = by_request[rid], metric_by_id[rid]
        times = [float(e["time_ms"]) for e in trace]
        require(times == sorted(times), f"request {rid}: non-monotone trace")
        names = [e["event"] for e in trace]
        for name in ("arrival", "prefill_start", "prefill_end", "first_token",
                     "network_start", "network_end", "complete"):
            require(names.count(name) == 1, f"request {rid}: bad {name} count")
        require(names.index("arrival") < names.index("prefill_start") < names.index("prefill_end") <
                names.index("network_start") < names.index("network_end") < names.index("complete"),
                f"request {rid}: invalid phase order")
        starts = [e for e in trace if e["event"] == "decode_start"]
        ends = [e for e in trace if e["event"] == "decode_end"]
        require(len(starts) == len(ends) == steps, f"request {rid}: decode count")
        require([int(e["step"]) for e in starts] == list(range(1, steps + 1)), "bad decode steps")
        arrival, first, finish = one(trace, "arrival"), one(trace, "first_token"), one(trace, "complete")
        ttft, decode = first - arrival, finish - first
        close(metric["arrival_ms"], spec["arrival_ms"], "arrival")
        close(metric["first_token_ms"], first, "first token")
        close(metric["finish_ms"], finish, "finish")
        close(metric["ttft_ms"], ttft, "TTFT")
        close(metric["decode_ms"], decode, "decode latency")
        close(metric["tpot_ms"], decode / steps, "TPOT")
        close(metric["total_ms"], finish - arrival, "total")
        token_ends = [float(e["time_ms"]) for e in ends]
        token_intervals = [right - left for left, right in
                           zip([first] + token_ends[:-1], token_ends)]
        close(metric["max_inter_token_ms"], max(token_intervals), "max inter-token")
        network = next(e for e in trace if e["event"] == "network_start")
        payload, duration = int(network["bytes"]), float(network["duration_ms"])
        require(payload == 2 * 40 * 5120 * 2 * spec["input_tokens"], "bad KV volume")
        expected_duration = (config["network_latency_ms"] +
                             1000 * payload / (config["network_gbps"] * 1e9 / 8))
        close(duration, expected_duration, "network capacity")
        close(metric["network_service_ms"], duration, "network service")
        close(metric["network_wait_ms"], float(network["time_ms"]) - one(trace, "prefill_end"),
              "network wait")
        slo = ttft <= config["ttft_slo_ms"] and decode / steps <= config["tpot_slo_ms"]
        require(metric["slo_ok"] == str(slo), "bad SLO flag")
        completed += 1
        successes += slo
    # Every modeled resource is single-capacity: intervals must not overlap.
    intervals = defaultdict(list)
    seen_batches = set()
    for event in events:
        if event["event"] in ("prefill_start", "network_start", "decode_start"):
            if event["event"] == "decode_start":
                batch_key = (event["resource"], event["batch_id"])
                if batch_key in seen_batches:
                    continue
                seen_batches.add(batch_key)
            start, duration = float(event["time_ms"]), float(event["duration_ms"])
            require(duration >= 0, "negative service time")
            intervals[event["resource"]].append((start, start + duration))
    for resource, values in intervals.items():
        values.sort()
        require(all(left[1] <= right[0] + 1e-8 for left, right in zip(values, values[1:])),
                f"resource overlap: {resource}")
    max_batch = max(int(e["batch_size"]) for e in events if e["batch_size"])
    require(max_batch > 1, "working scenario did not exercise decode batching")
    require(summary["max_decode_batch_size"] == max_batch, "bad maximum batch size")
    points = []
    for spec in config["requests"]:
        trace = by_request[spec["id"]]
        volume = 2 * 40 * 5120 * 2 * spec["input_tokens"]
        points.append((one(trace, "prefill_end"), 1, volume))
        points.append((one(trace, "complete"), 0, -volume))
    resident = peak = 0
    for _, _, delta in sorted(points):
        resident += delta
        peak = max(peak, resident)
    require(summary["peak_kv_resident_bytes"] == peak, "bad peak KV residency")
    require(peak <= config["kv_cache_capacity_bytes"], "KV capacity exceeded")
    close(summary["peak_kv_capacity_fraction"], peak / config["kv_cache_capacity_bytes"],
          "KV capacity fraction")
    comparison = read_csv(directory / "reference-comparison.csv")
    require(len(comparison) == 28, "missing single/burst reference comparisons")
    require({row["case"] for row in comparison} == {"single", "burst"},
            "missing reference case")
    for row in comparison:
        close(row["independent_ms"], row["reference_ms"], "reference mismatch")
        require(float(row["abs_difference_ms"]) <= float(row["tolerance_ms"]),
                "reference tolerance exceeded")
        require(row["pass"] == "True", "reference check failed")
    require(summary["completed"] == completed and summary["slo_ok"] == successes,
            "summary counts disagree")
    window = (max(float(r["finish_ms"]) for r in metrics) -
              min(float(r["arrival_ms"]) for r in metrics)) / 1000
    close(summary["measurement_window_s"], window, "measurement window")
    close(summary["throughput_rps"], completed / window, "throughput")
    close(summary["goodput_rps"], successes / window, "goodput")
    close(summary["mean_ttft_ms"],
          sum(float(r["ttft_ms"]) for r in metrics) / completed, "mean TTFT")
    close(summary["mean_tpot_ms"],
          sum(float(r["tpot_ms"]) for r in metrics) / completed, "mean TPOT")
    require(checks["events"] == len(events) and checks["requests_completed"] == completed,
            "check report disagrees")
    print(f"PASS: {len(hashes)} checksums; {len(events)} events; {completed} requests; "
          f"{len(comparison)} reference comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
