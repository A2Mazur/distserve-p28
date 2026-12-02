"""Small deterministic discrete-event model of disaggregated LLM serving.

The implementation intentionally does not import simdistserve.  It models FIFO
prefill workers, one FIFO KV-transfer channel, and FIFO decode workers.  Decode
is token-by-token and requests return to the tail of the queue after each token.
All simulated times are milliseconds.
"""
from __future__ import annotations

import heapq
import itertools
import json
from collections import deque
from pathlib import Path


def load_profile(path: Path, model: str = "facebook/opt-13b", tp: str = "1") -> dict:
    return json.loads(path.read_text())[model][tp]


def kv_bytes(input_tokens: int, layers: int = 40, hidden_size: int = 5120) -> int:
    if input_tokens < 0:
        raise ValueError("input_tokens must be non-negative")
    return 2 * layers * hidden_size * 2 * input_tokens


class Simulation:
    """A minimal event engine plus the independent serving policy."""

    def __init__(self, config: dict, requests: list[dict], profile: dict):
        self.config = config
        self.profile = profile
        self.requests = {int(r["id"]): dict(r, id=int(r["id"])) for r in requests}
        self.states = {rid: {"decode_done": 0} for rid in self.requests}
        self.now = 0.0
        self._serial = itertools.count()
        self._events = []
        self.log = []
        self.prefill_queue = deque()
        self.decode_queue = deque()
        self.network_queue = deque()
        self.prefill_free = list(range(config["prefill_workers"]))
        self.decode_free = list(range(config["decode_workers"]))
        self.network_free = True
        self._batch_serial = itertools.count()

    def _schedule(self, time_ms, callback, *args):
        heapq.heappush(self._events, (float(time_ms), next(self._serial), callback, args))

    def _record(self, request_id, event, resource="", step="", duration_ms="", byte_count="",
                batch_id="", batch_size=""):
        self.log.append({"sequence": len(self.log), "request_id": request_id,
                         "time_ms": self.now, "event": event, "resource": resource,
                         "step": step, "duration_ms": duration_ms, "bytes": byte_count,
                         "batch_id": batch_id, "batch_size": batch_size,
                         "prefill_queue": len(self.prefill_queue),
                         "network_queue": len(self.network_queue),
                         "decode_queue": len(self.decode_queue)})

    def _prefill_ms(self, length):
        a, b, c = self.profile["prefill"]
        return a + b * length + c * length**2 + 1 + 2 + 0.0001 * length

    def _decode_ms(self, request_ids):
        contexts = [self.requests[rid]["input_tokens"] + self.states[rid]["decode_done"]
                    for rid in request_ids]
        key = ("decoding_smallbs" if len(request_ids) <
               self.profile["decoding_large_small_bs_threshold"] else "decoding_largebs")
        a, b, c = self.profile[key]
        return (a + b * sum(context + 1 for context in contexts) + c * len(request_ids) +
                2 + 0.0001 * sum(contexts))

    def _network_ms(self, byte_count):
        bandwidth = self.config["network_gbps"]
        if bandwidth is None:  # ideal control case
            return 0.0
        return (self.config["network_latency_ms"] +
                1000 * byte_count / (bandwidth * 1e9 / 8))

    def _arrive(self, rid):
        self._record(rid, "arrival")
        self.prefill_queue.append(rid)
        self._record(rid, "prefill_queued")
        self._start_prefill()

    def _start_prefill(self):
        while self.prefill_free and self.prefill_queue:
            worker, rid = self.prefill_free.pop(0), self.prefill_queue.popleft()
            duration = self._prefill_ms(self.requests[rid]["input_tokens"])
            resource = f"prefill-{worker}"
            self._record(rid, "prefill_start", resource, duration_ms=duration)
            self._schedule(self.now + duration, self._finish_prefill, rid, worker, duration)

    def _finish_prefill(self, rid, worker, duration):
        resource = f"prefill-{worker}"
        self._record(rid, "prefill_end", resource, duration_ms=duration)
        self._record(rid, "first_token")
        self.prefill_free.append(worker)
        self.prefill_free.sort()
        payload = kv_bytes(self.requests[rid]["input_tokens"])
        self.network_queue.append(rid)
        self._record(rid, "network_queued", byte_count=payload)
        self._start_network()
        self._start_prefill()

    def _start_network(self):
        if self.network_free and self.network_queue:
            self.network_free = False
            rid = self.network_queue.popleft()
            payload = kv_bytes(self.requests[rid]["input_tokens"])
            duration = self._network_ms(payload)
            self._record(rid, "network_start", "network-0", duration_ms=duration,
                         byte_count=payload)
            self._schedule(self.now + duration, self._finish_network, rid, duration, payload)

    def _finish_network(self, rid, duration, payload):
        self._record(rid, "network_end", "network-0", duration_ms=duration,
                     byte_count=payload)
        self.network_free = True
        self.decode_queue.append(rid)
        self._record(rid, "decode_queued", step=1)
        self._start_decode()
        self._start_network()

    def _start_decode(self):
        while self.decode_free and self.decode_queue:
            worker = self.decode_free.pop(0)
            limit = int(self.config.get("decode_max_batch_size", 10**7))
            request_ids = [self.decode_queue.popleft()
                           for _ in range(min(limit, len(self.decode_queue)))]
            duration = self._decode_ms(request_ids)
            resource = f"decode-{worker}"
            batch_id = next(self._batch_serial)
            for rid in request_ids:
                step = self.states[rid]["decode_done"] + 1
                self._record(rid, "decode_start", resource, step, duration,
                             batch_id=batch_id, batch_size=len(request_ids))
            self._schedule(self.now + duration, self._finish_decode_batch,
                           request_ids, worker, batch_id, duration)

    def _finish_decode_batch(self, request_ids, worker, batch_id, duration):
        resource = f"decode-{worker}"
        for rid in request_ids:
            self.states[rid]["decode_done"] += 1
            step = self.states[rid]["decode_done"]
            self._record(rid, "decode_end", resource, step, duration,
                         batch_id=batch_id, batch_size=len(request_ids))
        self.decode_free.append(worker)
        self.decode_free.sort()
        for rid in request_ids:
            if self.states[rid]["decode_done"] == self.requests[rid]["decode_steps"]:
                self._record(rid, "complete")
            else:
                self.decode_queue.append(rid)
                self._record(rid, "decode_queued", step=self.states[rid]["decode_done"] + 1)
        self._start_decode()

    def run(self):
        for rid, request in self.requests.items():
            self._schedule(request["arrival_ms"], self._arrive, rid)
        while self._events:
            self.now, _, callback, args = heapq.heappop(self._events)
            callback(*args)
        if self.prefill_queue or self.network_queue or self.decode_queue:
            raise AssertionError("simulation ended with a non-empty queue")
        return self.log
