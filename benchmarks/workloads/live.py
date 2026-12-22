"""Run the frozen workload queries against a temporary local Loci service."""

import argparse
from collections import deque
import contextlib
import json
from pathlib import Path
import time
from queue import Empty, Queue
import secrets
import subprocess
import sys
import tempfile
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import validate


DAY_START = 1735689600
DAY = 86400


class Server:
    def __init__(self, binary, directory):
        self.binary = str(binary.resolve())
        self.data = directory / "data"
        self.credentials = directory / "credentials.json"
        self.process = None
        self.tokens = {name: secrets.token_urlsafe(36) for name in ("admin", "sales", "ops", "guest")}
        self.credentials.write_text(json.dumps([
            {"token": token, "indexes": ["*"] if name == "admin" else ["records"],
             "write": name == "admin", "principals": [] if name == "admin" else [name]}
            for name, token in self.tokens.items()
        ]), encoding="utf-8")

    def start(self):
        self.process = subprocess.Popen(
            [self.binary, "serve", "--bind", "127.0.0.1:0", "--data", str(self.data),
             "--credentials", str(self.credentials)], stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        ready = Queue()

        def read_log(pipe):
            recent = deque(maxlen=8)
            with pipe:
                for line in pipe:
                    line = line.strip()
                    if line.startswith("Listening on http://127.0.0.1:"):
                        ready.put(line.removeprefix("Listening on "))
                    recent.append(line)
            ready.put(RuntimeError("service exited: " + " ".join(recent)))

        threading.Thread(target=read_log, args=(self.process.stderr,), daemon=True).start()
        try:
            value = ready.get(timeout=30)
        except Empty as error:
            raise RuntimeError("service did not report its local address within 30 seconds") from error
        if isinstance(value, Exception):
            raise value
        self.url = value
        self._watch_memory()

    def _watch_memory(self):
        if getattr(self, "_watch_started", False):
            return
        self._watch_started = True
        self._watch_stop = threading.Event()
        self.peak_working_set = 0

        def sample():
            while not self._watch_stop.is_set():
                process = self.process
                if process is not None and process.poll() is None:
                    size = working_set_bytes(process.pid)
                    if size:
                        self.peak_working_set = max(self.peak_working_set, size)
                self._watch_stop.wait(0.05)

        threading.Thread(target=sample, daemon=True).start()

    def reset_peak(self):
        self.peak_working_set = 0

    def stop(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None

    def api(self, method, path, body=None, principal="admin"):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = Request(self.url + path, data=data, method=method, headers={
            "Content-Type": "application/json", "Authorization": "Bearer " + self.tokens[principal],
        })
        try:
            with urlopen(request, timeout=120) as response:
                return json.load(response)
        except HTTPError as error:
            detail = error.read(4096).decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {error.code}: {detail}") from error


class Adapter:
    def __init__(self, server, name, model):
        self.server = server
        self.name = name
        self.model = model if name == "knowledge" else "lexical"
        self.index = "/v1/indexes/" + name
        self.documents = {}
        self.versions = {}
        self.by_uri = {}
        self.cursors = {}

    def create(self, docs):
        settings = {"model": self.model}
        if self.name == "records":
            settings["default_visibility"] = "private"
        if self.name == "logs":
            settings["stream"] = {"timestamp": "time", "rollover_seconds": 3600,
                                  "retention_seconds": DAY, "automatic": False}
        self.server.api("PUT", self.index, settings)
        self.write(docs)

    def write(self, docs):
        ops = []
        for raw in docs:
            key = raw["id"]
            self.documents[key] = dict(raw)
            self.versions[key] = self.versions.get(key, 0) + 1
            fields = {k: v for k, v in raw.items() if k not in ("id", "text", "revision", "groups")}
            if self.name == "logs":
                fields["time"] += DAY_START
            text = raw.get("text", raw.get("name", key))
            uri = raw.get("uri", key)
            self.by_uri[uri] = key
            ops.append({"op": "upsert", "document": {
                "id": uri, "text": text, "readers": raw.get("groups", []), "fields": fields,
                "revision": raw.get("revision", str(self.versions[key])),
            }})
        if ops:
            self.server.api("POST", self.index + "/bulk", {"operations": ops})

    def mutate(self, step):
        if "upsert" in step:
            self.write([step["upsert"]])
        elif "patch" in step:
            patch = step["patch"]
            self.write([{**self.documents[patch["id"]], **patch}])
        elif "append_series" in step:
            for doc in validate.expand_series(step["append_series"]):
                self.write([doc])
        elif "expire_before" in step:
            self.server.api("POST", self.index + "/expire", {"now": DAY_START + step["expire_before"] + DAY})
        elif step == {"restart": True}:
            self.server.stop()
            self.server.start()
        else:
            raise ValueError(f"unknown fixture operation {step}")

    def ranked(self, step):
        query = step["search"]
        body = {"text": query["text"], "limit": query["k"]}
        if self.name == "catalog" and step["id"] == "typo":
            body["fuzzy"] = True
        response = self.server.api("POST", self.index + "/search", body)
        if self.name != "knowledge":
            return {"hits": [{"id": h["id"]} for h in response["hits"]]}
        result = []
        for h in response["hits"]:
            # Regional hits cite passage coordinates. Exact lexical hits return a
            # complete document, whose citation covers its complete returned body.
            uri = h["document"] if self.model != "lexical" else h["id"]
            if self.model != "lexical":
                start, end = h["start"], h["end"]
            else:
                start, end = 0, len(h["text"].encode("utf-8"))
            result.append({"id": self.by_uri[uri], "uri": uri, "revision": h["revision"],
                           "start": start, "end": end, "quote": h["text"]})
        return {"hits": result}

    def structured(self, q):
        if "resume" in q:
            cursor, old_query = self.cursors[q["resume"]]
            body = {"cursor": cursor}
            facet = old_query.get("facet")
        else:
            body = {"limit": q.get("limit", 200)}
            if "sort" in q:
                body["sort"] = [{"field": q["sort"], "direction": "asc"}]
            facet = q.get("facet")
            if facet:
                body["facets"] = [facet]
            filters = []
            for field, constraints in q.get("filter", {}).items():
                if "eq" in constraints:
                    filters.append({"op": "eq", "field": field, "value": constraints["eq"]})
                else:
                    shift = DAY_START if self.name == "logs" and field == "time" else 0
                    filters.append({"op": "range", "field": field, **{k: v + shift for k, v in constraints.items()}})
            if filters:
                body["filter"] = filters[0] if len(filters) == 1 else {"op": "and", "filters": filters}
            if "histogram" in q:
                spec = q["histogram"]
                body["aggregations"] = {"buckets": {"kind": "date_histogram", "field": "time",
                    "start": spec["start"] + DAY_START, "end": spec["end"] + DAY_START, "width": spec["width"]}}
        page = self.server.api("POST", self.index + "/search", body, q.get("principal", "admin"))
        if "histogram" in q:
            return {"buckets": [[t - DAY_START, count] for t, count in page["aggregations"]["buckets"]]}
        if "save_cursor" in q:
            self.cursors[q["save_cursor"]] = (page.get("next_cursor"), q)
        result = {"ids": [h["id"] for h in page["hits"]], "count": page["total"]}
        if facet:
            result["facets"] = {b["value"]: b["count"] for b in page["facets"][facet]}
        return result


def measure_followups(server):
    def repeat(call, count=31):
        samples = []
        for _ in range(count):
            started = time.perf_counter()
            call()
            samples.append(round((time.perf_counter() - started) * 1000, 3))
        warm = samples[1:]
        return {
            "cold_ms": samples[0],
            "p50_ms": percentile(warm, 0.50),
            "p95_ms": percentile(warm, 0.95),
            "p99_ms": percentile(warm, 0.99),
        }

    warm = repeat(lambda: server.api("POST", "/v1/indexes/catalog/search", {"text": "LMP-201", "limit": 1}))
    autocomplete = repeat(lambda: server.api("POST", "/v1/indexes/catalog/suggest", {"prefix": "lan", "limit": 5}))
    started = time.perf_counter()
    server.api("POST", "/v1/indexes/catalog/bulk", {"operations": [{
        "op": "upsert",
        "document": {"id": "signal", "revision": "1", "text": "signal lantern", "fields": {"sku": "SIG-1"}},
    }]})
    visible = server.api("POST", "/v1/indexes/catalog/search", {"text": "SIG-1", "limit": 1})
    delay_ms = round((time.perf_counter() - started) * 1000, 3)
    if not visible["hits"] or visible["hits"][0]["id"] != "signal":
        raise RuntimeError(f"written document was not searchable: {visible}")
    ingest = measure_log_ingest(server)
    return {
        "catalog_warm_search": warm,
        "catalog_autocomplete": autocomplete,
        "write_to_search_ms": delay_ms,
        "log_ingest_during_search": ingest,
    }


def measure_log_ingest(server, events=2000):
    server.api("PUT", "/v1/indexes/ingest", {
        "model": "lexical",
        "stream": {"timestamp": "time", "rollover_seconds": 3600, "retention_seconds": 86400, "automatic": False},
    })
    stop = threading.Event()
    samples = []
    errors = []

    def reader():
        while not stop.is_set():
            started = time.perf_counter()
            try:
                page = server.api("POST", "/v1/indexes/ingest/search", {"text": "", "limit": 1})
                samples.append(round((time.perf_counter() - started) * 1000, 3))
                if page.get("exact", True) is not True:
                    errors.append("inexact total during ingest")
            except RuntimeError as error:
                errors.append(str(error))

    thread = threading.Thread(target=reader)
    thread.start()
    started = time.perf_counter()
    batch = []
    for number in range(events):
        batch.append({"op": "upsert", "document": {
            "id": f"e{number}", "revision": "1", "text": "error burst", "fields": {"time": number},
        }})
        if len(batch) == 200:
            server.api("POST", "/v1/indexes/ingest/bulk", {"operations": batch})
            batch = []
    if batch:
        server.api("POST", "/v1/indexes/ingest/bulk", {"operations": batch})
    elapsed = time.perf_counter() - started
    stop.set()
    thread.join()
    page = server.api("POST", "/v1/indexes/ingest/search", {"text": "error", "limit": 1})
    if page["total"] != events or page.get("exact", True) is not True or errors:
        raise RuntimeError(f"ingest drifted: total={page['total']} errors={errors[:3]}")
    return {
        "events": events,
        "events_per_second": round(events / elapsed, 1),
        "search_p50_ms": percentile(samples, 0.50),
        "search_p95_ms": percentile(samples, 0.95),
    }


def catalog_bytes(data):
    total = 0
    for name in ("catalog.sqlite", "catalog.sqlite-wal", "catalog.sqlite-shm"):
        # SQLite deletes the last two when the server's last connection closes, at any moment.
        with contextlib.suppress(FileNotFoundError):
            total += (data / name).stat().st_size
    return total


def working_set_bytes(pid):
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return None
        try:
            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return None
            return int(counters.WorkingSetSize)
        finally:
            kernel.CloseHandle(handle)
    status = Path(f"/proc/{pid}/status")
    if not status.exists():
        return None
    for line in status.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return None


def workload_latency(rows):
    elapsed = [row["elapsed_ms"] for row in rows if row["passed"]]
    if not elapsed:
        return None
    warm = elapsed[1:] or elapsed
    return {
        "cold_ms": elapsed[0],
        "p50_ms": percentile(warm, 0.50),
        "p95_ms": percentile(warm, 0.95),
        "p99_ms": percentile(warm, 0.99),
        "cases": len(elapsed),
    }


def recover(server, name):
    probes = {
        "catalog": ("admin", {"text": "LMP-210", "limit": 1}, "p2"),
        "knowledge": ("admin", {"text": "VLC-019", "limit": 1}, "tickets/138.md"),
        "records": ("sales", {"text": "b2", "limit": 1}, "b2"),
        "logs": ("admin", {"filter": {"op": "eq", "field": "trace", "value": "trace-42"}, "limit": 5}, None),
    }
    principal, body, expected = probes[name]
    server.stop()
    started = time.perf_counter()
    server.start()
    page = server.api("POST", f"/v1/indexes/{name}/search", body, principal)
    elapsed = round((time.perf_counter() - started) * 1000, 3)
    # Hybrid hits cite a passage of `document`; exact hits are whole documents with no passage.
    hit = page["hits"][0] if page["hits"] else {}
    found = hit.get("document") if "start" in hit else hit.get("id")
    if not page["hits"] or (expected and found != expected):
        raise RuntimeError(f"{name} did not recover its saved document: {page}")
    if name == "logs" and page["total"] != 2:
        raise RuntimeError(f"logs recovery count changed: {page['total']}")
    return elapsed


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * fraction
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return round(ordered[low] + (ordered[high] - ordered[low]) * (rank - low), 3)


def run_workload(server, name, model, stream):
    fixture = json.loads((validate.ROOT / f"{name}.json").read_text(encoding="utf-8"))
    adapter = Adapter(server, name, model)
    successes = failures = 0
    timings = []
    try:
        adapter.create(fixture["documents"])
    except (OSError, RuntimeError, ValueError) as error:
        print(f"FAIL {name} setup: {error}", file=sys.stderr)
        return 0, sum("id" in s for s in fixture["steps"]), timings
    blocked = None
    for step in fixture["steps"]:
        if "id" not in step:
            try:
                adapter.mutate(step)
            except (KeyError, OSError, RuntimeError, ValueError) as error:
                blocked = f"setup operation {next(iter(step))} failed: {error}"
            continue
        case = step["id"]
        result = None
        started = time.perf_counter()
        try:
            if blocked:
                raise RuntimeError(blocked)
            if "search" in step:
                result = adapter.ranked(step)
                validate.grade_ranked(adapter.documents, step, result, name == "knowledge")
            else:
                result = adapter.structured(step["select"])
                validate.require(json.dumps(result, sort_keys=True) == json.dumps(step["expect"], sort_keys=True),
                                 f"expected {step['expect']}, received {result}")
        except (KeyError, TypeError, OSError, RuntimeError, ValueError) as error:
            if result is None:
                result = {"error": str(error)}
            print(f"FAIL {name}/{case}: {error}", file=sys.stderr)
            failures += 1
            passed = False
        else:
            print(f"PASS {name}/{case}")
            successes += 1
            passed = True
        timings.append({
            "workload": name,
            "id": case,
            "passed": passed,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        })
        if stream:
            print(json.dumps({"workload": name, "id": case, "result": result}), file=stream)
    return successes, failures, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path, help="built loci executable")
    parser.add_argument("--workload", choices=validate.WORKLOADS)
    parser.add_argument("--capture", type=Path, help="new JSONL output file")
    parser.add_argument("--scorecard", type=Path, help="write one sequential pass, including timings")
    parser.add_argument("--model", choices=("lexical", "bge-small-en-v1.5", "multilingual-e5-small"), default="lexical")
    parser.add_argument("--model-source", type=Path, help="local pinned model assets for a semantic run")
    args = parser.parse_args()
    if (args.model == "lexical") != (args.model_source is None):
        parser.error("semantic runs require --model-source and a supported --model")
    try:
        with tempfile.TemporaryDirectory(prefix="loci-workloads-") as temporary:
            server = Server(args.binary, Path(temporary))
            output = args.capture.open("x", encoding="utf-8") if args.capture else None
            try:
                if args.model_source:
                    subprocess.run([server.binary, "model-install", args.model, "--data", str(server.data),
                                    "--source", str(args.model_source)], check=True)
                server.start()
                passed = failed = 0
                timings = []
                resources = {}
                for name in ([args.workload] if args.workload else validate.WORKLOADS):
                    before = catalog_bytes(server.data)
                    server.reset_peak()
                    ok, bad, rows = run_workload(server, name, args.model, output)
                    passed += ok
                    failed += bad
                    timings.extend(rows)
                    entry = {
                        "disk_bytes": catalog_bytes(server.data),
                        "disk_growth_bytes": catalog_bytes(server.data) - before,
                        "peak_working_set_bytes": server.peak_working_set,
                        "latency": workload_latency(rows),
                    }
                    if ok and not bad:
                        entry["recovery_ms"] = recover(server, name)
                    resources[name] = entry
                print(f"{passed} live cases passed, {failed} failed; knowledge model={args.model}")
                followups = measure_followups(server) if not args.workload or args.workload == "catalog" else None
                if args.scorecard:
                    elapsed = [row["elapsed_ms"] for row in timings if row["passed"]]
                    args.scorecard.parent.mkdir(parents=True, exist_ok=True)
                    args.scorecard.write_text(json.dumps({
                        "kind": "workload-fixtures",
                        "note": "One sequential pass on a fresh process. These tiny fixtures are not a load, latency, or 1M relevance gate. Disk is the shared catalog file. Recovery restarts the process and searches the saved fixture.",
                        "model": args.model,
                        "cases": len(timings),
                        "passed": passed,
                        "failed": failed,
                        "p50_ms": percentile(elapsed, 0.50),
                        "p95_ms": percentile(elapsed, 0.95),
                        "max_ms": max(elapsed) if elapsed else None,
                        "resources": resources,
                        "followups": followups,
                        "rows": timings,
                    }, indent=2) + "\n", encoding="utf-8")
                return 1 if failed else 0
            finally:
                server.stop()
                if output:
                    output.close()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"Live run failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
