"""Opt-in phase-aware MTP check. Never starts a server or executes team tools.

Requires jsonschema in the test environment. Keeps each original request,
response, metrics snapshot and log segment; a failed cell stops the test.
"""
import argparse
import concurrent.futures
import copy
import json
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="retain completed cells; never repeat them")
    parser.add_argument("--concurrency", type=int, nargs="+", choices=(1, 2, 4), default=[1, 2, 4])
    args = parser.parse_args()
    import jsonschema
    out = args.output
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    else:
        assert out.is_dir()
    host = args.url.rstrip("/").removesuffix("/v1")
    template = json.loads(args.request.read_text())
    schema = template["response_format"]["json_schema"]["schema"]
    validator = jsonschema.Draft202012Validator(schema)
    validator.check_schema(schema)
    assert template.get("tool_choice") == "none", "only no-tools diagnostics admitted"
    assert template["model"] == args.model
    assert template["chat_template_kwargs"]["enable_thinking"] is True
    cells = json.loads((out / "results.json").read_text())["cells"] if args.resume else []

    def save(name, data):
        raw = data if isinstance(data, bytes) else json.dumps(data, indent=2).encode()
        (out / name).write_bytes(raw)

    def get(path, name):
        with urllib.request.urlopen(host + path, timeout=10) as response:
            raw = response.read()
        save(name, raw)
        return raw

    def idle(name):
        raw = get("/metrics", name)
        for _ in range(100):
            if b"vllm:num_requests_running 0\n" in raw and b"vllm:num_requests_waiting 0\n" in raw:
                break
            time.sleep(0.1)
            raw = get("/metrics", name)
        assert b"vllm:num_requests_running 0\n" in raw, "server not idle within 10s; stop"
        assert b"vllm:num_requests_waiting 0\n" in raw, "server queue not empty within 10s; stop"
        return raw

    props = json.loads(get("/props", "props.json"))
    models = json.loads(get("/v1/models", "models.json"))
    assert any(row["id"] == args.model for row in models["data"])
    assert props["settings"]["mtp"]["loaded"]
    assert props["settings"]["mtp"]["acceptance"] == "exact"

    def call(label, body, gate):
        save(label + "-request.json", body)
        gate.wait(timeout=15)
        started = time.monotonic()
        request = urllib.request.Request(host + "/v1/chat/completions",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:
            save(label + "-response.json", error.read())
            raise
        save(label + "-response.json", raw)
        elapsed = time.monotonic() - started
        if not body["stream"]:
            result = json.loads(raw)
        else:
            # Preserve every SSE frame above; reconstruct only for validation.
            text, reasoning, usage, finish = "", "", None, None
            for line in raw.splitlines():
                if not line.startswith(b"data: ") or line == b"data: [DONE]":
                    continue
                frame = json.loads(line[6:])
                assert "error" not in frame, frame
                if frame.get("usage"):
                    usage = frame["usage"]
                for choice in frame.get("choices", []):
                    delta = choice.get("delta", {})
                    text += delta.get("content") or ""
                    reasoning += delta.get("reasoning_content") or ""
                    finish = choice.get("finish_reason") or finish
            assert raw.rstrip().endswith(b"data: [DONE]"), "incomplete SSE response"
            result = {"choices": [{"message": {"content": text,
                "reasoning_content": reasoning}, "finish_reason": finish}], "usage": usage}
            save(label + "-reconstructed.json", result)
        assert result["choices"][0]["finish_reason"] == "stop", result
        message = result["choices"][0]["message"]
        document = json.loads(message["content"])
        validator.validate(document)
        # This Teams schema deliberately admits tool calls OR final submission.
        # Formal validity and diagnostic correctness are separate measurements;
        # never reject an allowed branch as a runtime/schema failure.
        correct = False
        if "submit_result" in document:
            assert isinstance(document["submit_result"], dict)
            product = document["submit_result"]["work_product"]
            assert isinstance(product, dict), "string-encoded work_product"
            correct = product["next_action"] == "request_clarification"
        else:
            assert isinstance(document["calls"], list)
            for tool in document["calls"]:
                assert isinstance(next(iter(tool.values())), dict), "string-encoded arguments"
        if body["enable_thinking"]:
            assert message.get("reasoning_content"), "thinking silently disabled"
        return {"id": label, "seconds": elapsed, "usage": result["usage"],
            "timings": result.get("timings"), "valid": True, "diagnostic_correct": correct}

    def cell(label, n, mtp, streaming=False, thinking=True):
        retained = next((row for row in cells if row["label"] == label), None)
        if retained:
            assert retained["concurrency"] == n and retained["mtp"] == mtp
            assert retained["thinking"] == thinking and retained["streaming"] == streaming
            for row in retained["requests"]:
                prior = json.loads((out / (row["id"] + "-request.json")).read_text())
                assert prior["response_format"] == template["response_format"]
                assert prior["model"] == args.model
                source = row["id"] + ("-reconstructed.json" if streaming else "-response.json")
                response = json.loads((out / source).read_text())
                validator.validate(json.loads(response["choices"][0]["message"]["content"]))
            print(label + " retained; not repeated", flush=True)
            return
        idle(label + "-metrics-before.txt")
        log_offset = args.server_log.stat().st_size
        gate = threading.Barrier(n)
        bodies = []
        for i in range(n):
            body = copy.deepcopy(template)
            body.update(enable_mtp=mtp, enable_thinking=thinking, stream=streaming)
            body["chat_template_kwargs"]["enable_thinking"] = thinking
            if not thinking:
                # A positive reasoning_effort is an independent thinking opt-in
                # in the server. Do not retain the template's contradictory one.
                body["reasoning_effort"] = "none"
                body["chat_template_kwargs"].pop("reasoning_effort", None)
            if streaming:
                body["stream_options"] = {"include_usage": True}
            body["messages"][-1]["content"] += "\nDiagnostic nonce: " + label + str(i)
            bodies.append(body)
        start = time.monotonic()
        stopped = threading.Event()
        samples = []
        sample_errors = []

        def sample_metrics():
            try:
                while not stopped.is_set():
                    raw = get("/metrics", label + f"-metrics-sample{len(samples)}.txt")
                    match = re.search(rb"mlx_serve:batched_group_size (\d+)", raw)
                    samples.append(int(match[1]) if match else 0)
                    stopped.wait(0.5)
            except Exception as error:
                sample_errors.append(str(error))

        sampler = threading.Thread(target=sample_metrics)
        sampler.start()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            try:
                futures = [pool.submit(call, label + f"-slot{i+1}", body, gate)
                    for i, body in enumerate(bodies)]
                rows = [future.result() for future in futures]
            finally:
                stopped.set()
                sampler.join(timeout=15)
        assert not sampler.is_alive() and not sample_errors, sample_errors
        seconds = time.monotonic() - start
        # HTTP completion precedes slot release by at most a few scheduler ticks.
        get("/metrics", label + "-metrics-after.txt")
        with args.server_log.open("rb") as log:
            log.seek(log_offset)
            segment = log.read()
        save(label + "-server.log", segment)
        attempts = sum(int(value) for value in re.findall(rb"mode=mtp attempts=(\d+)", segment))
        handoffs = segment.count(b"[mtp] reasoning acceleration released;")
        if mtp and n == 1 and thinking:
            assert attempts > 0, "MTP requested but never engaged"
            assert handoffs > 0, "no serial schema handoff"
            assert b"[grammar] reasoning boundary reached; enforcing final-answer schema" in segment
        if not mtp or not thinking:
            assert attempts == 0, "MTP engaged outside admitted reasoning"
        row = {"label": label, "concurrency": n, "mtp": mtp, "thinking": thinking,
            "streaming": streaming, "wall_seconds": seconds, "requests": rows,
            "mtp_attempts": attempts, "handoffs": handoffs,
            "maximum_observed_batch_group": max(samples, default=0),
            "aggregate_output_tokens_per_second": sum(r["usage"]["completion_tokens"] for r in rows) / seconds}
        cells.append(row)
        save("results.json", {"cells": cells})
        print(json.dumps({key: row[key] for key in ("label", "wall_seconds",
            "aggregate_output_tokens_per_second", "mtp_attempts", "handoffs")}), flush=True)

    # One cell per setting, no automatic retries. An inference of a stable
    # speedup needs repeated measurements beyond this bounded engagement check.
    for n in args.concurrency:
        for mtp in (False, True):
            cell(f"n{n}-mtp{int(mtp)}", n, mtp)
    cell("stream-reasoning", 1, True, streaming=True)
    cell("direct-json", 1, True, thinking=False)


if __name__ == "__main__":
    main()
