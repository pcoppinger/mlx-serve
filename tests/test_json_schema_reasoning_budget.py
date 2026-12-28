#!/usr/bin/env python3
"""Live regression: finite reasoning closes through the schema protocol.

Run against an idle server: python3 tests/test_json_schema_reasoning_budget.py URL
"""
import json
import sys
import urllib.request

SCHEMA = {
    "type": "object",
    "properties": {"note": {"type": "string", "enum": ["</think> is data"]}},
    "required": ["note"],
    "additionalProperties": False,
}
PROMPT = "Consider how to arrange twelve different books on three shelves, with four books per shelf. Return only the object required by the schema."


def check(base, surface, streaming):
    body = {"model": "mlx-serve", "temperature": 0, "stream": streaming}
    if surface == "responses":
        body.update(max_output_tokens=256, reasoning_budget_tokens=16,
                    reasoning={"effort": "medium"}, input=PROMPT,
                    text={"format": {"type": "json_schema", "name": "budget", "strict": True, "schema": SCHEMA}})
    else:
        body.update(max_tokens=256, messages=[{"role": "user", "content": PROMPT}])
        if surface == "messages":
            body.update(thinking={"type": "enabled", "budget_tokens": 16},
                        output_config={"format": {"type": "json_schema", "schema": SCHEMA}})
        else:
            body.update(enable_thinking=True, reasoning_budget_tokens=16,
                        stream_options={"include_usage": True},
                        response_format={"type": "json_schema", "json_schema": {"name": "budget", "strict": True, "schema": SCHEMA}})
    req = urllib.request.Request(base + "/v1/" + surface, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as response:
        raw = response.read().decode()
    if streaming:
        events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        if surface == "chat/completions":
            content = "".join(c.get("delta", {}).get("content", "") or "" for e in events for c in e.get("choices", []))
            reasoning = "".join(c.get("delta", {}).get("reasoning_content", "") or "" for e in events for c in e.get("choices", []))
            assert any(c.get("finish_reason") == "stop" for e in events for c in e.get("choices", [])), events
        elif surface == "messages":
            content = "".join(e["delta"]["text"] for e in events if e.get("type") == "content_block_delta" and e["delta"]["type"] == "text_delta")
            reasoning = "".join(e["delta"]["thinking"] for e in events if e.get("type") == "content_block_delta" and e["delta"]["type"] == "thinking_delta")
            assert any(e.get("type") == "message_stop" for e in events), events
        else:
            content = "".join(e["delta"] for e in events if e.get("type") == "response.output_text.delta")
            reasoning = "".join(e["delta"] for e in events if e.get("type") == "response.reasoning_summary_text.delta")
            assert any(e.get("type") == "response.completed" for e in events), events
    else:
        result = json.loads(raw)
        if surface == "chat/completions":
            content = result["choices"][0]["message"]["content"]
            reasoning = result["choices"][0]["message"].get("reasoning_content")
            assert result["choices"][0]["finish_reason"] == "stop", result
            assert result["usage"]["completion_tokens"] <= 256, result
        elif surface == "messages":
            content = "".join(c["text"] for c in result["content"] if c["type"] == "text")
            reasoning = [c for c in result["content"] if c["type"] == "thinking" and c.get("thinking")]
            assert result["stop_reason"] == "end_turn", result
        else:
            content = "".join(c["text"] for e in result["output"] if e["type"] == "message" for c in e["content"] if c["type"] == "output_text")
            reasoning = [e for e in result["output"] if e["type"] == "reasoning" and e.get("summary")]
            assert result["status"] == "completed", result
    assert json.loads(content) == {"note": "</think> is data"}, content
    assert reasoning, "thinking was silently disabled"
    print(f"PASS: {surface}, stream={streaming}: bounded thinking and exact schema payload", flush=True)


if __name__ == "__main__":
    for surface in ("chat/completions", "messages", "responses"):
        for streaming in (False, True):
            check(sys.argv[1].rstrip("/"), surface, streaming)
