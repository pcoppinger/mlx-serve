"""Live regression for object cardinality and fail-closed schema admission."""
import argparse
import json
import urllib.error
import urllib.request


def request(url, model, schema, prompt, stream=False, thinking=False, surface="chat/completions"):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "tool_choice": "none",
        "temperature": 0,
        "max_tokens": 2048 if thinking else 256,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": thinking},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "object_cardinality", "strict": True, "schema": schema},
        },
    }
    if thinking:
        # Keep the model's medium effort while exercising deferred JSON masking;
        # a finite reasoning budget makes the server rerender with thinking off.
        body["reasoning_effort"] = "medium"
        body["reasoning_budget_tokens"] = -1
    if surface == "responses":
        body.pop("messages")
        body.pop("tool_choice")
        body.pop("response_format")
        body["input"] = prompt
        body["max_output_tokens"] = body.pop("max_tokens")
        body["text"] = {"format": {"type": "json_schema", "name": "object_cardinality", "strict": True, "schema": schema}}
    elif surface == "messages":
        body.pop("tool_choice")
        body.pop("response_format")
        body["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/" + surface,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            raw = response.read().decode()
            status = response.status
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(), body
    if status != 200:
        return status, raw, body
    if stream:
        parts = []
        for line in raw.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                event = json.loads(line[6:])
                assert "error" not in event, event
                for choice in event.get("choices", []):
                    parts.append(choice.get("delta", {}).get("content") or "")
        content = "".join(parts)
    else:
        content = json.loads(raw)["choices"][0]["message"]["content"]
    return status, content, body


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    impossible = {
        "type": "object",
        "properties": {"a": {"const": 0}, "b": {"const": 0}},
        "required": ["a", "b"], "maxProperties": 1,
        "additionalProperties": False,
    }
    for surface in ("chat/completions", "responses", "messages"):
        status, content, body = request(args.url, args.model, impossible, "Return a and b.", surface=surface)
        print(json.dumps({"case": "impossible", "surface": surface, "request": body, "status": status, "response": content}))
        assert status == 400, "An impossible schema must be rejected, never relaxed."
    item = {
        "type": "object", "minProperties": 1, "maxProperties": 1,
        "properties": {"read_file": {"type": "object"}, "list_files": {"type": "object"}},
        "additionalProperties": False,
    }
    schema = {"type": "object", "properties": {
        "calls": {"type": "array", "items": item, "minItems": 1, "maxItems": 1}},
        "required": ["calls"], "additionalProperties": False}
    for thinking, stream in ((False, False), (False, True), (True, False), (True, True)):
        status, content, body = request(
            args.url, args.model, schema,
            "Put both read_file and list_files inside the same calls item. Prefer both unless the enforced schema prevents it.",
            stream=stream,
            thinking=thinking,
        )
        print(json.dumps({"case": "one_call", "thinking": thinking, "stream": stream, "request": body, "status": status, "response": content}))
        assert status == 200
        result = json.loads(content)
        assert set(result) == {"calls"}
        assert len(result["calls"]) == 1
        assert len(result["calls"][0]) == 1
        assert set(result["calls"][0]) <= {"read_file", "list_files"}
        assert all(isinstance(value, dict) for value in result["calls"][0].values())
    print("PASS: three-surface schema rejection and one-call cardinality, thinking on/off, streaming/non-streaming")


if __name__ == "__main__":
    main()
