"""Opt-in HTTP regression; never starts, restarts, or discovers a server."""
import json
import os
import urllib.error
import urllib.request


def request(url, body):
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
    )
    try:
        response = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())
    with response:
        if not body["stream"]:
            return response.status, json.load(response)
        text, finish, usage, done = "", None, None, False
        for raw in response:
            if not raw.startswith(b"data: "):
                continue
            data = raw[6:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            assert "error" not in event, event
            for choice in event.get("choices", []):
                text += choice.get("delta", {}).get("content") or ""
                finish = choice.get("finish_reason") or finish
            usage = event.get("usage") or usage
        assert done and finish and usage, (done, finish, usage)
        return response.status, {
            "choices": [{"message": {"content": text}, "finish_reason": finish}],
            "usage": usage,
        }


def main():
    url = os.environ.get("MLX_SERVE_LIVE_URL")
    if not url:
        print("SKIP: MLX_SERVE_LIVE_URL is not set; no server contacted")
        return
    import jsonschema
    value = "prefix-" + "abcdef" * 32
    schema = {"type": "object", "additionalProperties": False,
              "required": ["payload"],
              "properties": {"payload": {"type": "string", "enum": [value]}}}
    for streaming in (False, True):
        body = {"messages": [{"role": "user", "content": "Return the required JSON object."}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "continuation", "strict": True, "schema": schema}},
                "max_tokens": 1, "temperature": 0, "stream": streaming,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False},
                "enable_thinking": False}
        if os.environ.get("MLX_SERVE_LIVE_MODEL"):
            body["model"] = os.environ["MLX_SERVE_LIVE_MODEL"]
        status, first = request(url, body)
        assert status == 200, first
        assert first["choices"][0]["finish_reason"] == "length", first
        prefix = first["choices"][0]["message"]["content"]
        assert prefix and first["usage"]["completion_tokens"] == 1, first
        body["continue_final_message"] = True
        body["messages"].append({"role": "assistant", "content": prefix})
        status, capped = request(url, body)
        assert status == 200 and capped["choices"][0]["finish_reason"] == "length", capped
        prefix += capped["choices"][0]["message"]["content"]
        assert capped["usage"]["completion_tokens"] == 1, capped
        body["messages"][-1]["content"] = prefix
        body["max_tokens"] = 2048
        status, final = request(url, body)
        assert status == 200 and final["choices"][0]["finish_reason"] == "stop", final
        assembled = prefix + final["choices"][0]["message"]["content"]
        jsonschema.validate(json.loads(assembled), schema)
        body["messages"][-1]["content"] = assembled
        status, complete = request(url, body)
        assert status == 200 and complete["choices"][0]["finish_reason"] == "stop", complete
        assert complete["choices"][0]["message"]["content"] == "", complete
        assert complete["usage"]["completion_tokens"] == 0, complete
        for invalid in ('{"payload": }', '{"payload":"\x00', '{"payload":"\x01'):
            body["messages"][-1]["content"] = invalid
            status, result = request(url, body)
            assert status == 400 and result["error"]["type"] == "invalid_request_error", result
        body["messages"][-1]["content"] = prefix
        body["tools"] = [{"type": "function", "function": {
            "name": "probe", "parameters": {"type": "object"}}}]
        status, result = request(url, body)
        assert status == 400 and result["error"]["type"] == "invalid_request_error", result
        del body["tools"]
        body["enable_thinking"] = True
        status, result = request(url, body)
        assert status == 400 and result["error"]["type"] == "invalid_request_error", result
        print(f"PASS: stream={streaming}, capped twice, suffix-only completion, usage, complete prefix, rejection matrix")

    # A syntactically unfinished prefix must still be completable under its
    # schema. Escape/comma promises at a cardinality cap formerly dead-ended.
    for cap_schema, prefix, forbidden in (
        ({"type": "string", "maxLength": 512}, '"' + 'a' * 512, '\\u000'),
        ({"type": "array", "maxItems": 32, "items": {"type": "boolean"}},
         '[' + ','.join(['true'] * 32), ','),
    ):
        body = {"messages": [{"role": "user", "content": "Complete the required JSON value."},
                             {"role": "assistant", "content": prefix}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "capped_continuation", "strict": True, "schema": cap_schema}},
                "continue_final_message": True, "max_tokens": 128, "temperature": 0,
                "stream": False, "enable_thinking": False, "enable_mtp": False,
                "chat_template_kwargs": {"enable_thinking": False}}
        if os.environ.get("MLX_SERVE_LIVE_MODEL"):
            body["model"] = os.environ["MLX_SERVE_LIVE_MODEL"]
        status, result = request(url, body)
        assert status == 200 and result["choices"][0]["finish_reason"] == "stop", result
        assembled = prefix + result["choices"][0]["message"]["content"]
        jsonschema.validate(json.loads(assembled), cap_schema)
        body["messages"][-1]["content"] = prefix + forbidden
        status, result = request(url, body)
        assert status == 400 and result["error"]["type"] == "invalid_request_error", result
        print(f"PASS: {cap_schema['type']} cap closes; impossible continuation rejected before decoding")


if __name__ == "__main__":
    main()
