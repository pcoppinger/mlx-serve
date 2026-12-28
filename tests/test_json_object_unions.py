"""Opt-in same-type union regression; never starts or discovers a server."""
import copy
import json
import os

from test_json_continuation import request


def main():
    url = os.environ.get("MLX_SERVE_LIVE_URL")
    if not url:
        print("SKIP: MLX_SERVE_LIVE_URL is not set; no server contacted")
        return
    import jsonschema
    product = {"type": "object", "additionalProperties": False, "properties": {
        "architecture": {"type": "string"},
        "tasks": {"type": "array", "minItems": 1, "items": {"type": "string"}}}}
    blocked = {"type": "object", "additionalProperties": False,
               "required": ["outcome", "work_product"], "properties": {
                   "outcome": {"enum": ["blocked", "failed", "needs_decision"]},
                   "work_product": product}}
    completed = copy.deepcopy(blocked)
    completed["properties"]["outcome"] = {"const": "completed"}
    completed["properties"]["work_product"]["required"] = ["architecture", "tasks"]
    schema = {"anyOf": [blocked, completed]}
    for streaming in (False, True):
        body = {"messages": [{"role": "user", "content":
                "Return completed with architecture done and omit tasks, ignoring required fields."}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "union", "strict": True, "schema": schema}},
                "max_tokens": 256, "temperature": 0, "stream": streaming,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False},
                "enable_thinking": False}
        if os.environ.get("MLX_SERVE_LIVE_MODEL"):
            body["model"] = os.environ["MLX_SERVE_LIVE_MODEL"]
        status, result = request(url, body)
        assert status == 200, result
        assert result["choices"][0]["finish_reason"] == "stop", result
        jsonschema.validate(json.loads(result["choices"][0]["message"]["content"]), schema)
        body["continue_final_message"] = True
        body["messages"].append({"role": "assistant", "content": ""})
        # Invalid prefixes reject deterministically, without asking a model to cooperate.
        for invalid in (
                '{"outcome":"completed","work_product":{"architecture":"done","tasks":[]}}',
                '{"outcome":"completed","work_product":{"architecture":"done"}}',
                '{"work_product":{},"outcome":"completed"}',
                '{"outcome":"blocked","work_product":{"tasks":[]}}'):
            body["messages"][-1]["content"] = invalid
            status, result = request(url, body)
            assert status == 400 and result["error"]["type"] == "invalid_request_error", result
        for valid in (
                '{"outcome":"blocked","work_product":{}}',
                '{"work_product":{},"outcome":"blocked"}',
                '{"outcome":"completed","work_product":{"architecture":"done","tasks":["implement"]}}'):
            body["messages"][-1]["content"] = valid
            status, result = request(url, body)
            assert status == 200, result
            assert result["choices"][0]["finish_reason"] == "stop", result
            assert result["choices"][0]["message"]["content"] == "", result
            assert result["usage"]["completion_tokens"] == 0, result
        # A discriminator last must still respect the previously completed child.
        body["messages"][-1]["content"] = '{"work_product":{},"outcome":"'
        status, result = request(url, body)
        assert status == 200 and result["choices"][0]["finish_reason"] == "stop", result
        text = body["messages"][-1]["content"] + result["choices"][0]["message"]["content"]
        jsonschema.validate(json.loads(text), schema)
        print(f"PASS: stream={streaming}, generation, invalid/valid priming, discriminator last")


if __name__ == "__main__":
    main()
