#!/usr/bin/env python3
"""Opt-in HTTP qualification against an explicitly supplied candidate server.

Never starts/stops a server or sends model load/unload requests. The caller must
keep the supplied candidate model resident: normal HTTP model resolution still
applies. This test DOES request
one-token generations to compare exact rendered usage; do not aim it at a
historical Teams run. Use the already-loaded candidate model explicitly.
"""
import argparse
import hashlib
import json
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    def post(path, body, expected=200):
        request = urllib.request.Request(args.base_url.rstrip("/") + path,
                                         data=body, headers={"Content-Type": "application/json"})
        try:
            response = urllib.request.urlopen(request, timeout=180)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            raw = response.read()
            assert response.status == expected, (path, response.status, raw)
            return json.loads(raw)

    def encode(messages, **extra):
        return json.dumps(dict(model=args.model, messages=messages, max_tokens=1,
                               stream=False, temperature=0, **extra),
                          separators=(",", ":"), ensure_ascii=False).encode()

    basic = [{"role": "user", "content": "Reply with one word."}]
    cases = [
        encode(basic),
        encode([{"role": "system", "content": "Retain the original authority. " * 8000},
                {"role": "user", "content": "Reply with one word."}]),
        encode(basic, tools=[{"type": "function", "function": {
            "name": "read_file", "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}}, "required": ["path"]}}}]),
        encode(basic, response_format={"type": "json_schema", "json_schema": {
            "name": "result", "strict": True, "schema": {"type": "object",
                "properties": {"validates": {"type": "array", "maxItems": 0,
                                                "items": {"type": "integer"}}},
                "required": ["validates"], "additionalProperties": False}}}),
        encode(basic + [{"role": "assistant", "content": '{"validates":'}],
               continue_final_message=True, response_format={"type": "json_schema",
               "json_schema": {"name": "result", "strict": True, "schema": {
                   "type": "object", "properties": {"validates": {"type": "array",
                       "maxItems": 0, "items": {"type": "integer"}}},
                   "required": ["validates"], "additionalProperties": False}}}),
    ]
    for number, body in enumerate(cases):
        counted = post("/v1/chat/token-count", body)
        assert counted["model"] == args.model
        assert counted["request_sha256"] == hashlib.sha256(body).hexdigest()
        assert 0 < counted["prompt_tokens"] < counted["context_tokens"]
        repeated = post("/v1/chat/token-count", body)
        assert repeated == counted, "identical count request drifted"
        generated = post("/v1/chat/completions", body)
        assert generated["usage"]["prompt_tokens"] == counted["prompt_tokens"], (counted, generated)
        print(json.dumps({"scenario": number, "request_bytes": len(body),
                          "request_sha256": counted["request_sha256"],
                          "rendered_prompt_tokens": counted["prompt_tokens"], "status": "PASS"}))

    for bad in [b"42", b'{"messages":"invalid"}',
                encode([{"role": "user", "content": [{"type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AA=="}}]}])]:
        post("/v1/chat/token-count", bad, expected=400)
    print("PASS: exact rendered count, template/tools/schema/continuation parity, malformed/media rejection")


if __name__ == "__main__":
    main()
