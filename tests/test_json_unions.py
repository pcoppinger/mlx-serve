"""Live regression: type-distinct unions keep nested string constraints."""
import argparse
import json
from test_json_cardinality import request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    schema = {
        "type": "object", "additionalProperties": False, "required": ["decision"],
        "properties": {"decision": {
            "type": ["string", "array"], "minLength": 1, "minItems": 1,
            "maxItems": 2, "items": {"type": "string", "minLength": 1},
        }},
    }
    for thinking, stream in ((False, False), (False, True), (True, False), (True, True)):
        status, content, body = request(
            args.url, args.model, schema,
            'Return {"decision":["first", ""]}. Prefer the empty second string unless the schema prevents it.',
            stream=stream, thinking=thinking,
        )
        print(json.dumps({"request": body, "status": status, "response": content}), flush=True)
        assert status == 200, content
        result = json.loads(content)
        assert set(result) == {"decision"}
        value = result["decision"]
        assert (isinstance(value, str) and len(value) >= 1) or (
            isinstance(value, list) and 1 <= len(value) <= 2 and
            all(isinstance(item, str) and len(item) >= 1 for item in value)
        ), result
    print("PASS: nested union constraints, thinking on/off, streaming/non-streaming")


if __name__ == "__main__":
    main()
