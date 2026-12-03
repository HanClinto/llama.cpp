"""Run against llama-server with --jinja and an LFM3 or GLM 5.x deferred-tool template.

    python deferred_tool_smoke.py http://127.0.0.1:8080 [messages|responses|both]

Uses client search with one inert tool. No tool is executed.
With --eligibility-only, replay a synthetic search call and check request acceptance
without requiring a model that can generate calls for the selected template.
"""
import argparse
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen

SEARCH = "tool_search"
TARGET = "fixture_ping"
SCHEMA = {"type": "object", "properties": {}, "additionalProperties": False}
PROMPT = "Use fixture_ping. Search for it first if necessary."


def post(base, endpoint, body, expected=200):
    request = Request(f"{base}/v1/{endpoint}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        response = urlopen(request, timeout=120)
    except HTTPError as exc:
        response = exc
    with response:
        data = json.load(response)
        assert response.status == expected, (endpoint, expected, response.status, data)
        return data


def messages(base, eligibility_only):
    initial = [{"role": "user", "content": PROMPT}]
    tools = [{"name": SEARCH, "input_schema": SCHEMA},
             {"name": TARGET, "input_schema": SCHEMA, "defer_loading": True}]

    def send(history, name, expected=200):
        return post(base, "messages", dict(messages=history, tools=tools, max_tokens=1 if eligibility_only else 256,
                    temperature=0, tool_choice={"type": "tool", "name": name}), expected)

    send(initial, TARGET, 400)
    if eligibility_only:
        call = {"type": "tool_use", "id": "search_1", "name": SEARCH, "input": {}}
    else:
        call = one_item(send(initial, SEARCH)["content"], "tool_use")
        assert call["name"] == SEARCH, call
    history = initial + [{"role": "assistant", "content": [call]}]

    def result(content, call_id=call["id"]):
        return history + [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id,
                                                         "content": content}]}]

    send(result(TARGET), TARGET, 400)
    reference = [{"type": "tool_reference", "tool_name": TARGET}]
    send(result(reference, "wrong"), TARGET, 400)
    content = send(result(reference), TARGET)["content"]
    if not eligibility_only:
        assert one_item(content, "tool_use")["name"] == TARGET, content


def one_item(items, kind):
    matches = [item for item in items if item["type"] == kind]
    assert len(matches) == 1, (kind, items)
    return matches[0]


def responses(base, eligibility_only):
    initial = [{"role": "user", "content": PROMPT}]
    search = {"type": "tool_search", "execution": "client", "parameters": SCHEMA}
    target = {"type": "function", "name": TARGET, "parameters": SCHEMA, "defer_loading": True}

    def send(history, choice, expected=200, tools=None):
        return post(base, "responses", dict(input=history, tools=[search] if tools is None else tools,
                    max_output_tokens=1 if eligibility_only else 256, temperature=0, tool_choice=choice), expected)

    choose_target = {"type": "function", "name": TARGET}
    send(initial, choose_target, 400, [search, target])
    if eligibility_only:
        call = {"type": "tool_search_call", "execution": "client", "status": "completed",
                "call_id": "search_1", "arguments": {}}
    else:
        call = one_item(send(initial, "required")["output"], "tool_search_call")
    history = initial + [call]
    output = {"type": "tool_search_output", "execution": "client", "status": "completed",
              "call_id": call["call_id"], "tools": [target]}
    send(history + [dict(output, call_id="wrong")], choose_target, 400)
    items = send(history + [output], choose_target)["output"]
    if not eligibility_only:
        assert one_item(items, "function_call")["name"] == TARGET, items
        body = dict(input=initial, tools=[search], tool_choice={"type": "tool_search"},
                    stream=True, max_output_tokens=256, temperature=0)
        request = Request(f"{base}/v1/responses", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as stream:
            events = [json.loads(line[6:]) for line in stream if line.startswith(b"data: {")]
        done, = [event["item"] for event in events if event["type"] == "response.output_item.done"
                 and event["item"]["type"] == "tool_search_call"]
        added, = [event["item"] for event in events if event["type"] == "response.output_item.added"
                  and event["item"]["id"] == done["id"]]
        assert added["type"] == "tool_search_call" and added["call_id"] == done["call_id"], (added, done)
        assert done["status"] == "completed" and isinstance(done["arguments"], dict), done
        assert not any(event["type"] == "response.function_call_arguments.delta" for event in events), events


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("endpoint", nargs="?", choices=("messages", "responses", "both"), default="both")
    parser.add_argument("--eligibility-only", action="store_true")
    args = parser.parse_args()
    for check in (messages, responses):
        if args.endpoint in ("both", check.__name__):
            check(args.url.rstrip("/"), args.eligibility_only)
            print(f"PASS /v1/{check.__name__}")
