"""Deferred tools are a catalog, not an allowlist of callable functions.

Messages loads a catalog entry by name through a typed tool_reference.
Responses client search hands back definitions through tool_search_output.
In both cases the result must match the search call, and plain text is not discovery.
No test executes a tool.
"""

from pathlib import Path

import pytest

from utils import ServerPreset


CLIENT_SEARCH = {
    "type": "tool_search", "execution": "client",
    "description": "Search for a tool",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                   "required": ["query"], "additionalProperties": False},
}
SEARCH_HIT = {
    "type": "function", "name": "get_shipping_eta", "defer_loading": True,
    "description": "Look up the shipping estimate for a specific order",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}},
}

@pytest.fixture
def deferred_server():
    server = ServerPreset.tinyllama2()
    server.jinja = True
    server.chat_template_file = str(Path(__file__).resolve().parents[4] / "models/templates/LFM3.jinja")
    server.start()
    return server


def test_messages_tool_reference_unlocks_a_deferred_tool(deferred_server):
    # Register an eager search function and a deferred target in the same catalog.
    tools = [
        {"name": "tool_search", "input_schema": CLIENT_SEARCH["parameters"]},
        {"name": SEARCH_HIT["name"], "input_schema": SEARCH_HIT["parameters"], "defer_loading": True},
    ]
    user = {"role": "user", "content": "Find the shipping estimate."}
    target = {"type": "tool", "name": SEARCH_HIT["name"]}

    def count(messages, choice=target):
        # Token counting builds the real prompt and grammar without sampling.
        return deferred_server.make_request("POST", "/v1/messages/count_tokens", data={
            "messages": messages, "tools": tools, "tool_choice": choice,
        })

    # A name being in the catalog does not make the target callable.
    before = count([user])
    assert before.status_code == 400, before.body
    assert "eligible tool" in before.body["error"]["message"]
    eager = count([user], {"type": "tool", "name": "tool_search"})
    assert eager.status_code == 200, eager.body

    # Replay the assistant's search call, then attach the client's result to its ID.
    search = {"role": "assistant", "content": [{
        "type": "tool_use", "id": "search_1", "name": "tool_search", "input": {"query": "shipping"},
    }]}

    def result(content, call_id="search_1"):
        return {"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": call_id, "content": content,
        }]}

    text = count([user, search, result(SEARCH_HIT["name"])])
    assert text.status_code == 400, text.body
    assert "eligible tool" in text.body["error"]["message"]

    reference = [{"type": "tool_reference", "tool_name": SEARCH_HIT["name"]}]
    wrong_id = count([user, search, result(reference, "wrong_id")])
    assert wrong_id.status_code == 400, wrong_id.body
    assert "matching tool call" in wrong_id.body["error"]["message"]

    # Only the matching typed reference makes the selected target callable.
    after = count([user, search, result(reference)])
    assert after.status_code == 200, after.body
    assert after.body["input_tokens"] > eager.body["input_tokens"]


def test_responses_client_search_replay(deferred_server):
    server = deferred_server

    # Responses replays a typed search call and returns the selected tool definitions.
    user = {"role": "user", "content": "Find the shipping tool"}
    call = {
        "type": "tool_search_call", "execution": "client", "status": "completed",
        "id": "tsc_example", "call_id": "call_example", "arguments": {"query": "shipping estimate"},
    }
    output = {
        "type": "tool_search_output", "execution": "client", "status": "completed",
        "call_id": call["call_id"], "tools": [SEARCH_HIT],
    }

    def count(items, tools=None, **kwargs):
        body = {"input": items, **kwargs}
        if tools is not None:
            body["tools"] = tools
        return server.make_request("POST", "/v1/responses/input_tokens", data=body)

    # An empty result does not load anything; a matching result adds the selected schema.
    empty = count([user, call, {**output, "tools": []}], [CLIENT_SEARCH])
    assert empty.status_code == 200, empty.body
    hidden = count([user, call, {**output, "tools": []}], [CLIENT_SEARCH, SEARCH_HIT])
    assert hidden.status_code == 200, hidden.body
    assert hidden.body == empty.body
    revealed = count([user, call, output], [CLIENT_SEARCH])
    assert revealed.status_code == 200, revealed.body
    assert revealed.body["input_tokens"] > hidden.body["input_tokens"]
    assert count([user, call, output], [CLIENT_SEARCH, SEARCH_HIT]).body == revealed.body
    # The continuation can replay just the input items, without resending the search definition.
    target_choice = {"type": "function", "name": SEARCH_HIT["name"]}
    replay = count([user, call, output], tool_choice=target_choice)
    assert replay.status_code == 200, replay.body
    unavailable = count([user], [CLIENT_SEARCH, SEARCH_HIT], tool_choice=target_choice)
    assert unavailable.status_code == 400, unavailable.body

    # A result is valid only for its own outstanding search call, not its item ID.
    for invalid in (
        [user, call, {**output, "call_id": call["id"]}],
        [user, call, output, output],
        [user, call, user, output],
        [user, call, {"type": "function_call_output", "call_id": call["call_id"], "output": "wrong kind"}],
        [user, {"type": "function_call", "name": "tool_search", "call_id": call["call_id"],
                "arguments": '{"query":"shipping estimate"}'}, output],
    ):
        res = count(invalid, [CLIENT_SEARCH])
        assert res.status_code == 400, res.body
        assert "call_id" in res.body["error"]["message"]

    for unsupported in (
        count([user], [{"type": "tool_search"}]),
        count([user, call, {**output, "tools": [{"type": "namespace", "name": "shipping", "tools": [SEARCH_HIT]}]}]),
        count([user, call, output], [CLIENT_SEARCH, {**SEARCH_HIT, "defer_loading": False}]),
    ):
        assert unsupported.status_code == 400, unsupported.body


@pytest.mark.parametrize("stream", [False, True])
def test_responses_client_search_call(stream):
    server = ServerPreset.small_test()
    server.start()

    # The fixture model is trained for tool calls with its own template.
    body = {
        "input": "Call tool_search with query shipping.", "tools": [CLIENT_SEARCH],
        "tool_choice": {"type": "tool_search"}, "parallel_tool_calls": False,
        "temperature": 0, "max_output_tokens": 256, "stream": stream,
        "extra_params": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    if stream:
        events = list(server.make_stream_request("POST", "/v1/responses", data=body))
        output = next(ev["response"]["output"] for ev in events if ev["type"] == "response.completed")
        call = next(item for item in output if item["type"] == "tool_search_call")
        added = next(ev["item"] for ev in events if ev["type"] == "response.output_item.added"
                     and ev["item"]["id"] == call["id"])
        done = next(ev["item"] for ev in events if ev["type"] == "response.output_item.done"
                    and ev["item"]["id"] == call["id"])
        assert added["type"] == "tool_search_call"
        assert added["call_id"] == call["call_id"]
        assert done == call
        assert not any(ev["type"] == "response.function_call_arguments.delta" for ev in events)
    else:
        res = server.make_request("POST", "/v1/responses", data=body)
        assert res.status_code == 200, res.body
        call = next(item for item in res.body["output"] if item["type"] == "tool_search_call")

    assert call["execution"] == "client"
    assert call["status"] == "completed"
    assert call["id"].startswith("tsc_")
    assert call["call_id"].startswith("call_")
    assert call["arguments"] == {"query": "shipping"}
