import os
import re

import pytest

from utils import ServerPreset

# Tests support for OpenAI-style custom tools as per:
#  https://developers.openai.com/api/docs/guides/function-calling?api-mode=responses&lang=python#custom-tools
# Custom tools can have their inputs constrained according to CFG

@pytest.fixture
def server():
    server = ServerPreset.small_test()
    server.start()
    return server

# OpenAI supports Lark and regex for CFG formats. By default, llama.cpp only supports GBNF and JSON schema.
# However, llama.cpp supports Lark and Regex via llguidance. Set LLAMA_TEST_LLGUIDANCE=1 to run these OpenAI examples on a build with LLAMA_LLGUIDANCE=ON.
requires_llguidance = pytest.mark.skipif(
    os.environ.get("LLAMA_TEST_LLGUIDANCE") != "1", reason="requires LLAMA_LLGUIDANCE=ON"
)


def custom_call(response, name):
    # A valid tool request must succeed before we inspect its output.
    assert response.status_code == 200, response.body
    calls = [item for item in response.body["output"] if item["type"] == "custom_tool_call"]
    # Require exactly one custom call, not plain text or a JSON function call.
    assert len(calls) == 1, response.body["output"]
    call = calls[0]
    # Check the name so the client dispatches to the intended tool.
    assert call["name"] == name
    # Only a completed call is ready to execute.
    assert call["status"] == "completed", call
    # The client needs a call ID to associate its result with this call.
    assert call["call_id"]
    # The custom-tool contract carries raw text, not a structured object.
    assert isinstance(call["input"], str)
    return call


def count_input_tokens(server, tools, history):
    response = server.make_request("POST", "/v1/responses/input_tokens", data={
        "tools": tools,
        "input": history,
    })
    # The server must accept the replay before it can build the next prompt.
    assert response.status_code == 200, response.body
    return response.body["input_tokens"]


@requires_llguidance
def test_custom_tool_lark_math_expression(server):
    # Test that the Lark grammar example from OpenAI docs works as-expected
    # https://developers.openai.com/api/docs/guides/function-calling?api-mode=responses#lark-cfg
    grammar = '''
start: expr
expr: term (SP ADD SP term)* -> add
| term
term: factor (SP MUL SP factor)* -> mul
| factor
factor: INT
SP: " "
ADD: "+"
MUL: "*"
%import common.INT
'''
    response = server.make_request("POST", "/v1/responses", data={
        "input": "Use the math_exp tool to add four plus four.",
        "tools": [{
            "type": "custom",
            "name": "math_exp",
            "description": "Creates valid mathematical expressions",
            "format": {"type": "grammar", "syntax": "lark", "definition": grammar},
        }],
        "tool_choice": "required",
        "parallel_tool_calls": False,
        "max_output_tokens": 256,
        "temperature": 0.0,
    })
    call = custom_call(response, "math_exp")
    # Check the grammar, not whether the small model did the requested math.
    assert re.fullmatch(r"[0-9]+(?: [*+] [0-9]+)*", call["input"]), call


@requires_llguidance
def test_custom_tool_regex_timestamp(server):
    # Test that the Regex example from OpenAI docs works as-expected
    # https://developers.openai.com/api/docs/guides/function-calling?api-mode=responses#regex-cfg
    grammar = (
        r"^(?P<month>January|February|March|April|May|June|July|August|September|October|November|December)"
        r"\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+(?P<year>\d{4})\s+at\s+"
        r"(?P<hour>0?[1-9]|1[0-2])(?P<ampm>AM|PM)$"
    )
    response = server.make_request("POST", "/v1/responses", data={
        "input": "Use the timestamp tool to save a timestamp for August 7th 2025 at 10AM.",
        "tools": [{
            "type": "custom",
            "name": "timestamp",
            "description": "Saves a timestamp in date + time in 24-hr format.",
            "format": {"type": "grammar", "syntax": "regex", "definition": grammar},
        }],
        "tool_choice": "required",
        "parallel_tool_calls": False,
        "max_output_tokens": 256,
        "temperature": 0.0,
    })
    call = custom_call(response, "timestamp")
    # Check the entire raw input against the regex, not the exact date the model picked.
    assert re.fullmatch(grammar, call["input"]), call


def test_custom_tool_gbnf_chess_move(server):
    # Test that the GBNF example from our own grammar engine docs works as-expected
    # https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md#example
    # Adapt chess.gbnf to accept one move rather than a game transcript.
    grammar = '''
root    ::= move
move    ::= (pawn | nonpawn | castle) [+#]?
nonpawn ::= [NBKQR] [a-h]? [1-8]? "x"? [a-h] [1-8]
pawn    ::= ([a-h] "x")? [a-h] [1-8] ("=" [NBKQR])?
castle  ::= "O-O" "-O"?
'''
    tool = {
        "type": "custom",
        "name": "apply_chess_move",
        "description": "Applies a single chess move.",
        "format": {"type": "grammar", "syntax": "gbnf", "definition": grammar},
    }
    user_input = {"role": "user", "content": "Use the apply_chess_move tool with the exact coordinate notation e2e4."}
    request = {
        "input": [user_input],
        "tool_choice": "required",
        "parallel_tool_calls": False,
        "max_output_tokens": 256,
        "temperature": 0.0,
    }

    invalid_tool = {**tool, "format": {**tool["format"], "definition": 'root ::= ("e4"'}}
    rejected = server.make_request("POST", "/v1/responses", data={**request, "tools": [invalid_tool]})
    # Malformed GBNF is a client error, not a reason to generate without a constraint.
    assert rejected.status_code == 400, rejected.body
    # Report the grammar as the cause so the caller knows what to fix.
    assert re.search(r"\b(?:grammar|gbnf)\b", rejected.body["error"]["message"], re.IGNORECASE), rejected.body

    response = server.make_request("POST", "/v1/responses", data={**request, "tools": [tool]})
    call = custom_call(response, "apply_chess_move")
    # A valid grammar must still work after rejection; check notation, not board legality.
    assert re.fullmatch(r"(?:[NBKQR][a-h]?[1-8]?x?[a-h][1-8]|(?:[a-h]x)?[a-h][1-8](?:=[NBKQR])?|O-O(?:-O)?)[+#]?", call["input"]), call

    # Replay the actual call with a stubbed client result; no chess engine is needed.
    result = {"type": "custom_tool_call_output", "call_id": call["call_id"], "output": "Move applied."}
    original_count = count_input_tokens(server, [tool], [user_input, call, result])
    longer_result = {**result, "output": "Move applied. The board was updated and it is now the opponent's turn."}
    # Changing only the result must change the prompt, or the adapter silently dropped it.
    assert count_input_tokens(server, [tool], [user_input, call, longer_result]) > original_count