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
    assert response.status_code == 200, response.body
    calls = [item for item in response.body["output"] if item["type"] == "custom_tool_call"]
    assert len(calls) == 1, response.body["output"]
    call = calls[0]
    assert call["name"] == name
    assert call["status"] == "completed", call
    assert call["call_id"]
    assert isinstance(call["input"], str)
    return call


def count_input_tokens(server, tools, history):
    response = server.make_request("POST", "/v1/responses/input_tokens", data={
        "tools": tools,
        "input": history,
    })
    assert response.status_code == 200, response.body
    return response.body["input_tokens"]


@requires_llguidance
def test_custom_tool_lark_math_expression(server):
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
    assert re.fullmatch(grammar, call["input"]), call


def test_custom_tool_gbnf_round_trip(server):
    # Native GBNF extension, using the single example payload from:
    # https://developers.openai.com/api/docs/guides/function-calling?api-mode=responses#lark-cfg
    tools = [{
        "type": "custom",
        "name": "math_exp",
        "description": "Creates valid mathematical expressions",
        "format": {"type": "grammar", "syntax": "gbnf", "definition": 'root ::= "4 + 4"'},
    }]
    # The prompt asks for a different expression so prompt-following alone cannot pass.
    user_input = {"role": "user", "content": "Use the math_exp tool with the exact expression 9 + 9."}
    response = server.make_request("POST", "/v1/responses", data={
        "input": [user_input],
        "tools": tools,
        "tool_choice": "required",
        "parallel_tool_calls": False,
        "max_output_tokens": 256,
        "temperature": 0.0,
    })
    call = custom_call(response, "math_exp")
    assert call["input"] == "4 + 4"

    # Only the call input is constrained. The caller can return arbitrary text.
    result = {"type": "custom_tool_call_output", "call_id": call["call_id"], "output": "8"}
    short_count = count_input_tokens(server, tools, [user_input, call, result])
    long_count = count_input_tokens(server, tools, [
        user_input, call, {**result, "output": "The calculator evaluated the expression and got a result of 8."},
    ])
    assert long_count > short_count


def test_custom_tool_gbnf_chess_move(server):
    # https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md#example
    # Adapt chess.gbnf to accept one move rather than a game transcript.
    grammar = '''
root    ::= move
move    ::= (pawn | nonpawn | castle) [+#]?
nonpawn ::= [NBKQR] [a-h]? [1-8]? "x"? [a-h] [1-8]
pawn    ::= ([a-h] "x")? [a-h] [1-8] ("=" [NBKQR])?
castle  ::= "O-O" "-O"?
'''
    response = server.make_request("POST", "/v1/responses", data={
        "input": "Use the apply_chess_move tool with the exact coordinate notation e2e4.",
        "tools": [{
            "type": "custom",
            "name": "apply_chess_move",
            "description": "Applies a single chess move.",
            "format": {"type": "grammar", "syntax": "gbnf", "definition": grammar},
        }],
        "tool_choice": "required",
        "parallel_tool_calls": False,
        "max_output_tokens": 256,
        "temperature": 0.0,
    })
    call = custom_call(response, "apply_chess_move")
    # Check notation, not whether the move is legal in any particular position.
    assert re.fullmatch(r"(?:[NBKQR][a-h]?[1-8]?x?[a-h][1-8]|(?:[a-h]x)?[a-h][1-8](?:=[NBKQR])?|O-O(?:-O)?)[+#]?", call["input"]), call


def test_custom_tool_freeform_replay(server):
    # https://developers.openai.com/api/docs/guides/function-calling?api-mode=responses#custom-tools
    # Replay the documented input as text; never execute code in the test.
    tools = [{"type": "custom", "name": "code_exec", "description": "Executes arbitrary Python code"}]
    user_input = {"role": "user", "content": "Use the code_exec tool to print hello world to the console."}
    call = {"type": "custom_tool_call", "name": "code_exec", "call_id": "call_code", "input": 'print("hello world")'}
    result = {"type": "custom_tool_call_output", "call_id": call["call_id"], "output": "hello world\n"}

    original_count = count_input_tokens(server, tools, [user_input, call, result])
    longer_call = {**call, "input": call["input"] + "\n# Print a greeting to the console."}
    longer_result = {**result, "output": result["output"] + "The program exited successfully."}
    assert count_input_tokens(server, tools, [user_input, longer_call, result]) > original_count
    assert count_input_tokens(server, tools, [user_input, call, longer_result]) > original_count