import pytest
from openai import OpenAI
from utils import *

server: ServerProcess

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()

def test_responses_with_openai_library():
    global server
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    res = client.responses.create(
        model="gpt-4.1",
        input=[
            {"role": "system", "content": "Book"},
            {"role": "user", "content": "What is the best book"},
        ],
        max_output_tokens=8,
        temperature=0.8,
    )
    assert res.id.startswith("resp_")
    assert res.output[0].id is not None
    assert res.output[0].id.startswith("msg_")
    assert match_regex("(Suddenly)+", res.output_text)
    assert res.status == "incomplete"
    assert res.incomplete_details.reason == "max_output_tokens"

@pytest.mark.parametrize("capped", [
    pytest.param(False, id="completed-before-cap"),  # Grammar ends generation after "Suddenly".
    pytest.param(True, id="incomplete-at-cap"),      # The unconstrained fixture hits its eight-token budget.
])
def test_responses_stream_with_openai_library(capped):
    global server
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    extra_body = {} if capped else {"extra_params": {"grammar": 'root ::= "Suddenly"'}}
    stream = list(client.responses.create(
        model="gpt-4.1",
        input=[
            {"role": "system", "content": "Book"},
            {"role": "user", "content": "What is the best book"},
        ],
        max_output_tokens=8 if capped else 64,
        temperature=0.8,
        stream=True,
        extra_body=extra_body,
    ))

    gathered_text = ''
    resp_id = ''
    msg_id = ''
    terminal = []
    for r in stream:
        if r.type == "response.created":
            assert r.response.id.startswith("resp_")
            resp_id = r.response.id
        if r.type == "response.in_progress":
            assert r.response.id == resp_id
        if r.type == "response.output_item.added":
            assert r.item.id is not None
            assert r.item.id.startswith("msg_")
            msg_id = r.item.id
        if (r.type == "response.content_part.added" or
            r.type == "response.output_text.delta" or
            r.type == "response.output_text.done" or
            r.type == "response.content_part.done"):
            assert r.item_id == msg_id
        if r.type == "response.output_item.done":
            assert r.item.id == msg_id

        if r.type == "response.output_text.delta":
            gathered_text += r.delta
        if r.type in {"response.completed", "response.incomplete", "response.failed"}:
            terminal.append(r.type)

    status = "incomplete" if capped else "completed"
    assert terminal == [f"response.{status}"]
    assert stream[-1].type == terminal[0]
    response = stream[-1].response
    assert response.status == status
    assert response.id == resp_id
    assert response.output[0].id == msg_id
    assert gathered_text == response.output_text
    if capped:
        assert response.incomplete_details.reason == "max_output_tokens"
        assert match_regex("(Suddenly)+", response.output_text)
    else:
        assert response.incomplete_details is None
        assert response.output_text == "Suddenly"


def test_responses_context_limit():
    global server
    server.n_ctx = 256
    server.n_slots = 1
    server.enable_ctx_shift = False
    server.start()

    res = server.make_request("POST", "/v1/responses", data={
        "input": "Book",
        "max_output_tokens": 1024,
        # The context fills before the grammar can end or the output budget runs out.
        "extra_params": {"grammar": 'root ::= "Suddenly"{512}'},
    })
    assert res.status_code == 200
    assert 0 < res.body["usage"]["output_tokens"] < 1024
    assert res.body["status"] == "incomplete"
    assert res.body["incomplete_details"] == {"reason": "context_limit"}


def test_responses_stream_with_llama_telemetry():
    global server
    server.n_ctx = 256
    server.n_batch = 32
    server.n_slots = 1
    server.start()

    saw_progress = False
    saw_delta_timings = False
    incomplete = None

    res = server.make_stream_request("POST", "/responses", data={
        "input": "This is a test" * 10,
        "max_output_tokens": 8,
        "temperature": 0.8,
        "stream": True,
        "timings_per_token": True,
        "return_progress": True,
    })

    for data in res:
        if "prompt_progress" in data:
            assert data["type"] == "response.in_progress"
            assert data["prompt_progress"]["total"] > 0
            assert data["prompt_progress"]["processed"] >= data["prompt_progress"]["cache"]
            saw_progress = True
        if "timings" in data:
            assert "prompt_per_second" in data["timings"]
            assert "predicted_per_second" in data["timings"]
            if data["type"] == "response.output_text.delta":
                saw_delta_timings = True
        if data["type"] == "response.incomplete":
            incomplete = data

    assert saw_progress
    assert saw_delta_timings
    assert incomplete is not None
    assert "usage" in incomplete["response"]
    assert "timings" in incomplete
