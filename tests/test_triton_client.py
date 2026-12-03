"""Unit tests for TritonClient: request shape, error contract, pool sizing."""
import json
from unittest.mock import MagicMock

import pytest
import requests

from skimgpt.triton_client import TritonClient


def _client(**kw):
    return TritonClient(temperature=0, top_p=0.95, max_tokens=1, **kw)


def _ok_response(body):
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = body
    return resp


def test_generate_posts_payload_and_returns_response():
    client = _client(server_url="http://triton.test/", model_name="m")
    client.session.post = MagicMock(return_value=_ok_response({"text_output": "1"}))

    result = client.generate("prompt text")

    assert result == {"text_output": "1"}
    (url,), kwargs = client.session.post.call_args
    assert url == "http://triton.test/v2/models/m/generate"
    payload = kwargs["json"]
    assert payload["text_input"] == "prompt text"
    assert payload["stream"] is False
    assert payload["exclude_input_in_output"] is True
    assert json.loads(payload["sampling_parameters"]) == {
        "temperature": 0, "top_p": 0.95, "max_tokens": 1,
    }
    assert kwargs["timeout"] == (client.connect_timeout, client.read_timeout)


def test_generate_explicit_sampling_parameters_override_defaults():
    client = _client()
    client.session.post = MagicMock(return_value=_ok_response({"text_output": "0"}))

    client.generate("p", sampling_parameters={"temperature": 0.7, "max_tokens": 5})

    payload = client.session.post.call_args.kwargs["json"]
    assert json.loads(payload["sampling_parameters"]) == {
        "temperature": 0.7, "max_tokens": 5,
    }


def test_generate_timeout_returns_error_dict():
    client = _client()
    client.session.post = MagicMock(side_effect=requests.exceptions.ReadTimeout("slow"))

    result = client.generate("p")

    assert result["error"] == "timeout"
    assert "text_output" not in result


def test_generate_http_error_returns_status_and_body():
    client = _client()
    err_resp = MagicMock(status_code=500, text="NoFreeBlocksError: engine wedged")
    resp = MagicMock()
    resp.raise_for_status.side_effect = requests.exceptions.HTTPError(response=err_resp)
    client.session.post = MagicMock(return_value=resp)

    result = client.generate("p")

    assert result["error"] == "request_failed"
    assert result["status_code"] == 500
    assert "NoFreeBlocksError" in result["response_body"]


def test_generate_connection_error_has_no_status():
    client = _client()
    client.session.post = MagicMock(
        side_effect=requests.exceptions.ConnectionError("refused"))

    result = client.generate("p")

    assert result["error"] == "request_failed"
    assert result["status_code"] is None


@pytest.mark.parametrize("n", [1, 10, 32])
def test_connection_pool_sized_to_max_concurrency(n):
    client = _client(max_concurrency=n)
    adapter = client.session.get_adapter("https://xdddev.chtc.io/triton")
    assert adapter._pool_maxsize == n


def test_check_server_health():
    client = _client()
    client.session.get = MagicMock(return_value=MagicMock(status_code=200))
    assert client.check_server_health() is True
    client.session.get = MagicMock(return_value=MagicMock(status_code=503))
    assert client.check_server_health() is False
    client.session.get = MagicMock(
        side_effect=requests.exceptions.ConnectionError("down"))
    assert client.check_server_health() is False
