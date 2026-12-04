import json
from pathlib import Path

from factory.avatar.judges import grok

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/avatar/grok"


def _images(tmp_path):
    out = []
    for index in range(6):
        path = tmp_path / f"panel-{index}.png"
        path.write_bytes(b"\x89PNG\r\n\x1a\nfixture")
        out.append(path)
    return out


def _transport(name):
    payload = json.loads((FIXTURES / name).read_text("utf-8"))
    return lambda _request, _timeout: payload


def test_absent_key_is_unavailable_and_never_calls_transport(tmp_path):
    called = []
    result = grok.judge("same prompt", _images(tmp_path), api_key="",
                        transport=lambda *_a: called.append(True))
    assert result["verdict"] == "UNAVAILABLE"
    assert result["family"] == "xai"
    assert result["verdict_source"] == "grok"
    assert called == []


def test_recorded_pass_response(tmp_path):
    result = grok.judge("same prompt", _images(tmp_path), api_key="fixture",
                        transport=_transport("pass.json"))
    assert result["verdict"] == "PRESCREEN_PASS"
    assert result["family"] == "xai"
    assert result["image_count"] == 6


def test_recorded_fail_response(tmp_path):
    result = grok.judge("same prompt", _images(tmp_path), api_key="fixture",
                        transport=_transport("fail.json"))
    assert result["verdict"] == "PRESCREEN_FAIL"


def test_malformed_response_is_unavailable(tmp_path):
    result = grok.judge("same prompt", _images(tmp_path), api_key="fixture",
                        transport=_transport("malformed.json"))
    assert result["verdict"] == "UNAVAILABLE"
    assert "machine-readable" in result["reason"]


def test_exactly_six_panels_are_required(tmp_path):
    result = grok.judge("same prompt", _images(tmp_path)[:5], api_key="fixture",
                        transport=_transport("pass.json"))
    assert result["verdict"] == "UNAVAILABLE"
    assert "six" in result["reason"]


def test_request_uses_same_prompt_and_all_six_panels(tmp_path):
    captured = {}
    payload = json.loads((FIXTURES / "pass.json").read_text("utf-8"))
    def transport(request, _timeout):
        captured.update(json.loads(request.data.decode("utf-8")))
        return payload
    result = grok.judge("identical prescreen prompt", _images(tmp_path),
                        api_key="fixture", transport=transport)
    content = captured["input"][0]["content"]
    assert content[0] == {"type": "input_text", "text": "identical prescreen prompt"}
    assert len([part for part in content if part["type"] == "input_image"]) == 6
    assert result["verdict"] == "PRESCREEN_PASS"
