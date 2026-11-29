import json
from types import SimpleNamespace as NS

import pytest

from rag import config
from rag.config import LLMSettings
from rag.llm import LLM, MAX_TOKENS


def test_missing_llm_settings_name_the_variables(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: None)  # do not read the real .env
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_MODEL", "some-model")
    with pytest.raises(RuntimeError, match="LLM_BASE_URL, LLM_API_KEY"):
        config.llm_settings()


def fake_response(text=None, calls=(), finish_reason="stop"):
    tool_calls = [NS(id=i, function=NS(name=n, arguments=a)) for i, n, a in calls] or None
    return NS(choices=[NS(message=NS(content=text, tool_calls=tool_calls), finish_reason=finish_reason)],
              usage=NS(prompt_tokens=100, completion_tokens=20))


def make_llm(tmp_path, response, log=True):
    settings = LLMSettings(base_url="http://x/v1", model="m", api_key="k", timeout=5,
                           log_path=str(tmp_path / "log.jsonl") if log else "")
    llm = LLM(settings)
    llm.sent = []  # the keyword arguments of every request

    def create(**kwargs):  # no network
        llm.sent.append(kwargs)
        return response
    llm.client = NS(chat=NS(completions=NS(create=create)))
    return llm


def test_written_tokens_are_capped_and_a_cut_off_reply_is_marked(tmp_path):
    llm = make_llm(tmp_path, fake_response(text="1. a long list ...", finish_reason="length"), log=False)
    reply = llm.chat([{"role": "user", "content": "hi"}])
    assert llm.sent[0]["max_tokens"] == MAX_TOKENS and reply.cut_off
    assert not make_llm(tmp_path, fake_response(text="ok"), log=False).chat([]).cut_off


def test_reply_keeps_raw_tool_arguments(tmp_path):
    llm = make_llm(tmp_path, fake_response(calls=[("c1", "add", '{"a": 1,')]), log=False)
    reply = llm.chat([{"role": "user", "content": "hi"}])
    assert reply.text is None and reply.tool_calls[0].arguments == '{"a": 1,'  # bad JSON is left to the loop
    assert (reply.prompt_tokens, reply.completion_tokens) == (100, 20)
    assert not (tmp_path / "log.jsonl").exists()


def test_log_has_the_whole_request_and_reply(tmp_path):
    llm = make_llm(tmp_path, fake_response(calls=[("c1", "add", '{"a": 1, "b": 2}')]))
    messages, tools = [{"role": "user", "content": "1 + 2?"}], [{"type": "function", "function": {"name": "add"}}]
    llm.chat(messages, tools)
    llm.chat(messages, tools)
    lines = (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    record = json.loads(lines[0])
    assert record["messages"] == messages and record["tools"] == tools
    assert record["reply"]["tool_calls"][0] == {"id": "c1", "name": "add", "arguments": '{"a": 1, "b": 2}'}
