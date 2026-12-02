"""The chat model behind the agent, through any OpenAI-compatible API (set in .env).

    llm = LLM.load()
    reply = llm.chat(messages, tools)    # reply.text, reply.tool_calls, tokens, seconds

Check that the model calls tools:  python -m rag.llm

With LLM_LOG=<file> in .env, every request (messages and tool schemas) and its reply or error is appended to that
file as one JSON line, to see the whole context of each call. A relative path is taken from the project folder.
"""

import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import openai

from rag.config import PROJECT_DIR, LLMSettings, llm_settings

MAX_RETRIES = 5  # the openai package retries 429 and connection errors with growing waits and follows "retry after"
MAX_TOKENS = 300  # written tokens per call: a tool call needs ~50, an answer ~100; a runaway list is cut off
# Some APIs check a tool call against its schema themselves and answer 400 when it does not fit. That is a mistake
# the model can fix, so it comes back as a rejected reply, not as an error.
REJECTED_CALL = ("tool call validation failed", "tool_use_failed")


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # the raw text the model wrote; the agent loop parses it and handles bad JSON


@dataclass
class Reply:
    text: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    cut_off: bool = False  # the reply hit MAX_TOKENS
    rejected: str | None = None  # the API's reason when it rejected the model's tool call (not run, no text)


class LLMError(RuntimeError):
    """The model could not be reached or answered with an error; the message says what to check."""


class LLM:
    def __init__(self, settings: LLMSettings) -> None:
        self.settings = settings
        self.client = openai.OpenAI(base_url=settings.base_url, api_key=settings.api_key,
                                    timeout=settings.timeout, max_retries=MAX_RETRIES)

    @classmethod
    def load(cls) -> "LLM":
        return cls(llm_settings())

    def chat(self, messages: list[dict], tools: list[dict] | None = None, max_tokens: int = MAX_TOKENS) -> Reply:
        """One request: the conversation so far and the tool schemas. temperature 0 keeps answers repeatable."""
        started = time.perf_counter()
        try:
            try:
                response = self.client.chat.completions.create(
                    model=self.settings.model, messages=messages, tools=tools or openai.NOT_GIVEN, temperature=0,
                    max_tokens=max_tokens, reasoning_effort=self.settings.reasoning_effort or openai.NOT_GIVEN)
            except openai.APITimeoutError as exc:
                raise LLMError(f"no answer from {self.settings.model} within {self.settings.timeout:.0f} s "
                               f"(raise LLM_TIMEOUT in .env for a slow model)") from exc
            except openai.APIConnectionError as exc:
                raise LLMError(f"cannot reach the LLM at {self.settings.base_url}") from exc
            except openai.APIStatusError as exc:
                if exc.status_code == 400 and any(r in exc.message.lower() for r in REJECTED_CALL):
                    reply = Reply(text=None, rejected=exc.message, seconds=round(time.perf_counter() - started, 2))
                    self._log(messages, tools, reply=asdict(reply))
                    return reply
                raise LLMError(f"the LLM answered {exc.status_code}: {exc.message}") from exc
        except LLMError as exc:
            self._log(messages, tools, error=str(exc))
            raise
        choice = response.choices[0]
        message = choice.message
        calls = [ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments or "")
                 for c in (message.tool_calls or [])]
        usage = response.usage
        reply = Reply(text=message.content, tool_calls=calls,
                      prompt_tokens=usage.prompt_tokens if usage else 0,
                      completion_tokens=usage.completion_tokens if usage else 0,
                      seconds=round(time.perf_counter() - started, 2),
                      cut_off=getattr(choice, "finish_reason", None) == "length")
        self._log(messages, tools, reply=asdict(reply))
        return reply

    def _log(self, messages: list[dict], tools: list[dict] | None, **outcome) -> None:
        """Append one request and its reply (or error) to LLM_LOG, if set."""
        if not self.settings.log_path:
            return
        path = Path(self.settings.log_path)
        path = path if path.is_absolute() else PROJECT_DIR / path
        record = {"time": datetime.now().isoformat(timespec="seconds"), "model": self.settings.model,
                  "messages": messages, "tools": tools or []} | outcome
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------- check: does the model call a tool? ----------
ADD_TOOL = {
    "type": "function",
    "function": {
        "name": "add",
        "description": "Add two whole numbers.",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    },
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    llm = LLM.load()
    print(f"model {llm.settings.model} at {llm.settings.base_url}")
    messages = [{"role": "user", "content": "What is 17 + 25? Use the add tool."}]
    reply = llm.chat(messages, [ADD_TOOL])
    print(f"{reply.seconds} s, {reply.prompt_tokens} prompt + {reply.completion_tokens} completion tokens")
    if not reply.tool_calls:
        print(f"no tool call; the model answered: {reply.text!r}")
        return
    call = reply.tool_calls[0]
    print(f"tool call: {call.name}({call.arguments})")
    args = json.loads(call.arguments)
    # second turn: give the tool result back and let the model answer
    messages += [
        {"role": "assistant", "content": reply.text or "", "tool_calls": [
            {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments}}]},
        {"role": "tool", "tool_call_id": call.id, "content": str(args["a"] + args["b"])},
    ]
    reply = llm.chat(messages, [ADD_TOOL])
    print(f"{reply.seconds} s; final answer: {reply.text!r}")


if __name__ == "__main__":
    try:
        main()
    except LLMError as exc:
        sys.exit(str(exc))
