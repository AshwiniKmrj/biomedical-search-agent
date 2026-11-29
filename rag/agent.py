"""The agent loop, written by hand: one request in, an answer and a trace out.

    answer = run_agent(request, llm, tools)    # answer.text, answer.steps, answer.stopped

Flow: the fixed first step embeds the request and lists its strongest topics; then the model picks tools until
it answers. Guardrails in the loop: at most MAX_SEARCHES searches (find_topics lookups are not searches), at most
MAX_STEPS model calls, and "fix once, then stop": a tool error goes back to the model; if the next error repeats a
problem of the one before (the same topic name, the same bad argument), the request ends. A new problem gets its own
chance to be fixed.
"""

import re
import time
from dataclasses import asdict, dataclass, field

from rag.llm import LLM
from rag.summaries import excluded_topics, shown_papers, write_sentences
from rag.tools import (KEEP_EXCLUSION_HINT, LONG_REQUEST, LOOKUP, LOOKUP_FIRST_HINT, REPEATED, SCHEMAS, Tools, answer_list, plain_label, plain_list,
                       search_label)

HEAD_WORDS, TAIL_WORDS = 40, 15  # what the model sees of a long request: its start and its end
MAX_STEPS = 8  # model calls per request
MAX_SEARCHES = 3  # successful tool calls per request
SHORT = 300  # characters of a tool output kept in the trace

SYSTEM_PROMPT = """\
## Role
You are a medical paper search assistant. You find papers in the database that match what the user asks for.

## Context
The database holds about 10,000 biomedical paper abstracts. Every abstract is labelled with a set of topics, each strong (the topic is very present in the abstract) or soft (less present).
You can search by meaning (semantic search) and by topics, both strong and soft.
The input contains the user's request and the topics detected in it, strongest first, one per line: the topic name, then a description of what the topic is about. These are the topic names you can use for search. Use the description to judge what a topic is about.
find_topics ranks topic names by similarity in the embedding model. Similar does not mean the same: a name can rank close to a subject and still be about a different or opposite subject, for example "Lung Health in Non-Smokers" ranks close to "smoking".

## Tool Guidance
- You have a set of tools for different kinds of search. Each tool's description says when to use it.
- Do not repeat a search. At most 3 searches per request. find_topics is a lookup, not a search: it does not count.
- If a tool answers with "error:", fix every problem it names in the next call. If the same problem comes back, stop and say what went wrong.

## Response Framework
1. Decide: search or decline. Never answer the question yourself. Decline only personal medical advice, for the user or others: call no tool, not even find_topics; say that you cannot give medical advice, and offer a request they can send, for example: ask "find studies on <what they asked about>". Search for everything else, including studies on medicines or doses.
2. Split the request into its parts. For example, "papers on migraine and anxiety but not caffeine" has three parts: include abstracts with migraine and anxiety, but exclude abstracts with caffeine.
3. Topic names are fixed. Match each part of the request to a detected topic that means it, using its name exactly. Do not use a topic that means something not included in the request. If no detected topic matches a part, call find_topics with that part rewritten as a short phrase with a few words that say what it is (for example "BRCA1 gene, DNA repair, breast cancer", not "BRCA1"). For a part to search for, use a topic it returns only if it means that part. In excluding, list every topic that is about the excluded subject, wholly or in part. A topic that covers only a small part of the excluded subject should still be excluded: every excluded topic removes papers the user does not want. Do not list a topic that is about a different subject, even if find_topics ranks it close. If the listed topics do not cover the whole excluded subject, state in the note that the exclusion is partial. If no topic fits, search without that part and say so. Exclude only what the user excluded.
4. Choose the tool whose description fits how the parts are joined.
5. Search with every part of the request. Do not leave a part out.
6. If the search finds too few papers, you may loosen it (any instead of all, or search by meaning). Fewer papers than asked for can also be the right answer. Every search after a search with an exclusion must also exclude.
7. Answer.

## Output
Write a short note about the search, one to three sentences in the user's words: what you searched for, any part of the request no topic covered, anything that could not be excluded, and any condition you loosened with how many papers met the original one. The papers, each with a one-sentence summary, are added below your note automatically.
Do not use tool or topic names.
State that a subject was excluded only if a search listed topics for it in excluding. If no topic could express an exclusion, state that the exclusion was not applied.
"""
# shown once by each front end, not appended to every answer
DISCLAIMER = "This is a research tool, not medical advice."


@dataclass
class Step:
    kind: str  # "detect", "llm", "tool" or "summary" (the per-paper sentences)
    seconds: float
    tool: str | None = None
    arguments: str | None = None
    output: str | None = None  # tool output (cut to SHORT) or the model's text
    error: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cut_off: bool = False  # the model's reply hit the written-token cap


@dataclass
class Answer:
    request: str
    text: str  # what the user sees: the model's sentences, then every search in plain words, its papers and sentences
    details: str  # the same with topic names and the computed explanation lines (--details, the trace)
    model_text: str  # the model's own sentences, or the reason the request stopped
    stopped: str | None  # None: the model answered; else "repeated error" or "step limit"
    searches: int
    steps: list[Step] = field(default_factory=list)
    seconds: float = 0.0
    sentences: dict[str, str] = field(default_factory=dict)  # paper id -> the model's sentence (passed the checks)
    dropped_sentences: list[str] = field(default_factory=list)  # why the others were dropped

    @property
    def tokens(self) -> tuple[int, int]:
        return sum(s.prompt_tokens for s in self.steps), sum(s.completion_tokens for s in self.steps)

    def to_dict(self) -> dict:
        return asdict(self) | {"prompt_tokens": self.tokens[0], "completion_tokens": self.tokens[1]}


def shown_request(request: str) -> str:
    """The request as the model sees it. A long one (a pasted abstract) keeps only its start and end, where the
    user's instruction is: the full text was already embedded in the first step and the searches use it. The
    model never needs the full text, and shortening it saves tokens in every call and keeps the model from copying
    it into a tool call."""
    words = request.split()
    if len(words) <= LONG_REQUEST:
        return request
    hidden = len(words) - HEAD_WORDS - TAIL_WORDS
    return (" ".join(words[:HEAD_WORDS]) + f" [... {hidden} more words of pasted text: already used for the "
            f"search, do not copy it] ... " + " ".join(words[-TAIL_WORDS:]))


def error_problems(output: str) -> set[str]:
    """The separate problems in a tool error, without the argument they were in, to tell an error that repeats a
    problem from a new one: "error: missing argument 'topics'; in excluding: ... 'Spine'" -> two problems.
    Hint lines are the same in every error of their kind, so they are not problems."""
    text = output.removeprefix("error:")
    for hint in (LOOKUP_FIRST_HINT, KEEP_EXCLUSION_HINT):
        text = text.replace(hint, "")
    problems = set()
    for line in text.splitlines():
        line = re.sub(r"^\s*in \w+:", "", line)
        problems |= {p.strip().lower() for p in line.split(";") if p.strip()}
    return problems


def run_agent(request: str, llm: LLM, tools: Tools, max_steps: int = MAX_STEPS, summarize: bool = True) -> Answer:
    """summarize: write one sentence per shown paper after the searches; one more model call."""
    started = time.perf_counter()
    steps: list[Step] = []

    def done(model_text: str, stopped: str | None) -> Answer:
        # the papers come from the searches themselves, never from the model's text: the format cannot break,
        # explanation lines cannot be dropped, and no paper or link can be invented
        sentences, dropped = {}, []
        papers = shown_papers(tools.searches)
        if summarize and papers:
            written = write_sentences(shown_request(request), papers, tools.abstracts([p.id for p in papers]),
                                      excluded_topics(tools.searches), llm)
            sentences, dropped = written.by_id, written.dropped
            steps.append(Step(kind="summary", seconds=written.seconds, cut_off=written.cut_off,
                              output=f"{len(sentences)} of {len(papers)} sentences kept"
                                     + (f"; dropped: {'; '.join(dropped)}" if dropped else ""),
                              prompt_tokens=written.prompt_tokens, completion_tokens=written.completion_tokens))
        plain, details = [model_text.strip()], [model_text.strip()]
        for n, search in enumerate(tools.searches, start=1):
            plain.append(f"Search {n}: {plain_label(search)}\n{plain_list(search, sentences)}")
            details.append(f"Search {n}: {search_label(search)}\n{answer_list(search)}")
        return Answer(request=request, text="\n\n".join(p for p in plain if p),
                      details="\n\n".join(p for p in details if p), model_text=model_text, stopped=stopped,
                      searches=searches, steps=steps, seconds=round(time.perf_counter() - started, 2),
                      sentences=sentences, dropped_sentences=dropped)

    t0 = time.perf_counter()
    detected = tools.start(request)
    steps.append(Step(kind="detect", seconds=round(time.perf_counter() - t0, 2), output=detected))
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Request: {shown_request(request)}\n\n{detected}"}]
    searches = 0
    last_problems: set[str] = set()  # the problems of the previous tool error; empty after a call that worked

    for _ in range(max_steps):
        reply = llm.chat(messages, SCHEMAS)
        steps.append(Step(kind="llm", seconds=reply.seconds, output=reply.text, cut_off=reply.cut_off,
                          prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens))
        if not reply.tool_calls:
            return done(reply.text or "", None)

        # some chat templates drop tool calls from an assistant message that also has text, so the text of a
        # message with tool calls is left out
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in reply.tool_calls]})
        for call in reply.tool_calls:  # results in the same order as the calls (the template matches by order)
            t0 = time.perf_counter()
            lookup = call.name == LOOKUP  # finds no papers: never counted, still allowed after the search limit
            if searches >= MAX_SEARCHES and not lookup:
                output = f"search limit reached ({MAX_SEARCHES} searches); answer with the papers you have"
            else:
                output = tools.run(call.name, call.arguments)
            error = output.startswith("error:")
            if not error and not lookup and searches < MAX_SEARCHES and not output.startswith(REPEATED):
                searches += 1
            steps.append(Step(kind="tool", seconds=round(time.perf_counter() - t0, 2), tool=call.name,
                              arguments=call.arguments, output=output[:SHORT], error=error))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
            problems = error_problems(output) if error else set()
            if problems & last_problems:  # fix once: the same problem after a fix ends the request
                return done(f"The request could not be completed: the same error came back after a fix. {output}",
                            "repeated error")
            last_problems = problems

    return done(f"The request could not be completed within {max_steps} model calls.", "step limit")
