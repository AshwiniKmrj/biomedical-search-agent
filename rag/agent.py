"""The agent loop, written by hand: one request in, an answer and a trace out.

    answer = run_agent(request, llm, tools)    # answer.text, answer.steps, answer.stopped

A fixed first step embeds the request (and lists the strongest topics of a pasted abstract); then the model calls
tools until it answers.

Guardrails:
    searches       at most MAX_SEARCHES (find_topics lookups do not count)
    model calls    at most MAX_STEPS
    tool errors    go back to the model; if the next error repeats a problem of the one before, the request ends
                   ("fix once, then stop"); a new problem gets its own chance
"""

import re
import time
from dataclasses import asdict, dataclass, field

from rag.verify_and_describe import Verification, details_lines, result_lines
from rag.llm import LLM
from rag.summaries import excluded_topics, shown_papers, write_sentences
from rag.tools import (KEEP_EXCLUSION_HINT, LONG_REQUEST, LOOKUP, LOOKUP_FIRST_HINT, REPEATED, SCHEMAS, Tools, answer_list, final_search,
                       plain_label, plain_list, search_label)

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
Topic names come from find_topics: call it to look up the names for a part of the request. Each line of its answer has a topic name, then a description of what the topic is about. It returns names close in meaning, but a close name can be about a different or opposite subject, so read the description to judge whether the topic matches that part.
When the user pastes an abstract, the input also lists the topics detected in the abstract, strongest first.

## Tool Guidance
- You have a set of tools for different kinds of search. Each tool's description says when to use it.
- Do not repeat a search. At most 3 searches per request. find_topics is a lookup, not a search: it does not count.
- If a tool answers with "error:", fix every problem it names in the next call. If the same problem comes back, stop and say what went wrong.

## Response Framework
1. Decide whether the request asks for papers or for personal medical advice: a question about what a particular person, the user or someone else, should do for their health.
2. If it asks for personal medical advice, do not search and do not call find_topics: call no tool at all. Say that you cannot give medical advice, and offer a request they can send, for example: ask "find studies on <what they asked about>".
3. Otherwise search, also for studies on medicines or doses. Never answer the question yourself.
4. Split the request into its parts. For example, "papers on migraine and anxiety but not caffeine" has three parts: include abstracts with migraine and anxiety, but exclude abstracts with caffeine.
5. Topic names are fixed. Before searching by topics, call find_topics for each part of the request. Never pass a single word: always add two or three similar words or medical terms for the same subject, separated by commas, because they make a fitting topic easier to find (for example "eczema, dermatitis, skin inflammation", not "eczema"). For a pasted abstract, look up only the subjects the user names in the request, not those of the abstract. You can look up several parts in one reply. Use a name exactly as find_topics returned it, and only if it means that part. Do not use a topic that means something not included in the request. For a pasted abstract, you can also use its detected topics. In excluding, list every topic that is about the excluded subject, wholly or in part. A topic that covers only a small part of the excluded subject should still be excluded: every excluded topic removes papers the user does not want. Do not list a topic that is about a different subject, even if find_topics ranks it close. If the listed topics do not cover the whole excluded subject, state in the note that the exclusion is partial. If no topic fits, search without that part and say so. Exclude only what the user excluded.
6. Choose the tool whose description fits how the parts are joined.
7. Search with every part of the request. Do not leave a part out.
8. If the search finds too few papers, you may loosen it (any instead of all, or search by meaning). Fewer papers than asked for can also be the right answer. Every search after a search with an exclusion must also exclude.
9. Answer.

## Output
Write a short note about the search, one to three sentences in the user's words: what you searched for, any part of the request no topic covered, anything that could not be excluded, and any condition you loosened with how many papers met the original one. The papers, each with a one-sentence summary, are added below your note automatically.
Do not use tool or topic names.
State that a subject was excluded only if a search listed topics for it in excluding. If no topic could express an exclusion, state that the exclusion was not applied.
"""
# shown once by each front end, not appended to every answer
DISCLAIMER = "This is a research tool, not medical advice."

# sent once when the model answers before any search worked and the answer is not a decline
NO_SEARCH = ("You have not run a search, so no papers will be shown. Run a search now, unless the request asks for "
             "personal medical advice: then decline it as your instructions say.")
NO_SEARCH_STEP = "answered without a search and without declining: asked once to search"
REJECTED = "error: the tool call was rejected before it ran: "  # start of the message for a rejected call
DECLINE = "medical advice"  # the decline rule of the system prompt makes the model say this phrase


def needs_search(text: str | None, searches: int) -> bool:
    """An answer given before any search worked that does not decline medical advice."""
    return searches == 0 and DECLINE not in (text or "").lower()


@dataclass
class Step:
    kind: str  # "detect", "llm", "tool", "send_back" (asked to search or to exclude), "summary" (the per-paper
    # sentences), "verify_and_describe" or "pause" (the user's choice, graph only)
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
    text: str  # what the user sees: the model's sentences, then the final search in plain words, its papers and sentences
    details: str  # every search, with topic names and the computed explanation lines (--details, the trace)
    model_text: str  # the model's own sentences, or the reason the request stopped
    stopped: str | None  # None: the model answered; else "repeated error" or "step limit"
    searches: int
    steps: list[Step] = field(default_factory=list)
    seconds: float = 0.0
    sentences: dict[str, str] = field(default_factory=dict)  # paper id -> the model's sentence (passed the checks)
    dropped_sentences: list[str] = field(default_factory=list)  # why the others were dropped
    skipped: dict[str, str] = field(default_factory=dict)  # paper id -> the excluded subject it was left out for

    @property
    def tokens(self) -> tuple[int, int]:
        return sum(s.prompt_tokens for s in self.steps), sum(s.completion_tokens for s in self.steps)

    def to_dict(self) -> dict:
        return asdict(self) | {"prompt_tokens": self.tokens[0], "completion_tokens": self.tokens[1]}


def shown_request(request: str) -> str:
    """The request as the model sees it.

    A long request (a pasted abstract) keeps only its start and end, where the user's instruction is. The full
    text was already embedded in the first step and the searches use it, so the model never needs it, and
    shortening it saves tokens in every call.
    """
    words = request.split()
    if len(words) <= LONG_REQUEST:
        return request
    hidden = len(words) - HEAD_WORDS - TAIL_WORDS
    return (" ".join(words[:HEAD_WORDS]) + f" [... {hidden} more words of pasted text: already used for the "
            f"search, do not copy it] ... " + " ".join(words[-TAIL_WORDS:]))


EMBEDDED = "request embedded"  # the detect step's trace output when no topics are listed


def first_message(request: str, detected: str) -> str:
    """The request as the model sees it, then the detected topics when there are any (a pasted abstract)."""
    return "\n\n".join(part for part in (f"Request: {shown_request(request)}", detected) if part)


def error_problems(output: str) -> set[str]:
    """Split a tool error into its separate problems, to tell a repeated problem from a new one.

        error: missing argument 'topics'
        in excluding: unknown topic 'Xyz'
    gives two problems: "missing argument 'topics'" and "unknown topic 'xyz'".

    Problems are split at line breaks and semicolons, lower-cased, and kept without their "in <argument>:" part.
    Hint lines are left out: every error of their kind carries the same hint.
    """
    text = output.removeprefix("error:")
    for hint in (LOOKUP_FIRST_HINT, KEEP_EXCLUSION_HINT):
        text = text.replace(hint, "")
    problems = set()
    for line in text.splitlines():
        line = re.sub(r"^\s*in \w+:", "", line)
        problems |= {p.strip().lower() for p in line.split(";") if p.strip()}
    return problems


def finish(request: str, model_text: str, stopped: str | None, steps: list[Step], searches: int, tools: Tools,
           llm: LLM, summarize: bool, started: float, verification: Verification | None = None) -> Answer:
    """Build the answer of a finished request: the model's note, then the final search with its papers.

    The details view lists every search. The sentence under each paper comes from verification when given;
    otherwise, with summarize, one more model call writes them and its step is added to steps.
    """
    # the papers come from the searches themselves, never from the model's text: the format cannot break,
    # explanation lines cannot be dropped, and no paper or link can be invented
    sentences, dropped = {}, []
    papers = shown_papers(tools.searches)
    if verification is not None:
        sentences = verification.sentences
        dropped = [problem for call in verification.calls for problem in call.problems]
    elif summarize and papers:
        written = write_sentences(shown_request(request), papers, tools.abstracts([p.id for p in papers]),
                                  excluded_topics(tools.searches), llm)
        sentences, dropped = written.by_id, written.dropped
        steps.append(Step(kind="summary", seconds=written.seconds, cut_off=written.cut_off,
                          output=f"{len(sentences)} of {len(papers)} sentences kept"
                                 + (f"; dropped: {'; '.join(dropped)}" if dropped else ""),
                          prompt_tokens=written.prompt_tokens, completion_tokens=written.completion_tokens))
    plain, details = [model_text.strip()], [model_text.strip()]
    skipped_by_search = verification.skipped if verification else {}
    final = final_search(tools.searches)
    for n, search in enumerate(tools.searches, start=1):
        detail_lines = [f"Search {n}: {search_label(search)}", answer_list(search)]
        if search is final:
            plain_lines = [f"Search {n}: {plain_label(search)}", plain_list(search, sentences)]
            if verification:
                skipped = skipped_by_search.get(n - 1, [])
                plain_lines += result_lines(verification, skipped, search.result.results,
                                            search.result.papers_kept)
                detail_lines += details_lines(verification, skipped, search.result.results)
            plain.append("\n".join(plain_lines))
        details.append("\n".join(detail_lines))
    if len(tools.searches) > 1:
        plain.append("Earlier searches are in the details.")
    return Answer(request=request, text="\n\n".join(p for p in plain if p),
                  details="\n\n".join(p for p in details if p), model_text=model_text, stopped=stopped,
                  searches=searches, steps=steps, seconds=round(time.perf_counter() - started, 2),
                  sentences=sentences, dropped_sentences=dropped,
                  skipped={p.id: s for found in skipped_by_search.values() for p, s in found})


def run_agent(request: str, llm: LLM, tools: Tools, max_steps: int = MAX_STEPS, summarize: bool = True) -> Answer:
    """summarize: write one sentence per shown paper after the searches; one more model call."""
    started = time.perf_counter()
    steps: list[Step] = []
    searches = 0

    def done(model_text: str, stopped: str | None) -> Answer:
        return finish(request, model_text, stopped, steps, searches, tools, llm, summarize, started)

    t0 = time.perf_counter()
    detected = tools.start(request)
    steps.append(Step(kind="detect", seconds=round(time.perf_counter() - t0, 2), output=detected or EMBEDDED))
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": first_message(request, detected)}]
    last_problems: set[str] = set()  # the problems of the previous tool error; empty after a call that worked

    asked_to_search = False
    for model_calls in range(1, max_steps + 1):
        reply = llm.chat(messages, SCHEMAS)
        steps.append(Step(kind="llm", seconds=reply.seconds, output=reply.text, cut_off=reply.cut_off,
                          prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens))
        if reply.rejected:  # handled like a tool error: back to the model, "fix once, then stop"
            output = REJECTED + reply.rejected
            steps.append(Step(kind="tool", seconds=0.0, tool="(rejected call)", output=output[:SHORT], error=True))
            messages.append({"role": "user", "content": output})
            problems = error_problems(output)
            if problems & last_problems:
                return done(f"The request could not be completed: the same error came back after a fix. {output}",
                            "repeated error")
            last_problems = problems
            continue
        if not reply.tool_calls:
            if needs_search(reply.text, searches) and not asked_to_search and model_calls < max_steps:
                asked_to_search = True
                messages += [{"role": "assistant", "content": reply.text or ""}, {"role": "user", "content": NO_SEARCH}]
                steps.append(Step(kind="send_back", seconds=0.0, output=NO_SEARCH_STEP))
                continue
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
