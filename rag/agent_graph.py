"""The agent as a LangGraph graph: the same tools and guardrails as the hand-written loop in rag.agent, plus a step
that checks and describes the papers found.

    answer = run_graph_agent(request, llm, tools)    # answer.text, answer.steps, answer.stopped; no pauses
    run = GraphRun(llm, tools)                       # with pauses: run.start(request), then run.resume(choice)

    START -> detect -> agent <-> tools -> verify_and_describe -> finish -> END
                         ask_user (pauses only), after agent or tools

Nodes:
    detect               embeds the request (and lists the strongest topics of a pasted abstract)
    agent                one LLM call: the next move (tool calls or an answer)
    tools                runs the tool calls of one reply, with the search limit and "fix once, then stop"
    ask_user             pauses for the user's choice (interrupt), then acts on it
    verify_and_describe  checks the shown papers against the user's exclusions, refills the shown search to K
                         papers and writes one sentence per kept paper
    finish               builds the answer

Routes:
    agent -> tools                 the reply has tool calls
    agent -> agent                 answered without a search, not declining medical advice: sent back once
    agent -> agent                 named an excluded subject it did not look up or exclude: sent back once
    agent -> ask_user              medical advice declined: ask whether to search for studies instead
    agent -> verify_and_describe   final answer (searches done, or medical advice declined), or the step limit
    tools -> agent                 after the tool results
    agent -> agent                 the API rejected the tool call: the reason goes back to the agent as an error
    tools -> ask_user              a topic search with more than one condition found no papers: offer the changes
                                   that would find some, with their paper counts
    tools -> verify_and_describe   a repeated error, or the step limit
    ask_user -> tools              the user chose a change: the graph runs that search itself
    ask_user -> agent              "yes" to searching, search by meaning, stop, or a typed answer: the agent goes on
    ask_user -> verify_and_describe  "no" to searching

When the agent has searched, its final answer starts with a "User excluded:" line, which is removed from the note.
"""

import json
import re
import time
import uuid
from dataclasses import dataclass
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from rag.agent import (EMBEDDED, MAX_SEARCHES, MAX_STEPS, NO_SEARCH, NO_SEARCH_STEP, REJECTED, SHORT, SYSTEM_PROMPT,
                       Answer, Step, error_problems, finish, first_message, needs_search, shown_request)
from rag.verify_and_describe import Call, Verification, describe_more, papers_left, verify_and_describe
from rag.llm import LLM, ToolCall
from rag.summaries import excluded_topics
from rag.tools import LOOKUP, REPEATED, SCHEMAS, Tools, changes

# The graph uses SYSTEM_PROMPT from rag.agent with four sentences swapped:
# each pair is (sentence in SYSTEM_PROMPT, sentence the graph uses instead).
GRAPH_CHANGES = [
    ("If the listed topics do not cover the whole excluded subject, state in the note that the exclusion is partial. "
     "If no topic fits, search without that part and say so.", "If no topic fits an excluded part, search without it."),
    ("any part of the request no topic covered, anything that could not be excluded, and",
     "any part of the request no topic covered, and"),
    ("State that a subject was excluded only if a search listed topics for it in excluding. ", ""),
    ("If no topic could express an exclusion, state that the exclusion was not applied.",
     "Excluded subjects are handled in two ways: the topic filter in your search, and a paper check after your search "
     "that reads the papers for every subject in the \"User excluded\" line. If no topic fits an excluded subject, say "
     "that it could not be filtered by topic and that the papers are checked for it instead.\n"
     "After a search, start your answer with one line: \"User excluded:\" and every subject the user asked to leave "
     "out, in the user's words and not the words you looked up, separated by commas, whether or not a search could "
     "exclude it, or \"User excluded: none\". Write nothing else on that line. Then write the note."),
]
GRAPH_SYSTEM_PROMPT = SYSTEM_PROMPT
for old, new in GRAPH_CHANGES:
    assert old in GRAPH_SYSTEM_PROMPT, old
    GRAPH_SYSTEM_PROMPT = GRAPH_SYSTEM_PROMPT.replace(old, new)

EXCLUDED_LINE = re.compile(r"^[\s*_]*(?:user\s+)?excluded[\s*_]*:(.*)$", re.IGNORECASE | re.MULTILINE)
BRACKETS = re.compile(r"\([^)]*\)|\[[^\]]*\]")  # text in brackets after a subject; removed so it is not read as a subject
NOTHING = {"", "none", "nothing", "no", "n/a", "-"}
VERIFY = "verify_and_describe"  # the node and the kind of its trace steps
# sent once when the "User excluded:" line names subjects that were not looked up, and no search excluded a topic
NO_EXCLUSION = ("You named {subjects} as excluded, but no search excluded a topic. Look up each excluded subject with "
                "find_topics, then search again with a tool whose name ends in _excluding. If no topic fits, give your "
                "answer again.")
KEPT_STEP = "the reply was empty or cut off: the answer before it is kept"
NO_EXCLUSION_STEP = "named an excluded subject, but no search excluded a topic: asked once to exclude it"
ASK = "ask_user"  # the node that pauses for the user's choice
# the project's types that the checkpointer may read back from a saved state; others are refused
STATE_TYPES = [("rag.agent", "Step"), ("rag.agent", "Answer"), ("rag.llm", "ToolCall"),
               ("rag.verify_and_describe", "Verification"), ("rag.verify_and_describe", "Call"),
               ("rag.search", "Paper"), ("rag.search", "SearchResult")]

# the pause after a topic search with more than one condition found no papers
MEANING = "Search by meaning instead"
MEANING_NOTE = ("The user chose to search by meaning instead of by topics. Use search_by_description with the subject of "
                "the request. Subjects the user excluded stay excluded.")
STOP = "Stop here"
STOP_NOTE = "The user chose to stop here. Answer with what you have; do not search again."
CHOSEN_NOTE = ("The user chose a change to the search: {label}. The search below was run for them. A subject the user "
               "allowed is no longer excluded.")
# the pause after the agent declined a request for personal medical advice
YES, NO = "Yes", "No"
SEARCH_QUESTION = "Search for studies on this instead?"
YES_NOTE = "Yes, find studies on that."
TYPED_NOTE = "The user answered: {text}"  # an answer typed instead of choosing an option


@dataclass
class Pause:
    """The graph waits for the user: one of options, or any other text, goes to GraphRun.resume."""
    question: str
    options: list[str]


def looked_up(subject: str, steps: list[Step]) -> bool:
    """Whether a find_topics phrase has a word that starts like a word of the subject."""
    phrases = " ".join(s.arguments or "" for s in steps if s.tool == LOOKUP).lower()
    return any(re.search(rf"\b{re.escape(word[:5])}", phrases) for word in re.findall(r"[a-z]{4,}", subject.lower()))


def read_excluded(text: str) -> tuple[list[str] | None, str]:
    """The subjects of the "User excluded:" line (or "Excluded:") and the text without it; None when the line is
    missing."""
    match = EXCLUDED_LINE.search(text)
    if not match:
        return None, text
    subjects = [s.strip(" .\"'*_") for s in BRACKETS.sub("", match.group(1)).split(",")]
    rest = (text[:match.start()] + text[match.end():]).strip()
    return [s for s in subjects if s.lower() not in NOTHING], rest


class State(TypedDict, total=False):
    request: str
    started: float  # perf_counter at the start, for Answer.seconds
    messages: list[dict]  # the conversation in the OpenAI chat format
    steps: list[Step]
    calls: list[ToolCall]  # the tool calls of the last model reply; empty when the model answered
    model_text: str  # the model's answer without the "User excluded:" line, or the reason the request stopped
    exclusions: list[str] | None  # the subjects of the "User excluded:" line; None when there was no such line
    model_calls: int
    searches: int
    asked_to_search: bool  # the model answered before any search worked and was asked once to search
    asked_to_exclude: bool  # the model was asked once to exclude by topic, or the user dropped the exclusion by topic
    kept_answer: str | None  # the answer that was sent back to exclude by topic
    again: bool  # the last model reply was sent back: ask the model again
    last_problems: set[str]  # the problems of the previous tool error; empty after a call that worked
    stopped: str | None  # None: the model answered; else "repeated error" or "step limit"
    verification: Verification
    answer: Answer
    # the choice the user is asked next: {"kind": "drop" or "search", "question", "options": [{"label", and for a
    # change of the search "tool" and "arguments"}]}; None when nothing is asked
    offer: dict | None
    offered_search: bool  # the user was already asked whether to search after a decline


def drop_question(tool: str, args: dict) -> str:
    """What the user is asked when a topic search found no papers (Markdown)."""
    def bold(names: list[str]) -> str:
        return ", ".join(f"**{n}**" for n in names)

    joined = "all of" if tool.startswith("search_all_topics") else "any of"
    these = f"{joined} these topics: " if len(args["topics"]) > 1 else "the topic "
    without = f", leaving out {bold(args['excluding'])}" if args.get("excluding") else ""
    return (f"No paper is labelled with {these}{bold(args['topics'])}{without}.\n\n"
            "Topics are broad labels from the database, picked as the closest match to your request. "
            "How would you like to continue?")


def verify_step(call: Call, subjects: list[str]) -> Step:
    """The trace step of one verify_and_describe call."""
    what = (f"{call.papers} papers checked for {', '.join(subjects)}, {call.skipped} left out" if subjects
            else f"{call.papers} papers described")
    flags = ("; retried" if call.retried else "") + ("; FAILED, papers kept unchecked" if call.failed else "")
    return Step(kind=VERIFY, seconds=call.seconds, cut_off=call.cut_off,
                output=what + flags + (f"; problems: {'; '.join(call.problems)}" if call.problems else ""),
                prompt_tokens=call.prompt_tokens, completion_tokens=call.completion_tokens)


def build_graph(llm: LLM, tools: Tools, max_steps: int = MAX_STEPS, summarize: bool = True,
                verify_llm: LLM | None = None, pauses: bool = False):
    """The compiled graph. llm, verify_llm and tools are held by the nodes, not put in the state. verify_llm:
    the model for verify_and_describe; None: the same as llm. pauses: ask the user when a topic search with more
    than one condition finds no papers, and after a decline whether to search for studies; needs GraphRun."""
    verify_llm = verify_llm or llm

    def detect(state: State) -> State:
        t0 = time.perf_counter()
        detected = tools.start(state["request"])
        step = Step(kind="detect", seconds=round(time.perf_counter() - t0, 2), output=detected or EMBEDDED)
        messages = [{"role": "system", "content": GRAPH_SYSTEM_PROMPT},
                    {"role": "user", "content": first_message(state["request"], detected)}]
        return {"messages": messages, "steps": [step], "model_calls": 0, "searches": 0, "last_problems": set(),
                "stopped": None, "exclusions": None, "asked_to_search": False, "offer": None,
                "offered_search": False, "asked_to_exclude": False, "kept_answer": None}

    def agent(state: State) -> State:
        reply = llm.chat(state["messages"], SCHEMAS)
        step = Step(kind="llm", seconds=reply.seconds, output=reply.text, cut_off=reply.cut_off,
                    prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens)
        update: State = {"steps": state["steps"] + [step], "model_calls": state["model_calls"] + 1,
                         "calls": reply.tool_calls, "again": False}
        if reply.rejected:  # handled like a tool error: back to the agent, "fix once, then stop"
            output = REJECTED + reply.rejected
            update["steps"].append(Step(kind="tool", seconds=0.0, tool="(rejected call)", output=output[:SHORT],
                                        error=True))
            update["messages"] = state["messages"] + [{"role": "user", "content": output}]
            problems = error_problems(output)
            update["last_problems"] = problems
            if problems & state["last_problems"]:
                return update | {"stopped": "repeated error", "model_text": "The request could not be completed: "
                                 f"the same error came back after a fix. {output}"}
            if state["model_calls"] + 1 >= max_steps:
                return update | {"stopped": "step limit",
                                 "model_text": f"The request could not be completed within {max_steps} model calls."}
            return update | {"again": True}
        if (not reply.tool_calls and needs_search(reply.text, state["searches"]) and not state["asked_to_search"]
                and state["model_calls"] + 1 < max_steps):
            update["messages"] = state["messages"] + [{"role": "assistant", "content": reply.text or ""},
                                                      {"role": "user", "content": NO_SEARCH}]
            update["steps"].append(Step(kind="send_back", seconds=0.0, output=NO_SEARCH_STEP))
            return update | {"asked_to_search": True, "again": True}
        if not reply.tool_calls:
            text = reply.text or ""
            if state["kept_answer"] and (reply.cut_off or not text.strip()):
                text = state["kept_answer"]
                update["steps"].append(Step(kind="send_back", seconds=0.0, output=KEPT_STEP))
            update["exclusions"], update["model_text"] = read_excluded(text)
            missed = [s for s in update["exclusions"] or [] if not looked_up(s, state["steps"])]
            if (missed and 0 < state["searches"] < MAX_SEARCHES and not state["asked_to_exclude"]
                    and state["model_calls"] + 1 < max_steps
                    and not any(s.arguments.get("excluding") for s in tools.searches)):
                note = NO_EXCLUSION.format(subjects=", ".join(missed))
                update["messages"] = state["messages"] + [{"role": "assistant", "content": reply.text or ""},
                                                          {"role": "user", "content": note}]
                update["steps"].append(Step(kind="send_back", seconds=0.0, output=NO_EXCLUSION_STEP))
                return update | {"asked_to_exclude": True, "kept_answer": text, "again": True}
            declined = state["searches"] == 0 and not needs_search(reply.text, 0)
            if pauses and declined and not state["offered_search"] and state["model_calls"] + 1 < max_steps:
                update["offer"] = {"kind": "search", "question": f"{update['model_text']}\n\n{SEARCH_QUESTION}",
                                   "options": [{"label": YES}, {"label": NO}]}
                update["offered_search"] = True
            return update
        # some chat templates drop tool calls from an assistant message that also has text, so the text of a
        # message with tool calls is left out
        update["messages"] = state["messages"] + [{"role": "assistant", "content": "", "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in reply.tool_calls]}]
        if state["model_calls"] + 1 >= max_steps:
            # the calls of the last allowed reply still run; the request ends after them
            update["model_text"] = f"The request could not be completed within {max_steps} model calls."
        return update

    def run_tools(state: State) -> State:
        messages, steps = list(state["messages"]), list(state["steps"])
        searches, last_problems = state["searches"], state["last_problems"]
        before = len(tools.searches)
        update: State = {}
        for call in state["calls"]:  # results in the same order as the calls (the template matches by order)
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
                update = {"stopped": "repeated error", "model_text": "The request could not be completed: the "
                          f"same error came back after a fix. {output}"}
                break
            last_problems = problems
        else:
            if state["model_calls"] >= max_steps:
                update = {"stopped": "step limit"}
        new = tools.searches[before:]
        if pauses and not update.get("stopped") and searches < MAX_SEARCHES and new and new[-1].result.papers_kept == 0:
            update["offer"] = drop_offer(new[-1].tool, new[-1].arguments)
        return update | {"messages": messages, "steps": steps, "searches": searches, "last_problems": last_problems}

    def drop_offer(tool: str, args: dict) -> dict | None:
        """The options after a search without papers; None when no change would find any."""
        options = []
        for change in changes(tool, args):
            n = tools.count(change.tool, change.arguments)
            if n:
                options.append({"label": f"{change.label} ({n} {'paper' if n == 1 else 'papers'})",
                                 "tool": change.tool, "arguments": change.arguments})
        if not options:
            return None
        return {"kind": "drop", "question": drop_question(tool, args), 
                "options": [{"label": MEANING}, *options, {"label": STOP}]}

    def ask_user(state: State) -> State:
        # nothing runs before interrupt(): on resume LangGraph runs this node again from its start
        offer = state["offer"]
        choice = interrupt({"question": offer["question"], "options": [o["label"] for o in offer["options"]]})
        chosen = next((o for o in offer["options"] if o["label"] == choice), None)
        steps = state["steps"] + [Step(kind="pause", seconds=0.0, output=f"{offer['question']}\nuser: {choice}")]
        messages = list(state["messages"])
        update: State = {"offer": None, "steps": steps, "calls": [], "again": False, "kept_answer": None}
        if offer["kind"] == "search":  # the decline is not in the messages yet: the model answered without a call
            if chosen and chosen["label"] == NO:
                return update
            messages += [{"role": "assistant", "content": state["model_text"]},
                         {"role": "user", "content": YES_NOTE if chosen else TYPED_NOTE.format(text=choice)}]
            return update | {"messages": messages, "again": True}
        if chosen is None or "tool" not in chosen:
            if choice == MEANING:  # this search takes no excluded topics
                tools.drop_exclusion_rule()
                update["asked_to_exclude"] = True
            note = {MEANING: MEANING_NOTE, STOP: STOP_NOTE}.get(choice) or TYPED_NOTE.format(text=choice)
            return update | {"messages": messages + [{"role": "user", "content": note}], "again": True}
        if "excluding" not in chosen["arguments"]:
            tools.drop_exclusion_rule()
            update["asked_to_exclude"] = True
        # the chosen search goes to the tools node as a tool call, so it runs like any other search
        call = ToolCall(id=f"user-choice-{len(steps)}", name=chosen["tool"], arguments=json.dumps(chosen["arguments"]))
        messages += [{"role": "user", "content": CHOSEN_NOTE.format(label=chosen["label"])},
                     {"role": "assistant", "content": "", "tool_calls": [
                         {"id": call.id, "type": "function", "function": {"name": call.name,
                                                                          "arguments": call.arguments}}]}]
        return update | {"messages": messages, "calls": [call]}

    def verify_node(state: State) -> State:
        subjects = state["exclusions"] or []
        if not any(s.result.results for s in tools.searches) or not (subjects or summarize):
            return {}
        verification = verify_and_describe(shown_request(state["request"]), subjects, tools, verify_llm,
                                           excluded_topics(tools.searches))
        steps = list(state["steps"])
        if state["exclusions"] is None and state["stopped"] is None:
            steps.append(Step(kind=VERIFY, seconds=0.0,
                              output="the answer had no \"User excluded:\" line: papers were described, not checked"))
        steps += [verify_step(call, subjects) for call in verification.calls]
        return {"verification": verification, "steps": steps}

    def finish_node(state: State) -> State:
        steps = list(state["steps"])
        answer = finish(state["request"], state["model_text"], state["stopped"], steps, state["searches"], tools,
                        llm, summarize, state["started"], verification=state.get("verification"))
        return {"steps": steps, "answer": answer}

    def after_agent(state: State) -> str:
        return "tools" if state["calls"] else "agent" if state["again"] else ASK if state["offer"] else VERIFY

    def after_tools(state: State) -> str:
        return VERIFY if state["stopped"] else ASK if state["offer"] else "agent"

    def after_ask(state: State) -> str:
        return "tools" if state["calls"] else "agent" if state["again"] else VERIFY

    graph = StateGraph(State)
    graph.add_node("detect", detect)
    graph.add_node("agent", agent)
    graph.add_node("tools", run_tools)
    graph.add_node(ASK, ask_user)
    graph.add_node(VERIFY, verify_node)
    graph.add_node("finish", finish_node)
    graph.add_edge(START, "detect")
    graph.add_edge("detect", "agent")
    graph.add_conditional_edges("agent", after_agent, ["tools", "agent", ASK, VERIFY])
    graph.add_conditional_edges("tools", after_tools, ["agent", ASK, VERIFY])
    graph.add_conditional_edges(ASK, after_ask, ["tools", "agent", VERIFY])
    graph.add_edge(VERIFY, "finish")
    graph.add_edge("finish", END)
    # a pause needs a checkpointer: the state is saved when the graph stops and read back on resume
    saver = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)) if pauses else None
    return graph.compile(checkpointer=saver)


class GraphRun:
    """One request on the graph, with its own Tools and graph, so a paused run resumes with its own searches.

        run = GraphRun(llm, Tools(searcher))
        result = run.start(request)          # an Answer, or a Pause
        result = run.resume(choice)          # after a Pause: one of its options, or any other text
        result = run.show_more()             # after an Answer, while run.papers_left: the answer with further papers

    The time the user takes to choose is left out of Answer.seconds. After an Answer, run.tools.searches holds the
    searches and run.verification the paper check (None when no papers were checked).
    """

    def __init__(self, llm: LLM, tools: Tools, max_steps: int = MAX_STEPS, summarize: bool = True,
                 verify_llm: LLM | None = None, pauses: bool = True) -> None:
        self.tools = tools
        self.llm, self.verify_llm = llm, verify_llm or llm
        self.answer: Answer | None = None
        self.verification: Verification | None = None
        self.graph = build_graph(llm, tools, max_steps, summarize, verify_llm, pauses)
        # each agent call, tool round and pause is one graph step; the limit leaves room for detect, verify and
        # finish, and for a pause and its search after each search
        limit = 2 * max_steps + 5 + (2 * (MAX_SEARCHES + 1) if pauses else 0)
        self.config = {"configurable": {"thread_id": uuid.uuid4().hex}, "recursion_limit": limit}
        self.waited = 0.0
        self.paused_at: float | None = None

    def start(self, request: str) -> Answer | Pause:
        return self._result(self.graph.invoke({"request": request, "started": time.perf_counter()}, self.config))

    def resume(self, choice: str) -> Answer | Pause:
        if self.paused_at is None:
            raise RuntimeError("the run is not paused")
        self.waited += time.perf_counter() - self.paused_at
        self.paused_at = None
        return self._result(self.graph.invoke(Command(resume=choice), self.config))

    @property
    def papers_left(self) -> int:
        """The number of papers left for show_more."""
        return len(papers_left(self.verification, self.tools)) if self.answer and self.verification else 0

    def show_more(self) -> Answer:
        """The answer with the next papers of the same search."""
        if not self.papers_left:
            raise RuntimeError("there are no further papers")
        old, check = self.answer, self.verification
        call = describe_more(shown_request(old.request), check, self.tools, self.verify_llm,
                             excluded_topics(self.tools.searches))
        steps = old.steps + ([verify_step(call, check.subjects)] if call else [])
        self.answer = finish(old.request, old.model_text, old.stopped, steps, old.searches, self.tools, self.llm, True,
                             time.perf_counter(), verification=check)
        self.answer.seconds = round(old.seconds + (call.seconds if call else 0), 2)
        return self.answer

    def _result(self, state: dict) -> Answer | Pause:
        if state.get("__interrupt__"):
            self.paused_at = time.perf_counter()
            asked = state["__interrupt__"][0].value
            return Pause(asked["question"], asked["options"])
        self.verification = state.get("verification")
        answer = state["answer"]
        answer.seconds = round(answer.seconds - self.waited, 2)
        self.answer = answer
        return answer


def run_graph_agent(request: str, llm: LLM, tools: Tools, max_steps: int = MAX_STEPS, summarize: bool = True,
                    verify_llm: LLM | None = None) -> Answer:
    """One request without pauses. summarize: write one sentence per shown paper after the searches. verify_llm:
    the model of verify_and_describe; None: llm."""
    return GraphRun(llm, tools, max_steps, summarize, verify_llm, pauses=False).start(request)
