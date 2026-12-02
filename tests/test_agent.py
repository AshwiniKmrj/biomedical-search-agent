"""The agent loop with a scripted fake LLM and fake tools: no model, no database."""

import json

from rag.agent import MAX_SEARCHES, NO_SEARCH, REJECTED, error_problems, run_agent
from rag.llm import Reply, ToolCall
from rag.search import Paper, SearchResult
from rag.tools import LOOKUP, LOOKUP_FIRST_HINT, Search


class FakeLLM:
    """Plays back scripted replies and keeps a copy of every request's messages."""

    def __init__(self, *replies: Reply) -> None:
        self.replies = list(replies)
        self.requests: list[list[dict]] = []

    def chat(self, messages, tools=None, max_tokens=None) -> Reply:
        self.requests.append([dict(m) for m in messages])
        return self.replies.pop(0)


class FakeTools:
    """start() returns fixed topics; run() returns scripted outputs in order."""

    def __init__(self, *outputs: str) -> None:
        self.outputs = list(outputs)
        self.calls: list[tuple[str, str]] = []
        self.searches: list[Search] = []

    def start(self, request: str) -> str:
        return "Topics detected in the request, strongest first: Bone Health; Dietary Nutrition and Health"

    def run(self, name: str, arguments: str) -> str:
        self.calls.append((name, arguments))
        return self.outputs.pop(0)

    def abstracts(self, ids: list[str]) -> dict[str, str]:
        return {i: f"Abstract of {i}." for i in ids}


def call(name="search_all_topics", args='{"topics": ["Bone Health"]}', id="c1") -> Reply:
    return Reply(text=None, tool_calls=[ToolCall(id=id, name=name, arguments=args)], prompt_tokens=10,
                 completion_tokens=5)


def answer(text="Here are the papers.") -> Reply:
    return Reply(text=text, prompt_tokens=20, completion_tokens=30)


def test_first_message_carries_the_request_and_its_topics():
    llm = FakeLLM(answer(), answer())
    result = run_agent("bone papers", llm, FakeTools())
    first = llm.requests[0]
    assert first[0]["role"] == "system" and first[1]["role"] == "user"
    assert "Request: bone papers" in first[1]["content"] and "strongest first: Bone Health" in first[1]["content"]
    assert result.model_text == "Here are the papers." and result.stopped is None and result.searches == 0
    assert result.text == "Here are the papers."  # the disclaimer is shown by the front end, not in the answer


def test_a_long_request_is_shown_to_the_model_only_in_part():
    """A pasted abstract: the model sees its start and end (where the instruction is), not the whole text."""
    abstract = " ".join(f"w{i}" for i in range(200))
    request = f"Find similar papers, only on the same subject: {abstract} thanks"
    llm = FakeLLM(answer(), answer())
    result = run_agent(request, llm, FakeTools())
    shown = llm.requests[0][1]["content"]
    assert shown.startswith("Request: Find similar papers, only on the same subject: w0")
    assert "[... 154 more words of pasted text: already used for the search, do not copy it] ..." in shown
    assert shown.split("\n\n")[0].endswith("w199 thanks") and "w100 " not in shown
    assert result.request == request  # the trace keeps the full request


def test_a_short_request_is_shown_whole():
    llm = FakeLLM(answer(), answer())
    run_agent("papers on heart and lungs but not cancer", llm, FakeTools())
    assert llm.requests[0][1]["content"].startswith("Request: papers on heart and lungs but not cancer\n\n")


def test_an_answer_before_any_search_is_sent_back_once_then_the_model_searches():
    llm = FakeLLM(answer("I searched by meaning."), call(), answer("Here are the papers."))
    tools = FakeTools("search_all_topics: 412 papers pass ...")
    result = run_agent("vitamin D dosage", llm, tools)
    assert llm.requests[1][-2:] == [{"role": "assistant", "content": "I searched by meaning."},
                                    {"role": "user", "content": NO_SEARCH}]
    assert [s.kind for s in result.steps] == ["detect", "llm", "send_back", "llm", "tool", "llm"]
    assert result.model_text == "Here are the papers." and result.searches == 1


def test_a_decline_is_the_answer_at_once():
    decline = "I can't provide Medical Advice. You can ask: find studies on headache treatment."
    llm = FakeLLM(answer(decline))
    result = run_agent("what is the best treatment for my headache?", llm, FakeTools())
    assert len(llm.requests) == 1 and result.model_text == decline and result.stopped is None
    assert [s.kind for s in result.steps] == ["detect", "llm"]


def test_a_decline_without_the_phrase_is_sent_back_once():
    llm = FakeLLM(answer("I cannot help with personal health questions."), answer("I cannot help with that."))
    result = run_agent("what is the best treatment for my headache?", llm, FakeTools())
    assert llm.requests[1][-1] == {"role": "user", "content": NO_SEARCH}
    assert result.model_text == "I cannot help with that." and [s.kind for s in result.steps] == [
        "detect", "llm", "send_back", "llm"]


def test_tool_call_then_answer():
    llm, tools = FakeLLM(call(), answer()), FakeTools("search_all_topics: 412 papers pass ...")
    result = run_agent("bone papers", llm, tools)
    assert tools.calls == [("search_all_topics", '{"topics": ["Bone Health"]}')]
    second = llm.requests[1]
    # the assistant message with tool calls is sent with empty text (see run_agent), then the tool result
    assert second[2] == {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
        "name": "search_all_topics", "arguments": '{"topics": ["Bone Health"]}'}}]}
    assert second[3] == {"role": "tool", "tool_call_id": "c1", "content": "search_all_topics: 412 papers pass ..."}
    assert result.searches == 1 and [s.kind for s in result.steps] == ["detect", "llm", "tool", "llm"]
    assert result.tokens == (30, 35)


def test_several_calls_in_one_reply_keep_their_order():
    two = Reply(text=None, tool_calls=[ToolCall("a", "search_any_topic", "{}"), ToolCall("b", "search_by_description", "{}")])
    llm, tools = FakeLLM(two, answer()), FakeTools("first", "second")
    run_agent("x", llm, tools)
    assert [m["content"] for m in llm.requests[1] if m["role"] == "tool"] == ["first", "second"]


REJECTION = "Tool call validation failed: parameters for tool search_any_topic did not match schema: /topics: minItems"


def test_a_call_the_api_rejects_goes_back_to_the_model_and_is_fixed():
    llm, tools = FakeLLM(Reply(text=None, rejected=REJECTION), call(), answer()), FakeTools("ok")
    result = run_agent("x", llm, tools)
    assert llm.requests[1][-1] == {"role": "user", "content": REJECTED + REJECTION}
    assert [s.kind for s in result.steps] == ["detect", "llm", "tool", "llm", "tool", "llm"]
    assert result.steps[2].tool == "(rejected call)" and result.steps[2].error
    assert result.stopped is None and result.searches == 1


def test_the_same_rejection_twice_stops():
    llm = FakeLLM(Reply(text=None, rejected=REJECTION), Reply(text=None, rejected=REJECTION))
    result = run_agent("x", llm, FakeTools())
    assert result.stopped == "repeated error" and len(llm.requests) == 2


def test_an_error_is_fixed_once():
    llm = FakeLLM(call(args='{"topics": "Bone"}'), call(), answer())
    tools = FakeTools("error: 'topics' must be a list of topic names", "search_all_topics: 412 papers pass ...")
    result = run_agent("x", llm, tools)
    assert result.stopped is None and result.searches == 1
    assert [s.error for s in result.steps if s.kind == "tool"] == [True, False]


def unshown(argument: str, name: str) -> str:
    """The error for a topic name the model has not been shown, as Tools.run writes it."""
    return (f"error: in {argument}: not from the detected topics, a find_topics answer or a search result: "
            f"'{name}'\n{LOOKUP_FIRST_HINT}")


def test_the_same_problem_after_a_fix_stops():
    llm = FakeLLM(call(), call(), answer("never reached"))
    tools = FakeTools(unshown("topics", "Lungs"), unshown("topics", "lungs"))
    result = run_agent("x", llm, tools)
    assert result.stopped == "repeated error" and "the same error came back after a fix" in result.text
    assert "'lungs'" in result.text and len(llm.requests) == 2


def test_a_new_problem_after_a_fix_gets_its_own_chance():
    """The fix replaced the wanted name, then the excluded one failed. That is a new problem, not the same one, so
    the request goes on; repeating it then stops."""
    llm = FakeLLM(call(), call(), call(), answer("never reached"))
    tools = FakeTools(unshown("topics", "Spine"), unshown("excluding", "Surgery"), unshown("excluding", "Surgery"))
    result = run_agent("spine without surgery", llm, tools)
    assert len(tools.calls) == 3 and result.stopped == "repeated error"

    llm = FakeLLM(call(), call(), call(), answer("Here are the papers."))
    tools = FakeTools(unshown("topics", "Spine"), unshown("excluding", "Surgery"), "search_all_topics: 40 papers pass")
    result = run_agent("spine without surgery", llm, tools)
    assert result.stopped is None and result.searches == 1


def test_error_problems_ignore_the_argument_hint_lines_and_case():
    assert error_problems("error: missing argument 'topics'; 'excluding' needs 1 to 3 names, got 4") == {
        "missing argument 'topics'", "'excluding' needs 1 to 3 names, got 4"}
    # the same name in another argument is the same problem
    assert error_problems(unshown("topics", "Spine")) == error_problems(unshown("excluding", "spine")) == {
        "not from the detected topics, a find_topics answer or a search result: 'spine'"}
    # a hint line is in every error of its kind: two errors about different names must not share a problem
    assert not error_problems(unshown("topics", "Spine")) & error_problems(unshown("topics", "Surgery"))


def test_errors_apart_do_not_stop():
    llm = FakeLLM(call(), call(), call(), call(), answer())
    tools = FakeTools("error: a", "ok 1", "error: b", "ok 2")
    result = run_agent("x", llm, tools)
    assert result.stopped is None and result.searches == 2


def test_a_repeated_search_is_not_counted_and_not_an_error():
    llm = FakeLLM(call(), call(), answer())
    tools = FakeTools("search_all_topics: 0 papers pass", "repeated search: this search was already run (...)")
    result = run_agent("x", llm, tools)
    assert result.searches == 1 and result.stopped is None
    assert [s.error for s in result.steps if s.kind == "tool"] == [False, False]


def test_search_limit():
    llm = FakeLLM(*[call(id=f"c{i}") for i in range(MAX_SEARCHES + 1)], answer())
    tools = FakeTools(*[f"result {i}" for i in range(MAX_SEARCHES)])
    result = run_agent("x", llm, tools)
    assert len(tools.calls) == MAX_SEARCHES and result.searches == MAX_SEARCHES  # the extra call never ran
    last_tool = [m for m in llm.requests[-1] if m["role"] == "tool"][-1]
    assert last_tool["content"].startswith("search limit reached") and result.stopped is None


def test_a_lookup_is_not_a_search_and_runs_after_the_search_limit():
    lookup = call(name=LOOKUP, args='{"phrase": "BRCA1 gene, DNA repair, breast cancer"}')
    llm = FakeLLM(lookup, *[call(id=f"c{i}") for i in range(MAX_SEARCHES)], lookup, answer())
    tools = FakeTools("Closest topics ...", *[f"result {i}" for i in range(MAX_SEARCHES)], "Closest topics ...")
    result = run_agent("x", llm, tools)
    assert result.searches == MAX_SEARCHES and len(tools.calls) == MAX_SEARCHES + 2  # both lookups ran
    assert [m for m in llm.requests[-1] if m["role"] == "tool"][-1]["content"] == "Closest topics ..."


def test_step_limit():
    llm = FakeLLM(*[call(id=f"c{i}") for i in range(3)])
    result = run_agent("x", llm, FakeTools("r1", "r2", "r3"), max_steps=3)
    assert result.stopped == "step limit" and "within 3 model calls" in result.text


def paper(n: int) -> Paper:
    return Paper(id=f"relish:{n}", pmid=str(n), link=f"https://pubmed.ncbi.nlm.nih.gov/{n}/", title=f"Paper {n}",
                 score=0.5, topics_strong=[], topics_soft=[], explanation=f"topic-level part of the match: shared T {n}%")


def test_answer_lists_the_papers_of_every_search_labelled():
    """The model writes only its sentences; the papers come from the searches, each list under its own label."""
    tools = FakeTools("r1", "r2")
    strict = SearchResult(mode_used="topics", papers_kept=1, fallback=False, wanted_topics=["A", "B"], note="",
                          results=[paper(1)])
    loose = SearchResult(mode_used="topics", papers_kept=40, fallback=False, wanted_topics=["A", "B"], note="",
                         results=[paper(2), paper(3)])
    original_run = tools.run

    def run(name, arguments):  # record a search the way the real Tools.run does
        tools.searches.append(Search(name, json.loads(arguments), strict if not tools.searches else loose))
        return original_run(name, arguments)
    tools.run = run

    llm = FakeLLM(call(args='{"topics": ["A", "B"], "excluding": ["C"]}', name="search_all_topics_excluding"),
                  call(args='{"topics": ["A", "B"], "excluding": ["C"]}', name="search_any_topic_excluding"),
                  answer("Only 1 paper has both A and B; the second search was loosened to either."),
                  answer('{"1": "Studies A in adults.", "2": "Studies B."}'))
    result = run_agent("A and B but not C", llm, tools)
    # details: every search, topic names and computed lines
    details = result.details
    assert details.startswith("Only 1 paper has both A and B")
    assert "Search 1: search_all_topics_excluding (all of: A, B; none of: C): 1 paper matched\n1. Paper 1" in details
    assert "Search 2: search_any_topic_excluding (any of: A, B; none of: C): 40 papers matched\n1. Paper 2" in details
    assert "topic-level part of the match: shared T 3%" in details
    # what users see: the final search only, no topic names, no computed lines, the model's sentence under each paper
    text = result.text
    assert "Search 1" not in text and "Paper 1\n" not in text
    assert "Search 2: papers on any of the subjects, with exclusions: 40 matched\n1. Paper 2" in text
    assert text.endswith("Earlier searches are in the details.")
    assert "topic-level" not in text and "none of: C" not in text
    assert "1. Paper 2\n   https://pubmed.ncbi.nlm.nih.gov/2/\n   Studies A in adults." in text
    assert result.sentences == {"relish:2": "Studies A in adults.", "relish:3": "Studies B."}
    assert result.dropped_sentences == [] and [s.kind for s in result.steps][-1] == "summary"


def test_no_sentences_without_papers_or_when_switched_off():
    llm = FakeLLM(answer(), answer())
    run_agent("x", llm, FakeTools())
    assert len(llm.requests) == 2  # the answer and its repeat after the no-search check; no papers: no summary call

    tools = FakeTools("r1")
    tools.searches.append(Search("search_by_description", {"description": "d"},
                                 SearchResult(mode_used="none", papers_kept=10, fallback=False, wanted_topics=[],
                                              note="", results=[paper(7)])))
    llm = FakeLLM(answer(), answer())
    result = run_agent("x", llm, tools, summarize=False)
    assert len(llm.requests) == 2 and result.sentences == {}
    assert "1. Paper 7\n   https://pubmed.ncbi.nlm.nih.gov/7/" in result.text


def test_a_stopped_request_still_shows_what_was_found():
    tools = FakeTools("error: x", "error: x")
    tools.searches.append(Search("search_by_description", {"description": "d"},
                                 SearchResult(mode_used="none", papers_kept=10, fallback=False, wanted_topics=[],
                                              note="", results=[paper(7)])))
    result = run_agent("x", FakeLLM(call(), call(), answer('{"1": "About d."}')), tools)
    assert result.stopped == "repeated error"
    assert 'Search 1: search_by_description (by meaning only: "d"): the 1 nearest papers' in result.details
    assert 'Search 1: papers by meaning: "d": the 1 nearest\n1. Paper 7' in result.text and "About d." in result.text


def test_trace_is_json():
    result = run_agent("x", FakeLLM(call(), answer()), FakeTools("r" * 1000))
    data = json.loads(json.dumps(result.to_dict()))
    tool_step = [s for s in data["steps"] if s["kind"] == "tool"][0]
    assert len(tool_step["output"]) == 300 and data["prompt_tokens"] == 30
