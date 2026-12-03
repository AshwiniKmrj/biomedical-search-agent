"""Tests for the LangGraph agent, with the fake model and fake tools of test_agent: no model, no database.

Every test of test_agent is imported and runs a second time here, with the graph in place of the hand-written loop.
The fake model plays back the same fixed replies, so the graph must give the same answers, steps and stops as the
loop. One test is replaced by a graph version below, because the graph writes its per-paper sentences differently.
"""

import dataclasses
import json

import pytest

import test_agent as manual
from rag.agent import MAX_SEARCHES, Answer, Step, run_agent
from rag.agent_graph import (CHOSEN_NOTE, MEANING, MEANING_NOTE, NO, NO_EXCLUSION, SEARCH_QUESTION, STOP, STOP_NOTE,
                             TYPED_NOTE, YES, YES_NOTE, GraphRun, Pause, build_graph, looked_up, run_graph_agent)
from rag.search import SearchResult
from rag.tools import LOOKUP, Search
from test_agent import *  # noqa: F401,F403  (the loop's tests, collected again for the graph)
from test_agent import FakeLLM, FakeTools, answer, call, unshown

# the graph's verify-and-describe step writes the sentences in search order, not last search first: its own version is below
del test_answer_lists_the_papers_of_every_search_labelled  # noqa: F821


@pytest.fixture(autouse=True)
def use_graph(monkeypatch):
    """The imported tests call run_agent from test_agent's namespace; point it at the graph."""
    monkeypatch.setattr(manual, "run_agent", run_graph_agent)


def steps_without_time(result):
    return [dataclasses.replace(s, seconds=0.0) for s in result.steps]


SCRIPTS = {  # name: (replies, tool outputs, max_steps)
    "answer at once": (lambda: [answer(), answer()], [], 8),
    "search then answer": (lambda: [call(), answer()], ["search_all_topics: 412 papers pass ..."], 8),
    "error fixed": (lambda: [call(args='{"topics": "Bone"}'), call(), answer()],
                    ["error: 'topics' must be a list of topic names", "ok"], 8),
    "repeated error": (lambda: [call(), call(), answer()], [unshown("topics", "Lungs"), unshown("topics", "lungs")], 8),
    "search limit": (lambda: [*[call(id=f"c{i}") for i in range(MAX_SEARCHES + 1)], answer()],
                     [f"result {i}" for i in range(MAX_SEARCHES)], 8),
    "step limit": (lambda: [call(id=f"c{i}") for i in range(3)], ["r1", "r2", "r3"], 3),
}


@pytest.mark.parametrize("name", SCRIPTS)
def test_graph_and_loop_give_the_same_steps(name):
    replies, outputs, max_steps = SCRIPTS[name]
    loop = run_agent("x", FakeLLM(*replies()), FakeTools(*outputs), max_steps=max_steps)
    graph = run_graph_agent("x", FakeLLM(*replies()), FakeTools(*outputs), max_steps=max_steps)
    assert steps_without_time(graph) == steps_without_time(loop)
    assert (graph.text, graph.stopped, graph.searches) == (loop.text, loop.stopped, loop.searches)


def test_the_graph_has_its_five_nodes():
    nodes = set(build_graph(FakeLLM(), FakeTools()).get_graph().nodes)
    assert {"detect", "agent", "tools", "verify_and_describe", "finish"} <= nodes


def test_answer_lists_the_papers_with_the_sentences_of_verify_and_describe():
    tools = FakeTools("r1", "r2")
    strict = SearchResult(mode_used="topics", papers_kept=1, fallback=False, wanted_topics=["A", "B"], note="",
                          results=[manual.paper(1)])
    loose = SearchResult(mode_used="topics", papers_kept=40, fallback=False, wanted_topics=["A", "B"], note="",
                         results=[manual.paper(2), manual.paper(3)])
    original_run = tools.run

    def run(name, arguments):
        tools.searches.append(Search(name, json.loads(arguments), strict if not tools.searches else loose))
        return original_run(name, arguments)
    tools.run = run

    llm = FakeLLM(call(args='{"topics": ["A", "B"], "excluding": ["C"]}', name="search_all_topics_excluding"),
                  call(args='{"topics": ["A", "B"], "excluding": ["C"]}', name="search_any_topic_excluding"),
                  answer("Only 1 paper has both A and B; the second search was loosened to either."),
                  answer('{"1": {"excluded": null, "sentence": "Studies A in adults."}, '
                         '"2": {"excluded": null, "sentence": "Studies B."}}'))
    result = run_graph_agent("A and B but not C", llm, tools)
    assert "Search 1: search_all_topics_excluding (all of: A, B; none of: C): 1 paper matched\n1. Paper 1" in \
        result.details
    text = result.text
    assert "Search 1" not in text and text.endswith("Earlier searches are in the details.")
    assert "1. Paper 2\n   https://pubmed.ncbi.nlm.nih.gov/2/\n   Studies A in adults." in text
    assert result.sentences == {"relish:2": "Studies A in adults.", "relish:3": "Studies B."}
    assert [s.kind for s in result.steps][-1] == "verify_and_describe"  # no separate summary call
    # the model wrote no "User excluded:" line: the papers were described, not checked, and the trace says so
    assert any("no \"User excluded:\" line" in (s.output or "") for s in result.steps)


# ----- pauses (GraphRun) -----

class PauseTools(FakeTools):
    """FakeTools that keep a search for every call, with the paper count given per call, and fixed counts for the
    changes the pause offers."""

    def __init__(self, *found: int, counts: dict[str, int] | None = None) -> None:
        super().__init__(*[f"{n} papers pass" for n in found])
        self.found = list(found)
        self.counts = counts or {}
        self.exclusion_rule_dropped = False

    def run(self, name, arguments):
        n = self.found.pop(0)
        self.searches.append(Search(name, json.loads(arguments), SearchResult(
            mode_used="topics", papers_kept=n, fallback=False, wanted_topics=[], note="",
            results=[manual.paper(i) for i in range(1, min(n, 2) + 1)])))
        return super().run(name, arguments)

    def count(self, name, args):
        return self.counts.get(f"{name} {json.dumps(args)}", 0)

    def drop_exclusion_rule(self):
        self.exclusion_rule_dropped = True


ZERO = call("search_all_topics_excluding", '{"topics": ["A", "B"], "excluding": ["C"]}')
COUNTS = {'search_all_topics_excluding {"topics": ["A"], "excluding": ["C"]}': 12,
          'search_all_topics {"topics": ["A", "B"]}': 1,
          'search_any_topic_excluding {"topics": ["A", "B"], "excluding": ["C"]}': 30}
DESCRIBE = answer('{"1": {"excluded": null, "sentence": "S1."}}')
DECLINED = "I cannot give medical advice. You can ask: \"find studies on headache treatment\"."


def test_a_search_with_no_papers_pauses_with_the_changes_that_find_some():
    run = GraphRun(FakeLLM(ZERO), PauseTools(0, counts=COUNTS), summarize=False)
    pause = run.start("A and B but not C")
    assert isinstance(pause, Pause)
    assert pause.question.startswith("No paper is labelled with all of these topics: **A**, **B**, leaving out **C**.")
    # "Only B" finds no papers: not offered
    assert pause.options == [MEANING, "Only A (12 papers)", "Allow C (1 paper)", "A or B (30 papers)", STOP]


def test_the_chosen_change_runs_as_a_search_then_the_agent_answers():
    tools, llm = PauseTools(0, 1, counts=COUNTS), FakeLLM(ZERO, answer("User excluded: none\nOne paper."), DESCRIBE)
    run = GraphRun(llm, tools)
    run.start("A and B but not C")
    result = run.resume("Allow C (1 paper)")
    assert isinstance(result, Answer) and result.model_text == "One paper." and result.searches == 2
    assert tools.calls[-1] == ("search_all_topics", '{"topics": ["A", "B"]}')  # the graph's call, not the model's
    assert tools.exclusion_rule_dropped
    sent = llm.requests[1]  # what the agent saw after the user's choice
    assert sent[-3] == {"role": "user", "content": CHOSEN_NOTE.format(label="Allow C (1 paper)")}
    assert sent[-2]["tool_calls"][0]["function"]["name"] == "search_all_topics"
    assert sent[-1]["role"] == "tool" and sent[-1]["content"] == "1 papers pass"
    assert [s.kind for s in result.steps].count("pause") == 1


def test_stop_and_a_typed_answer_go_to_the_agent():
    for choice, note in [(STOP, STOP_NOTE), ("only reviews please", TYPED_NOTE.format(text="only reviews please"))]:
        tools, llm = PauseTools(0, counts=COUNTS), FakeLLM(ZERO, answer("No papers."))
        run = GraphRun(llm, tools, summarize=False)
        run.start("A and B but not C")
        result = run.resume(choice)
        assert result.model_text == "No papers." and len(tools.calls) == 1
        assert llm.requests[1][-1] == {"role": "user", "content": note}


def test_no_pause_when_no_change_finds_papers_or_the_search_has_one_condition():
    for first, counts in [(ZERO, {}), (call(), COUNTS)]:
        run = GraphRun(FakeLLM(first, answer("No papers.")), PauseTools(0, counts=counts), summarize=False)
        assert isinstance(run.start("x"), Answer)


def test_run_graph_agent_never_pauses():
    result = run_graph_agent("x", FakeLLM(ZERO, answer("No papers.")), PauseTools(0, counts=COUNTS), summarize=False)
    assert result.model_text == "No papers."


def test_a_decline_asks_whether_to_search_and_yes_searches():
    tools = PauseTools(5)
    llm = FakeLLM(answer(DECLINED), call(), answer("User excluded: none\nStudies."), DESCRIBE)
    run = GraphRun(llm, tools)
    pause = run.start("what should I take for my headache?")
    assert pause.question == f"{DECLINED}\n\n{SEARCH_QUESTION}" and pause.options == [YES, NO]
    result = run.resume(YES)
    assert result.model_text == "Studies." and result.searches == 1
    assert llm.requests[1][-2:] == [{"role": "assistant", "content": DECLINED}, {"role": "user", "content": YES_NOTE}]


def test_no_to_searching_ends_with_the_decline():
    llm = FakeLLM(answer(DECLINED))
    run = GraphRun(llm, PauseTools())
    run.start("what should I take for my headache?")
    result = run.resume(NO)
    assert result.model_text == DECLINED and result.searches == 0 and len(llm.requests) == 1


def test_the_user_is_asked_to_search_only_once():
    llm = FakeLLM(answer(DECLINED), answer(DECLINED))
    run = GraphRun(llm, PauseTools(), summarize=False)
    run.start("what should I take for my headache?")
    result = run.resume("are there any studies?")
    assert isinstance(result, Answer) and result.model_text == DECLINED


def test_waiting_for_the_user_is_not_counted_in_the_seconds():
    run = GraphRun(FakeLLM(answer(DECLINED)), PauseTools())
    run.start("what should I take for my headache?")
    run.paused_at -= 100  # the user took 100 s to choose
    assert run.resume(NO).seconds < 100


def test_search_by_meaning_goes_to_the_agent_and_lifts_the_exclusion_rule():
    """The papers of a search by meaning are still checked for the excluded subject."""
    tools = PauseTools(0, 1, counts=COUNTS)
    llm = FakeLLM(ZERO, call("search_by_description", '{"description": "A and B"}'),
                  answer("User excluded: C\nOne paper."), answer('{"1": {"excluded": "C"}}'))
    run = GraphRun(llm, tools)
    run.start("A and B but not C")
    result = run.resume(MEANING)
    assert llm.requests[1][-1] == {"role": "user", "content": MEANING_NOTE}
    assert tools.exclusion_rule_dropped and tools.calls[-1][0] == "search_by_description"
    assert result.skipped == {"relish:1": "C"}


# ----- an excluded subject that no search excluded -----

EXCLUDED_C = "User excluded: C\nPapers on A."


def test_an_exclusion_no_search_applied_is_sent_back_once():
    tools = PauseTools(5, 5)
    llm = FakeLLM(call(), answer(EXCLUDED_C), call("search_all_topics_excluding", '{"topics": ["A"], "excluding": ["C"]}'),
                  answer(EXCLUDED_C), DESCRIBE)
    result = run_graph_agent("A but not C", llm, tools)
    assert llm.requests[2][-2:] == [{"role": "assistant", "content": EXCLUDED_C},
                                    {"role": "user", "content": NO_EXCLUSION.format(subjects="C")}]
    assert result.searches == 2 and [s.kind for s in result.steps].count("send_back") == 1


def test_the_second_answer_is_accepted_when_no_topic_fits():
    llm = FakeLLM(call(), answer(EXCLUDED_C), answer(EXCLUDED_C), DESCRIBE)
    result = run_graph_agent("A but not C", llm, PauseTools(5))
    assert result.model_text == "Papers on A." and result.searches == 1


def test_an_applied_exclusion_is_not_sent_back():
    llm = FakeLLM(call("search_all_topics_excluding", '{"topics": ["A"], "excluding": ["C"]}'), answer(EXCLUDED_C), DESCRIBE)
    result = run_graph_agent("A but not C", llm, PauseTools(5))
    assert "send_back" not in [s.kind for s in result.steps]


def test_an_excluded_subject_that_was_looked_up_is_not_sent_back():
    tools = PauseTools(5)
    tools.run_search, tools.run = tools.run, lambda name, args: (
        "Closest topics ..." if name == LOOKUP else tools.run_search(name, args))
    note = "User excluded: children\nPapers on A."
    llm = FakeLLM(call(LOOKUP, '{"phrase": "child, pediatric"}'), call(), answer(note), DESCRIBE)
    result = run_graph_agent("A but not in children", llm, tools)
    assert "send_back" not in [s.kind for s in result.steps] and result.model_text == "Papers on A."


def test_the_earlier_answer_is_kept_when_the_reply_is_empty_or_cut_off():
    for bad in (answer(""), dataclasses.replace(answer("User exc"), cut_off=True)):
        llm = FakeLLM(call(), answer(EXCLUDED_C), bad, answer('{"1": {"excluded": "C"}, "2": {"excluded": null, "sentence": "S."}}'))
        result = run_graph_agent("A but not C", llm, PauseTools(5))
        assert result.model_text == "Papers on A." and result.skipped == {"relish:1": "C"}


def test_looked_up_matches_word_starts():
    steps = [Step(kind="tool", seconds=0.0, tool=LOOKUP, arguments='{"phrase": "child, pediatric care"}')]
    assert looked_up("children", steps) and not looked_up("cancer", steps)
