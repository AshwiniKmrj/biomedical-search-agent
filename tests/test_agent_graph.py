"""Tests for the LangGraph agent, with the fake model and fake tools of test_agent: no model, no database.

Every test of test_agent is imported and runs a second time here, with the graph in place of the hand-written loop.
The fake model plays back the same fixed replies, so the graph must give the same answers, steps and stops as the
loop. One test is replaced by a graph version below, because the graph writes its per-paper sentences differently.
"""

import dataclasses
import json

import pytest

import test_agent as manual
from rag.agent import MAX_SEARCHES, run_agent
from rag.agent_graph import build_graph, run_graph_agent
from rag.search import SearchResult
from rag.tools import Search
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
