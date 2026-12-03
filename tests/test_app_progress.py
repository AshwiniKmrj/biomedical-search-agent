"""The progress lines of a running request, with the fake model and tools of test_agent."""

import pytest

from app.progress import LOOK_UP, READ, SEARCH, UNDERSTAND, Progress, progress_text
from rag.agent import Answer
from rag.agent_graph import GraphRun
from rag.llm import LLMError
from rag.tools import LOOKUP
from test_agent import FakeLLM, FakeTools, answer, call
from test_app_details import paper, search


def test_the_steps_are_shown_as_they_start():
    run = GraphRun(FakeLLM(call(LOOKUP, '{"phrase": "bone"}'), call(), answer(), answer()), FakeTools("names", "papers"))
    progress = Progress(run)
    texts = list(progress.follow(lambda: run.start("bone papers")))
    assert texts == [progress_text([UNDERSTAND]), progress_text([UNDERSTAND, LOOK_UP]),
                     progress_text([UNDERSTAND, LOOK_UP, SEARCH])]  # the fake tools found no papers to read
    assert isinstance(progress.result, Answer)


def test_reading_is_shown_only_when_papers_were_found():
    tools = FakeTools()
    progress = Progress(GraphRun(FakeLLM(), tools))
    assert progress.step("verify_and_describe", {}) is None
    tools.searches = [search("search_all_topics", {"topics": ["A"]}, 1, [paper(1)])]
    assert progress.step("verify_and_describe", {}) == READ
    assert progress.step("agent", {}) is None


def test_an_error_of_the_request_is_raised():
    def fail():
        raise LLMError("429")
    with pytest.raises(LLMError):
        list(Progress(GraphRun(FakeLLM(), FakeTools())).follow(fail))


def test_finished_steps_are_ticked():
    assert progress_text([UNDERSTAND, SEARCH]) == "✓ Understanding your request  \n**Searching papers ...**"
