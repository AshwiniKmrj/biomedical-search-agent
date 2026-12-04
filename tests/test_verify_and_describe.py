"""The verify-and-describe step, alone and in the graph, with scripted fake models and fake searches: no model,
no database."""

import json
import re

import pytest

from rag.agent_graph import GraphRun, GRAPH_CHANGES, GRAPH_SYSTEM_PROMPT, read_excluded, run_graph_agent
from rag.agent_graph import VERIFY
from rag.llm import Reply
from rag.verify_and_describe import (MAX_BATCH, Verification, check_papers, details_lines, result_lines,
                                     verify_and_describe)
from rag.search import SearchResult
from rag.tools import POOL, Search, final_search
from test_agent import FakeLLM, answer, call, paper


class PoolTools:
    """Every search finds the papers of one pool, best first: like a real search, it shows the first 5 and keeps
    the following ones up to POOL."""

    def __init__(self, pool_size: int = 30) -> None:
        self.pool = [paper(n) for n in range(1, pool_size + 1)]
        self.searches: list[Search] = []

    def start(self, request: str) -> str:
        return "Topics detected in the request, strongest first: Surgery and Pain Management"

    def result(self, k: int) -> SearchResult:
        return SearchResult(mode_used="none", papers_kept=len(self.pool), fallback=False, wanted_topics=[], note="",
                            results=self.pool[:k], more=self.pool[k:POOL])

    def run(self, name: str, arguments: str) -> str:
        self.searches.append(Search(name, json.loads(arguments), self.result(5)))
        return "search_by_description: searched all papers by meaning."

    def abstracts(self, ids: list[str]) -> dict[str, str]:
        return {i: f"Abstract of {i}." for i in ids}


def papers_sent(checker: FakeLLM) -> list[int]:
    """How many papers each check call was given."""
    return [len(re.findall(r"^\[\d+\] ", r[1]["content"], re.MULTILINE)) for r in checker.requests]


def search() -> object:
    return call(name="search_by_description", args='{"description": "spine treatment"}')


def verdicts(numbers, skip: dict[int, str] | None = None):
    """A reply of the step: the numbers in skip get their subject, the others a sentence."""
    skip = skip or {}
    return answer(json.dumps({str(n): {"excluded": skip[n]} if n in skip else
                              {"excluded": None, "sentence": f"Studies thing {n}."} for n in numbers}))


def shown_ids(tools: PoolTools) -> list[str]:
    return [p.id for p in tools.searches[0].result.results]


def run(tools: PoolTools, note: str, *checker_replies):
    # the note twice: an answer that names an excluded subject is sent back once when no search excluded a topic
    brain, checker = FakeLLM(search(), answer(note), answer(note)), FakeLLM(*checker_replies)
    return run_graph_agent("spine without surgery", brain, tools, verify_llm=checker), brain, checker


def test_the_excluded_line_is_read_and_taken_out_of_the_note():
    assert read_excluded("Excluded: surgery, children\nI searched by meaning.") == (
        ["surgery", "children"], "I searched by meaning.")
    assert read_excluded("Excluded: none\nI searched.") == ([], "I searched.")
    assert read_excluded("**Excluded:** surgery.\n\nI searched.") == (["surgery"], "I searched.")
    assert read_excluded("I searched.") == (None, "I searched.")
    assert read_excluded("User excluded: children\nI searched.") == (["children"], "I searched.")
    assert read_excluded("User excluded: animal studies (no topic matched, so not applied), mice\nI searched.") == (
        ["animal studies", "mice"], "I searched.")


def test_the_graph_prompt_asks_for_the_line_and_no_longer_says_not_applied():
    assert 'After a search, start your answer with one line: "User excluded:"' in GRAPH_SYSTEM_PROMPT
    assert "whether or not a search could exclude it" in GRAPH_SYSTEM_PROMPT
    assert all(old not in GRAPH_SYSTEM_PROMPT for old, _ in GRAPH_CHANGES)
    assert "could not be filtered by topic and that the papers are checked for it instead" in GRAPH_SYSTEM_PROMPT


def test_skipped_papers_are_replaced_by_the_next_ones():
    tools = PoolTools()
    result, brain, checker = run(tools, "Excluded: surgery\nI searched by meaning.",
                                verdicts(range(1, 9), {2: "surgery", 4: "surgery"}))
    assert papers_sent(checker) == [8] and len(brain.requests) == 3
    assert shown_ids(tools) == ["relish:1", "relish:3", "relish:5", "relish:6", "relish:7"]
    sent = checker.requests[0][1]["content"]
    assert "Excluded by the user: surgery" in sent and "[8] Paper 8\nAbstract: Abstract of relish:8." in sent and "Paper 9" not in sent
    assert result.model_text == "I searched by meaning." and result.text.startswith("I searched by meaning.")
    assert "5. Paper 7\n   https://pubmed.ncbi.nlm.nih.gov/7/\n   Studies thing 7.\nPapers about surgery were " \
           "filtered out." in result.text and "2 papers" not in result.text and "Paper 2" not in result.text
    assert "Left out (2):\n- Paper 2 (https://pubmed.ncbi.nlm.nih.gov/2/): surgery" in result.details
    assert result.skipped == {"relish:2": "surgery", "relish:4": "surgery"}
    assert [s.output for s in result.steps if s.kind == VERIFY] == ["8 papers checked for surgery, 2 left out"]


def test_too_few_kept_checks_the_missing_papers_plus_two():
    tools = PoolTools()
    result, _, checker = run(tools, "Excluded: surgery\nI searched.",
                            verdicts(range(1, 9), {n: "surgery" for n in range(1, 7)}),  # 2 of 8 kept
                            verdicts(range(1, 6)))
    assert papers_sent(checker) == [8, 5]  # 3 missing + 2
    second = checker.requests[1][1]["content"]
    assert "[1] Paper 9" in second and "[5] Paper 13" in second and "Paper 8\n" not in second
    assert shown_ids(tools) == ["relish:7", "relish:8", "relish:9", "relish:10", "relish:11"]
    assert "Papers about surgery were filtered out." in result.text


def test_a_search_with_no_more_papers_shows_what_is_left():
    tools = PoolTools(pool_size=6)
    result, _, checker = run(tools, "Excluded: surgery\nI searched.", verdicts(range(1, 7), {1: "surgery", 2: "surgery",
                                                                                         3: "surgery"}))
    assert papers_sent(checker) == [6]  # the search kept only 6 papers: nothing more to check
    assert shown_ids(tools) == ["relish:4", "relish:5", "relish:6"]


def test_an_unreadable_reply_is_asked_for_once_more():
    tools = PoolTools()
    result, _, checker = run(tools, "Excluded: surgery\nI searched.", answer("Sorry, I cannot help with that."),
                             verdicts(range(1, 9), {2: "surgery"}))
    assert len(checker.requests) == 2 and checker.requests[0] == checker.requests[1]
    assert result.skipped == {"relish:2": "surgery"} and "not checked" not in result.text
    assert [s.output for s in result.steps if s.kind == VERIFY] == [
        "8 papers checked for surgery, 1 left out; retried; problems: the reply is not one JSON object"]


def test_two_failed_replies_keep_every_paper_and_say_so():
    tools = PoolTools()
    unreadable = answer("Sorry, I cannot help with that.")
    result, _, checker = run(tools, "Excluded: surgery\nI searched.", unreadable, unreadable)
    assert len(checker.requests) == 2 and shown_ids(tools) == [f"relish:{n}" for n in range(1, 6)]
    assert result.skipped == {} and result.dropped_sentences == ["the reply is not one JSON object"] * 2
    assert result.text.endswith("These papers were not checked for surgery: the check failed.")
    assert "No paper here is about" not in result.text
    assert "Not checked, the check failed (5):\n- Paper 1 (https://pubmed.ncbi.nlm.nih.gov/1/)" in result.details


def test_a_cut_off_reply_is_asked_for_again_with_twice_the_cap():
    class CapLLM(FakeLLM):
        caps: list = []

        def chat(self, messages, tools=None, max_tokens=None):
            self.caps.append(max_tokens)
            return super().chat(messages, tools, max_tokens)

    cut = Reply(text='{"1": {"excluded": null, "sen', prompt_tokens=100, completion_tokens=20, cut_off=True)
    papers = PoolTools().pool[:3]
    llm = CapLLM(cut, verdicts(range(1, 4)))
    call, found, sentences = check_papers("r", ["surgery"], papers, {}, [], llm)
    assert llm.caps == [600, 1200] and call.retried and not call.failed and len(sentences) == 3
    assert call.prompt_tokens == 120 and call.problems == ["the reply was cut off at the token cap"]


def test_a_subject_that_was_not_given_does_not_skip():
    tools = PoolTools()
    reply = json.loads(verdicts(range(1, 9)).text)
    reply["1"] = {"excluded": "operations"}
    result, _, _ = run(tools, "Excluded: surgery\nI searched.", answer(json.dumps(reply)))
    assert shown_ids(tools)[0] == "relish:1" and result.skipped == {}
    assert "1: excluded 'operations' is not one of the subjects (kept)" in result.dropped_sentences


def test_without_exclusions_the_shown_papers_are_only_described():
    tools = PoolTools()
    result, _, checker = run(tools, "Excluded: none\nI searched by meaning.", verdicts(range(1, 6)))
    assert papers_sent(checker) == [5]  # only the shown papers, no refill without subjects
    assert "Excluded by the user: nothing" in checker.requests[0][1]["content"]
    assert len(result.sentences) == 5 and result.model_text == "I searched by meaning."
    assert [s.output for s in result.steps if s.kind == VERIFY] == ["5 papers described"]
    assert "studies" not in result.text.split("Search 1")[1].replace("Studies thing", "")  # no exclusion line


def test_only_the_final_search_is_checked_and_shown():
    tools = PoolTools()
    brain = FakeLLM(search(), call(name="search_by_description", args='{"description": "back pain"}'),
                    *[answer("Excluded: surgery\nI searched twice.")] * 2)
    checker = FakeLLM(verdicts(range(1, 9), {1: "surgery"}))
    result = run_graph_agent("spine without surgery", brain, tools, verify_llm=checker)
    assert papers_sent(checker) == [8]
    assert shown_ids(tools) == [f"relish:{n}" for n in range(1, 6)]  # the first search is untouched
    assert [p.id for p in tools.searches[1].result.results] == [f"relish:{n}" for n in range(2, 7)]
    assert result.skipped == {"relish:1": "surgery"}
    assert "Search 1" not in result.text and "Search 2: " in result.text and "Papers about surgery were filtered out." in result.text
    assert '"spine treatment"): the 5 nearest papers\n' in result.details
    assert '"back pain"): the 5 nearest papers\n' in result.details


def test_the_final_search_is_the_last_one_with_papers():
    empty = Search("search_all_topics", {"topics": ["A"]}, PoolTools(pool_size=0).result(5))
    full = Search("search_any_topic", {"topics": ["A", "B"]}, PoolTools().result(5))
    assert final_search([full, empty]) is full and final_search([empty]) is empty and final_search([]) is None


def test_a_refill_round_checks_at_most_max_batch_papers():
    tools = PoolTools()
    tools.searches.append(Search("search_by_description", {"description": "d"}, tools.result(5)))
    checker = FakeLLM(verdicts(range(1, 9), {n: "surgery" for n in range(1, 9)}), verdicts(range(1, MAX_BATCH + 1)),
                      verdicts(range(1, 5)))
    verify_and_describe("spine without surgery", ["surgery"], tools, checker, [], k=12)
    # round 2: 12 missing + 2, capped at MAX_BATCH; round 3: 2 missing + 2
    assert papers_sent(checker) == [8, MAX_BATCH, 4] and "[10] Paper 18" in checker.requests[1][1]["content"]
    assert [p.id for p in tools.searches[0].result.results] == [f"relish:{n}" for n in range(9, 21)]


def test_one_plain_line_per_excluded_subject_without_counts():
    shown = [paper(1), paper(2)]
    v = Verification(["surgery", "children"])
    assert result_lines(v, [(paper(3), "surgery"), (paper(4), "surgery")], shown) == [
        "Papers about surgery were filtered out.", "No paper here is about children."]
    assert result_lines(Verification([]), [], shown) == []
    v.unchecked = {"relish:2"}
    assert result_lines(v, [(paper(3), "surgery")], shown) == [
        "Papers about surgery were filtered out.",
        "Some of these papers were not checked for surgery, children: the check failed."]
    assert details_lines(v, [(paper(3), "surgery")], shown) == [
        "Left out (1):\n- Paper 3 (https://pubmed.ncbi.nlm.nih.gov/3/): surgery",
        "Not checked, the check failed (1):\n- Paper 2 (https://pubmed.ncbi.nlm.nih.gov/2/)"]


def test_the_answer_says_how_many_papers_were_checked_when_all_were_left_out():
    v, skipped = Verification(["surgery", "children"]), [(paper(1), "surgery"), (paper(2), "surgery")]
    assert result_lines(v, skipped, [], found=1844) == [
        "The 2 closest papers were all about surgery. The others were not checked."]
    assert result_lines(v, skipped, [], found=2) == ["All papers found were about surgery."]


# ----- further papers -----
def start(tools: PoolTools, note: str, *checker_replies) -> tuple[GraphRun, FakeLLM]:
    checker = FakeLLM(*checker_replies)
    run = GraphRun(FakeLLM(search(), answer(note), answer(note)), tools, verify_llm=checker)
    run.start("spine treatment")
    return run, checker


def test_no_further_call_until_more_papers_are_asked_for():
    tools = PoolTools(pool_size=12)
    run, checker = start(tools, "Excluded: none\nI searched.", verdicts(range(1, 6)), verdicts(range(1, 6)),
                         verdicts(range(1, 3)))
    assert len(checker.requests) == 1 and run.papers_left == 7
    first = run.answer
    more = run.show_more()
    assert papers_sent(checker) == [5, 5] and run.papers_left == 2
    assert shown_ids(tools) == [f"relish:{n}" for n in range(1, 11)] and len(more.sentences) == 10
    assert "10. Paper 10\n" in more.text and more.model_text == first.model_text
    assert [s.kind for s in more.steps].count(VERIFY) == 2
    run.show_more()
    assert papers_sent(checker) == [5, 5, 2] and run.papers_left == 0
    with pytest.raises(RuntimeError):
        run.show_more()


def test_further_papers_are_checked_for_the_excluded_subject():
    tools = PoolTools()
    # 8 checked, 1 left out: 5 shown, 2 more already described (7 and 8)
    run, checker = start(tools, "Excluded: surgery\nI searched.", verdicts(range(1, 9), {2: "surgery"}),
                         verdicts(range(1, 4), {1: "surgery"}))
    assert shown_ids(tools) == [f"relish:{n}" for n in (1, 3, 4, 5, 6)]
    more = run.show_more()
    assert papers_sent(checker) == [8, 3]  # 7 and 8 are not checked again
    assert shown_ids(tools) == [f"relish:{n}" for n in (1, 3, 4, 5, 6, 7, 8, 10, 11)]
    assert more.skipped == {"relish:2": "surgery", "relish:9": "surgery"}
