"""The per-paper sentences with a scripted fake LLM: no model, no database."""

from rag.llm import LLMError, Reply
from rag.search import Paper, SearchResult
from rag.summaries import (MAX_PAPERS, MAX_SENTENCE, SUMMARY_TOKENS, check_reply, excluded_topics, parse_json,
                           shown_papers, write_sentences)
from rag.tools import Search


def paper(n: int) -> Paper:
    return Paper(id=f"relish:{n}", pmid=str(n), link=None, title=f"Paper {n}", score=0.5, topics_strong=[],
                 topics_soft=[], explanation=f"topic-level part of the match: shared T {n}%")


def search(*numbers: int, excluding=None) -> Search:
    args = {"topics": ["A"]} | ({"excluding": excluding} if excluding else {})
    return Search("search_all_topics", args, SearchResult(mode_used="topics", papers_kept=len(numbers),
                                                          fallback=False, wanted_topics=["A"], note="",
                                                          results=[paper(n) for n in numbers]))


class FakeLLM:
    def __init__(self, reply: Reply | Exception) -> None:
        self.reply = reply
        self.requests = []

    def chat(self, messages, tools=None, max_tokens=None):
        self.requests.append((messages, tools, max_tokens))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


NUMBERED = {"1": paper(1), "2": paper(2)}


def test_shown_papers_are_the_final_searchs_capped():
    papers = shown_papers([search(1, 2), search(2, 3, 4, 5, 6, 7)])
    assert [p.id for p in papers] == [f"relish:{n}" for n in (2, 3, 4, 5, 6)] and len(papers) == MAX_PAPERS
    # a last search with no papers: the one before it is shown
    assert [p.id for p in shown_papers([search(1), search()])] == ["relish:1"]
    assert shown_papers([search()]) == [] and shown_papers([]) == []


def test_excluded_topics_from_every_search():
    assert excluded_topics([search(1, excluding=["C"]), search(2, excluding=["C", "D"]), search(3)]) == ["C", "D"]


def test_parse_json_inside_a_code_fence_or_words():
    assert parse_json('```json\n{"1": "a"}\n```') == {"1": "a"}
    assert parse_json('Here: {"1": "a"} done') == {"1": "a"}
    assert parse_json("no json here") is None and parse_json('{"1": "a"') is None


def test_good_reply_keeps_every_sentence_by_paper_id():
    by_id, dropped = check_reply('{"1": "Studies bone loss.", "[2]": "  Studies   diet. "}', NUMBERED, [])
    assert by_id == {"relish:1": "Studies bone loss.", "relish:2": "Studies diet."} and dropped == []


def test_each_failing_sentence_is_dropped_with_a_reason():
    reply = ('{"1": "Studies lung cancer in smokers.", "2": "' + "x" * (MAX_SENTENCE + 1) + '", '
             '"3": "A paper that was never shown.", "4": ""}')
    numbered = NUMBERED | {"4": paper(4)}
    by_id, dropped = check_reply(reply, numbered, ["Lung Cancer"])
    assert by_id == {}
    assert dropped == ["1: names an excluded topic (Lung Cancer)", f"2: {MAX_SENTENCE + 1} characters, at most "
                       f"{MAX_SENTENCE}", "3: not a shown paper", "4: empty"]


def test_a_paper_the_model_skipped_is_logged():
    """'spine without surgery': 5 papers shown, 2 sentences written; the trace must say which are missing."""
    by_id, dropped = check_reply('{"1": "Studies bone loss."}', NUMBERED | {"3": paper(3)}, [])
    assert by_id == {"relish:1": "Studies bone loss."}
    assert dropped == ["2: no sentence written", "3: no sentence written"]


def test_reply_that_is_not_one_json_object():
    assert check_reply("Paper 1 is about bones.", NUMBERED, []) == ({}, ["the reply is not one JSON object"])
    assert check_reply('["a", "b"]', NUMBERED, [])[1] == ["the reply is not one JSON object"]


def test_write_sentences_sends_abstracts_and_keeps_what_passes():
    llm = FakeLLM(Reply(text='{"1": "Studies bones.", "2": "Studies diet."}', prompt_tokens=900,
                        completion_tokens=40, seconds=2.0))
    result = write_sentences("bone papers", [paper(1), paper(2)], {"relish:1": "Bone abstract."}, ["C"], llm)
    assert result.by_id == {"relish:1": "Studies bones.", "relish:2": "Studies diet."}
    assert (result.prompt_tokens, result.completion_tokens, result.dropped) == (900, 40, [])
    messages, tools, max_tokens = llm.requests[0]
    assert tools is None and max_tokens == SUMMARY_TOKENS
    user = messages[1]["content"]
    assert user.startswith("Request: bone papers\n\nExcluded by the user: C")
    assert "[1] Paper 1\nAbstract: Bone abstract.\nBackground: topic-level part of the match: shared T 1%" in user
    assert "[2] Paper 2\nAbstract: (no abstract)" in user


def test_a_cut_off_or_failed_call_gives_no_sentences():
    cut = write_sentences("x", [paper(1)], {}, [], FakeLLM(Reply(text='{"1": "Stud', cut_off=True)))
    assert cut.by_id == {} and cut.cut_off and cut.dropped == ["the reply was cut off at the token cap"]
    failed = write_sentences("x", [paper(1)], {}, [], FakeLLM(LLMError("the LLM answered 429: rate limit")))
    assert failed.by_id == {} and failed.dropped == ["the model call failed: the LLM answered 429: rate limit"]
