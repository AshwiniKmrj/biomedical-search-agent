"""The Details section of the search page: no model, no database, no page."""

from app.details import PERCENTAGES, search_details, strongest
from rag.search import Paper, SearchResult
from rag.tools import Search
from rag.verify_and_describe import Verification


def paper(n: int, title: str = "", link: str | None = None, strong=(), soft=(), shared=()) -> Paper:
    return Paper(id=f"p{n}", pmid=None, link=link, title=title or f"Paper {n}", score=0.5, topics_strong=list(strong),
                 topics_soft=list(soft), explanation="topic-level part; boost: rank 2 -> 1", shared=list(shared))


def search(tool: str, args: dict, kept: int, papers=(), mode="topics", loosened_from=None) -> Search:
    return Search(tool, args, SearchResult(mode_used=mode, papers_kept=kept, fallback=False, wanted_topics=[], note="",
                                           results=list(papers)), loosened_from)


def test_searches_in_order_with_the_searched_topics_each_paper_carries():
    strict = search("search_all_topics", {"topics": ["A", "B"]}, 0)
    loose = search("search_any_topic", {"topics": ["a", "B"]}, 2, loosened_from=strict, papers=[
        paper(1, link="https://x/1", strong=["A"], shared=[("A", 0.76), ("C", 0.10), ("D", 0.09)]), paper(2, soft=["B"])])
    text = search_details([strict, loose], None)
    assert "**Search 1:** all of *A*, *B* · 0 papers" in text
    assert "**Search 2:** any of *a*, *B* · 2 papers, 0 with all of the topics" in text
    assert "| [Paper 1](https://x/1) | a | A 76%, C 10% |\n| Paper 2 | B |  |" in text
    assert text.endswith(PERCENTAGES)
    assert "search_" not in text and "boost" not in text


def test_a_search_by_meaning_has_no_column_for_searched_topics():
    text = search_details([search("search_by_description", {"description": "lung *x*"}, 10049, [paper(1)], "none")], None)
    assert "by meaning, \"lung \\*x\\*\" · the 1 nearest papers" in text
    assert "| Paper | Strongest topics in common |" in text


def test_excluded_topics_and_the_papers_left_out_or_not_checked():
    found = search("search_all_topics_excluding", {"topics": ["A"], "excluding": ["D"]}, 1, [paper(1)])
    check = Verification(["diet"], skipped={0: [(paper(2), "diet")]}, unchecked={"p1"})
    text = search_details([found], check)
    assert "all of *A*, filtering out *D* · 1 paper\n" in text
    assert "- Paper 2 (about diet)" in text
    assert "because the check failed:\n\n- Paper 1" in text


def test_a_title_cannot_break_the_table():
    text = search_details([search("search_all_topics", {"topics": ["A"]}, 1, [paper(1, title="p | q <b>")])], None)
    assert "| p \\| q \\<b\\> |" in text


def test_the_strongest_topic_stays_when_all_are_small():
    assert strongest(paper(1, shared=[("A", 0.08), ("B", 0.06)])) == [("A", 0.08)]
    assert strongest(paper(1)) == []


def test_no_search():
    assert search_details([], None) == "No search was run."
