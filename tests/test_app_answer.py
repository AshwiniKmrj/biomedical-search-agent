"""The answer of the search page: no model, no database, no page."""

from app.answer import answer_text, heading, topics_in_common
from rag.agent import Answer
from rag.verify_and_describe import Verification
from test_app_details import paper, search


def answer(**sentences: str) -> Answer:
    return Answer(request="r", text="", details="", model_text="The note.", stopped=None, searches=1, sentences=sentences)


def test_each_paper_has_its_summary_link_and_abstract():
    found = search("search_all_topics", {"topics": ["A", "B"]}, 41, [paper(1, link="https://x.org/1/"), paper(2)])
    text = answer_text(answer(p1="Studies A."), [found], None, {"p1": "BACKGROUND: x < y.\n\nMore."})
    assert text.startswith("The note.\n\n### 41 papers on all of your subjects (2 shown)\n\n")
    assert ("**1. Paper 1**  \nStudies A.  \nLink: [x.org/1](https://x.org/1/)\n\n"
            "<details><summary>Abstract</summary>BACKGROUND: x &lt; y. More.</details>") in text
    assert text.endswith("**2. Paper 2**  \nLink: not available")


def test_the_shared_topics_are_listed_without_percentages():
    found = search("search_all_topics", {"topics": ["A"]}, 1, [paper(1, shared=[("A", 0.76), ("C*", 0.15)])])
    assert "**1. Paper 1**  \nTopics in common: A · C\\*  \nLink: " in answer_text(answer(), [found], None, {})


def test_searched_topics_come_first_and_the_line_has_two_topics():
    one = paper(1, soft=["Depression"], shared=[("Diet", 0.6), ("Aging", 0.2)])
    assert topics_in_common(one, ["depression", "Cancer"]) == ["depression", "Diet"]
    assert topics_in_common(one, []) == ["Diet", "Aging"]
    same = paper(2, strong=["Diet"], shared=[("Diet", 0.8), ("Aging", 0.05)])
    assert topics_in_common(same, ["diet"]) == ["diet"]  # each topic once, and no small one


def test_every_searched_topic_a_paper_carries_is_listed():
    three = paper(1, strong=["A", "B"], soft=["C"], shared=[("D", 0.9)])
    assert topics_in_common(three, ["A", "B", "C"]) == ["A", "B", "C"]


def test_headings():
    one, two = {"topics": ["A"]}, {"topics": ["A", "B"]}
    strict = search("search_all_topics", two, 0)
    assert heading(search("search_all_topics", one, 1, [paper(1)])) == "1 paper on your subject"
    assert heading(strict) == "No papers on all of your subjects"
    assert heading(search("search_any_topic", two, 121, [paper(1)], loosened_from=strict)) == \
        "121 papers on any of your subjects, none on all of them (1 shown)"
    assert heading(search("search_by_description", {"description": "d"}, 10049, [paper(1)], "none")) == \
        "Most similar to your request"
    assert heading(search("search_by_abstract_excluding", {"excluding": ["C"]}, 9, [paper(1)])) == \
        "Most similar to your abstract"
    assert heading(search("search_by_abstract_with_topics", one, 9, [paper(1)])) == \
        "Most similar to your abstract, on the same subjects"


def test_the_final_search_is_shown_with_its_exclusion_lines():
    first = search("search_all_topics_excluding", {"topics": ["A"], "excluding": ["D"]}, 0)
    last = search("search_by_description", {"description": "d"}, 10049, [paper(1)], "none")
    check = Verification(["diet"], skipped={1: [(paper(2), "diet")]})
    text = answer_text(answer(), [first, last], check, {})
    assert text.endswith("*Papers about diet were left out.*\n\n*Earlier searches are listed under \"Why these papers?\".*")


def test_all_checked_papers_left_out():
    found = search("search_all_topics", {"topics": ["A"]}, 1844)
    text = answer_text(answer(), [found], Verification(["diet"], skipped={0: [(paper(2), "diet")]}), {})
    assert "### 1844 papers on your subject\n" in text and "The others were not checked." in text


def test_without_a_search_only_the_note_is_shown():
    assert answer_text(answer(), [], None, {}) == "The note."


def test_a_cut_title_is_shown_in_full():
    cut = paper(1, title="Incidence in 2 commu...")
    cut.full_title = "Incidence in 2 communities"
    text = answer_text(answer(), [search("search_all_topics", {"topics": ["A"]}, 1, [cut])], None, {})
    assert "**1. Incidence in 2 communities**" in text and "commu..." not in text
