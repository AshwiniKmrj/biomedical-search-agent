"""Tools against the database, with a fake embedder (every text becomes a stored paper's vector); no model, no LLM."""

import json

import pytest

from rag.config import load_settings
from rag.db import connect
from rag.search import Searcher
from rag.tools import (POOL, KEEP_EXCLUSION_HINT, LONG_REQUEST, LOOKUP, LOOKUP_FIRST_HINT, MAX_OUTPUT, NAMES, NO_TOPIC_HINT, PARAMETERS, REPEATED, SCHEMAS,
                       SHOWN_NOTE, Tools, answer_list, check_arguments, cut, name_key,
                       changes, plain_label, search_label)


@pytest.fixture(scope="module")
def db():
    try:
        conn = connect()
    except Exception as exc:  # noqa: BLE001 - any connection problem means: skip
        pytest.skip(f"database not reachable: {exc}")
    conn.autocommit = True
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def seed(db):
    """A RELISH paper with at least two topics: (vector, [its strong and soft topics])."""
    vector, strong, soft = db.execute(
        "SELECT embedding, topics_strong, topics_soft FROM papers WHERE source = 'relish' "
        "AND cardinality(topics_strong) > 0 AND cardinality(topics_strong) + cardinality(topics_soft) >= 2 "
        "ORDER BY id LIMIT 1").fetchone()
    return vector, strong + soft


@pytest.fixture(scope="module")
def tools(db, seed):
    s = load_settings()
    t = Tools(Searcher(db, embed=lambda text: seed[0], strong=s.topic_strong, soft=s.topic_soft))
    t.start("a request")
    return t


PASTED = "Find papers like this one: " + " ".join(["word"] * LONG_REQUEST)


def begin(tools: Tools) -> None:
    """A new request with pasted text and every topic name marked as shown, for tests of the searches themselves."""
    tools.start(PASTED)
    tools.show(tools.searcher.dims_of)


def test_abstract_tools_need_pasted_text(tools, seed):
    tools.start("papers like this one")
    tools.show(tools.searcher.dims_of)
    for name, args in [("search_by_abstract", {}), ("search_by_abstract_with_topics", {"topics": [seed[1][0]]}),
                       ("search_by_abstract_excluding", {"excluding": [seed[1][0]]}),
                       ("search_by_abstract_with_topics_excluding", {"topics": [seed[1][0]], "excluding": [seed[1][1]]})]:
        assert tools.run(name, json.dumps(args)) == (f"error: {name} is for a pasted abstract, and this request "
                                                     f"contains none. Use another tool.")
    assert not tools.run("search_by_description", json.dumps({"description": "x"})).startswith("error")


@pytest.fixture(autouse=True)
def fresh_request(request):
    """Every test starts a new request, so a search run by an earlier test is not blocked as a repeat."""
    if "tools" in request.fixturenames:
        begin(request.getfixturevalue("tools"))


def lines(output: str) -> list[str]:
    return [line for line in output.splitlines()[1:] if line[:1].isdigit()]


def carries(line: str, topic: str) -> bool:
    return topic in line.split(" | ")[3]  # the "strong: ...; soft: ..." part


# ----- first step -----
def detected_names(text: str) -> list[str]:
    return [line[2:].split(": ", 1)[0] for line in text.splitlines()[1:]]


def test_start_lists_the_strongest_topics_of_a_pasted_abstract_only(tools, seed):
    assert tools.start("a request") == "" and tools.shown == set()  # topic names come from find_topics
    text = tools.start(PASTED)
    lines = text.splitlines()
    assert lines[0] == "Topics detected in the request, strongest first:" and len(lines) == 6
    assert all(line.startswith("- ") for line in lines[1:])
    assert seed[1][0] in detected_names(text)  # the paper's strongest topic is among the request's top topics
    assert all(name_key(n) in tools.shown for n in detected_names(text))  # usable in searches


def test_topic_lines_carry_the_description(tools):
    name = next(iter(tools.searcher.dims_of))
    tools.searcher.short_of[name], saved = "What the topic is about", tools.searcher.short_of.get(name)
    try:
        assert tools.described([name]) == f"- {name}: What the topic is about"
        tools.searcher.short_of[name] = ""
        assert tools.described([name]) == f"- {name}"
    finally:
        tools.searcher.short_of[name] = saved or ""


def test_successful_searches_are_recorded_and_labelled(tools, seed):
    a, b = seed[1][:2]
    begin(tools)  # starts a new request: no searches yet
    assert tools.searches == []
    tools.run("search_all_topics", json.dumps({"topics": ["no such topic xyz"]}))  # an error is not a search
    tools.run("search_all_topics_excluding", json.dumps({"topics": [a], "excluding": [b]}))
    assert len(tools.searches) == 1
    label = search_label(tools.searches[0])
    assert label.startswith(f"search_all_topics_excluding (all of: {a}; none of: {b}): ")
    assert label.endswith(f"{tools.searches[0].result.papers_kept} papers matched")  # the seed's topics: many papers
    listed = answer_list(tools.searches[0])
    assert listed.startswith("1. ") and "topic-level part of the match" in listed


# ----- the topic tools -----
def test_all_topics_and(tools, seed):
    a, b = seed[1][:2]
    out = tools.run("search_all_topics", json.dumps({"topics": [a, b]}))
    assert out.startswith("search_all_topics:") and f"all of: {a}, {b}" in out
    assert lines(out) and all(carries(line, a) and carries(line, b) for line in lines(out))


def test_all_topics_count_matches_sql(db, tools, seed):
    a = seed[1][0]
    out = tools.run("search_all_topics", json.dumps({"topics": [a]}))
    expected = db.execute("SELECT count(*) FROM papers WHERE %(t)s = ANY(topics_strong) OR %(t)s = ANY(topics_soft)",
                          {"t": a}).fetchone()[0]
    assert out.split(": ", 1)[1].startswith(f"{expected} papers pass")


def test_excluding_leaves_the_topic_out(tools, seed):
    a, b = seed[1][:2]
    out = tools.run("search_all_topics_excluding", json.dumps({"topics": [a], "excluding": [b]}))
    assert "none of: " + b in out
    assert all(carries(line, a) and not carries(line, b) for line in lines(out))


def test_excluded_topic_is_not_named_in_any_explanation(db, seed):
    """With the request's vector carrying the excluded topic (the seed's own strongest topic here), no explanation
    names it, neither as shared nor as the difference."""
    s = load_settings()
    searcher = Searcher(db, embed=lambda text: seed[0], strong=s.topic_strong, soft=s.topic_soft)
    excluded = seed[1][0]
    others = db.execute("SELECT t FROM papers, unnest(topics_strong || topics_soft) t WHERE t <> %s "
                        "GROUP BY t ORDER BY count(*) DESC, t LIMIT 1", (excluded,)).fetchone()[0]
    result = searcher.topic_search(seed[0], all_of=[others], none_of=[excluded], k=10)
    assert result.results and all(excluded not in p.explanation for p in result.results)


def test_any_topic_or(tools, seed):
    a, b = seed[1][:2]
    out = tools.run("search_any_topic_excluding", json.dumps({"topics": [a, b], "excluding": ["Meta Analysis"]}))
    assert all((carries(line, a) or carries(line, b)) and not carries(line, "Meta Analysis") for line in lines(out))


PAIRS = ("SELECT a.t, b.t FROM papers, unnest(topics_strong || topics_soft) a(t), unnest(topics_strong || topics_soft) "
         "b(t) WHERE a.t < b.t GROUP BY 1, 2 HAVING count(*) BETWEEN %s AND %s ORDER BY count(*), 1, 2 LIMIT 2")


def test_loosening_all_to_any_keeps_the_all_papers_first(db, tools):
    (a, b), (c, _) = db.execute(PAIRS, (2, 4)).fetchall()  # two topics that share 2 to 4 papers
    tools.run("search_all_topics", json.dumps({"topics": [a, b]}))
    strict = tools.searches[0]
    out = tools.run("search_any_topic", json.dumps({"topics": [b, a]}))  # same topics, any order
    loose = tools.searches[1]
    n = len(strict.result.results)
    assert loose.loosened_from is strict and 2 <= n <= 4 and len(loose.result.results) == 5
    assert [p.id for p in loose.result.results[:n]] == [p.id for p in strict.result.results]
    assert (f"; loosened from search 1: {strict.result.papers_kept} of them pass all of the topics; shown: those "
            f"{n} first, then {5 - n} of the rest, alternating between the topics.") in out.splitlines()[0]
    assert search_label(loose).endswith(f", {strict.result.papers_kept} on all of them")
    assert plain_label(loose).endswith(f"matched, {strict.result.papers_kept} on all of them")
    # the further papers kept for verify_and_describe follow the shown ones, the all-topics papers still first
    kept = loose.result.results + loose.result.more
    assert [p.id for p in kept[:n]] == [p.id for p in strict.result.results] and len(kept) == POOL
    # other topics, or another tool, are not a loosening
    tools.run("search_any_topic", json.dumps({"topics": [a, c]}))
    tools.run("search_by_description", json.dumps({"description": "x"}))
    assert tools.searches[2].loosened_from is None and tools.searches[3].loosened_from is None


def test_loosening_with_no_paper_on_all_topics_says_0(db, tools):
    rare = db.execute("SELECT t FROM papers, unnest(topics_strong || topics_soft) t GROUP BY t "
                      "ORDER BY count(*), t LIMIT 1").fetchone()[0]
    other = db.execute("SELECT t FROM papers, unnest(topics_strong || topics_soft) t WHERE NOT %(r)s = ANY("
                       "topics_strong || topics_soft) GROUP BY t ORDER BY count(*) DESC, t LIMIT 1", {"r": rare}
                       ).fetchone()[0]
    tools.run("search_all_topics_excluding", json.dumps({"topics": [rare, other], "excluding": ["Meta Analysis"]}))
    out = tools.run("search_any_topic_excluding", json.dumps({"topics": [rare, other], "excluding": ["Meta Analysis"]}))
    assert tools.searches[0].result.papers_kept == 0 and tools.searches[1].loosened_from is tools.searches[0]
    assert "0 of them pass all of the topics; shown: those 0 first, then 5 of the rest, alternating between the topics" in out
    assert plain_label(tools.searches[1]).endswith(", 0 on all of them")


def test_topic_results_are_boosted_and_in_score_order(tools, seed):
    out = tools.run("search_all_topics", json.dumps({"topics": seed[1][:1]}))
    scores = [float(line.split(" | ")[2].removeprefix("score ")) for line in lines(out)]
    assert len(scores) == 5 and scores == sorted(scores, reverse=True)
    assert all("boost:" in line for line in lines(out))


def test_too_few_papers_is_said_not_hidden(db, tools):
    rare = db.execute("SELECT t FROM papers, unnest(topics_strong || topics_soft) t "
                      "GROUP BY t HAVING count(*) < 5 ORDER BY count(*), t LIMIT 1").fetchone()
    if rare is None:
        pytest.skip("no topic on fewer than 5 papers")
    out = tools.run("search_all_topics", json.dumps({"topics": [rare[0]]}))
    assert "only" in out.splitlines()[0] and "of the 5 asked for" in out.splitlines()[0]


def test_topic_names_ignore_case(tools, seed):
    out = tools.run("search_all_topics", json.dumps({"topics": [seed[1][0].upper()]}))
    assert not out.startswith("error")


# ----- the text tools -----
@pytest.mark.parametrize("name, args", [
    ("search_by_abstract", {}),
    ("search_by_description", {"description": "bone fractures"}),
])
def test_text_tools_search_by_meaning(tools, name, args):
    out = tools.run(name, json.dumps(args))
    assert out.startswith(f"{name}: searched all") and len(lines(out)) == 5
    assert "boost:" not in out


def test_abstract_tools_use_the_request_and_take_no_abstract(tools, seed):
    """The pasted abstract is the request: the model does not copy it into the call."""
    assert tools.run("search_by_abstract", "").startswith("search_by_abstract: searched all")  # no arguments at all
    out = tools.run("search_by_abstract", json.dumps({"abstract": "copied text"}))
    assert out.startswith("error:") and "unknown argument 'abstract'" in out
    a = seed[1][0]
    out = tools.run("search_by_abstract_with_topics", json.dumps({"topics": [a]}))
    assert lines(out) and all(carries(line, a) for line in lines(out))
    # the request's vector is the seed paper's here, so the paper itself comes first (similarity 1, plus its boost)
    assert tools.searches[-1].result.results[0].score >= 1.0 - 1e-3


def test_abstract_excluding_leaves_the_topic_out_without_a_boost(tools, seed):
    a = seed[1][0]
    out = tools.run("search_by_abstract_excluding", json.dumps({"excluding": [a]}))
    assert f"none of: {a}" in out and "shown: the 5 nearest" in out
    assert len(lines(out)) == 5 and all(not carries(line, a) and "boost:" not in line for line in lines(out))
    assert search_label(tools.searches[-1]).startswith(f"search_by_abstract_excluding (similar to the pasted "
                                                       f"abstract; none of: {a}): ")
    assert tools.run("search_by_abstract_excluding", "{}").startswith("error: missing argument 'excluding'")


# ----- guardrails: every problem is text for the model, never an exception -----
@pytest.mark.parametrize("name, arguments, message", [
    ("search_everything", "{}", "unknown tool"),
    ("search_all_topics", '{"topics": ["a"', "not valid JSON"),
    ("search_all_topics", "[]", "must be a JSON object"),
    ("search_all_topics", "{}", "missing argument 'topics'"),
    ("search_all_topics", '{"topics": "Bone Health"}', "must be a list of topic names"),
    ("search_all_topics", '{"topics": ["a", "b", "c", "d"]}', "needs 1 to 3 names, got 4"),
    ("search_all_topics", '{"topics": ["x"], "k": 50}', "unknown argument 'k'"),
    ("search_all_topics_excluding", '{"topics": ["x"], "excluding": []}', "needs 1 to 3 names, got 0"),
    ("search_any_topic", '{"topics": ["x"]}', "needs 2 to 5 names, got 1"),
    ("search_by_description", '{"description": "  "}', "non-empty string"),
    ("search_by_description", json.dumps({"description": "x" * 501}), "at most 500"),
    ("search_all_topics", '{"topics": ["no such topic xyz"]}', "Look up each part of the request with find_topics first"),
])
def test_bad_calls_return_an_error_text(tools, name, arguments, message):
    out = tools.run(name, arguments)
    assert out.startswith("error:") and message in out


def test_a_topic_cannot_be_wanted_and_excluded(tools, seed):
    a = seed[1][0]
    out = tools.run("search_all_topics_excluding", json.dumps({"topics": [a], "excluding": [a.lower()]}))
    assert out.startswith("error:") and "both wanted and excluded" in out


def test_only_looked_up_names_reach_a_search(db, seed):
    """Usable names: find_topics answers (and the detected topics of a pasted abstract), not paper topics."""
    s = load_settings()
    t = Tools(Searcher(db, embed=lambda text: seed[0], strong=s.topic_strong, soft=s.topic_soft))
    t.start("a request")
    wanted, excluded = seed[1][:2]
    out = t.run("search_all_topics_excluding", json.dumps({"topics": [wanted], "excluding": [excluded, "made up"]}))
    assert out == (f"error: in topics: not from a find_topics answer: {wanted!r}\n"
                   f"in excluding: not from a find_topics answer: {excluded!r}, 'made up'\n{LOOKUP_FIRST_HINT}")
    assert t.searches == []
    for name in (wanted, excluded):
        assert name in t.run(LOOKUP, json.dumps({"phrase": name}))  # its own name is the closest by spelling
    assert not t.run("search_all_topics_excluding", json.dumps({"topics": [wanted],
                                                                 "excluding": [excluded.upper()]})).startswith("error")
    in_results = {x for p in t.searches[-1].result.results for x in p.topics_strong + p.topics_soft}
    assert not any(name_key(x) in t.shown for x in in_results - set(t.searcher.closest_topics(wanted, 5))
                   - set(t.searcher.closest_topics(excluded, 5)))


# ----- the lookup -----
def test_find_topics_answers_with_names_and_is_not_a_search(tools, seed):
    tools.start("a request")
    out = tools.run(LOOKUP, json.dumps({"phrase": "BRCA1 gene, DNA repair, breast cancer"}))
    assert out.startswith("Closest topics to 'BRCA1 gene, DNA repair, breast cancer', closest first:\n- ")
    assert f"- {seed[1][0]}" in out and out.endswith(NO_TOPIC_HINT)  # the fake embedder gives the seed's vector
    assert tools.searches == []  # a lookup finds no papers: not kept, not shown in the answer
    again = tools.run(LOOKUP, json.dumps({"phrase": "BRCA1 gene, DNA repair, breast cancer"}))
    assert again == out  # not blocked as a repeated search


@pytest.mark.parametrize("arguments, message", [
    ("{}", "missing argument 'phrase'"),
    ('{"phrase": "  "}', "non-empty string"),
    (json.dumps({"phrase": "x" * 201}), "at most 200"),
])
def test_find_topics_bad_calls(tools, arguments, message):
    out = tools.run(LOOKUP, arguments)
    assert out.startswith("error:") and message in out


def test_after_an_exclusion_every_search_excludes(tools, seed):
    a, b = seed[1][:2]
    assert not tools.run("search_any_topic", json.dumps({"topics": [a, b]})).startswith("error")  # none used yet
    assert not tools.run("search_all_topics_excluding", json.dumps({"topics": [a], "excluding": [b]})).startswith("error")
    for name, args in [("search_any_topic", {"topics": [a, b]}), ("search_by_description", {"description": "x"}),
                       ("search_by_abstract", {})]:
        out = tools.run(name, json.dumps(args))
        assert out == (f"error: {name} has no exclusion, and an earlier search of this request used one\n"
                       f"{KEEP_EXCLUSION_HINT}")
    other = next(t for t in tools.searcher.dims_of if t not in (a, b))
    assert not tools.run("search_any_topic_excluding", json.dumps({"topics": [a, b], "excluding": [other]})
                         ).startswith("error")  # a different exclusion is allowed
    begin(tools)  # a new request starts without exclusions
    assert not tools.run("search_any_topic", json.dumps({"topics": [a, b]})).startswith("error")


def test_results_end_with_the_do_not_repeat_note(tools, seed):
    out = tools.run("search_all_topics", json.dumps({"topics": [seed[1][0]]}))
    assert out.endswith(SHOWN_NOTE)


def test_a_repeated_search_does_not_run_again(tools, seed):
    a, b = seed[1][:2]
    begin(tools)
    first = tools.run("search_any_topic", json.dumps({"topics": [a, b]}))
    again = tools.run("search_any_topic", json.dumps({"topics": [f"  {b.upper()} ", a]}))  # other order and case
    assert not first.startswith(REPEATED) and again.startswith(REPEATED)
    assert "already run (search_any_topic (any of: " in again and len(tools.searches) == 1
    # a different condition is a new search
    assert not tools.run("search_all_topics", json.dumps({"topics": [a, b]})).startswith(REPEATED)
    assert len(tools.searches) == 2


# ----- schemas and output size -----
def test_every_schema_requires_all_its_arguments_and_check_accepts_a_valid_call():
    assert len(NAMES) == 10 == len(set(NAMES)) and LOOKUP in NAMES
    for s in SCHEMAS:
        params = s["function"]["parameters"]
        assert params["required"] == list(params["properties"])
    assert check_arguments(PARAMETERS["search_all_topics"], {"topics": ["Bone Health"]}) == []


def test_output_is_cut_at_a_line():
    text = "head\n" + "\n".join("x" * 99 for _ in range(100))
    out = cut(text)
    assert len(out) <= MAX_OUTPUT + 40 and out.endswith("(cut: output limit)")
    assert all(len(line) == 99 for line in out.splitlines()[1:-1])


def test_changes_of_an_all_topics_search_with_an_exclusion():
    found = [(c.label, c.tool, c.arguments) for c in
             changes("search_all_topics_excluding", {"topics": ["A", "B"], "excluding": ["C"]})]
    assert found == [
        ("Only B", "search_all_topics_excluding", {"topics": ["B"], "excluding": ["C"]}),
        ("Only A", "search_all_topics_excluding", {"topics": ["A"], "excluding": ["C"]}),
        ("Allow C", "search_all_topics", {"topics": ["A", "B"]}),  # no exclusion left: the plain tool
        ("A or B", "search_any_topic_excluding", {"topics": ["A", "B"], "excluding": ["C"]}),
    ]


def test_changes_keep_the_other_exclusions():
    found = changes("search_any_topic_excluding", {"topics": ["A", "B"], "excluding": ["C", "D"]})
    # topics of an "any of" search are not dropped: fewer topics cannot find more papers
    assert [(c.label, c.tool, c.arguments) for c in found] == [
        ("Allow C", "search_any_topic_excluding", {"topics": ["A", "B"], "excluding": ["D"]}),
        ("Allow D", "search_any_topic_excluding", {"topics": ["A", "B"], "excluding": ["C"]}),
    ]


def test_no_changes_for_a_single_condition_or_another_tool():
    assert changes("search_all_topics", {"topics": ["A"]}) == []
    assert changes("search_any_topic", {"topics": ["A", "B"]}) == []
    assert changes("search_by_description", {"description": "x"}) == []
    assert changes("search_by_abstract_excluding", {"excluding": ["C"]}) == []


def test_count_matches_the_papers_a_search_passes(tools, seed):
    a, b = seed[1][:2]
    for name, args in [("search_all_topics", {"topics": [a, b]}), ("search_any_topic", {"topics": [a, b]}),
                       ("search_all_topics_excluding", {"topics": [a], "excluding": [b]})]:
        tools.run(name, json.dumps(args))
        assert tools.count(name, args) == tools.searches[-1].result.papers_kept


def test_abstract_with_topics_excluding_keeps_one_topic_and_leaves_out_the_other(tools, seed):
    a, b = seed[1][:2]
    out = tools.run("search_by_abstract_with_topics_excluding", json.dumps({"topics": [a], "excluding": [b]}))
    assert lines(out) and all(carries(line, a) and not carries(line, b) for line in lines(out))
    assert search_label(tools.searches[-1]).startswith(
        f"search_by_abstract_with_topics_excluding (similar to the pasted abstract, any of: {a}; none of: {b}): ")
    assert plain_label(tools.searches[-1]).startswith(
        "papers similar to the pasted abstract, on the same subjects, with exclusions: ")
