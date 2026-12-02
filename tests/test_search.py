"""Tests for rag/search.py.

The explanation tests need nothing. The search tests need the Docker database with the papers loaded and are
skipped when it is not reachable. They do not load the model: the "query" is a stored paper's own vector.
"""

import re

import numpy as np
import pytest

from rag.config import load_settings
from rag.db import connect
from rag.search import BOOST, BOOST_POOL, EXTRA_ROWS, Searcher, explain, topic_shares

# ---------- explanation line, on made-up vectors ----------
DIMS = {"A": [0], "B": [1], "C": [2], "D": [3, 4]}  # D sits on two dimensions, like a repeated label


def vec(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def test_shares_add_up_and_merge_repeated_labels():
    shares = topic_shares(vec(1, 1, 0, 1, 1), vec(1, -1, 5, 1, 1), DIMS)
    assert shares == pytest.approx({"A": 0.25, "B": -0.25, "C": 0.0, "D": 0.5})
    assert sum(abs(s) for s in shares.values()) == pytest.approx(1.0)


def test_shared_topics_are_the_largest_positive_shares():
    line = explain(vec(1, 1, 0, 1, 0), vec(2, 0.5, 1, 0, 0.3), DIMS, soft=0.24)
    # products: A 2, B 0.5, C 0, D 0 -> A 80%, B 20%; C is strong in the paper and absent from the query
    assert line == "topic-level part of the match: shared A 80%, B 20%; differs: C (paper only)"


def test_negative_shares_are_never_shown_as_shared():
    line = explain(vec(1, -1, 0, 0, 0), vec(1, 1, 0, 0, 0), DIMS, soft=0.24, other="seed")
    assert "shared A 50%" in line and "B" not in line.split(";")[0]
    assert "differs: B (paper only)" in line


def test_a_shared_topic_is_never_also_the_difference():
    # B is weak in the query (0.1, below soft) but strong in the paper: it has a 9% share, so it is shown as shared
    line = explain(vec(1, 0.1, 0, 0, 0), vec(1, 1, 0, 0, 0), DIMS, soft=0.24)
    assert line == "topic-level part of the match: shared A 91%, B 9%"


def test_boost_effect_on_rank():
    q, p = vec(1, 0, 0, 0, 0), vec(1, 0, 0, 0, 0)
    assert explain(q, p, DIMS, 0.24, boost_ranks=(7, 3)).endswith("boost: rank 7 -> 3")
    assert explain(q, p, DIMS, 0.24, boost_ranks=(2, 2)).endswith("boost: no change (rank 2)")


def test_no_shared_topic():
    assert "no shared topic" in explain(vec(1, 0, 0, 0, 0), vec(0, 1, 0, 0, 0), DIMS, soft=0.24)


def test_an_excluded_topic_is_never_named():
    """"A but not C": the request's vector carries C (an embedding cannot express "not"); a paper with a faint trace
    of C (below soft, so it passed the filter) would otherwise show "shared C", and C would be the difference."""
    q, p = vec(1, 0, 0.8, 0, 0), vec(1, 0, 0.2, 0, 0)
    assert "C" in explain(q, p, DIMS, soft=0.24)  # without skip: "shared A 86%, C 14%; differs ..."
    line = explain(q, p, DIMS, soft=0.24, skip=frozenset({"C"}))
    assert line == "topic-level part of the match: shared A 86%"


# ---------- search, against the database ----------
@pytest.fixture(scope="module")
def db():
    try:
        conn = connect()
    except Exception as exc:  # noqa: BLE001 - any connection problem means: skip
        pytest.skip(f"database not reachable: {exc}")
    conn.autocommit = True  # before any query: the fixtures below read from it before the Searcher exists
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def seed(db):
    """A RELISH paper with a strong topic: (id, embedding, its topics)."""
    pid, vector, strong, soft = db.execute(
        "SELECT id, embedding, topics_strong, topics_soft FROM papers "
        "WHERE source = 'relish' AND cardinality(topics_strong) > 0 ORDER BY id LIMIT 1").fetchone()
    return pid, vector, set(strong + soft)


@pytest.fixture(scope="module")
def searcher(db, seed):
    settings = load_settings()
    return Searcher(db, embed=lambda text: seed[1], strong=settings.topic_strong, soft=settings.topic_soft)


def test_abstracts_by_id(searcher, seed):
    found = searcher.abstracts([seed[0], "relish:no-such-paper"])
    assert list(found) == [seed[0]] and len(found[seed[0]]) > 100
    assert searcher.abstracts([]) == {}


def test_plain_search_finds_the_paper_itself(searcher, seed):
    result = searcher.search_papers("its own vector stands in for this text")
    assert (result.mode_used, result.fallback, result.papers_kept) == ("none", False, searcher.n_papers)
    assert result.results[0].id == seed[0]
    assert result.results[0].score == pytest.approx(1.0, abs=1e-4)
    assert all("topic-level part of the match" in p.explanation for p in result.results)


def test_seed_mode_filter_leaves_out_the_seed_and_shares_a_topic(searcher, seed):
    result = searcher.similar_papers(seed[0], k=10)
    assert result.mode_used == "filter" and not result.fallback
    assert set(result.wanted_topics) == seed[2]
    assert 10 <= result.papers_kept < searcher.n_papers - 1
    assert seed[0] not in [p.id for p in result.results]
    assert all(seed[2] & set(p.topics_strong + p.topics_soft) for p in result.results)
    scores = [p.score for p in result.results]
    assert scores == sorted(scores, reverse=True)


def test_results_link_to_pubmed_when_they_have_a_pmid(searcher, seed):
    result = searcher.similar_papers(seed[0], k=10)
    for p in result.results:
        if p.id.startswith("relish:"):
            assert p.link == f"https://pubmed.ncbi.nlm.nih.gov/{p.pmid}/"
        else:
            assert p.pmid is None and p.link is None


def test_seed_mode_finds_the_same_papers_by_pmid(searcher, seed):
    pmid = seed[0].split(":", 1)[1]
    assert [p.id for p in searcher.similar_papers(pmid).results] == [p.id for p in searcher.similar_papers(seed[0]).results]


def test_boost_orders_by_boosted_score_and_reports_rank_change(searcher, seed):
    result = searcher.search_papers("x", mode="boost", k=10)
    assert result.mode_used == "boost" and result.papers_kept == BOOST_POOL
    assert result.note == f"boost re-ranked the {BOOST_POOL} nearest papers"
    assert result.results[0].id == seed[0]  # cosine 1 plus a full bonus
    assert result.results[0].score == pytest.approx(1.05, abs=1e-4)
    scores = [p.score for p in result.results]
    assert scores == sorted(scores, reverse=True)
    assert all("boost:" in p.explanation for p in result.results)
    assert "boost: no change (rank 1)" in result.results[0].explanation


def test_boost_matches_scoring_every_paper(db, searcher, seed):
    """The re-ranked nearest papers give the same top 10 as scoring every paper in SQL (full scan), on the test seed."""
    result = searcher.similar_papers(seed[0], mode="boost", k=10)
    bonus = ("CASE WHEN topics_strong && %(t)s::text[] THEN %(b)s "
             "WHEN topics_soft && %(t)s::text[] THEN %(b)s / 2 ELSE 0 END")
    full = [pid for (pid,) in db.execute(
        f"SELECT id FROM papers WHERE id <> %(ex)s ORDER BY 1 - (embedding <=> %(q)s) + {bonus} DESC LIMIT 10",
        {"q": seed[1], "ex": seed[0], "t": result.wanted_topics, "b": BOOST})]
    assert [p.id for p in result.results] == full


def test_boost_rank_before_is_the_plain_search_rank(searcher, seed):
    boosted = searcher.similar_papers(seed[0], mode="boost", k=10)
    plain = [p.id for p in searcher.similar_papers(seed[0], mode="none", k=BOOST_POOL).results]
    for after, p in enumerate(boosted.results, start=1):
        before = plain.index(p.id) + 1
        expected = f"boost: rank {before} -> {after}" if before != after else f"boost: no change (rank {after})"
        assert p.explanation.endswith(expected), (p.id, p.explanation)


def test_boost_with_a_large_k(searcher, seed):
    result = searcher.similar_papers(seed[0], mode="boost", k=45)
    assert len(result.results) == 45 and result.papers_kept == 45 + EXTRA_ROWS


def test_filter_falls_back_when_too_few_papers_share_the_topic(db, searcher):
    topic, count = db.execute(
        "SELECT t, count(*) FROM papers, unnest(topics_strong || topics_soft) AS t GROUP BY t ORDER BY 2, 1 LIMIT 1"
    ).fetchone()
    if count >= 50:
        pytest.skip(f"every topic is on 50 or more papers (rarest: {count})")
    result = searcher.search_papers("x", topics=[topic], mode="filter", k=count + 1)
    assert result.fallback and result.mode_used == "none"
    assert len(result.results) == count + 1
    assert "without the filter" in result.note


def test_filter_on_a_named_topic_ignores_case(db, searcher):
    topic = db.execute("SELECT label FROM topics ORDER BY id LIMIT 1").fetchone()[0]
    result = searcher.search_papers("x", topics=[topic.upper()], mode="filter")
    assert result.wanted_topics == [topic]


def test_unknown_topic_lists_the_closest_names(searcher):
    with pytest.raises(ValueError, match=r"unknown topic 'diabetes'; closest: '"):
        searcher.search_papers("x", topics=["diabetes"], mode="filter")


def test_topic_search_matches_names_whatever_their_case(searcher, seed):
    topic = sorted(seed[2])[0]
    result = searcher.topic_search(seed[1], any_of=[topic.upper()], k=5)
    assert result.wanted_topics == [topic]


def test_unknown_topic_suggests_by_meaning_first(searcher, seed):
    """The searcher's fake embedder turns any text into the seed's vector, so its strongest topic comes first."""
    strongest = searcher.topics_by_meaning("x", 1)[0]
    with pytest.raises(ValueError, match=rf"closest: '{re.escape(strongest)}'"):
        searcher.resolve_topics(["no such topic xyz"])


def test_closest_topics_by_meaning_then_spelling(db, searcher):
    label = db.execute("SELECT label FROM topics ORDER BY id LIMIT 1").fetchone()[0]
    closest = searcher.closest_topics(label.lower(), 5)
    assert closest[:3] == searcher.topics_by_meaning("x", 3)  # the fake embedder: every text gives the same vector
    assert label in closest and len(closest) == len(set(closest)) <= 5
    assert searcher.closest_topics("   ") == []


def test_closest_topics_matches_each_piece_of_a_phrase_by_whole_words(db):
    """Pieces of a phrase match labels as whole words (also plural). No embedder here, so only spelling counts."""
    s = load_settings()
    searcher = Searcher(db, embed=None, strong=s.topic_strong, soft=s.topic_soft)
    label = db.execute("SELECT label FROM topics ORDER BY id LIMIT 1").fetchone()[0]
    word = max(re.findall(r"[a-z]+", label.lower()), key=len)
    assert label in searcher.closest_topics(f"qqq zzz xxx, {word}s, vvv www", 10)
    assert label not in searcher.closest_topics(f"qqq zzz xxx, {word[1:-1]}", 10)  # part of a word: no match
    assert label not in searcher.closest_topics(word[1:-1], 10)  # the same for the whole text
    assert label in searcher.closest_topics(word, 10)


@pytest.mark.parametrize("kwargs, message", [
    ({"mode": "fast"}, "mode must be"),
    ({"k": 0}, "k must be"),
    ({"topics": ["anything"], "mode": "none"}, "mode 'none'"),
])
def test_bad_arguments(searcher, kwargs, message):
    with pytest.raises(ValueError, match=message):
        searcher.search_papers("x", **kwargs)


def test_repeated_papers_appear_once(db):
    """NFCorpus has the same paper under several ids; a copy of it is the closest paper to its own vector."""
    pid, title, vector = db.execute(
        "SELECT id, title, embedding FROM papers p WHERE "
        "(SELECT count(*) FROM papers q WHERE lower(q.title) = lower(p.title)) > 1 ORDER BY id LIMIT 1").fetchone()
    settings = load_settings()
    s = Searcher(db, embed=lambda text: vector, strong=settings.topic_strong, soft=settings.topic_soft)
    for result in (s.search_papers("x", k=10), s.search_papers("x", mode="boost", k=10),
                   s.search_papers("x", mode="filter", k=10)):
        titles = [p.title.lower() for p in result.results]
        assert len(titles) == len(set(titles)) == 10
        assert titles[0] == title.lower()
    # in seed mode the seed's copy under another id is left out as well
    assert title.lower() not in [p.title.lower() for p in s.similar_papers(pid, k=10).results]


def test_repeated_filtered_searches_are_not_prepared(db, searcher, seed):
    """After 5 runs psycopg would prepare the query and Postgres could switch to a slow generic plan.
    With preparation off there is no prepared statement, so every run is planned for its own values."""
    for _ in range(7):
        searcher.similar_papers(seed[0], mode="filter")
    assert db.execute("SELECT count(*) FROM pg_prepared_statements").fetchone()[0] == 0
    # a plan made for the seed's own topics uses the vector index
    plan = db.execute(
        "EXPLAIN SELECT id FROM papers WHERE id <> %(ex)s AND (topics_strong && %(t)s::text[] OR "
        "topics_soft && %(t)s::text[]) ORDER BY embedding <=> %(q)s LIMIT 15",
        {"ex": seed[0], "t": sorted(seed[2]), "q": seed[1]}).fetchall()
    assert any("papers_embedding_hnsw" in line for (line,) in plan)


@pytest.mark.parametrize("constraint", [False, True])
def test_results_come_in_score_order(db, searcher, seed, constraint):
    """relaxed_order may return rows out of order; the search sorts them again. constraint: a filter on a common
    topic the seed lacks, where the index has to keep searching (iterative scan) the most."""
    if constraint:
        topic = db.execute(
            "SELECT t FROM papers, unnest(topics_strong || topics_soft) AS t WHERE NOT t = ANY(%s) "
            "GROUP BY t ORDER BY count(*) DESC, t LIMIT 1", (list(seed[2]),)).fetchone()[0]
        result = searcher.search_papers("x", topics=[topic], mode="filter", k=20)  # embeds as the seed's vector
        assert not result.fallback and all(topic in p.topics_strong + p.topics_soft for p in result.results)
    else:
        result = searcher.similar_papers(seed[0], mode="filter", k=20)
    scores = [p.score for p in result.results]
    assert len(scores) == 20 and scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("mode", ["none", "boost", "filter"])
def test_source_limits_results_to_one_dataset(searcher, seed, mode):
    result = searcher.similar_papers(seed[0], mode=mode, k=20, source="relish")
    assert len(result.results) == 20 and not result.fallback
    assert all(p.id.startswith("relish:") for p in result.results)
    if mode == "none":  # the seed is a RELISH paper, so it is left out of the count
        assert result.papers_kept == searcher.n_by_source["relish"] - 1
    elif mode == "boost":  # boost re-ranks the nearest k + EXTRA_ROWS papers
        assert result.papers_kept == 20 + EXTRA_ROWS
    else:
        assert result.papers_kept < searcher.n_by_source["relish"] - 1


def test_source_for_a_seed_from_the_other_dataset(searcher, seed):
    """A RELISH seed searched against NFCorpus only: every NFCorpus paper is a candidate."""
    result = searcher.similar_papers(seed[0], mode="none", k=10, source="nfcorpus")
    assert result.papers_kept == searcher.n_by_source["nfcorpus"]
    assert all(p.id.startswith("nfcorpus:") for p in result.results)


def test_unknown_source(searcher):
    with pytest.raises(ValueError, match="source must be one of nfcorpus, relish"):
        searcher.search_papers("x", source="pubmed")


def test_unknown_seed_id(searcher):
    with pytest.raises(ValueError, match="no paper with id or PMID"):
        searcher.similar_papers("relish:0")


def carried(paper) -> set[str]:
    return set(paper.topics_strong + paper.topics_soft)


def test_balanced_any_of_alternates_between_topics_that_share_no_paper(db, searcher, seed):
    """The two topics take turns."""
    own = sorted(seed[2])[0]
    other = next(t for t in searcher.dims_of if t != own and searcher.count_papers(all_of=[own, t]) == 0
                 and searcher.count_papers(all_of=[t]) >= 10)
    result = searcher.topic_search(seed[1], any_of=[own, other], k=6, more=4, balanced=True)
    places = [own in carried(p) for p in result.results + result.more]
    assert places[:6] == [True, False] * 3
    assert result.papers_kept == searcher.count_papers(any_of=[own, other])
    assert "alternating between the topics" in result.note
    assert not any("boost" in p.explanation for p in result.results)  # the place is not due to the boost


def test_balanced_any_of_puts_papers_on_several_topics_first_and_keeps_exclusions(db, searcher):
    vector, strong, soft = db.execute(
        "SELECT embedding, topics_strong, topics_soft FROM papers "
        "WHERE cardinality(topics_strong) + cardinality(topics_soft) >= 3 ORDER BY id LIMIT 1").fetchone()
    a, b, c = (strong + soft)[:3]
    result = searcher.topic_search(vector, any_of=[a, b], k=10, more=10, balanced=True)
    assert {a, b} <= carried(result.results[0])  # the paper itself is the nearest and carries both
    ids = [p.id for p in result.results + result.more]
    assert len(ids) == len(set(ids))
    without = searcher.topic_search(vector, any_of=[a, b], none_of=[c], k=10, balanced=True)
    assert without.results and not any(c in carried(p) for p in without.results)


def test_balanced_changes_nothing_with_one_topic(searcher, seed):
    topic = sorted(seed[2])[0]
    plain, balanced = (searcher.topic_search(seed[1], any_of=[topic], k=5, balanced=b) for b in (False, True))
    assert plain.results == balanced.results and plain.note == balanced.note
