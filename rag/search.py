"""Dense search over the papers in Postgres, with an optional topic boost or filter, and a topic-level explanation.

Entry points:
    Searcher.search_papers(query, topics=None, mode="none", k=5)   request mode: "find papers on X"
    Searcher.similar_papers(paper_or_text, mode="filter", k=5)     seed mode: "papers like this one"

Modes:
    none    rank by cosine similarity only; topics only explain the results
    boost   the BOOST_POOL nearest papers (or k + 10 if more); BOOST added to the score when a wanted topic is
            strong for the paper, half of it when soft, then re-sorted
    filter  only papers where a wanted topic is strong or soft ("any topic shared"); if fewer than k such papers
            are found, search again without the filter and set fallback=True

Every answer carries mode_used, papers_kept (the papers the ranking chose from) and fallback, so the agent can
see what happened. Each result carries an explanation line: the topic-level part of the match.

Run a search without the agent (Docker database running):  python -m rag.search "vitamin D and bone fractures"
"""

import argparse
import difflib
import re
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from itertools import zip_longest

import numpy as np
import psycopg

from rag.db import as_array, connect
from rag.local_model import Vector, topic_levels

MODES = ("none", "boost", "filter")
BOOST = 0.05  # bonus per wanted topic: full if strong for the paper, half if soft
BOOST_POOL = 20  # boost re-ranks this many nearest papers (measured: 99.8% the same top 10 as scoring all papers)
MAX_K = 50
SHARED_MAX = 3  # at most this many shared topics in an explanation
SHARED_MIN = 0.05  # a shared topic needs at least this share of the topic-level signal (the top one is always shown)
SUGGEST_BY_MEANING = 3  # closest topics to a text: this many by meaning (the embedded text), then by spelling
EXTRA_ROWS = 10  # fetched beyond k so repeated papers can be dropped (the corpus has at most 4 copies of a title)
SELECT = "SELECT id, pmid, title, topics_strong, topics_soft, embedding, 1 - (embedding <=> %(q)s) AS score, link, full_title"
CARRIES = "(topics_strong && %({p})s::text[] OR topics_soft && %({p})s::text[])"  # one of the topics, strong or soft


@dataclass
class Paper:
    id: str
    pmid: str | None
    link: str | None  # PubMed or PubMed Central page; None if the paper has no link
    title: str
    score: float
    topics_strong: list[str]
    topics_soft: list[str]
    explanation: str
    shared: list[tuple[str, float]] = field(default_factory=list)  # strongest shared topics with their shares
    full_title: str | None = None  # the uncut title, for display


@dataclass
class SearchResult:
    mode_used: str
    papers_kept: int
    fallback: bool
    wanted_topics: list[str]
    note: str
    results: list[Paper] = field(default_factory=list)
    seconds: float = 0.0
    more: list[Paper] = field(default_factory=list)  # further papers after the k shown, best first (not shown)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------- explanation ----------
class TopicLayout:
    """The topic dimensions in one flat array, so values for all topics come from a few array operations."""

    def __init__(self, dims_of: dict[str, list[int]]) -> None:
        self.dims_of = dims_of
        self.labels = list(dims_of)
        self.flat = np.array([d for ds in dims_of.values() for d in ds], dtype=np.intp)
        self.group = np.repeat(np.arange(len(self.labels)), [len(ds) for ds in dims_of.values()])
        self.starts = np.concatenate([[0], np.cumsum([len(ds) for ds in dims_of.values()])[:-1]]).astype(np.intp)

    def products(self, a: Vector, b: Vector) -> np.ndarray:
        """The sum of a*b over each topic's dimensions, one value per topic."""
        prod = a[self.flat].astype(np.float64) * b[self.flat]
        return np.bincount(self.group, weights=prod, minlength=len(self.labels))

    def strongest(self, v: Vector) -> np.ndarray:
        """Each topic's highest dimension value."""
        return np.maximum.reduceat(v[self.flat], self.starts)


_LAYOUTS: dict[int, TopicLayout] = {}


def layout(dims_of: dict[str, list[int]]) -> TopicLayout:
    """The layout of a topic mapping, made once per mapping."""
    found = _LAYOUTS.get(id(dims_of))
    if found is None or found.dims_of is not dims_of:
        found = _LAYOUTS[id(dims_of)] = TopicLayout(dims_of)
    return found


def topic_shares(a: Vector, b: Vector, dims_of: dict[str, list[int]]) -> dict[str, float]:
    """Signed share of each topic in the topic-level signal of two embeddings.

    Each topic dimension's product a*b, divided by the sum of the absolute products; dimensions with the same
    label are added up. Large positive shares are topics both texts carry.
    """
    lay = layout(dims_of)
    total = float(np.abs(a[lay.flat].astype(np.float64) * b[lay.flat]).sum())
    if total == 0.0:
        return {label: 0.0 for label in lay.labels}
    return dict(zip(lay.labels, (lay.products(a, b) / total).tolist()))


def shared_topics(query: Vector, paper: Vector, dims_of: dict[str, list[int]],
                  skip: frozenset[str] = frozenset()) -> list[tuple[str, float]]:
    """Up to SHARED_MAX shared topics with their shares, strongest first; skip: topics never named."""
    shares = topic_shares(query, paper, dims_of)
    ranked = sorted((s, t) for t, s in shares.items() if s > 0 and t not in skip)[::-1]
    return [(t, s) for s, t in ranked[:SHARED_MAX] if s >= SHARED_MIN] or [(t, s) for s, t in ranked[:1]]


def explain(query: Vector, paper: Vector, dims_of: dict[str, list[int]], soft: float,
            other: str = "query", boost_ranks: tuple[int, int] | None = None,
            skip: frozenset[str] = frozenset()) -> str:
    """One explanation line for a paper: up to 3 shared topics with their shares, one topic only one side has,
    and how the boost moved the paper ("boost: rank 3 -> 1").

    other: what the "differs" part calls the query side: "query" (a request), "abstract" (a pasted abstract)
    or "seed" (a paper from the database).
    boost_ranks: (rank before the boost, rank after); None leaves the boost part out.
    skip: topics left out of the line (the ones the user excluded)
    """
    shared = shared_topics(query, paper, dims_of, skip)
    parts = ["shared " + ", ".join(f"{t} {s:.0%}" for t, s in shared) if shared else "no shared topic"]

    # one difference: the strongest topic that one side carries (at least soft) and the other does not;
    # a topic already shown as shared is left out (weak on one side can still give it a visible share)
    lay = layout(dims_of)
    q_val = dict(zip(lay.labels, lay.strongest(query).tolist()))
    p_val = dict(zip(lay.labels, lay.strongest(paper).tolist()))
    rest = [t for t in dims_of if t not in {name for name, _ in shared} and t not in skip]
    candidates = [(p_val[t], t, "paper only") for t in rest if p_val[t] >= soft and q_val[t] < soft]
    candidates += [(q_val[t], t, f"{other} only") for t in rest if q_val[t] >= soft and p_val[t] < soft]
    if candidates:
        _, topic, side = max(candidates)
        parts.append(f"differs: {topic} ({side})")

    if boost_ranks is not None:
        before, after = boost_ranks
        parts.append(f"boost: rank {before} -> {after}" if before != after else f"boost: no change (rank {after})")
    return "topic-level part of the match: " + "; ".join(parts)


# ---------- search ----------
class Searcher:
    """Holds the database connection, the topic names and the embedding function."""

    def __init__(self, conn: psycopg.Connection, embed: Callable[[str], Vector] | None, strong: float,
                 soft: float) -> None:
        """embed may be None when only seed search by paper id is used."""
        self.conn = conn
        if not conn.autocommit:  # read-only work; no transaction left open between calls
            self.conn.autocommit = True  # psycopg allows this only before the connection's first query
        # psycopg turns a query into a prepared statement after 5 runs; Postgres may then use a generic plan made
        # without the topic values, which for the filter is the slow exact one (measured: 8 ms instead of 1.7 ms).
        # Off, every search is planned for its own values (about 0.1 ms of planning).
        self.conn.prepare_threshold = None
        # A topic filter can remove most of the papers the vector index finds first, leaving fewer than asked for.
        # Iterative scan makes the index keep searching until enough papers pass the filter. relaxed_order is
        # faster but may return them slightly out of order, so _search sorts them by score again.
        self.conn.execute("SET hnsw.iterative_scan = relaxed_order")
        self.embed = embed
        self.strong, self.soft = strong, soft
        self.labels: dict[int, str] = dict(conn.execute("SELECT id, label FROM topics").fetchall())
        self.dims_of: dict[str, list[int]] = {}
        for dim, label in sorted(self.labels.items()):
            self.dims_of.setdefault(label, []).append(dim)
        has_short = conn.execute("SELECT EXISTS (SELECT 1 FROM information_schema.columns "
                                 "WHERE table_name = 'topics' AND column_name = 'short')").fetchone()[0]
        self.short_of: dict[str, str] = {}  # label -> one-sentence description (of its first dimension)
        if has_short:
            for label, short in conn.execute("SELECT label, short FROM topics ORDER BY id").fetchall():
                self.short_of.setdefault(label, short)
        self.n_by_source: dict[str, int] = dict(
            conn.execute("SELECT source, count(*) FROM papers GROUP BY source").fetchall())
        self.n_papers: int = sum(self.n_by_source.values())

    def check_source(self, source: str | None) -> None:
        if source is not None and source not in self.n_by_source:
            raise ValueError(f"source must be one of {', '.join(sorted(self.n_by_source))} or None, not {source!r}")

    @classmethod
    def load(cls) -> "Searcher":
        """The normal setup: the embedding model loaded locally for embedding queries."""
        from rag.config import load_settings
        from rag.local_model import LocalModel  # imported here so tests with a fake embedder skip the heavy import

        settings = load_settings()
        model = LocalModel(settings)
        return cls(connect(), lambda text: model.embed_texts([text])[0], settings.topic_strong, settings.topic_soft)

    # ----- topic names -----
    def resolve_topics(self, names: list[str]) -> list[str]:
        """Topic labels for the given names (case does not matter). Unknown names raise ValueError with the closest:
        by meaning first (the topics the embedded name activates most, when an embedder is set), then by spelling."""
        lookup = {label.lower(): label for label in self.dims_of}
        found, problems = [], []
        for name in names:
            key = " ".join(name.split()).lower()
            if key in lookup:
                found.append(lookup[key])
                continue
            hints = self.closest_topics(name)
            problems.append(f"unknown topic {name!r}; closest: " + (", ".join(repr(h) for h in hints) or "none"))
        if problems:
            raise ValueError("; ".join(problems))
        return list(dict.fromkeys(found))

    def closest_topics(self, text: str, n: int = 5) -> list[str]:
        """The topic names closest to a text: by meaning first (the topics the embedded text activates most, when
        an embedder is set), then by spelling. Spelling: the whole text and each comma- or semicolon-separated piece
        as whole words in a label (also without a plural s), then labels spelled close to the whole text."""
        key = " ".join(text.split()).lower()
        if not key:
            return []
        lookup = {label.lower(): label for label in self.dims_of}
        by_meaning = self.topics_by_meaning(text, SUGGEST_BY_MEANING) if self.embed else []
        close = []
        for piece in dict.fromkeys([key] + [p.strip() for p in re.split(r"[,;]", key) if p.strip()]):
            forms = "|".join(re.escape(f) for f in dict.fromkeys([piece, piece.removesuffix("s")]) if f)
            close += [k for k in lookup if re.search(rf"\b(?:{forms})\b", k)]
        close += difflib.get_close_matches(key, list(lookup), n=n, cutoff=0.5)
        return list(dict.fromkeys(by_meaning + [lookup[k] for k in close]))[:n]

    def topics_by_meaning(self, text: str, n: int) -> list[str]:
        """The n topics the embedded text activates most (strongest first)."""
        vector = as_array(self.embed(text))
        values = {t: float(vector[ds].max()) for t, ds in self.dims_of.items()}
        return sorted(values, key=values.get, reverse=True)[:n]

    def own_topics(self, vector: Vector) -> list[str]:
        """A text's strong and soft topics; its top two if it has none at the soft level (as in the retrieval check)."""
        strong, soft = topic_levels(vector, self.labels, self.strong, self.soft)
        if strong or soft:
            return strong + soft
        values = {t: float(vector[ds].max()) for t, ds in self.dims_of.items()}
        return sorted(values, key=values.get, reverse=True)[:2]

    # ----- entry points -----
    def search_papers(self, query: str, topics: list[str] | None = None, mode: str = "none", k: int = 5,
                      source: str | None = None) -> SearchResult:
        """Request mode. topics: names to boost or filter on; None takes the query's own topics (boost, filter only).
        source: search only papers from this dataset ("relish" or "nfcorpus"); None searches all."""
        check_args(mode, k)
        self.check_source(source)
        if not query.strip():
            raise ValueError("query is empty")
        if topics and mode == "none":
            raise ValueError("topics were given with mode 'none'; use mode 'boost' or 'filter', or leave topics out")
        started = time.perf_counter()
        vector = as_array(self.embed(query))
        wanted = self.resolve_topics(topics) if topics else (self.own_topics(vector) if mode != "none" else [])
        return self._search(vector, wanted, mode, k, exclude=None, other="query", started=started, source=source)

    def similar_papers(self, paper_or_text: str, mode: str = "filter", k: int = 5,
                       source: str | None = None) -> SearchResult:
        """Seed mode. paper_or_text: a paper id (relish:..., nfcorpus:...), a PMID, or a pasted abstract.

        The wanted topics are the seed's own strong and soft topics. A seed from the database is left out of its results.
        source: search only papers from this dataset; None searches all.
        """
        check_args(mode, k)
        self.check_source(source)
        text = paper_or_text.strip()
        if not text:
            raise ValueError("no paper or text given")
        started = time.perf_counter()
        row = None
        if " " not in text:  # looks like an id or a PMID, not an abstract
            row = self.conn.execute(
                "SELECT id, title, embedding, topics_strong, topics_soft FROM papers WHERE id = %s OR pmid = %s LIMIT 1",
                (text, text)).fetchone()
            if row is None:
                raise ValueError(f"no paper with id or PMID {text!r}")
        if row:
            seed_id, seed_title, vector, strong, soft = row
            vector = as_array(vector)
            wanted = strong + soft or self.own_topics(vector)
        else:
            seed_id, seed_title, vector = None, None, as_array(self.embed(text))
            wanted = self.own_topics(vector)
        # a copy of the seed under another id is left out too
        return self._search(vector, wanted if mode != "none" else [], mode, k, exclude=seed_id, other="seed",
                            started=started, skip_title=seed_title, source=source)

    def _topic_filter(self, all_of, any_of, none_of) -> tuple[list[str], list[str], list[str], str, dict]:
        """The topic names as stored, and the SQL condition with its parameters for papers passing all_of (every
        one), any_of (at least one) and none_of (none of them)."""
        all_of, any_of, none_of = (self.resolve_topics(list(n)) if n else [] for n in (all_of, any_of, none_of))
        if not (all_of or any_of or none_of):
            raise ValueError("give at least one topic")
        both = set(all_of + any_of) & set(none_of)
        if both:
            raise ValueError(f"topics both wanted and excluded: {', '.join(sorted(both))}")
        params, conditions = {}, []
        for i, topic in enumerate(all_of):  # one condition per topic, so each can use the GIN indexes
            params[f"all{i}"] = [topic]
            conditions.append(CARRIES.format(p=f"all{i}"))
        if any_of:
            params["any"] = any_of
            conditions.append(CARRIES.format(p="any"))
        if none_of:
            params["none"] = none_of
            conditions.append("NOT " + CARRIES.format(p="none"))
        return all_of, any_of, none_of, " AND ".join(conditions), params

    def count_papers(self, all_of: list[str] = (), any_of: list[str] = (), none_of: list[str] = ()) -> int:
        """How many papers pass a topic condition, as in topic_search."""
        *_, where, params = self._topic_filter(all_of, any_of, none_of)
        return self.conn.execute(f"SELECT count(*) FROM papers WHERE {where}", params).fetchone()[0]

    def topic_search(self, vector: Vector, all_of: list[str] = (), any_of: list[str] = (), none_of: list[str] = (),
                     k: int = 5, other: str = "query", more: int = 0, balanced: bool = False) -> SearchResult:
        """Papers passing a topic condition, nearest to the vector first, then boosted. A topic counts when it is
        strong or soft for the paper. all_of: every one (AND); any_of: at least one (OR); none_of: none (NOT).

        Ranking: the nearest BOOST_POOL papers that pass (or k + 10 if more), BOOST added for each wanted topic
        (all_of and any_of) that is strong for the paper and half of it for soft, then re-sorted. There is no
        fallback: if fewer than k papers pass, fewer come back and the note says so.

        more: how many further papers to keep after the k shown, in the same ranking (SearchResult.more).
        balanced: with two or more any_of topics, papers carrying several of them come first, then the best papers of
        each topic in turn, so one topic cannot fill the list.
        """
        check_args("filter", k + more)
        started = time.perf_counter()
        all_of, any_of, none_of, where, params = self._topic_filter(all_of, any_of, none_of)
        balanced = balanced and len(any_of) > 1
        wanted = all_of + any_of
        kept = self.conn.execute(f"SELECT count(*) FROM papers WHERE {where}", params).fetchone()[0]

        def nearest_ranked(where: str, params: dict) -> tuple[list, list]:
            """The nearest papers that pass, and the same re-ranked with the boost."""
            params = params | {"q": as_array(vector), "n": max(BOOST_POOL, k + more + EXTRA_ROWS)}
            nearest = by_score(self.conn.execute(
                f"{SELECT} FROM papers WHERE {where} ORDER BY embedding <=> %(q)s LIMIT %(n)s", params).fetchall())
            return nearest, rerank(nearest, k + more, lambda row: sum(
                BOOST if t in row[3] else BOOST / 2 if t in row[4] else 0.0 for t in wanted))

        nearest, ranked = nearest_ranked(where, params)
        if balanced:
            several = [row for row in ranked if len(set(any_of) & set(row[3] + row[4])) > 1]
            taken = {title_key(row[2]) for row in several}
            per_topic = [[row for row in nearest_ranked(*self._topic_filter(all_of, [t], none_of)[3:])[1]
                          if title_key(row[2]) not in taken] for t in any_of]
            in_turn = [row for turn in zip_longest(*per_topic) for row in turn if row is not None]
            ranked = drop_repeats(several + in_turn, k + more, title_of=lambda r: r[2])
        rows, further = ranked[:k], ranked[k:]
        parts = ([f"all of: {', '.join(all_of)}"] if all_of else []) + \
                ([f"any of: {', '.join(any_of)}"] if any_of else []) + \
                ([f"none of: {', '.join(none_of)}"] if none_of else [])
        shown = ("papers on several of the topics first, then alternating between the topics" if balanced
                 else f"the top {len(rows)}, re-ranked by topic match from the {len(nearest)} nearest" if wanted
                 else f"the {len(rows)} nearest")
        note = f"{kept} papers pass ({'; '.join(parts)}); shown: {shown}"
        if len(rows) < k:
            note += f"; only {len(rows)} of the {k} asked for"
        papers = self._papers(rows + further, as_array(vector), other, skip=frozenset(none_of),
                              boosted=bool(wanted) and not balanced)
        return SearchResult(mode_used="topics", papers_kept=kept, fallback=False, wanted_topics=wanted, note=note,
                            results=papers[:k], more=papers[k:], seconds=round(time.perf_counter() - started, 3))

    def nearest_papers(self, vector: Vector, k: int = 5, other: str = "query", more: int = 0) -> SearchResult:
        """Plain similarity search from a vector (a request or a pasted abstract already embedded); no topics.

        more: how many further papers to keep after the k shown (SearchResult.more).
        """
        check_args("none", k + more)
        result = self._search(as_array(vector), [], "none", k + more, exclude=None, other=other,
                              started=time.perf_counter())
        result.results, result.more = result.results[:k], result.results[k:]
        return result

    def abstracts(self, ids: list[str]) -> dict[str, str]:
        """The abstracts of the given papers, by id (for the per-paper sentences)."""
        if not ids:
            return {}
        return dict(self.conn.execute("SELECT id, abstract FROM papers WHERE id = ANY(%s)", [list(ids)]).fetchall())

    # ----- the SQL -----
    def _search(self, q: Vector, wanted: list[str], mode: str, k: int, exclude: str | None, other: str,
                started: float, skip_title: str | None = None, source: str | None = None) -> SearchResult:
        # "k" in the SQL is k plus spare rows; drop_repeats() below cuts the list back to k
        params = {"q": q, "k": k + EXTRA_ROWS, "ex": exclude or "", "t": wanted, "src": source}
        unique = lambda rows: drop_repeats(rows, k, title_of=lambda r: r[2], skip_title=skip_title)  # noqa: E731
        note = ""
        fallback = False
        # the excluded seed counts only if it is among the papers searched
        in_scope = exclude is not None and (source is None or exclude.startswith(f"{source}:"))
        all_kept = (self.n_by_source[source] if source else self.n_papers) - (1 if in_scope else 0)
        select = SELECT
        scope = "id <> %(ex)s" + source_sql(source)

        if mode == "filter":
            share = "(topics_strong && %(t)s::text[] OR topics_soft && %(t)s::text[])"
            kept = self.conn.execute(f"SELECT count(*) FROM papers WHERE {scope} AND {share}", params).fetchone()[0]
            rows = unique(by_score(self.conn.execute(
                f"{select} FROM papers WHERE {scope} AND {share} ORDER BY embedding <=> %(q)s LIMIT %(k)s",
                params).fetchall()))
            if len(rows) < k:
                fallback, mode = True, "none"
                note = (f"only {kept} papers share a wanted topic, fewer than the {k} asked for; "
                        f"searched again without the filter")
            else:
                note = f"{kept} of {all_kept} papers share at least one wanted topic"
        if mode == "none":
            kept = all_kept
            rows = unique(by_score(self.conn.execute(
                f"{select} FROM papers WHERE {scope} ORDER BY embedding <=> %(q)s LIMIT %(k)s", params).fetchall()))
        if mode == "boost":
            # Sorting by "similarity + bonus" in SQL cannot use the vector index (a full scan, ~25 ms). Instead the
            # BOOST_POOL nearest papers come from the index and the bonus is added here. A paper further away
            # would need a similarity within BOOST of the k-th paper to make the list; measured on the RELISH
            # test seeds, the top 10 is 99.8% the same as scoring all papers.
            nearest = self.conn.execute(
                f"{select} FROM papers WHERE {scope} ORDER BY embedding <=> %(q)s LIMIT %(n)s",
                params | {"n": max(BOOST_POOL, k + EXTRA_ROWS)}).fetchall()
            kept = len(nearest)
            want = set(wanted)
            rows = rerank(nearest, k, lambda row: BOOST if want & set(row[3]) else BOOST / 2 if want & set(row[4])
                          else 0.0, skip_title=skip_title)
            note = f"boost re-ranked the {kept} nearest papers"

        return SearchResult(mode_used=mode, papers_kept=kept, fallback=fallback, wanted_topics=wanted, note=note,
                            results=self._papers(rows, q, other, boosted=mode == "boost"),
                            seconds=round(time.perf_counter() - started, 3))

    def _papers(self, rows: list, q: Vector, other: str, boosted: bool,
                skip: frozenset[str] = frozenset()) -> list[Paper]:
        """Result rows as Papers with their explanation lines. Boosted rows carry (boosted score, rank without boost).
        skip: excluded topics, never named in an explanation."""
        papers = []
        for rank, (pid, pmid, title, strong, soft, vec, score, link, full_title, *extra) in enumerate(rows, start=1):
            ranks = (extra[1], rank) if boosted else None
            vec = as_array(vec)
            papers.append(Paper(
                id=pid, pmid=pmid, link=link or pubmed_link(pmid), title=title, full_title=full_title,
                score=round(float(extra[0] if extra else score), 4),
                topics_strong=strong, topics_soft=soft,
                explanation=explain(q, vec, self.dims_of, self.soft, other, ranks, skip=skip),
                shared=[(t, float(s)) for t, s in shared_topics(q, vec, self.dims_of, skip)]))
        return papers


def by_score(rows: list) -> list:
    """relaxed_order (see Searcher.__init__) can return rows slightly out of order; a stable sort restores it."""
    return sorted(rows, key=lambda r: -r[6])


def rerank(nearest: list, k: int, bonus_of: Callable, skip_title: str | None = None) -> list:
    """Add each row's bonus to its similarity and re-sort (ties keep the distance order); repeated titles dropped.

    Each returned row gets two more fields: the boosted score, and its rank without the bonus (its position among
    the nearest papers after repeated titles are dropped; by title, so copies share it).
    """
    boosted = sorted(((row[6] + bonus_of(row), position, row) for position, row in enumerate(nearest)),
                     key=lambda b: (-b[0], b[1]))
    distinct = drop_repeats(nearest, len(nearest), title_of=lambda r: r[2], skip_title=skip_title)
    plain = {title_key(row[2]): n for n, row in enumerate(distinct, start=1)}
    return drop_repeats([(*row, score, plain[title_key(row[2])]) for score, _, row in boosted
                         if title_key(row[2]) in plain], k, title_of=lambda r: r[2], skip_title=skip_title)


def source_sql(source: str | None) -> str:
    """The extra WHERE condition for a source; empty when all papers are searched. The value is a parameter."""
    return " AND source = %(src)s" if source else ""


def title_key(title: str) -> str:
    """Titles compared without case and spacing: NFCorpus has the same paper under several ids."""
    return " ".join(title.split()).lower()


def drop_repeats(rows: list, k: int, title_of: Callable, skip_title: str | None = None) -> list:
    """The first k rows whose titles have not appeared yet (and differ from skip_title), in order."""
    seen = {title_key(skip_title)} if skip_title else set()
    kept = []
    for row in rows:
        key = title_key(title_of(row))
        if key not in seen:
            seen.add(key)
            kept.append(row)
            if len(kept) == k:
                break
    return kept


def pubmed_link(pmid: str | None) -> str | None:
    return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None


def check_args(mode: str, k: int) -> None:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}, not {mode!r}")
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k must be between 1 and {MAX_K}, not {k}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query", nargs="?", help="request mode: what to search for")
    parser.add_argument("--seed", help="seed mode: a paper id, a PMID or an abstract")
    parser.add_argument("--mode", choices=MODES, help="default: none for a query, filter for a seed")
    parser.add_argument("--topic", action="append", help="topic to boost or filter on (repeatable)")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--source", choices=["relish", "nfcorpus"], help="search only this dataset (default: all)")
    args = parser.parse_args()
    if bool(args.query) == bool(args.seed):
        parser.error("give a query or --seed, not both")

    searcher = Searcher.load()
    if args.seed:
        result = searcher.similar_papers(args.seed, args.mode or "filter", args.k, args.source)
    elif args.query:
        result = searcher.search_papers(args.query, args.topic, args.mode or "none", args.k, args.source)
    print(f"mode_used={result.mode_used}  papers_kept={result.papers_kept}  fallback={result.fallback}  "
          f"{result.seconds:.2f} s")
    if result.wanted_topics:
        print(f"wanted topics: {', '.join(result.wanted_topics)}")
    if result.note:
        print(f"note: {result.note}")
    for n, p in enumerate(result.results, start=1):
        print(f"\n{n}. [{p.score:.3f}] {p.title}")
        print(f"   {p.link or p.id}")
        print(f"   strong: {', '.join(p.topics_strong) or '-'}   soft: {', '.join(p.topics_soft) or '-'}")
        print(f"   {p.explanation}")


if __name__ == "__main__":
    main()
