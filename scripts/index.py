"""Load the papers into Postgres: one row per paper, with its embedding and its strong and soft topics.

    python -m scripts.index             create the tables, embed and load every paper (replaces what is there)
    python -m scripts.index --relabel   recompute the topic columns and the topics table from the topic file

Uses the embedding model, the topic file and the topic thresholds from .env, and the papers prepared by
build_dataset.py.
The load runs in one transaction.
"""

import argparse
import json
import sys
import time

import numpy as np

from rag.config import DATA_DIR, Settings, load_settings
from rag.db import as_array, connect
from rag.local_model import LocalModel, load_topic_labels, load_topic_shorts, topic_levels, with_title

BATCH = 64  # papers embedded at a time


# ---------- embeddings ----------
def embed_all(model: LocalModel, papers: list[dict]) -> dict[str, np.ndarray]:
    """Embeddings of title + abstract, by paper id."""
    vectors: dict[str, np.ndarray] = {}
    for start in range(0, len(papers), BATCH):
        batch = papers[start:start + BATCH]
        for p, v in zip(batch, model.embed_texts([with_title(p["title"], p["abstract"]) for p in batch])):
            vectors[p["id"]] = v
        print(f"  {min(start + BATCH, len(papers))}/{len(papers)} embedded", flush=True)
    return vectors


# ---------- database ----------
def load(settings: Settings) -> None:
    papers = [json.loads(line) for line in open(DATA_DIR / "papers.jsonl", encoding="utf-8")]
    print(f"{len(papers)} papers in data/papers.jsonl")
    print("loading the model ...")
    model = LocalModel(settings)
    vectors = embed_all(model, papers)

    labels = model.labels
    dim =len(next(iter(vectors.values())))
    rows = []
    for p in papers:
        strong, soft = topic_levels(vectors[p["id"]], labels, settings.topic_strong, settings.topic_soft)
        rows.append((p["id"], p["source"], p["pmid"], p["title"], p["abstract"], vectors[p["id"]], strong, soft,
                     p["link"], p["full_title"]))

    started = time.perf_counter()
    with connect() as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS papers")
        cur.execute("DROP TABLE IF EXISTS topics")
        cur.execute("""
            CREATE TABLE topics (
                id    integer PRIMARY KEY,   -- the embedding dimension the topic is read from
                label text NOT NULL,         -- name in the topic file
                short text NOT NULL          -- one-sentence description of the topic
            )""")
        cur.execute(f"""
            CREATE TABLE papers (
                id            text PRIMARY KEY,     -- relish:<pmid> or nfcorpus:<id>
                source        text NOT NULL,
                pmid          text,                 -- RELISH only
                title         text NOT NULL,
                abstract      text NOT NULL,
                embedding     vector({int(dim)}) NOT NULL,
                topics_strong text[] NOT NULL,      -- strongest first
                topics_soft   text[] NOT NULL,
                link          text,                 -- web page (NFCorpus only; RELISH links come from the pmid)
                full_title    text                  -- for display, where the NFCorpus title is cut
            )""")
        cur.executemany("INSERT INTO topics VALUES (%s, %s, %s)", topic_rows(settings, labels))
        cur.executemany("INSERT INTO papers VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)", rows)
        print(f"\ninserted {len(rows)} papers in {time.perf_counter() - started:.0f} s")

        # Indexes are built after the rows are in, which is faster than updating them row by row.
        started = time.perf_counter()
        cur.execute("CREATE INDEX papers_embedding_hnsw ON papers USING hnsw (embedding vector_cosine_ops)")
        cur.execute("CREATE INDEX papers_topics_strong_gin ON papers USING gin (topics_strong)")
        cur.execute("CREATE INDEX papers_topics_soft_gin ON papers USING gin (topics_soft)")
        print(f"built the HNSW and GIN indexes in {time.perf_counter() - started:.0f} s")
    check(settings)


def topic_rows(settings: Settings, labels: dict[int, str]) -> list[tuple[int, str, str]]:
    shorts = load_topic_shorts(settings.topics_path)
    return [(dim, label, shorts.get(dim, "")) for dim, label in sorted(labels.items())]


def relabel(settings: Settings) -> None:
    labels = load_topic_labels(settings.topics_path)
    with connect() as conn:
        ids, vectors = zip(*conn.execute("SELECT id, embedding FROM papers ORDER BY id").fetchall())
        matrix = [as_array(v) for v in vectors]
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("DELETE FROM topics")  # names and descriptions may have changed in the topic file
            cur.executemany("INSERT INTO topics VALUES (%s, %s, %s)", topic_rows(settings, labels))
            cur.executemany(
                "UPDATE papers SET topics_strong = %s, topics_soft = %s WHERE id = %s",
                [(*topic_levels(v, labels, settings.topic_strong, settings.topic_soft), i) for i, v in zip(ids, matrix)],
            )
    print(f"relabelled {len(ids)} papers with strong >= {settings.topic_strong}, soft >= {settings.topic_soft}")
    check(settings)


def check(settings: Settings) -> None:
    """Counts read back from the database."""
    with connect() as conn:
        n, with_strong, with_any = conn.execute("""
            SELECT count(*),
                   count(*) FILTER (WHERE cardinality(topics_strong) > 0),
                   count(*) FILTER (WHERE cardinality(topics_strong) + cardinality(topics_soft) > 0)
            FROM papers""").fetchone()
    print(f"\nin the database: {n} papers; {with_strong} with a strong topic, {with_any} with any topic "
          f"(strong >= {settings.topic_strong}, soft >= {settings.topic_soft})")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--relabel", action="store_true", help="recompute only the topic columns")
    args = parser.parse_args()
    settings = load_settings()
    if args.relabel:
        relabel(settings)
    else:
        load(settings)


if __name__ == "__main__":
    main()
