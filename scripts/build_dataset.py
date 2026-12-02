"""Build the data files for the paper search: RELISH (seed mode) and NFCorpus (request mode).

Run from the project folder:  python -I scripts/build_dataset.py

Downloads (once, into data/raw/) the RELISH documents file from the Zenodo record 14801641 (277 MB), and the NFCorpus
files from the BEIR copies on Hugging Face, with the papers' web addresses from the original BEIR download. The raw
files are only read as data. Then writes, into data/:

  papers.jsonl             one line per paper: id, source ("relish" or "nfcorpus"), pmid (RELISH only), title, abstract,
                           link (NFCorpus only; null without a direct address), full_title (for display: the PubMed
                           title of an NFCorpus paper whose title is cut; otherwise null)
  relish_judgments.jsonl   one line per seed paper of the RELISH test split: its judged candidates and their relevance
                           (2 relevant, 1 partial, 0 irrelevant)
  nfcorpus_queries.jsonl   one line per NFCorpus test query: its text and its judged papers with their score (2, 1)

Seeds, candidates and queries whose papers have no title or abstract are dropped, and every drop is counted.
The script imports nothing from rag/, so it can run in isolated mode (-I).
"""

import csv
import html
import io
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
import requests

PROJECT = Path(__file__).resolve().parent.parent
RAW = PROJECT / "data" / "raw"
OUT = PROJECT / "data"
SPLIT = "test"  # the RELISH split used for evaluation

ZENODO = "https://zenodo.org/api/records/14801641/files/{}/content"
HF = "https://huggingface.co/datasets/BeIR"
PUBMED_API = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
DOWNLOADS = {
    RAW / "relish" / "relish_documents.tsv": ZENODO.format("relish_documents.tsv"),
    RAW / "relish" / "relish_ground_truth_split_datasets.zip": ZENODO.format("relish_ground_truth_split_datasets.zip"),
    RAW / "nfcorpus" / "corpus.parquet": f"{HF}/nfcorpus/resolve/main/corpus/corpus-00000-of-00001.parquet",
    RAW / "nfcorpus" / "nfcorpus.zip": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip",
    RAW / "nfcorpus" / "queries.parquet": f"{HF}/nfcorpus/resolve/main/queries/queries-00000-of-00001.parquet",
    RAW / "nfcorpus" / "qrels_test.tsv": f"{HF}/nfcorpus-qrels/resolve/main/test.tsv",
}


def download(path: Path, url: str) -> None:
    """Fetch one file unless it is already there. Written to a .part file first, so a stopped run leaves no half file."""
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {path.name} ...")
    part = path.with_suffix(path.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        expected = int(response.headers.get("Content-Length", 0))
        done = 0
        with open(part, "wb") as f:
            for block in response.iter_content(1 << 20):
                f.write(block)
                done += len(block)
    if expected and done != expected:
        part.unlink()
        sys.exit(f"{path.name}: got {done} bytes, expected {expected}; run again")
    part.replace(path)
    print(f"  {done / 1e6:.1f} MB")


def read_relish() -> tuple[list[dict], list[dict]]:
    """Papers and per-seed judgments of the RELISH split."""
    zf = zipfile.ZipFile(RAW / "relish" / "relish_ground_truth_split_datasets.zip")
    text = zf.read(f"RELISH Ground Truth Datasets/{SPLIT}_split.tsv").decode("utf-8")
    pairs = [(a, b, int(r)) for a, b, r in list(csv.reader(io.StringIO(text), delimiter="\t"))[1:]]
    needed = {a for a, _, _ in pairs} | {b for _, b, _ in pairs}
    print(f"RELISH {SPLIT} split: {len(pairs)} judged pairs, {len({a for a, _, _ in pairs})} seeds, "
          f"{len(needed)} distinct papers needed")

    csv.field_size_limit(10**9)
    found: dict[str, tuple[str, str]] = {}
    malformed = 0
    with open(RAW / "relish" / "relish_documents.tsv", encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) != 3:
                malformed += 1
                continue
            pmid, title, abstract = row[0].strip(), row[1].strip(), row[2].strip()
            if pmid in needed and pmid not in found:
                found[pmid] = (title, abstract)
    usable = {p: ta for p, ta in found.items() if ta[0] and ta[1]}
    print(f"  malformed lines in the documents file: {malformed}")
    print(f"  needed papers found: {len(found)}; with both title and abstract: {len(usable)}; "
          f"dropped: {len(needed) - len(usable)}")

    papers = [
        {"id": f"relish:{pmid}", "source": "relish", "pmid": pmid, "title": t, "abstract": a, "link": None,
         "full_title": None}
        for pmid, (t, a) in sorted(usable.items())
    ]
    judged: dict[str, dict[str, int]] = {}
    dropped_pairs = 0
    for seed, candidate, relevance in pairs:
        if seed in usable and candidate in usable:
            judged.setdefault(seed, {})[f"relish:{candidate}"] = relevance
        else:
            dropped_pairs += 1
    judgments = [{"seed": f"relish:{s}", "split": SPLIT, "judged": j} for s, j in sorted(judged.items())]
    print(f"  seeds kept: {len(judgments)}; judged pairs kept: {len(pairs) - dropped_pairs}; pairs dropped: {dropped_pairs}")
    return papers, judgments


def paper_link(url: str) -> str | None:
    """The PubMed or PubMed Central page for an address in the BEIR file; None for a keyword search."""
    pmid = re.search(r"/pubmed/\s*(\d+)|/pmc/articles/pmid/(\d+)|[?&]term=(\d+)(?:\[uid\])?$", url)
    if pmid:
        return f"https://pubmed.ncbi.nlm.nih.gov/{int(next(filter(None, pmid.groups())))}/"
    pmc = re.search(r"/pmc/articles/(PMC\d+)", url)
    return f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc.group(1)}/" if pmc else None


def pubmed_titles(pmids: list[str]) -> dict[str, str]:
    """Titles from the PubMed API, by PMID. Fetched once, then read from data/raw/nfcorpus/pubmed_titles.json."""
    path = RAW / "nfcorpus" / "pubmed_titles.json"
    if not path.exists():
        titles = {}
        for start in range(0, len(pmids), 100):
            response = requests.post(PUBMED_API, timeout=60, data={"db": "pubmed", "retmode": "json",
                                                                   "id": ",".join(pmids[start:start + 100])})
            response.raise_for_status()
            titles |= {k: v["title"] for k, v in response.json()["result"].items() if k != "uids" and v.get("title")}
            time.sleep(0.5)  # the API allows 3 requests a second
        path.write_text(json.dumps(titles, ensure_ascii=False, indent=1), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def add_full_titles(papers: list[dict]) -> None:
    """Set full_title for papers whose title ends in "...", when the PubMed title starts with the same words."""
    def letters(text: str) -> str:
        return re.sub(r"[^a-z0-9]", "", text.lower())

    cut = {p["id"]: m.group(1) for p in papers if p["title"].endswith("...")
           and (m := re.search(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)/", p["link"] or ""))}
    titles = pubmed_titles(sorted(set(cut.values())))
    for p in papers:
        full = " ".join(html.unescape(re.sub(r"</?\w+>", "", titles.get(cut.get(p["id"]), ""))).split())
        if full and letters(full).startswith(letters(p["title"])):
            p["full_title"] = full
    print(f"NFCorpus: {sum(p['title'].endswith('...') for p in papers)} cut titles, "
          f"{sum(p['full_title'] is not None for p in papers)} with the full title from PubMed")


def read_nfcorpus() -> tuple[list[dict], list[dict]]:
    """Papers and test queries of NFCorpus."""
    corpus = pq.read_table(RAW / "nfcorpus" / "corpus.parquet").to_pylist()
    lines = zipfile.ZipFile(RAW / "nfcorpus" / "nfcorpus.zip").read("nfcorpus/corpus.jsonl").decode("utf-8").split("\n")
    links = {d["_id"]: paper_link(d["metadata"].get("url", "")) for d in map(json.loads, filter(str.strip, lines))}
    papers = []
    for d in corpus:
        title, abstract = (d.get("title") or "").strip(), (d.get("text") or "").strip()
        if title and abstract:
            papers.append({"id": f"nfcorpus:{d['_id']}", "source": "nfcorpus", "pmid": None,
                           "title": title, "abstract": abstract, "link": links.get(d["_id"]), "full_title": None})
    add_full_titles(papers)
    print(f"NFCorpus: {len(corpus)} papers, {len(papers)} with both title and abstract, "
          f"{sum(p['link'] is not None for p in papers)} with a link")

    kept_ids = {p["id"] for p in papers}
    texts = {q["_id"]: q["text"].strip() for q in pq.read_table(RAW / "nfcorpus" / "queries.parquet").to_pylist()}
    rows = list(csv.reader(open(RAW / "nfcorpus" / "qrels_test.tsv", encoding="utf-8", newline=""), delimiter="\t"))[1:]
    judged: dict[str, dict[str, int]] = {}
    dropped = 0
    for query_id, doc_id, score in rows:
        if f"nfcorpus:{doc_id}" in kept_ids and texts.get(query_id):
            judged.setdefault(query_id, {})[f"nfcorpus:{doc_id}"] = int(score)
        else:
            dropped += 1
    queries = [{"id": f"nfcorpus:{q}", "text": texts[q], "judged": j} for q, j in sorted(judged.items())]
    print(f"  test queries kept: {len(queries)}; judgments kept: {len(rows) - dropped}; dropped: {dropped}")
    return papers, queries


def write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {path.relative_to(PROJECT)}: {len(records)} lines")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    for path, url in DOWNLOADS.items():
        download(path, url)

    relish_papers, relish_judgments = read_relish()
    nfcorpus_papers, nfcorpus_queries = read_nfcorpus()
    papers = relish_papers + nfcorpus_papers

    ids = {p["id"] for p in papers}
    assert len(ids) == len(papers), "duplicate paper ids"
    for record in relish_judgments + nfcorpus_queries:
        missing = [i for i in record["judged"] if i not in ids]
        assert not missing, f"judged papers without an abstract: {missing[:3]}"
    seeds_without_relevant = sum(1 for r in relish_judgments if not any(v == 2 for v in r["judged"].values()))
    print(f"\nchecks passed: every judged paper has its title and abstract; "
          f"RELISH seeds with no fully relevant candidate: {seeds_without_relevant}")

    write_jsonl(OUT / "papers.jsonl", papers)
    write_jsonl(OUT / "relish_judgments.jsonl", relish_judgments)
    write_jsonl(OUT / "nfcorpus_queries.jsonl", nfcorpus_queries)

    words = sorted(len(p["abstract"].split()) for p in papers)
    print(f"\n{len(papers)} papers in total; abstract words: median {words[len(words) // 2]}, "
          f"longest {words[-1]}, shortest {words[0]}")
    print("sample RELISH paper:", {k: str(v)[:70] for k, v in relish_papers[0].items()})
    print("sample NFCorpus query:", nfcorpus_queries[0]["text"], "->", len(nfcorpus_queries[0]["judged"]), "judged papers")


if __name__ == "__main__":
    main()
