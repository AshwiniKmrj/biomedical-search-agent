"""Faithfulness (RAGAS) of the one-sentence summaries of a saved run: the share of a summary's claims that the paper's
title and abstract support, judged by a model other than the one that wrote them.

    python -m scripts.ragas_faithfulness prepare --since YYYYMMDD-HHMMSS --until YYYYMMDD-HHMMSS
    python scripts/ragas_faithfulness.py judge

prepare (app environment, database loaded) writes eval/faithfulness_items.jsonl, and eval/faithfulness_check.md with
CHECKED random summaries to label by hand. judge (a separate environment with ragas 0.4.4, which is not in
requirements.txt) adds to eval/faithfulness_scores.jsonl, one line per summary, and skips those already there; the
hand-checked ones are judged only with --all. second gives the same claims, without the verdicts, to SECOND_JUDGE and
writes eval/faithfulness_second.jsonl.
"""

import argparse
import asyncio
import json
import os
import random
import textwrap
import time
from pathlib import Path

ITEMS, CHECK, SCORES, SECOND = (Path("eval") / n for n in (
    "faithfulness_items.jsonl", "faithfulness_check.md", "faithfulness_scores.jsonl",
    "faithfulness_second.jsonl"))
CHECKED = 20
QUESTION = "What does this paper study?"
JUDGE = "qwen/qwen3.8-27b"
SECOND_JUDGE = "openai/gpt-oss-20b"


def prepare(since: str, until: str) -> None:
    from rag.db import connect
    assert not ITEMS.exists() and not CHECK.exists(), "the files exist; labels are never overwritten"
    with connect() as conn:
        papers = {row[0]: row[1:] for row in conn.execute("select id, title, abstract from papers")}
    items = []
    for path in sorted(Path("data/traces").glob("*-test-*.json")):
        if since <= path.name[:15] <= until:
            trace = json.loads(path.read_text(encoding="utf-8"))
            for paper, sentence in trace["sentences"].items():
                title, abstract = papers[paper]
                items.append({"id": f"{trace['id']}|{paper}", "summary": sentence, "title": title, "abstract": abstract})
    random.Random(7).shuffle(items)
    for n, item in enumerate(items):
        item["hand_check"] = n < CHECKED
    ITEMS.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    out = [f"# Summary check: {CHECKED} summaries", "",
           "Does the title or abstract support everything the summary says? Write one letter after each `LABEL:`.", "",
           "- **y** = yes, every claim is supported", "- **n** = no, at least one claim is not supported or is wrong", "",
           "A summary may leave things out; judge only what it says. For an n, note the wrong part after `NOTE:`.", ""]
    for n, item in enumerate(items[:CHECKED], start=1):
        out += [f"## {n} · {item['id']}", "", f"Summary: **{item['summary']}**", "", f"Title: {item['title']}", "",
                *textwrap.wrap(" ".join(item["abstract"].split()), 110), "", "LABEL: ", "NOTE: ", ""]
    CHECK.write_text("\n".join(out), encoding="utf-8")
    print(f"{len(items)} summaries, {CHECKED} of them to check by hand in {CHECK}")


def load_metric(model: str):
    """The RAGAS metric with model as the judge, and the token counts [prompt, written], which grow with every call."""
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    from dotenv import load_dotenv
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import Faithfulness
    load_dotenv()
    client = AsyncOpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"], max_retries=8)
    used, create = [0, 0], client.chat.completions.create

    async def counted(*args, **kwargs):
        reply = await create(*args, **kwargs)
        used[0] += reply.usage.prompt_tokens
        used[1] += reply.usage.completion_tokens
        return reply

    client.chat.completions.create = counted
    return Faithfulness(llm=llm_factory(model, client=client, temperature=0, max_tokens=4096)), used


async def second(limit: int | None) -> None:
    metric, used = load_metric(SECOND_JUDGE)
    items = {i["id"]: i for i in map(json.loads, ITEMS.open(encoding="utf-8"))}
    done = {json.loads(line)["id"] for line in SECOND.open(encoding="utf-8")} if SECOND.exists() else set()
    rows = [r for r in map(json.loads, SCORES.open(encoding="utf-8")) if r["id"] not in done][:limit]
    failed = 0
    for row in rows:
        item, claims = items[row["id"]], [c["statement"] for c in row["claims"]]
        try:
            verdicts = (await metric._create_verdicts(claims, f"{item['title']}\n\n{item['abstract']}")).statements
            if len(verdicts) != len(claims):
                raise ValueError(f"{len(verdicts)} verdicts for {len(claims)} claims")
        except Exception as exc:
            failed += 1
            print("failed:", row["id"], str(exc)[:200])
            continue
        with SECOND.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"id": row["id"], "judge": SECOND_JUDGE, "claims": [
                {"statement": c, "verdict": v.verdict, "reason": v.reason} for c, v in zip(claims, verdicts)]},
                ensure_ascii=False) + "\n")
    print(f"judged {len(rows) - failed}, failed {failed}; tokens {used[0]} + {used[1]}")


async def judge(limit: int | None, everything: bool, show: bool) -> None:
    metric, used = load_metric(JUDGE)
    done = {json.loads(line)["id"] for line in SCORES.open(encoding="utf-8")} if SCORES.exists() else set()
    items = [json.loads(line) for line in ITEMS.open(encoding="utf-8")]
    items = [i for i in items if i["id"] not in done and (everything or not i["hand_check"])][:limit]
    started, failed = time.time(), 0
    for item in items:
        context = f"{item['title']}\n\n{item['abstract']}"
        try:  # the two steps of Faithfulness.ascore, to keep the claims and the judge's reasons
            claims = await metric._create_statements(QUESTION, item["summary"])
            verdicts = await metric._create_verdicts(claims, context)
        except Exception as exc:
            failed += 1
            print("failed:", item["id"], str(exc)[:200])
            continue
        row = {"id": item["id"], "judge": JUDGE, "score": metric._compute_score(verdicts),
               "claims": [v.model_dump() for v in verdicts.statements]}
        with SCORES.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        if show:
            print(f"\n{row['score']:.2f}  {item['summary']}")
            for c in row["claims"]:
                print(f"   {c['verdict']}  {c['statement']}  ({c['reason']})")
    print(f"\njudged {len(items) - failed}, failed {failed}; tokens {used[0]} + {used[1]}; {time.time() - started:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["prepare", "judge", "second"])
    parser.add_argument("--since", default="00000000-000000")
    parser.add_argument("--until", default="99999999-999999")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.since, args.until)
    elif args.step == "second":
        asyncio.run(second(args.limit))
    else:
        asyncio.run(judge(args.limit, args.all, args.show))
