"""The answer of the search page, as Markdown: the agent's note, then a card (HTML) for each paper with its summary,
topics, link and abstract.

    text = answer_text(answer, run.tools.searches, run.verification, abstracts)
"""

import html
import re

from app.details import TITLE, carried, plain
from rag.agent import Answer
from rag.search import Paper
from rag.tools import Search, final_search, name_key
from rag.verify_and_describe import Verification, result_lines

MAX_TOPICS = 3  # topics shown on a card; more only when the paper carries more of the searched topics
URL = re.compile(r"(https?://\S+)")


def as_markdown(text: str) -> str:
    """Plain text as Markdown: line breaks kept, links clickable."""
    return URL.sub(r"<\1>", text).replace("\n", "  \n")


def heading(search: Search) -> str:
    """What the shown papers are, in plain words without topic names."""
    result, topics = search.result, search.arguments.get("topics", [])
    if search.tool.startswith("search_by_abstract"):
        return "Most similar to your abstract" + (", on the same subjects" if topics else "")
    if result.mode_used != "topics":
        return "Most similar to your request"
    subjects = "your subject" if len(topics) == 1 else \
        f"{'all' if search.tool.startswith('search_all_topics') else 'any'} of your subjects"
    count = f"{result.papers_kept or 'No'} paper{'' if result.papers_kept == 1 else 's'} on {subjects}"
    if search.loosened_from:
        count += f", {search.loosened_from.result.papers_kept or 'none'} on all of them"
    shown = len(result.results)
    return count + (f" ({shown} shown)" if 0 < shown < result.papers_kept else "")


def card_topics(paper: Paper, wanted: list[str]) -> list[str]:
    """The paper's topics: all searched ones it carries, then its strong ones up to MAX_TOPICS, each topic once. When
    that gives none, its strongest soft topic."""
    names = carried(paper, wanted)
    seen = {name_key(t) for t in names}
    others = [t for t in paper.topics_strong if name_key(t) not in seen]
    return names + others[:max(0, MAX_TOPICS - len(names))] or paper.topics_soft[:1]


def escaped(text: str) -> str:
    """Text for HTML, on one line: a blank line would end the HTML block in Markdown."""
    return html.escape(" ".join(text.split()))


def entry(n: int, paper: Paper, sentence: str | None, abstract: str | None, wanted: list[str]) -> str:
    """The card of one paper: title, summary and topics when there are any, link, and the abstract to fold out."""
    parts = [f'<div class="paper-title">{n}. {escaped(paper.full_title or paper.title)}</div>']
    if sentence:
        parts.append(f'<div class="paper-summary">{escaped(sentence)}</div>')
    if topics := card_topics(paper, wanted):
        labels = "".join(f'<span class="paper-topic">{escaped(t)}</span>' for t in topics)
        parts.append(f'<div class="paper-topics">Topics: {labels}</div>')
    parts.append(f'<a href="{html.escape(paper.link)}" target="_blank" rel="noopener">Open paper</a>' if paper.link
                 else "<span>No link available</span>")
    if abstract:
        parts.append(f"<details><summary>Abstract</summary>{escaped(abstract)}</details>")
    return f'<div class="paper">{"".join(parts)}</div>'


def answer_text(answer: Answer, searches: list[Search], verification: Verification | None,
                abstracts: dict[str, str]) -> str:
    """The papers are those of the final search; abstracts: by paper id."""
    parts = [as_markdown(answer.model_text.strip())]
    final = final_search(searches)
    if final is not None:
        papers = final.result.results
        parts.append(f"### {heading(final)}")
        wanted = final.arguments.get("topics", [])
        parts += [entry(n, p, answer.sentences.get(p.id), abstracts.get(p.id), wanted)
                  for n, p in enumerate(papers, start=1)]
        if verification:
            index = next(i for i, s in enumerate(searches) if s is final)
            lines = result_lines(verification, verification.skipped.get(index, []), papers, final.result.papers_kept)
            parts += [f"*{plain(line)}*" for line in lines]
        if len(searches) > 1:
            parts.append(f"*Earlier searches are listed under \"{TITLE}\".*")
    return "\n\n".join(p for p in parts if p)
