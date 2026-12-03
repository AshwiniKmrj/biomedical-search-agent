"""The answer of the search page, as Markdown: the agent's note, then each paper with its summary, topics, link
and abstract.

    text = answer_text(answer, run.tools.searches, run.verification, abstracts)
"""

import html
import re

from app.details import TITLE, carried, plain, shown_title, strongest
from rag.agent import Answer
from rag.search import Paper
from rag.tools import Search, final_search, name_key
from rag.verify_and_describe import Verification, result_lines

MAX_TOPICS = 2  # topics in common shown under a paper; more only when it carries more of the searched topics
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


def topics_in_common(paper: Paper, wanted: list[str]) -> list[str]:
    """All searched topics the paper carries, then its strongest topics in common up to MAX_TOPICS; each topic once."""
    names = carried(paper, wanted)
    seen = {name_key(t) for t in names}
    others = [t for t, _ in strongest(paper) if name_key(t) not in seen]
    return names + others[:max(0, MAX_TOPICS - len(names))]


def entry(n: int, paper: Paper, sentence: str | None, abstract: str | None, wanted: list[str]) -> str:
    """One paper: title, summary and topics in common when there are any, link, and the abstract to fold out."""
    link = f"[{paper.link.removeprefix('https://').rstrip('/')}]({paper.link})" if paper.link else "not available"
    lines = [f"**{n}. {shown_title(paper)}**"] + ([plain(sentence)] if sentence else [])
    if topics := topics_in_common(paper, wanted):
        lines.append("Topics in common: " + " · ".join(plain(t) for t in topics))
    lines.append(f"Link: {link}")
    text = "  \n".join(lines)
    if abstract:  # on one line: a blank line would end the HTML block
        text += f"\n\n<details><summary>Abstract</summary>{html.escape(' '.join(abstract.split()))}</details>"
    return text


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
