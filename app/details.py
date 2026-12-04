"""The section "Why these papers?" of the search page, as Markdown: every search of a request
and why each paper is in it.

    text = search_details(run.tools.searches, run.verification)
"""

import re

from rag.search import Paper
from rag.tools import Search, name_key
from rag.verify_and_describe import Verification

TITLE = "Why these papers?"
MIN_SHARE = 0.10  # a topic in common with a smaller share is not shown, unless it is the strongest
PERCENTAGES = ("*Topics are one reason a paper matched your search, but other factors also contribute. There are "
               "about 300 topics, and each can contribute to the similarity, some more than others. The percentage "
               "is the share of one topic among all topics: 50% means half of the topic match came from that topic, "
               "and the other half from other topics. A lower percentage does not mean a weaker match, only that "
               "more topics contributed.*")


def plain(text: str) -> str:
    """Text with its Markdown characters escaped, so a title cannot break the table."""
    return re.sub(r"([\\|*_\[\]`<>])", r"\\\1", " ".join(text.split()))


def shown_title(paper: Paper) -> str:
    return plain(paper.full_title or paper.title)


def linked(paper: Paper) -> str:
    return f"[{shown_title(paper)}]({paper.link})" if paper.link else shown_title(paper)


def heading(search: Search) -> str:
    """What the search looked for, and how many papers it found."""
    args, result = search.arguments, search.result
    topics = ", ".join(f"*{plain(t)}*" for t in args.get("topics", []))
    if "description" in args:
        what = f"by meaning, \"{plain(args['description'])}\""
    elif search.tool.startswith("search_by_abstract"):
        what = "similar to your abstract" + (f", on any of {topics}" if topics else "")
    else:
        what = ("all of " if search.tool.startswith("search_all_topics") else "any of ") + topics
    if args.get("excluding"):
        what += ", filtering out " + ", ".join(f"*{plain(t)}*" for t in args["excluding"])
    if result.mode_used != "topics":
        found = f"the {len(result.results)} nearest papers"
    else:
        found = f"{result.papers_kept} paper{'' if result.papers_kept == 1 else 's'}"
    if search.loosened_from:
        found += f", {search.loosened_from.result.papers_kept} with all of the topics"
    return f"{what} · {found}"


def carried(paper: Paper, wanted: list[str]) -> list[str]:
    """The searched topics the paper is labelled with."""
    labels = {name_key(t) for t in paper.topics_strong + paper.topics_soft}
    return [t for t in wanted if name_key(t) in labels]


def strongest(paper: Paper) -> list[tuple[str, float]]:
    """The topics in common with their shares, strongest first, without the small ones."""
    return [(t, share) for t, share in paper.shared if share >= MIN_SHARE] or paper.shared[:1]


def table(search: Search) -> str:
    """The papers of a search. The searched topics get a column only when the search had topics."""
    wanted = search.arguments.get("topics", [])
    head = ["Paper"] + (["Topics you searched for"] if wanted else []) + ["Strongest topics in common"]
    rows = [head, ["---"] * len(head)]
    for paper in search.result.results:
        searched = [", ".join(plain(t) for t in carried(paper, wanted))] if wanted else []
        rows.append([linked(paper), *searched, ", ".join(f"{plain(t)} {share:.0%}" for t, share in strongest(paper))])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def search_details(searches: list[Search], verification: Verification | None) -> str:
    if not searches:
        return "No search was run."
    parts = []
    for n, search in enumerate(searches):
        parts.append(f"**Search {n + 1}:** {heading(search)}")
        if search.result.results:
            parts.append(table(search))
        left_out = verification.skipped.get(n, []) if verification else []
        if left_out:
            parts.append("Filtered out after reading the abstract:\n\n"
                         + "\n".join(f"- {linked(paper)} (about {plain(subject)})" for paper, subject in left_out))
        unchecked = [p for p in search.result.results if verification and p.id in verification.unchecked]
        if unchecked:
            parts.append("Not checked for what you excluded, because the check failed:\n\n"
                         + "\n".join(f"- {linked(p)}" for p in unchecked))
    if any(search.result.results for search in searches):
        parts.append(PERCENTAGES)
    return "\n\n".join(parts)
