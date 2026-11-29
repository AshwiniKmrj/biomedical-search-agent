"""One plain sentence per shown paper, written by the model from the paper's abstract.

    papers = shown_papers(tools.searches)
    result = write_sentences(request, papers, tools.abstracts(ids), excluded_topics(tools.searches), llm)
    result.by_id    # {paper id: sentence}; papers whose sentence failed a check are missing
    result.dropped  # why sentences were dropped, for the trace

The model sees the request, the topics the user excluded, and each paper's title, abstract and computed
explanation line (background only). It answers with one JSON object keyed by paper number. Code checks every
sentence and drops the ones that fail, so a bad reply means fewer sentences, never a broken answer. The computed
explanation stays the ground truth; users see these sentences instead of topic labels.
"""

import json
from dataclasses import dataclass, field

from rag.llm import LLM, LLMError
from rag.search import Paper
from rag.tools import Search

MAX_PAPERS = 5  # sentences are written for at most this many papers
ABSTRACT_CHARS = 1500  # of each abstract shown to the model (about 375 tokens)
MAX_SENTENCE = 300  # characters; a longer sentence is dropped
SUMMARY_TOKENS = 400  # written tokens for the whole reply (about 50 per sentence plus the JSON)

PROMPT = """\
You write one sentence for each paper below, for a person who searched a database of biomedical papers. The \
sentence says what the paper studies and how that relates to the request, based only on its abstract.
- Use plain words. Do not use the background topic names.
- Do not give medical advice and do not judge the paper's quality.
- Do not describe a paper as being about a subject the user excluded.
- Do not say whether the paper fits the request or should be excluded.
Reply with one JSON object and nothing else, keyed by the paper numbers: {"1": "...", "2": "..."}\
"""


@dataclass
class Sentences:
    by_id: dict[str, str] = field(default_factory=dict)
    dropped: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    cut_off: bool = False


def shown_papers(searches: list[Search]) -> list[Paper]:
    """The papers to write sentences for: the last search's first (where the agent ended up), then earlier
    searches' papers; each paper once, at most MAX_PAPERS."""
    seen, papers = set(), []
    for search in reversed(searches):
        for paper in search.result.results:
            if paper.id not in seen:
                seen.add(paper.id)
                papers.append(paper)
    return papers[:MAX_PAPERS]


def excluded_topics(searches: list[Search]) -> list[str]:
    """Every topic excluded in any search of the request."""
    return list(dict.fromkeys(t for s in searches for t in s.arguments.get("excluding", [])))


def user_message(request: str, numbered: dict[str, Paper], abstracts: dict[str, str], excluded: list[str]) -> str:
    parts = [f"Request: {request}", f"Excluded by the user: {', '.join(excluded) or 'nothing'}"]
    for n, paper in numbered.items():
        abstract = " ".join(abstracts.get(paper.id, "").split())[:ABSTRACT_CHARS] or "(no abstract)"
        parts.append(f"[{n}] {paper.title}\nAbstract: {abstract}\nBackground: {paper.explanation}")
    return "\n\n".join(parts)


def parse_json(text: str):
    """The JSON object in a reply, also when wrapped in a code fence or a few words; None if there is none."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def check_reply(text: str, numbered: dict[str, Paper], excluded: list[str]) -> tuple[dict[str, str], list[str]]:
    """The sentences that pass every check, by paper id, and why the others were dropped."""
    data = parse_json(text)
    if not isinstance(data, dict):
        return {}, ["the reply is not one JSON object"]
    by_id, dropped = {}, []
    for key, sentence in data.items():
        key = str(key).strip().strip("[]")
        paper = numbered.get(key)
        if paper is None:
            dropped.append(f"{key}: not a shown paper")
            continue
        if not isinstance(sentence, str) or not sentence.strip():
            dropped.append(f"{key}: empty")
            continue
        sentence = " ".join(sentence.split())
        if len(sentence) > MAX_SENTENCE:
            dropped.append(f"{key}: {len(sentence)} characters, at most {MAX_SENTENCE}")
            continue
        named = [t for t in excluded if t.lower() in sentence.lower()]
        if named:
            dropped.append(f"{key}: names an excluded topic ({', '.join(named)})")
            continue
        by_id[paper.id] = sentence
    answered = {str(k).strip().strip("[]") for k in data}
    dropped += [f"{key}: no sentence written" for key in numbered if key not in answered]
    return by_id, dropped


def write_sentences(request: str, papers: list[Paper], abstracts: dict[str, str], excluded: list[str],
                    llm: LLM) -> Sentences:
    """One model call for all papers. A failed or cut-off call gives no sentences: the answer then shows the papers
    without them, as before this step existed."""
    numbered = {str(n): p for n, p in enumerate(papers[:MAX_PAPERS], start=1)}
    messages = [{"role": "system", "content": PROMPT},
                {"role": "user", "content": user_message(request, numbered, abstracts, excluded)}]
    try:
        reply = llm.chat(messages, max_tokens=SUMMARY_TOKENS)
    except LLMError as exc:
        return Sentences(dropped=[f"the model call failed: {exc}"])
    result = Sentences(prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens,
                       seconds=reply.seconds, cut_off=reply.cut_off)
    if reply.cut_off:  # a half-written JSON object: nothing in it can be trusted to be complete
        result.dropped = ["the reply was cut off at the token cap"]
        return result
    result.by_id, result.dropped = check_reply(reply.text or "", numbered, excluded)
    return result
