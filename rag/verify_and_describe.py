"""Verify and describe: read the papers the answer shows, leave out those that include a subject the user excluded,
and write one plain sentence for each paper kept.

    verification = verify_and_describe(request, subjects, tools, llm, excluded_topics)
    verification.sentences    # {paper id: sentence}
    verification.skipped      # {search index: [(paper, subject), ...]}
    verification.unchecked    # ids of papers kept because their check failed

Topic filters do most of the excluding inside the searches; this step catches what a topic could not express.
Only the search the answer shows is read. The step checks the subjects it is given and decides nothing else
about the request.

Rounds, when the user excluded something:
    first round    FIRST_BATCH papers
    each refill    the papers still missing plus EXTRA, further down the search's kept list, at most MAX_BATCH
    stop           K papers kept, no more papers, or ROUNDS rounds
Without excluded subjects, the papers already found only get their sentences.

A cut-off or unreadable reply is asked for once more. If it fails again, its papers are kept and marked
unchecked: a paper that could not be checked is never hidden.
"""

import time
from dataclasses import dataclass, field

from rag.llm import LLM, LLMError
from rag.search import Paper
from rag.summaries import parse_json, sentence_problem
from rag.tools import K, Tools, final_search

FIRST_BATCH = 8  # papers checked in the first round when the user excluded something
EXTRA = 2  # a refill round checks the papers still missing plus this many
MAX_BATCH = 10  # papers in one call at most
ROUNDS = 3
ABSTRACT_CHARS = 1000  # of each abstract shown to the model (about 250 tokens)
TOKENS_PER_PAPER = 100  # written tokens allowed per paper (a sentence is about 50), plus BASE_TOKENS
BASE_TOKENS = 300

PROMPT = """\
You check and describe papers that a search of a database of biomedical papers found for a person's request.
For each paper:
1. Decide from its title and abstract whether the paper studies a subject the user excluded, wholly or in part. A paper studies the excluded subject if it reports results about it, or if the subject is part of what the paper investigates or proposes. A subject that is only mentioned does not count. Judge only the excluded subjects, not whether the paper fits the rest of the request.
2. If it does not study an excluded subject, write one sentence for the person who searched: what the paper studies and how that relates to the request, based only on its abstract. Use plain words, not the background topic names. Do not give medical advice, do not judge the paper's quality, and do not say whether the paper fits the request.
Reply with one JSON object and nothing else, keyed by paper number. "excluded" is the excluded subject the paper studies, written exactly as given, or null:
{"1": {"excluded": null, "sentence": "..."}, "2": {"excluded": "surgery"}}\
"""


@dataclass
class Call:
    """One call of this step (with its retry, if there was one), for the trace."""
    papers: int
    skipped: int = 0
    problems: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    cut_off: bool = False
    retried: bool = False  # the first reply was cut off or unreadable and was asked for again
    failed: bool = False  # no usable reply: every paper of the call was kept without a sentence


@dataclass
class Verification:
    subjects: list[str]
    sentences: dict[str, str] = field(default_factory=dict)
    skipped: dict[int, list[tuple[Paper, str]]] = field(default_factory=dict)
    unchecked: set[str] = field(default_factory=set)
    calls: list[Call] = field(default_factory=list)


def user_message(request: str, subjects: list[str], numbered: dict[str, Paper], abstracts: dict[str, str]) -> str:
    parts = [f"Request: {request}", f"Excluded by the user: {', '.join(subjects) or 'nothing'}"]
    for n, paper in numbered.items():
        abstract = " ".join(abstracts.get(paper.id, "").split())[:ABSTRACT_CHARS] or "(no abstract)"
        parts.append(f"[{n}] {paper.title}\nAbstract: {abstract}\nBackground: {paper.explanation}")
    return "\n\n".join(parts)


def read_reply(text: str, subjects: list[str], numbered: dict[str, Paper], excluded_topics: list[str],
               call: Call) -> tuple[dict[str, str | None], dict[str, str]] | None:
    """The verdicts and sentences of a reply, or None when it is not one JSON object."""
    data = parse_json(text)
    if not isinstance(data, dict):
        return None
    data = {str(key).strip().strip("[]"): entry for key, entry in data.items()}
    by_name = {s.lower(): s for s in subjects}
    verdicts, sentences = {}, {}
    for key, paper in numbered.items():
        entry = data.get(key)
        if isinstance(entry, str):  # a bare sentence: no verdict given
            entry = {"excluded": None, "sentence": entry}
        if not isinstance(entry, dict):
            call.problems.append(f"{key}: no answer (kept)")
            verdicts[paper.id] = None
            continue
        excluded = entry.get("excluded")
        if isinstance(excluded, str) and excluded.strip() and excluded.strip().lower() != "null":
            subject = by_name.get(excluded.strip().lower())
            if subject:
                verdicts[paper.id] = subject
                call.skipped += 1
                continue
            call.problems.append(f"{key}: excluded {excluded!r} is not one of the subjects (kept)")
        verdicts[paper.id] = None
        problem = sentence_problem(entry.get("sentence"), excluded_topics)
        if problem:
            call.problems.append(f"{key}: {problem}")
        else:
            sentences[paper.id] = " ".join(entry["sentence"].split())
    return verdicts, sentences


def check_papers(request: str, subjects: list[str], papers: list[Paper], abstracts: dict[str, str],
                 excluded_topics: list[str], llm: LLM) -> tuple[Call, dict[str, str | None], dict[str, str]]:
    """One model call for a batch of papers.

    Returns:
        the call, for the trace
        a verdict per paper id: the excluded subject it studies, or None to keep it
        the sentences of the kept papers that pass the checks

    A cut-off reply is asked for again with twice the token cap, an unreadable one with the same cap. A failed
    call is not retried here: the LLM client already retries.
    """
    numbered = {str(n): p for n, p in enumerate(papers, start=1)}
    keep_all = {p.id: None for p in papers}
    messages = [{"role": "system", "content": PROMPT},
                {"role": "user", "content": user_message(request, subjects, numbered, abstracts)}]
    call = Call(len(papers))
    max_tokens = BASE_TOKENS + TOKENS_PER_PAPER * len(papers)
    for attempt in (1, 2):
        try:
            reply = llm.chat(messages, max_tokens=max_tokens)
        except LLMError as exc:
            call.problems.append(f"the model call failed: {exc}")
            call.failed = True
            return call, keep_all, {}
        call.prompt_tokens += reply.prompt_tokens
        call.completion_tokens += reply.completion_tokens
        call.seconds = round(call.seconds + reply.seconds, 2)
        call.cut_off = reply.cut_off
        if reply.cut_off:  # a half-written JSON object: nothing in it can be trusted to be complete
            call.problems.append("the reply was cut off at the token cap")
            max_tokens *= 2
        else:
            read = read_reply(reply.text or "", subjects, numbered, excluded_topics, call)
            if read is not None:
                return call, *read
            call.problems.append("the reply is not one JSON object")
        call.retried = attempt == 1
    call.failed = True
    return call, keep_all, {}


def verify_and_describe(request: str, subjects: list[str], tools: Tools, llm: LLM, excluded_topics: list[str],
                        k: int = K) -> Verification:
    """Check the papers of the search the answer shows and keep the first k not left out, in search order.

    Changes that search's results in place.
    """
    verification = Verification(subjects)
    search = final_search(tools.searches)
    if search is None or not search.result.results:
        return verification
    verdicts: dict[str, str | None] = {}
    pool = search.result.results + search.result.more  # the papers shown, then the further ones the search kept
    batch = FIRST_BATCH if subjects else len(search.result.results)
    for _ in range(ROUNDS):
        new = [p for p in pool if p.id not in verdicts][:batch]
        if not new:
            break
        started = time.perf_counter()
        call, found, sentences = check_papers(request, subjects, new, tools.abstracts([p.id for p in new]),
                                              excluded_topics, llm)
        call.seconds = call.seconds or round(time.perf_counter() - started, 2)
        verification.calls.append(call)
        verdicts |= found
        verification.sentences |= sentences
        if call.failed and subjects:
            verification.unchecked |= {p.id for p in new}
        missing = k - sum(1 for p in pool if p.id in verdicts and verdicts[p.id] is None)
        # without subjects nothing is left out; a call that failed twice would most likely fail again
        if not subjects or call.failed or missing <= 0:
            break
        batch = min(missing + EXTRA, MAX_BATCH)

    # the first k papers that were checked and kept, in search order
    search.result.results = [p for p in pool if p.id in verdicts and verdicts[p.id] is None][:k]
    skipped = [(p, verdicts[p.id]) for p in pool if verdicts.get(p.id)]
    if skipped:
        verification.skipped[tools.searches.index(search)] = skipped
    return verification


def papers_left(verification: Verification, tools: Tools) -> list[Paper]:
    """The papers of the shown search that are neither shown nor left out yet."""
    search = final_search(tools.searches)
    if search is None:
        return []
    left_out = {p.id for p, _ in verification.skipped.get(tools.searches.index(search), [])}
    seen = left_out | {p.id for p in search.result.results}
    return [p for p in search.result.more if p.id not in seen]


def describe_more(request: str, verification: Verification, tools: Tools, llm: LLM, excluded_topics: list[str],
                  n: int = K) -> Call | None:
    """Check and describe the next n papers and add them to the shown search.

    Returns the model call; None if the papers were already described, so no call was made.
    """
    batch = papers_left(verification, tools)[:n]
    new = [p for p in batch if p.id not in verification.sentences]
    call, verdicts = None, {}
    if new:
        call, verdicts, sentences = check_papers(request, verification.subjects, new,
                                                 tools.abstracts([p.id for p in new]), excluded_topics, llm)
        verification.calls.append(call)
        verification.sentences |= sentences
        if call.failed and verification.subjects:
            verification.unchecked |= {p.id for p in new}
    search = final_search(tools.searches)
    skipped = [(p, verdicts[p.id]) for p in batch if verdicts.get(p.id)]
    if skipped:
        verification.skipped.setdefault(tools.searches.index(search), []).extend(skipped)
    search.result.results = search.result.results + [p for p in batch if not verdicts.get(p.id)]
    return call


def result_lines(verification: Verification, skipped: list[tuple[Paper, str]], shown: list[Paper],
                 found: int = 0) -> list[str]:
    """What users see under the search for the excluded subjects: one line per subject, no counts or titles.

    When every checked paper was left out, one line says how many were checked, and whether the search found more
    (found: the papers the search passed).
    """
    if not verification.subjects:
        return []
    left_out = {s for _, s in skipped}
    if skipped and not shown:
        about = " or ".join(s for s in verification.subjects if s in left_out)
        if found > len(skipped):
            return [f"The {len(skipped)} closest papers were all about {about}. The others were not checked."]
        return [f"All papers found were about {about}."]
    unchecked = [p for p in shown if p.id in verification.unchecked]
    lines = [f"Papers about {s} were filtered out." if s in left_out else f"No paper here is about {s}."
             for s in verification.subjects if s in left_out or not unchecked]
    if unchecked:
        which = "These papers were" if len(unchecked) == len(shown) else "Some of these papers were"
        lines.append(f"{which} not checked for {', '.join(verification.subjects)}: the check failed.")
    return lines


def details_lines(verification: Verification, skipped: list[tuple[Paper, str]], shown: list[Paper]) -> list[str]:
    """The same for the details view: the papers left out and those not checked, with counts, titles and links."""
    lines = []
    if skipped:
        lines.append(f"Left out ({len(skipped)}):\n" + "\n".join(f"- {p.title} ({p.link or p.id}): {s}"
                                                                for p, s in skipped))
    unchecked = [p for p in shown if p.id in verification.unchecked]
    if unchecked:
        lines.append(f"Not checked, the check failed ({len(unchecked)}):\n"
                     + "\n".join(f"- {p.title} ({p.link or p.id})" for p in unchecked))
    return lines
