"""The agent's tools: one tool per decision.

    tools = Tools(searcher)
    topics_text = tools.start(request)          # fixed first step: embed the request; for a pasted abstract, list
                                                # its strongest topics
    output = tools.run(name, arguments_json)    # one tool call; always returns text, errors included

Topic tools keep the papers that carry the wanted topics (strong or soft), rank them by similarity to the
request, then boost papers that carry the wanted topics. Each tool takes only lists of topic names or one text,
and every argument is checked before a query runs.
"""

import json
from dataclasses import dataclass, replace

from rag.db import as_array
from rag.search import Paper, SearchResult, Searcher

K = 5  # papers per search shown to the model and the user
POOL = 28  # papers each search keeps: the K shown and further ones, for the checks of verify_and_describe
LONG_REQUEST = 80  # words; a longer request contains pasted text (an abstract)
TOP_TOPICS = 5  # detected topics shown to the agent
CLOSEST = 5  # topic names find_topics answers with
MAX_PHRASE = 200  # characters of a find_topics phrase
LOOKUP = "find_topics"  # the one tool that is a lookup, not a search: it finds no papers and is not counted
MAX_OUTPUT = 4000  # characters of tool output; the rest is cut
MAX_DESCRIPTION = 500  # characters
SHOWN_NOTE = "(These papers are shown to the user automatically. Do not repeat them in your answer.)"
REPEATED = "repeated search:"  # start of the reply to a search that was already run; not an error, not a search
# last line of a find_topics answer
NO_TOPIC_HINT = ("Hint: To search for a part, use a name only if it means that part. To exclude a part, list every name that "
                 "is about the excluded subject, wholly or in part, and no name about a different subject, even a "
                 "similar one. If none fits, leave the part out of the search and say so.")
# last line of the error for a search without an exclusion after a search with one
KEEP_EXCLUSION_HINT = ("Hint: Every search after a search with an exclusion must also exclude: use a tool whose name ends "
                       "in _excluding.")
# last line of the error for a name that did not come from a lookup
LOOKUP_FIRST_HINT = ("Hint: Look up each part of the request with find_topics first, and use the names exactly as it "
                     "returns them.")

# last sentence of the topic tools' descriptions
NOT_ABSTRACT = "Not for a pasted abstract: use a search_by_abstract tool."

TOPIC_NAME = {"type": "string",
              "description": "a topic name, exactly as find_topics returned it, or a detected topic of a pasted abstract"}


def topic_list(low: int, high: int, what: str) -> dict:
    return {"type": "array", "items": TOPIC_NAME, "minItems": low, "maxItems": high, "description": what}


def tool(name: str, description: str, properties: dict) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": list(properties)}}}


SCHEMAS = [
    tool(LOOKUP,
         "Look up the topic names for one part of the request. Call it for each part before searching by topics. "
         "Pass that part with two or three similar words or medical terms for the same subject, separated by commas "
         "(\"eczema, dermatitis, skin inflammation\", not \"eczema\"). This is a lookup, not a search: it finds no papers and does not count as a search.",
         {"phrase": {"type": "string", "maxLength": MAX_PHRASE, "description": "the part of the request and similar "
                     "words, separated by commas"}}),
    tool("search_all_topics",
         "Find papers that carry every one of the given topics (AND), ranked by similarity to the user's request. "
         "Use for a request on one subject, or on two or three subjects together (\"bone health and nutrition\"). " + NOT_ABSTRACT,
         {"topics": topic_list(1, 3, "1 to 3 topics; every paper must carry all of them")}),
    tool("search_all_topics_excluding",
         "Like search_all_topics, but papers carrying any of the excluded topics are left out. Use when the user "
         "excludes a subject (\"migraine and anxiety, but not caffeine\"). " + NOT_ABSTRACT,
         {"topics": topic_list(1, 3, "1 to 3 topics; every paper must carry all of them"),
          "excluding": topic_list(1, 3, "1 to 3 topics no paper may carry")}),
    tool("search_any_topic",
         "Find papers that carry at least one of the given topics (OR), ranked by similarity to the user's request. "
         "Use when the user accepts either subject (\"pregnancy or neonatal care\"), or when search_all_topics "
         "found too few papers. " + NOT_ABSTRACT,
         {"topics": topic_list(2, 5, "2 to 5 topics; every paper must carry at least one")}),
    tool("search_any_topic_excluding",
         "Like search_any_topic, but papers carrying any of the excluded topics are left out. Use when the user "
         "accepts either subject but excludes one (\"psoriasis or gout, but not vaccines\"). " + NOT_ABSTRACT,
         {"topics": topic_list(2, 5, "2 to 5 topics; every paper must carry at least one"),
          "excluding": topic_list(1, 3, "1 to 3 topics no paper may carry")}),
    tool("search_by_abstract",
         "Find papers similar in meaning to an abstract the user pasted. Use when the user pastes an abstract and "
         "sets no topic condition. Takes no arguments: the pasted abstract is taken from the request.",
         {}),
    tool("search_by_abstract_with_topics",
         "Find papers similar to a pasted abstract that also carry at least one of the given topics. Use only "
         "when the user names a subject the papers must be about, or asks for papers on the same subject only: pass the "
         "topics of that subject, or the abstract's detected topics. A request for similar papers alone is not enough: "
         "use search_by_abstract. The pasted abstract is taken from the request; do not copy it.",
         {"topics": topic_list(1, 5, "1 to 5 topics; every paper must carry at least one")}),
    tool("search_by_abstract_with_topics_excluding",
         "Like search_by_abstract_with_topics, but papers carrying any of the excluded topics are left out. Use only when "
         "the user also names a subject the papers must be about.",
         {"topics": topic_list(1, 5, "1 to 5 topics; every paper must carry at least one"),
          "excluding": topic_list(1, 3, "1 to 3 topics no paper may carry")}),
    tool("search_by_abstract_excluding",
         "Find papers similar to a pasted abstract, leaving out papers that carry any of the excluded topics. Use "
         "when the user pastes an abstract and excludes a subject (\"papers like this one, but not about "
         "children\"). The pasted abstract is taken from the request; do not copy it.",
         {"excluding": topic_list(1, 3, "1 to 3 topics no paper may carry")}),
    tool("search_by_description",
         "Find papers by meaning only, without topics. Use when no topic that find_topics returns fits the "
         "request. Also use when a topic search found too few papers, or papers that do not "
         "match what the user asked to find. This search cannot exclude subjects. Pass the subject of the request, "
         "without words like "
         "\"find me papers on\". Do not include subjects the user wants excluded: this search would find them, "
         "not avoid them.",
         {"description": {"type": "string", "maxLength": MAX_DESCRIPTION, "description": "what the papers are about"}}),
]
NAMES = [s["function"]["name"] for s in SCHEMAS]
PARAMETERS = {s["function"]["name"]: s["function"]["parameters"] for s in SCHEMAS}


def check_arguments(schema: dict, args) -> list[str]:
    """Problems with the arguments of one call, as short sentences the model can act on; empty if they fit.

    Checks what the schemas use: required arguments, no unknown names, non-empty strings with a length cap, and
    lists of non-empty strings with a size range.
    """
    if not isinstance(args, dict):
        return ["arguments must be a JSON object"]
    props = schema["properties"]
    problems = [f"missing argument '{n}'" for n in schema.get("required", []) if n not in args]
    for name, value in args.items():
        spec = props.get(name)
        if spec is None:
            problems.append(f"unknown argument '{name}' (this tool takes: {', '.join(props)})")
        elif spec["type"] == "string":
            if not isinstance(value, str) or not value.strip():
                problems.append(f"'{name}' must be a non-empty string")
            elif len(value) > spec["maxLength"]:
                problems.append(f"'{name}' is {len(value)} characters; at most {spec['maxLength']}")
        elif spec["type"] == "array":
            if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
                problems.append(f"'{name}' must be a list of topic names, like [\"Bone Health\"]")
            elif not spec["minItems"] <= len(value) <= spec["maxItems"]:
                problems.append(f"'{name}' needs {spec['minItems']} to {spec['maxItems']} names, got {len(value)}")
    return problems


@dataclass
class Search:
    """One successful search of a request, kept for the answer's paper lists.

    loosened_from: for an "any topic" search, the "all topics" search it loosened; that search's papers come first.
    """
    tool: str
    arguments: dict
    result: SearchResult
    loosened_from: "Search | None" = None


# an "any topic" search after the "all topics" search with the same topics and exclusions loosens it
LOOSENS = {"search_any_topic": "search_all_topics", "search_any_topic_excluding": "search_all_topics_excluding"}


def merged(strict: SearchResult, loose: SearchResult, k: int) -> SearchResult:
    """The papers of the strict search first, then the loose search's other papers: k shown, the rest kept."""
    first = strict.results + strict.more
    ids = {p.id for p in first}
    papers = (first + [p for p in loose.results + loose.more if p.id not in ids])[:POOL]
    return replace(loose, results=papers[:k], more=papers[k:])


@dataclass
class Change:
    """One change to a topic search that found no papers: the search it becomes, for the user to choose."""
    label: str  # what the user is shown, without the paper count
    tool: str
    arguments: dict


def changes(tool: str, args: dict) -> list[Change]:
    """The changes to a topic search with more than one condition: drop one wanted topic (of an "all of" search
    with two or more), drop one excluded topic, or ask for any of the topics instead of all of them."""
    if tool not in LOOSENS and tool not in LOOSENS.values():  # not a topic search with these arguments
        return []
    topics, excluding = list(args.get("topics", [])), list(args.get("excluding", []))
    all_of = tool.startswith("search_all_topics")
    found = []
    if all_of and len(topics) > 1:
        for t in topics:
            rest = [x for x in topics if x != t]
            found.append(Change(f"Only {' and '.join(rest)}", tool, {**args, "topics": rest}))
    for e in excluding:
        rest = [x for x in excluding if x != e]
        plain = tool.removesuffix("_excluding")
        found.append(Change(f"Allow {e}", tool if rest else plain,
                            {"topics": topics, "excluding": rest} if rest else {"topics": topics}))
    if all_of and len(topics) > 1:
        found.append(Change(" or ".join(topics), tool.replace("all_topics", "any_topic"), dict(args)))
    return found


def final_search(searches: list[Search]) -> Search | None:
    """The search the answer shows: the last one that found papers, else the last one; None without searches."""
    with_papers = [s for s in searches if s.result.results]
    return (with_papers or searches or [None])[-1]


class Tools:
    def __init__(self, searcher: Searcher, k: int = K) -> None:
        self.searcher = searcher
        self.k = k
        self.more = max(0, POOL - k)  # further papers each search keeps after the k shown
        self.request_vector = None
        self.searches: list[Search] = []
        self.shown: set[str] = set()  # topic names the model may use in this request (looked up), lower case
        self.excluded = False  # a search of this request has used an exclusion
        self.pasted = False  # the request contains pasted text

    def show(self, names) -> None:
        self.shown |= {name_key(n) for n in names}

    def not_shown(self, args: dict) -> list[str]:
        """Problems for topic names in a call that did not come from a lookup, one line per argument."""
        source = "a find_topics answer or the detected topics" if self.pasted else "a find_topics answer"
        return [f"in {arg}: not from {source}: "
                + ", ".join(repr(n) for n in unseen)
                for arg in ("topics", "excluding")
                if (unseen := [n for n in args.get(arg, []) if name_key(n) not in self.shown])]

    # ----- fixed first step -----
    def start(self, request: str) -> str:
        """Embed the request for the topic tools. For a pasted abstract, list its strongest topics for the first
        message and allow their names in searches; otherwise return "" (topic names come from find_topics).

        Each line has a topic name and its description, strongest first. No values or levels are shown.
        """
        if not request.strip():
            raise ValueError("the request is empty")
        vector = as_array(self.searcher.embed(request))
        self.request_vector = vector
        self.searches = []
        values ={t: float(vector[ds].max()) for t, ds in self.searcher.dims_of.items()}
        top = sorted(values, key=values.get, reverse=True)[:TOP_TOPICS]
        self.shown = set()
        self.excluded = False
        self.pasted = len(request.split()) > LONG_REQUEST
        if not self.pasted:
            return ""
        self.show(top)
        return "Topics detected in the request, strongest first:\n" + self.described(top)

    def described(self, names: list[str]) -> str:
        """One line per topic: its name, then its one-sentence description when there is one."""
        return "\n".join(f"- {n}: {self.searcher.short_of[n]}" if self.searcher.short_of.get(n) else f"- {n}"
                         for n in names)

    # ----- one call -----
    def run(self, name: str, arguments: str) -> str:
        """Run one tool call. Every problem comes back as text starting with 'error:', so the model can correct it."""
        if name not in PARAMETERS:
            return f"error: unknown tool '{name}'. Tools: {', '.join(NAMES)}"
        try:
            args = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError as exc:
            return f"error: the arguments are not valid JSON ({exc.msg}); send one JSON object"
        problems = check_arguments(PARAMETERS[name], args)
        if problems:
            return "error: " + "; ".join(problems)
        if name == LOOKUP:  # not kept in self.searches: it finds no papers
            return self.find_topics(args["phrase"])
        unseen = self.not_shown(args)
        if unseen:
            return "error: " + "\n".join(unseen) + f"\n{LOOKUP_FIRST_HINT}"
        if name.startswith("search_by_abstract") and not self.pasted:
            return f"error: {name} is for a pasted abstract, and this request contains none. Use another tool."
        if self.excluded and "excluding" not in PARAMETERS[name]["properties"]:
            return (f"error: {name} has no exclusion, and an earlier search of this request used one\n"
                    f"{KEEP_EXCLUSION_HINT}")
        earlier = next((s for s in self.searches if same_search(s.tool, s.arguments, name, args)), None)
        if earlier:  # the same tool with the same topics or text, in any order: running it again cannot help
            return f"{REPEATED} this search was already run ({search_label(earlier)}). Change the condition, or answer."
        try:
            result = getattr(self, f"_{name}")(**args)
        except ValueError as exc:  # a topic both wanted and excluded
            return f"error: {exc}"
        strict = self.loosened(name, args)
        if strict:
            head = result.note.split("; shown:")[0]  # "N papers pass (any of: ...)"
            result = merged(strict.result, result, self.k)
            first = len(strict.result.results)
            result.note = (f"{head}; loosened from search {self.searches.index(strict) + 1}: "
                           f"{strict.result.papers_kept} of them pass all of the topics; shown: those {first} first, "
                           f"then {len(result.results) - first} of the rest, alternating between the topics")
            if len(result.results) < self.k:
                result.note += f"; only {len(result.results)} of the {self.k} asked for"
        self.searches.append(Search(name, args, result, loosened_from=strict))
        self.excluded = self.excluded or bool(args.get("excluding"))
        output = cut(format_result(name, result))
        # a reminder right where the model writes next is followed more reliably than one in the system prompt
        return f"{output}\n{SHOWN_NOTE}" if result.results else output

    def count(self, name: str, args: dict) -> int:
        """How many papers a topic search would pass, without running it."""
        topics, excluding = args.get("topics", []), args.get("excluding", [])
        wanted = {"all_of": topics} if name.startswith("search_all_topics") else {"any_of": topics}
        return self.searcher.count_papers(**wanted, none_of=excluding)

    def drop_exclusion_rule(self) -> None:
        """The user chose to search without any exclusion: later searches no longer need one."""
        self.excluded = False

    def loosened(self, name: str, args: dict) -> Search | None:
        """The latest "all topics" search that this "any topic" call loosens: same topics, same exclusions."""
        strict_tool = LOOSENS.get(name)
        return next((s for s in reversed(self.searches)
                     if strict_tool and same_search(s.tool, s.arguments, strict_tool, args)), None)

    # ----- the tools -----
    def find_topics(self, phrase: str) -> str:
        names = self.searcher.closest_topics(phrase, CLOSEST)
        self.show(names)
        if not names:
            return f"No topic names found for {phrase!r}.\n{NO_TOPIC_HINT}"
        return f"Closest topics to {phrase!r}, closest first:\n" + self.described(names) + f"\n{NO_TOPIC_HINT}"

    # Each search shows self.k papers and keeps self.more further ones in the same ranking.
    def _topics(self, **condition) -> SearchResult:
        return self.searcher.topic_search(self._request(), k=self.k, more=self.more, **condition)

    def _search_all_topics(self, topics):
        return self._topics(all_of=topics)

    def _search_all_topics_excluding(self, topics, excluding):
        return self._topics(all_of=topics, none_of=excluding)

    def _search_any_topic(self, topics):
        return self._topics(any_of=topics, balanced=True)

    def _search_any_topic_excluding(self, topics, excluding):
        return self._topics(any_of=topics, none_of=excluding, balanced=True)

    # The pasted abstract is the request, already embedded by start(), so the model does not copy it into the call.
    def _search_by_abstract(self):
        return self.searcher.nearest_papers(self._request(), k=self.k, more=self.more, other="abstract")

    def _search_by_abstract_with_topics(self, topics):
        return self._topics(any_of=topics, other="abstract")

    def _search_by_abstract_with_topics_excluding(self, topics, excluding):
        return self._topics(any_of=topics, none_of=excluding, other="abstract")

    def _search_by_abstract_excluding(self, excluding):
        return self._topics(none_of=excluding, other="abstract")

    def _request(self):
        if self.request_vector is None:
            raise RuntimeError("start(request) must run before a search")
        return self.request_vector

    def _search_by_description(self, description):
        return self.searcher.nearest_papers(self.searcher.embed(description), k=self.k, more=self.more)

    # ----- for the answer -----
    def abstracts(self, ids: list[str]) -> dict[str, str]:
        return self.searcher.abstracts(ids)


def format_result(name: str, result: SearchResult) -> str:
    """Compact text for the model: what was searched, then one line per paper (no abstracts)."""
    head = result.note if result.mode_used == "topics" else f"searched all {result.papers_kept} papers by meaning"
    if not result.results:
        return f"{name}: {head}. No papers found."
    return f"{name}: {head}.\n" + "\n".join(paper_line(n, p) for n, p in enumerate(result.results, start=1))


def paper_line(n: int, p: Paper) -> str:
    topics = f"strong: {', '.join(p.topics_strong) or '-'}; soft: {', '.join(p.topics_soft) or '-'}"
    return f"{n}. {p.title} | {p.link or p.id} | score {p.score:.3f} | {topics} | {p.explanation}"


def name_key(name: str) -> str:
    return " ".join(name.split()).lower()


def same_search(tool_a: str, args_a: dict, tool_b: str, args_b: dict) -> bool:
    """Same tool and same arguments, ignoring the order of topics, case and spacing."""
    def norm(args: dict) -> dict:
        return {k: sorted(" ".join(v.split()).lower() for v in val) if isinstance(val, list)
                else " ".join(val.split()).lower() for k, val in args.items()}
    return tool_a == tool_b and norm(args_a) == norm(args_b)


def search_label(search: Search) -> str:
    """One line saying what a search looked for and how many papers met it, for the answer."""
    a, r = search.arguments, search.result
    if search.tool.startswith("search_all_topics"):
        condition = "all of: " + ", ".join(a["topics"])
    elif search.tool.startswith("search_any_topic"):
        condition = "any of: " + ", ".join(a["topics"])
    elif search.tool.startswith("search_by_abstract_with_topics"):
        condition = "similar to the pasted abstract, any of: " + ", ".join(a["topics"])
    elif search.tool == "search_by_abstract":
        condition = "similar to the pasted abstract, by meaning only"
    elif search.tool == "search_by_abstract_excluding":
        condition = "similar to the pasted abstract"
    else:
        condition = f"by meaning only: \"{a['description']}\""
    if "excluding" in a:
        condition += "; none of: " + ", ".join(a["excluding"])
    if r.mode_used == "topics":
        matched = f"{r.papers_kept} {'paper' if r.papers_kept == 1 else 'papers'} matched"
    else:
        matched = f"the {len(r.results)} nearest papers"
    return f"{search.tool} ({condition}): {matched}{on_all(search)}"


def on_all(search: Search) -> str:
    """For a loosened search: how many of its papers matched all of the topics."""
    return f", {search.loosened_from.result.papers_kept} on all of them" if search.loosened_from else ""


def answer_list(search: Search) -> str:
    """The papers of one search for the details view: title, link, computed explanation line."""
    if not search.result.results:
        return "No papers."
    return "\n".join(f"{n}. {p.title}\n   {p.link or p.id}\n   {p.explanation}"
                     for n, p in enumerate(search.result.results, start=1))


def plain_label(search: Search) -> str:
    """What a search looked for, in plain words without topic names (the names are in the details view)."""
    a, r = search.arguments, search.result
    if search.tool.startswith("search_all_topics"):
        what = "papers on all of the subjects"
    elif search.tool.startswith("search_any_topic"):
        what = "papers on any of the subjects"
    elif search.tool.startswith("search_by_abstract_with_topics"):
        what = "papers similar to the pasted abstract, on the same subjects"
    elif search.tool in ("search_by_abstract", "search_by_abstract_excluding"):
        what = "papers similar to the pasted abstract"
    else:
        what = f"papers by meaning: \"{a['description']}\""
    if "excluding" in a:
        what += ", with exclusions"
    matched = f"{r.papers_kept} matched" if r.mode_used == "topics" else f"the {len(r.results)} nearest"
    return f"{what}: {matched}{on_all(search)}"


def plain_list(search: Search, sentences: dict[str, str]) -> str:
    """The papers of one search as users see them: title, link, and the model's sentence where one passed."""
    if not search.result.results:
        return "No papers."
    return "\n".join(f"{n}. {p.title}\n   {p.link or p.id}" + (f"\n   {sentences[p.id]}" if p.id in sentences else "")
                     for n, p in enumerate(search.result.results, start=1))


def cut(text: str) -> str:
    if len(text) <= MAX_OUTPUT:
        return text
    return text[:MAX_OUTPUT].rsplit("\n", 1)[0] + "\n... (cut: output limit)"
