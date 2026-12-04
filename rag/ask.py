"""Ask the agent from the command line, with the Docker database running and the LLM set in .env.

    python -m rag.ask "papers on heart and lungs but not cancer"
    python -m rag.ask "papers on heart and lungs but not cancer" --details     topic names and computed lines
    python -m rag.ask --file requests.jsonl                     every request in the file, then a summary table
    python -m rag.ask --file requests.jsonl --only id-1 id-2

AGENT in .env picks the agent: manual (the hand-written loop, the default) or langgraph; the trace records which.
One request prints the answer and a short trace. Every trace is saved as JSON in data/traces/.
With the langgraph agent, one request can pause to ask the user a question; a file runs without pauses.
A file whose name contains "test" is refused without --allow-test.
"""

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from rag.agent import DISCLAIMER, Answer, run_agent
from rag.agent_graph import GraphRun, Pause, run_graph_agent
from rag.config import DATA_DIR, PROJECT_DIR, agent_choice, verify_settings
from rag.llm import LLM, LLMError
from rag.search import Searcher
from rag.tools import LOOKUP, REPEATED, Tools

TRACES = DATA_DIR / "traces"


def print_trace(answer: Answer) -> None:
    for n, step in enumerate(answer.steps, start=1):
        if step.kind == "tool":
            flag = "  ERROR" if step.error else "  REPEATED (not run)" if step.output.startswith(REPEATED) else ""
            print(f"{n}. tool {step.tool}({step.arguments}){flag}  {step.seconds} s")
        elif step.kind in ("llm", "summary", "verify_and_describe"):
            what = {"llm": "model", "summary": f"sentences ({step.output})",
                    "verify_and_describe": f"verify and describe ({step.output})"}[step.kind]
            print(f"{n}. {what}  {step.seconds} s, {step.prompt_tokens} + {step.completion_tokens} tokens"
                  + ("  CUT OFF at the token cap" if step.cut_off else ""))
        else:
            print(f"{n}. {step.output}")
    prompt, completion = answer.tokens
    print(f"\n{answer.searches} searches, {answer.seconds} s, {prompt} prompt + {completion} completion tokens"
          + (f", stopped: {answer.stopped}" if answer.stopped else ""))


def ask_with_pauses(run: GraphRun, request: str) -> Answer:
    """Run one request; at each pause, show the question and options and read the user's choice."""
    result = run.start(request)
    while isinstance(result, Pause):
        print("\n" + result.question.replace("**", ""))  # the question is Markdown
        for n, option in enumerate(result.options, start=1):
            print(f"  {n}. {option}")
        text = ""
        while not text:
            text = input("Choose a number, or type what you want instead: ").strip()
        number = int(text) if text.isdigit() else 0
        result = run.resume(result.options[number - 1] if 1 <= number <= len(result.options) else text)
    print()
    return result


def save(answer: Answer, name: str, extra: dict | None = None) -> Path:
    TRACES.mkdir(parents=True, exist_ok=True)
    path = TRACES / f"{datetime.now():%Y%m%d-%H%M%S}-{name}.json"
    path.write_text(json.dumps(answer.to_dict() | (extra or {}), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# with one wanted topic, "all of" and "any of" find the same papers
SAME_WITH_ONE_TOPIC = {"search_all_topics": "search_any_topic",
                       "search_all_topics_excluding": "search_any_topic_excluding"}
SAME_WITH_ONE_TOPIC |= {v: k for k, v in SAME_WITH_ONE_TOPIC.items()}


def first_tool_ok(tool: str | None, arguments: str | None, expected: list) -> bool:
    """Whether the first search is one the request expects; with one wanted topic, all-of and any-of both count."""
    if tool in expected:
        return True
    topics = json.loads(arguments).get("topics", []) if arguments else []
    return len(topics) == 1 and SAME_WITH_ONE_TOPIC.get(tool) in expected


def check(answer: Answer, record: dict) -> dict:
    """Rough automatic checks against the file's expectations; reading the trace is still the real check."""
    # searches only: lookups are not searches
    used = [s for s in answer.steps if s.kind == "tool" and not s.error and s.tool != LOOKUP]
    tools_used = [s.tool for s in used]
    first = tools_used[0] if tools_used else None
    checks = {"first_tool": first, "first_tool_ok": first_tool_ok(first, used[0].arguments if used else None,
                                                                record["expect_first_tool"]),
              "lookups": sum(1 for s in answer.steps if s.kind == "tool" and s.tool == LOOKUP)}
    subject = record.get("excluded_subject")
    if subject:
        calls = [json.loads(s.arguments) for s in used if s.arguments]
        # the excluded subject must not be among the wanted topics of any search, and it must be excluded: by an
        # excluding tool, or by the paper check of the langgraph agent
        wanted = " ".join(str(c.get("topics", "")) for c in calls)
        named = re.search(rf"\b{re.escape(subject.lower())}\b", wanted.lower()) is not None  # as a whole word
        checked = any(s.kind == "verify_and_describe" and "checked for" in (s.output or "")
                      and subject.lower() in s.output.lower() for s in answer.steps)
        checks["exclusion_ok"] = (any(t.endswith("_excluding") for t in tools_used) or checked) and not named
        # the topic names used as exclusions, for reading next to the user's excluded subject
        checks["excluded"] = list(dict.fromkeys(t for c in calls for t in c.get("excluding", [])))
    return checks


def run_file(path: Path, only: list[str], runner, agent: str) -> None:
    records = [json.loads(line) for line in open(path, encoding="utf-8")]
    if only:
        records = [r for r in records if r["id"] in only]
    rows = []
    for record in records:
        print(f"{record['id']} ({record['type']}): {record['request'].splitlines()[0][:70]} ...", flush=True)
        try:
            answer = runner(record["request"])
        except LLMError as exc:  # one failed request does not end the run
            answer = Answer(request=record["request"], text="", details="", model_text=str(exc), stopped="LLM error",
                            searches=0)
        checks = check(answer, record)
        save(answer, record["id"], {"agent": agent, "id": record["id"], "type": record["type"], "checks": checks})
        rows.append((record, answer, checks))
        print(f"   {checks['first_tool']}, {answer.searches} searches, {checks['lookups']} lookups, {answer.seconds} s"
              + (f", stopped: {answer.stopped}" if answer.stopped else ""), flush=True)

    print(f"\n{'id':<8}{'type':<19}{'first tool':<34}{'ok':>4}{'excl':>6}{'searches':>9}{'seconds':>9}  "
          f"{'stopped':<15}excluded (user excluded -> names used)")
    for record, answer, c in rows:
        excl = "" if "exclusion_ok" not in c else ("yes" if c["exclusion_ok"] else "NO")
        print(f"{record['id']:<8}{record['type']:<19}{str(c['first_tool']):<34}{'yes' if c['first_tool_ok'] else 'NO':>4}"
              f"{excl:>6}{answer.searches:>9}{answer.seconds:>9.0f}  {answer.stopped or '':<15}"
              + (f"{record['excluded_subject']} -> {', '.join(c['excluded']) or 'nothing'}" if "excluded" in c else ""))
    ok = sum(c["first_tool_ok"] for _, _, c in rows)
    excl = [c["exclusion_ok"] for _, _, c in rows if "exclusion_ok" in c]
    print(f"\nfirst tool as expected: {ok} of {len(rows)}"
          + (f"; exclusion right: {sum(excl)} of {len(excl)}" if excl else ""))
    print(f"traces saved in {TRACES.relative_to(PROJECT_DIR)}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("request", nargs="?")
    parser.add_argument("--file", type=Path, help="a .jsonl file of requests")
    parser.add_argument("--only", nargs="+", default=[], help="request ids from the file")
    parser.add_argument("--allow-test", action="store_true", help="allow a file whose name contains \"test\"")
    parser.add_argument("--details", action="store_true",
                        help="show topic names and the computed explanation lines instead of the plain answer")
    args = parser.parse_args()
    if bool(args.request) == bool(args.file):
        parser.error("give a request or --file, not both")
    if args.file and "test" in args.file.name and not args.allow_test:
        parser.error("a file whose name contains \"test\" needs --allow-test")

    print(DISCLAIMER + "\n")
    agent = agent_choice()
    llm = LLM.load()
    searcher = Searcher.load()  # shared; each request gets its own Tools for its searches
    verify_llm = LLM(verify_settings()) if agent == "langgraph" else None
    if agent == "langgraph":
        runner = lambda request: run_graph_agent(request, llm, Tools(searcher), verify_llm=verify_llm)  # noqa: E731
    else:
        runner = lambda request: run_agent(request, llm, Tools(searcher))  # noqa: E731
    try:
        if args.file:  # a file runs without pauses
            run_file(args.file, args.only, runner, agent)
            return
        if agent == "langgraph":
            answer = ask_with_pauses(GraphRun(llm, Tools(searcher), verify_llm=verify_llm), args.request)
        else:
            answer = runner(args.request)
    except LLMError as exc:
        sys.exit(str(exc))
    print(answer.details if args.details else answer.text)
    print(f"\n--- trace ({agent} agent) ---")
    print_trace(answer)
    print(f"trace saved: {save(answer, 'ask', {'agent': agent}).relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
