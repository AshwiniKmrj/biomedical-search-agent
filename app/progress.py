"""The progress of a running request: the steps of the graph as short lines, sent while the graph works.

    for text in (steps := Progress(run)).follow(lambda: run.start(request)):
        ...                              # Markdown: the steps so far
    steps.result                         # what run.start returned
"""

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue

from langchain_core.callbacks import BaseCallbackHandler

from rag.agent_graph import VERIFY, Answer, GraphRun, Pause
from rag.tools import LOOKUP

UNDERSTAND, LOOK_UP, SEARCH, READ = ("Understanding your request", "Looking up topics", "Searching papers",
                                     "Checking the abstracts")


class Progress(BaseCallbackHandler):
    """LangGraph calls on_chain_start when a node starts. An error of the request is raised by follow()."""

    def __init__(self, run: GraphRun) -> None:
        self.run = run
        self.result: Answer | Pause | None = None
        self.started: SimpleQueue[str | None] = SimpleQueue()  # None: the request is finished

    def on_chain_start(self, serialized, inputs, **kwargs) -> None:
        step = self.step(kwargs.get("name"), inputs)
        if step:
            self.started.put(step)

    def step(self, node: str | None, state: dict) -> str | None:
        """The line for a node; None for a node the user is not told about."""
        if node == "detect":
            return UNDERSTAND
        if node == "tools":
            return LOOK_UP if all(call.name == LOOKUP for call in state["calls"]) else SEARCH
        if node == VERIFY and any(s.result.results for s in self.run.tools.searches):
            return READ
        return None

    def follow(self, work: Callable[[], Answer | Pause]) -> Iterator[str]:
        """Runs work in a thread. Leaving early still waits for the thread: the database connection is shared."""
        self.run.config["callbacks"] = [self]
        steps: list[str] = []
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(work)
            future.add_done_callback(lambda _: self.started.put(None))
            while (step := self.started.get()) is not None:
                if not steps or steps[-1] != step:
                    steps.append(step)
                    yield progress_text(steps)
            self.result = future.result()


def progress_text(steps: list[str]) -> str:
    """One line per step; the last one is still running."""
    return "  \n".join([f"✓ {step}" for step in steps[:-1]] + [f"**{steps[-1]} ...**"])
