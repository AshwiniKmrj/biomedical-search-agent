"""The search page: a request in, the answer out, with options to choose from when the agent pauses to ask.

    python -m app.main        then open http://localhost:7860

The page always uses the LangGraph agent, because the pauses exist only there. Each browser session keeps its own
GraphRun, so a paused request resumes with its own searches. Every answer's trace is saved in data/traces/.
"""

import gradio as gr

from app.answer import answer_text
from app.details import search_details
from app.examples import EXAMPLES
from rag.agent import DISCLAIMER, Answer
from rag.agent_graph import GraphRun, Pause
from rag.ask import save
from rag.config import verify_settings
from rag.llm import LLM, LLMError
from rag.search import Searcher
from rag.tools import K, Tools, final_search

INTRO = "# Biomedical paper search\n### Ask in plain words. An AI agent finds the papers and sums up each abstract in a sentence."
FEATURES = [
    ("Shows its work", "See how each paper matched your request."),
    ("Asks you", "No match? It offers ways to change the search instead of guessing."),
    ("Leaves out what you don't want", "Add \"but not about diet\", and those papers are filtered out."),
    ("Two ways to search", "By specific topics, or by overall similarity to your request."),
]
LIMITS = ("This app searches a small sample of about 10,000 papers, not all of PubMed, so some subjects have few or no "
          "matches.")
HIDDEN = "hidden"  # in the page, but not visible
# JavaScript: an inert element takes no clicks and no typing
SET_LOCK = ("() => document.querySelectorAll('#controls, #more').forEach("
            "c => {{ c.inert = {inert}; c.style.opacity = {opacity}; }})")
LOCK, UNLOCK = SET_LOCK.format(inert="true", opacity=0.5), SET_LOCK.format(inert="false", opacity=1)


def build_page(llm: LLM, verify_llm: LLM, searcher: Searcher) -> gr.Blocks:
    def shown(run: GraphRun, result: Answer | Pause | str, was_paused: bool) -> tuple:
        """The page after a step: the pause section for a Pause, the answer for an Answer, a message for an error.

        was_paused: whether the pause section is visible before this step.
        """
        if isinstance(result, Pause):
            return (run, gr.update(visible=True), result.question, gr.update(choices=result.options, value=None), "",
                    "", "", gr.update(visible=HIDDEN))
        if isinstance(result, Answer):
            save(result, "app", {"agent": "langgraph"})
            final = final_search(run.tools.searches)
            abstracts = run.tools.abstracts([p.id for p in final.result.results]) if final else {}
            text = answer_text(result, run.tools.searches, run.verification, abstracts)
            details = search_details(run.tools.searches, run.verification)
        else:
            text, details = result, ""
        left = min(K, run.papers_left)
        more = gr.update(visible=True if left else HIDDEN, value=f"Show {left} more")
        # hide the section only when it is visible
        pause_section = gr.update(visible=False) if was_paused else gr.update()
        return run, pause_section, "", gr.update(choices=[], value=None), "", text, details, more

    def search(request: str, old_run: GraphRun | None) -> tuple:
        if not request.strip():
            raise gr.Error("Write a request first.")
        was_paused = old_run is not None and old_run.paused_at is not None
        run = GraphRun(llm, Tools(searcher), verify_llm=verify_llm)  # a new request: its own Tools and graph
        try:
            return shown(run, run.start(request), was_paused)
        except LLMError as exc:
            return shown(run, f"The request could not be completed: {exc}", was_paused)

    def resume(choice: str | None, run: GraphRun | None) -> tuple:
        """choice: the option clicked, or the typed text."""
        choice = (choice or "").strip()
        if run is None or run.paused_at is None:
            raise gr.Error("There is no question to answer. Start a new search.")
        if not choice:
            raise gr.Error("Choose an option, or type what you want.")
        try:
            return shown(run, run.resume(choice), True)
        except LLMError as exc:
            return shown(run, f"The request could not be completed: {exc}", True)

    def show_more(run: GraphRun | None) -> tuple:
        if run is None or not run.papers_left:
            raise gr.Error("There are no more papers. Start a new search.")
        return shown(run, run.show_more(), False)

    with gr.Blocks(title="Biomedical paper search") as page:
        gr.Markdown(INTRO)
        with gr.Row(equal_height=True):
            for title, text in FEATURES:
                with gr.Column(min_width=200):
                    gr.Markdown(f"**{title}**\n\n{text}", container=True)
        gr.Markdown(f"*{LIMITS} {DISCLAIMER}*")
        run = gr.State(None)
        with gr.Column(elem_id="controls"):
            request = gr.Textbox(label="Request", lines=3, placeholder="papers on ..., or paste an abstract")
            search_button = gr.Button("Search", variant="primary")
            examples = gr.Examples([[r] for _, r in EXAMPLES], inputs=request,
                                   example_labels=[label for label, _ in EXAMPLES])
            with gr.Column(visible=False) as pause:
                question = gr.Markdown()
                options = gr.Radio(label="Options", choices=[])
                typed = gr.Textbox(label="Or type what you want")
                continue_button = gr.Button("Continue", variant="primary")
        answer = gr.Markdown(min_height=120)  # the height leaves room for the waiting sign
        more_button = gr.Button("Show more", visible=HIDDEN, elem_id="more")
        with gr.Accordion("Details", open=False):
            details = gr.Markdown()

        outputs = [run, pause, question, options, typed, answer, details, more_button]
        # one request at a time across all events: the database connection and the models are shared
        settings = {"concurrency_limit": 1, "concurrency_id": "agent", "show_progress_on": answer}
        # the controls are locked from the click until the result or an error is shown
        for clicked in (search_button.click, examples.dataset.click, options.input, continue_button.click, more_button.click):
            clicked(None, js=LOCK)
        loading = more_button.click(lambda: "Loading ...", None, more_button, queue=False)
        for event in (search_button.click(search, [request, run], outputs, **settings),
                      examples.load_input_event.then(search, [request, run], outputs, **settings),
                      options.input(resume, [options, run], outputs, **settings),
                      continue_button.click(resume, [typed, run], outputs, **settings),
                      loading.then(show_more, run, outputs, **(settings | {"show_progress_on": more_button}))):
            event.success(None, js=UNLOCK)
            event.failure(None, js=UNLOCK)
    return page


def main() -> None:
    build_page(LLM.load(), LLM(verify_settings()), Searcher.load()).launch()


if __name__ == "__main__":
    main()
