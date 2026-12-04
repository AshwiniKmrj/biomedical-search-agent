"""The search page: a request in, the answer out, with options to choose from when the agent pauses to ask.

    python -m app.main        then open http://localhost:7860

The page always uses the LangGraph agent, because the pauses exist only there. Each browser session keeps its own
GraphRun, so a paused request resumes with its own searches. Every answer's trace is saved in data/traces/.
"""

import logging
from collections.abc import Callable, Iterator

import gradio as gr

from app.answer import answer_text
from app.details import TITLE, search_details
from app.examples import EXAMPLES
from app.progress import Progress
from rag.agent import DISCLAIMER, Answer
from rag.agent_graph import YES, GraphRun, Pause
from rag.ask import save
from rag.config import verify_settings
from rag.llm import LLM, LLMError
from rag.search import Searcher
from rag.tools import K, Tools, final_search

INTRO = """# Biomedical paper search
### Describe a research topic or paste an abstract.
The AI searches a collection of biomedical papers, identifies relevant studies and summarizes each abstract in one \
sentence, so you can quickly see which papers are worth reading."""
PLACEHOLDER = ("e.g. papers on sleep and memory, but not in children. "
               "Or paste an abstract to find similar papers.")
SCOPE = ("**Scope and limitations:** This tool searches a collection of approximately 10,000 biomedical papers, not "
         "the entire PubMed database. Results may therefore be incomplete.")
FEATURES = [
    ("Two ways to search", "Describe a topic to find papers about it, or paste an abstract to find similar papers. "
                           "With either, you can add topics you want and topics you don't want."),
    ("Filters out what you don't want", "Add \"but not about diet\", and the AI also reads the abstracts to remove "
                                         "papers about it."),
    ("Refines the search with you", "If no paper matches all your conditions, the agent asks you a question and offers "
                                    "options to refine the search."),
    ("Transparent results", "See which searches were run and which topics each paper has in common with your "
                            "request."),
]
CAN_BE_WRONG = "Topics and AI-written text can be wrong."
UNAVAILABLE = "The language model is currently unavailable. Please try again in a minute."
CSS = """
#request textarea { font-size: 1.15rem; min-height: 4.2rem; }
@media (max-width: 600px) { #request textarea { min-height: 8rem; } }
.gradio-container > main, .gradio-container .main { max-width: 1040px !important; margin: 0 auto !important; }
footer { display: none !important; }
h1 { font-size: 2.1rem !important; letter-spacing: -0.02em; color: var(--accent) !important; }
:root { --accent: #0f766e; }
.dark { --accent: #5eead4; }
#controls button.primary, #pause button.primary { max-width: 220px; border-radius: 999px; }
#scope, #pause { padding: 12px 16px; border-left: 4px solid var(--tint); border-radius: 10px;
                 background: color-mix(in srgb, var(--tint) 9%, transparent); }
#scope { --tint: #0f766e; font-size: 0.92rem; }
#pause { --tint: #f59e0b; }
#disclaimer { text-align: center; opacity: 0.75; }
.paper { margin: 0 0 14px; padding: 16px 20px; border: 1px solid var(--border-color-primary); border-radius: 14px;
         background: var(--block-background-fill); }
.paper-title { font-size: 1.05rem; font-weight: 600; }
.paper-summary { margin: 6px 0 10px; }
.paper-topics { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin: 0 0 10px; font-size: 0.85rem; }
.paper-topic { padding: 2px 10px; border-radius: 999px; color: var(--accent);
               background: color-mix(in srgb, var(--accent) 12%, transparent); }
.paper a { color: var(--accent); font-weight: 600; }
.paper details { margin-top: 8px; }
.paper summary { cursor: pointer; color: var(--accent); }
"""
THEME = gr.themes.Soft(
    primary_hue="teal", secondary_hue="teal", neutral_hue="slate", radius_size="lg",
    font=["Segoe UI", "system-ui", "sans-serif"], font_mono=["Consolas", "monospace"],
).set(  # darker than the theme's own teal, so the text is easy to read
    button_primary_background_fill="*primary_700", button_primary_background_fill_hover="*primary_800",
    button_primary_background_fill_dark="*primary_700", button_primary_background_fill_hover_dark="*primary_600",
    body_background_fill="*neutral_100", checkbox_border_color="*neutral_400",
    block_label_text_color="*primary_800", block_title_text_color="*primary_800",
    block_title_text_color_dark="*primary_100", block_label_text_color_dark="*primary_100",
)
HIDDEN = "hidden"  # in the page, but not visible
# JavaScript: an inert element takes no clicks and no typing
SET_LOCK = ("() => {{ document.querySelectorAll('#controls, #pause, #more').forEach("
            "c => {{ c.inert = {inert}; c.style.opacity = {opacity}; }}); {then} }}")
HIDE_FEATURES = "document.querySelector('#features').style.display = 'none';"
LOCK, UNLOCK = SET_LOCK.format(inert="true", opacity=0.5, then=""), SET_LOCK.format(inert="false", opacity=1, then="")
# the feature cards make room for the results when a search starts; an empty request starts none
LOCK_EXAMPLE = SET_LOCK.format(inert="true", opacity=0.5, then=HIDE_FEATURES)
LOCK_SEARCH = SET_LOCK.format(inert="true", opacity=0.5, then=(
    "if (document.querySelector('#request textarea').value.trim()) " + HIDE_FEATURES))


def pause_texts(pause: Pause) -> tuple[str, str]:
    """The question with its heading (Markdown), and the label of the box for a typed answer."""
    if YES in pause.options:  # the agent declined the request and offers a search
        heading, label = "Search for studies instead?", "Or describe what to search for"
    else:
        heading, label = "Refine your search", "Or describe the change in your own words"
    return f"### {heading}\n\n{pause.question}", label


def unavailable(exc: LLMError) -> str:
    """The message for the user; the technical error goes to the log."""
    logging.getLogger(__name__).error("The request could not be completed: %s", exc)
    return UNAVAILABLE


def build_page(llm: LLM, verify_llm: LLM, searcher: Searcher) -> gr.Blocks:
    def shown(run: GraphRun, result: Answer | Pause | str, was_paused: bool) -> tuple:
        """The page after a step: the pause section for a Pause, the answer for an Answer, a message for an error.

        was_paused: whether the pause section is visible before this step.
        """
        if isinstance(result, Pause):
            text, label = pause_texts(result)
            return (run, gr.update(visible=True), text, gr.update(choices=result.options, value=None),
                    gr.update(label=label, value=""), "", gr.update(visible=HIDDEN), "", gr.update(visible=HIDDEN))
        if isinstance(result, Answer):
            save(result, "app", {"agent": "langgraph"})
            final = final_search(run.tools.searches)
            abstracts = run.tools.abstracts([p.id for p in final.result.results]) if final else {}
            text = answer_text(result, run.tools.searches, run.verification, abstracts)
            details = search_details(run.tools.searches, run.verification) if run.tools.searches else ""
        else:
            text, details = result, ""
        left = min(K, run.papers_left)
        more = gr.update(visible=True if left else HIDDEN, value=f"Show {left} more")
        # hide the section only when it is visible
        pause_section = gr.update(visible=False) if was_paused else gr.update()
        found = gr.update(visible=True if details else HIDDEN)
        return run, pause_section, "", gr.update(choices=[], value=None), "", text, found, details, more

    def followed(run: GraphRun, work: Callable[[], Answer | Pause], was_paused: bool) -> Iterator[tuple]:
        """The page while the graph works (the steps in place of the answer), then the page with the result."""
        progress = Progress(run)
        try:
            for text in progress.follow(work):
                yield (*[gr.skip()] * 5, text, gr.update(visible=HIDDEN), gr.skip(), gr.update(visible=HIDDEN))
            result = progress.result
        except LLMError as exc:
            result = unavailable(exc)
        yield shown(run, result, was_paused)

    def search(request: str, old_run: GraphRun | None) -> Iterator[tuple]:
        if not request.strip():
            raise gr.Error("Write a request first.")
        was_paused = old_run is not None and old_run.paused_at is not None
        run = GraphRun(llm, Tools(searcher), verify_llm=verify_llm)  # a new request: its own Tools and graph
        yield from followed(run, lambda: run.start(request), was_paused)

    def resume(choice: str | None, run: GraphRun | None) -> Iterator[tuple]:
        """choice: the option clicked, or the typed text."""
        choice = (choice or "").strip()
        if run is None or run.paused_at is None:
            raise gr.Error("There is no question to answer. Start a new search.")
        if not choice:
            raise gr.Error("Choose an option, or type what you want.")
        yield from followed(run, lambda: run.resume(choice), True)

    def show_more(run: GraphRun | None) -> tuple:
        if run is None or not run.papers_left:
            raise gr.Error("There are no more papers. Start a new search.")
        return shown(run, run.show_more(), False)

    with gr.Blocks(title="Biomedical paper search") as page:
        gr.Markdown(INTRO)
        run = gr.State(None)
        with gr.Column(elem_id="controls"):
            # one line to start with: Enter searches, Shift+Enter adds a line
            request = gr.Textbox(label="What would you like to find?", lines=1, max_lines=8, placeholder=PLACEHOLDER,
                                 autofocus=True, elem_id="request")
            search_button = gr.Button("Search", variant="primary")
            examples = gr.Examples([[r] for _, r in EXAMPLES], inputs=request, label="Try an example",
                                   example_labels=[label for label, _ in EXAMPLES])
        gr.Markdown(SCOPE, elem_id="scope")
        with gr.Row(equal_height=True, elem_id="features"):
            for title, text in FEATURES:
                with gr.Column(min_width=200):
                    gr.Markdown(f"**{title}**\n\n{text}", container=True)
        with gr.Column(visible=False, elem_id="pause") as pause:
            question = gr.Markdown()
            options = gr.Radio(label="Pick an option (takes effect right away)", choices=[])
            typed = gr.Textbox(label="Or describe the change in your own words")
            continue_button = gr.Button("Continue search", variant="primary")
        answer = gr.Markdown(min_height=120)  # the height leaves room for the waiting sign
        more_button = gr.Button("Show more", visible=HIDDEN, elem_id="more")
        with gr.Accordion(TITLE, open=False, visible=HIDDEN) as found:
            details = gr.Markdown()
        gr.Markdown(f"{DISCLAIMER} {CAN_BE_WRONG}", elem_id="disclaimer")

        outputs = [run, pause, question, options, typed, answer, found, details, more_button]
        # one request at a time across all events: the database connection and the models are shared
        settings = {"concurrency_limit": 1, "concurrency_id": "agent", "show_progress_on": answer}
        # the controls are locked from the click until the result or an error is shown
        for started, lock in ((search_button.click, LOCK_SEARCH), (request.submit, LOCK_SEARCH),
                              (examples.dataset.click, LOCK_EXAMPLE), (options.input, LOCK),
                              (continue_button.click, LOCK), (typed.submit, LOCK), (more_button.click, LOCK)):
            started(None, js=lock)
        loading = more_button.click(lambda: "Loading ...", None, more_button, queue=False)
        for event in (search_button.click(search, [request, run], outputs, **settings),
                      request.submit(search, [request, run], outputs, **settings),
                      examples.load_input_event.then(search, [request, run], outputs, **settings),
                      options.input(resume, [options, run], outputs, **settings),
                      continue_button.click(resume, [typed, run], outputs, **settings),
                      typed.submit(resume, [typed, run], outputs, **settings),
                      loading.then(show_more, run, outputs, **(settings | {"show_progress_on": more_button}))):
            event.success(None, js=UNLOCK)
            event.failure(None, js=UNLOCK)
    return page


def main() -> None:
    build_page(LLM.load(), LLM(verify_settings()), Searcher.load()).launch(css=CSS, theme=THEME)


if __name__ == "__main__":
    main()
