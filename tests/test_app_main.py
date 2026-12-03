"""The texts of the search page's pause section and of an error: no model, no database, no page."""

from app.main import UNAVAILABLE, pause_texts, unavailable
from rag.agent_graph import MEANING, NO, STOP, YES, Pause
from rag.llm import LLMError


def test_the_pause_says_what_is_asked():
    text, label = pause_texts(Pause("No paper.", [MEANING, "Only A (2 papers)", STOP]))
    assert text == "### Refine your search\n\nNo paper." and label == "Or describe the change in your own words"
    text, label = pause_texts(Pause("Declined.", [YES, NO]))
    assert text.startswith("### Search for studies instead?") and label == "Or describe what to search for"


def test_a_technical_error_goes_to_the_log_not_to_the_page(caplog):
    assert unavailable(LLMError("the LLM answered 429")) == UNAVAILABLE
    assert "429" in caplog.text
