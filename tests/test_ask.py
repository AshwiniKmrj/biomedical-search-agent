import json

import pytest

from rag.agent import Answer, Step
from rag.ask import check, main
from rag.tools import LOOKUP


def answer_with(*calls) -> Answer:
    steps = [Step(kind="tool", seconds=0, tool=t, arguments=json.dumps(a), error=e) for t, a, e in calls]
    return Answer(request="r", text="", details="", model_text="", stopped=None, searches=len(steps), steps=steps)


def test_check_first_tool_and_exclusion():
    record = {"expect_first_tool": ["search_all_topics_excluding"], "excluded_subject": "cancer"}
    good = answer_with((LOOKUP, {"phrase": "lungs, the respiratory organs"}, False),  # a lookup is not a search
                       ("search_all_topics", {"topics": ["x"]}, True),  # an error does not count as the first tool
                       ("search_all_topics_excluding", {"topics": ["Lungs"], "excluding": ["Cancer oncology"]}, False))
    assert check(good, record) == {"first_tool": "search_all_topics_excluding", "first_tool_ok": True, "lookups": 1,
                                   "exclusion_ok": True, "extra_exclusions": 0, "excluded": ["Cancer oncology"]}
    # the "not" subject put among the wanted topics: wrong polarity
    wrong = answer_with(("search_all_topics", {"topics": ["Lungs", "Cancer oncology"]}, False))
    assert check(wrong, record) == {"first_tool": "search_all_topics", "first_tool_ok": False, "lookups": 0,
                                    "exclusion_ok": False, "extra_exclusions": 0, "excluded": []}
    # right polarity, but two more topics excluded than the user asked
    over = answer_with(("search_all_topics_excluding", {"topics": ["Kidney"], "excluding": ["Diabetes", "Microplastic",
                                                                                            "Chronic Disease"]}, False))
    assert check(over, record)["extra_exclusions"] == 2
    # the subject inside a longer word of a wanted topic is not the subject
    liver = answer_with(("search_any_topic_excluding", {"topics": ["Nonalcoholic Fatty Liver Disease"],
                                                         "excluding": ["Substance Abuse"]}, False))
    assert check(liver, {**record, "excluded_subject": "alcohol"})["exclusion_ok"] is True


def test_test_file_needs_allow_test(monkeypatch):
    monkeypatch.setattr("sys.argv", ["ask", "--file", "eval/test_requests.jsonl"])
    with pytest.raises(SystemExit):
        main()
