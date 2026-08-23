from deep_research_agent.agents.planner import _parse_numbered_list


def test_parse_numbered_list_strips_numbering_and_bullets():
    text = "1. First topic\n2) Second topic\n- Third topic\n\n"
    assert _parse_numbered_list(text) == [
        "First topic",
        "Second topic",
        "Third topic",
    ]


def test_parse_numbered_list_ignores_blank_lines():
    assert _parse_numbered_list("\n\n1. Only one\n\n") == ["Only one"]
