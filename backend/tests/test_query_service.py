"""
Unit tests for query processing service.
"""
import pytest
from app.services.query_service import (
    normalize_query,
    expand_query,
    detect_language,
    classify_query_intent,
    process_query,
    integrate_conversation_context,
)


def test_normalize_query_strips_whitespace():
    assert normalize_query("  hello world  ") == "hello world"


def test_normalize_query_collapses_spaces():
    assert normalize_query("what   is   AI") == "what is AI"


def test_classify_intent_factoid():
    assert classify_query_intent("What is photosynthesis?") == "factoid"


def test_classify_intent_how_to():
    assert classify_query_intent("How to install Python?") == "how_to"


def test_classify_intent_yes_no():
    assert classify_query_intent("Is the Earth round?") == "yes_no"


def test_classify_intent_greeting():
    assert classify_query_intent("Hello there") == "greeting"


def test_expand_query_returns_list():
    results = expand_query("What is the cause of rain?")
    assert isinstance(results, list)
    assert len(results) >= 1
    assert results[0] == "What is the cause of rain?"


def test_process_query_structure():
    result = process_query("Who is Albert Einstein?")
    assert "original" in result
    assert "normalized" in result
    assert "expanded" in result
    assert "language" in result
    assert "intent" in result


def test_integrate_conversation_context():
    history = [
        {"role": "user", "content": "Tell me about Albert Einstein"},
        {"role": "assistant", "content": "Einstein was a physicist..."},
    ]
    result = integrate_conversation_context("When did he die?", history)
    assert "Albert Einstein" in result or "Context:" in result


def test_process_query_no_history():
    result = process_query("What is gravity?", history=None)
    assert result["intent"] in ("factoid", "definition", "other", "open_ended")
