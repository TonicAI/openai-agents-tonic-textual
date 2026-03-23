"""Integration tests for Tonic Textual tools.

These tests require TONIC_TEXTUAL_API_KEY to be set in the environment.
They make real API calls to the Tonic Textual service.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from agents.tool_context import ToolContext

from openai_agents_tonic_textual import textual_tools


def _invoke(tool, args_json: str) -> str:
    """Synchronously invoke a FunctionTool's on_invoke_tool handler."""
    ctx = ToolContext(
        context=None,
        tool_name=tool.name,
        tool_call_id="call-test",
        tool_arguments=args_json,
    )
    return asyncio.get_event_loop().run_until_complete(
        tool.on_invoke_tool(ctx, args_json)
    )


def _get_tool(tools, name: str):
    """Find a tool by name from the tools list."""
    for t in tools:
        if t.name == name:
            return t
    raise KeyError(f"No tool named {name}")


@pytest.fixture(scope="module")
def tools():
    """Create tools using TONIC_TEXTUAL_API_KEY from the environment."""
    return textual_tools()


# ---------------------------------------------------------------------------
# redact_text
# ---------------------------------------------------------------------------


class TestRedactText:
    def test_basic_redaction(self, tools):
        tool = _get_tool(tools, "redact_text")
        result = _invoke(
            tool,
            json.dumps({"text": "My name is John Smith and I live in Atlanta, GA."}),
        )
        assert isinstance(result, str)
        assert "John Smith" not in result
        assert "Atlanta" not in result

    def test_no_pii(self, tools):
        tool = _get_tool(tools, "redact_text")
        result = _invoke(tool, json.dumps({"text": "The weather is nice today."}))
        assert isinstance(result, str)

    def test_with_synthesis(self):
        tools = textual_tools(generator_default="Synthesis")
        tool = _get_tool(tools, "redact_text")
        result = _invoke(
            tool, json.dumps({"text": "Contact Jane Doe at jane.doe@example.com."})
        )
        assert isinstance(result, str)
        assert "jane.doe@example.com" not in result


# ---------------------------------------------------------------------------
# redact_json
# ---------------------------------------------------------------------------


class TestRedactJson:
    def test_basic_redaction(self, tools):
        tool = _get_tool(tools, "redact_json")
        result = _invoke(
            tool,
            json.dumps(
                {"json_string": '{"name": "John Smith", "email": "john@example.com"}'}
            ),
        )
        assert isinstance(result, str)
        assert "John Smith" not in result
        assert "john@example.com" not in result


# ---------------------------------------------------------------------------
# redact_html
# ---------------------------------------------------------------------------


class TestRedactHtml:
    def test_basic_redaction(self, tools):
        tool = _get_tool(tools, "redact_html")
        result = _invoke(
            tool,
            json.dumps({"html": "<p>Contact John Smith at john@example.com</p>"}),
        )
        assert isinstance(result, str)
        assert "John Smith" not in result
        assert "john@example.com" not in result


# ---------------------------------------------------------------------------
# extract_entities
# ---------------------------------------------------------------------------


class TestExtractEntities:
    def test_basic_extraction(self, tools):
        tool = _get_tool(tools, "extract_entities")
        result = _invoke(
            tool,
            json.dumps(
                {"text": "My name is John Smith and my email is john@example.com."}
            ),
        )
        entities = json.loads(result)
        assert isinstance(entities, list)
        assert len(entities) > 0

        labels = {e["label"] for e in entities}
        assert "NAME_GIVEN" in labels or "NAME_FAMILY" in labels
        assert "EMAIL_ADDRESS" in labels

        for entity in entities:
            assert "label" in entity
            assert "text" in entity
            assert "start" in entity
            assert "end" in entity
            assert "score" in entity

    def test_no_pii(self, tools):
        tool = _get_tool(tools, "extract_entities")
        result = _invoke(
            tool,
            json.dumps({"text": "The weather is nice today."}),
        )
        entities = json.loads(result)
        assert isinstance(entities, list)


# ---------------------------------------------------------------------------
# list_pii_types
# ---------------------------------------------------------------------------


class TestListPiiTypes:
    def test_returns_types(self, tools):
        tool = _get_tool(tools, "list_pii_types")
        result = _invoke(tool, json.dumps({}))
        assert isinstance(result, str)
        assert "NAME_GIVEN" in result
        assert "EMAIL_ADDRESS" in result
        assert "PHONE_NUMBER" in result
