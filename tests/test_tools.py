"""Unit tests for the Tonic Textual OpenAI Agents SDK integration.

All tests mock the tonic_textual SDK so no API key or network access is needed.
"""

# ruff: noqa: E501

from __future__ import annotations

import json
import os
import tempfile
from enum import Enum
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class _FakePiiType(Enum):
    NAME_GIVEN = "NAME_GIVEN"
    EMAIL_ADDRESS = "EMAIL_ADDRESS"
    PHONE_NUMBER = "PHONE_NUMBER"


class _FakeReplacement:
    """Minimal stand-in for a de_identify_results entry."""

    def __init__(
        self,
        label: str,
        text: str = "",
        start: int = 0,
        end: int = 0,
        score: float = 0.0,
    ) -> None:
        self.label = label
        self.text = text
        self.start = start
        self.end = end
        self.score = score


def _make_redaction_result(
    redacted_text: str,
    entities: list[_FakeReplacement] | None = None,
) -> SimpleNamespace:
    """Return a minimal object matching the SDK's RedactionResult API."""
    return SimpleNamespace(
        redacted_text=redacted_text,
        de_identify_results=entities or [],
    )


@pytest.fixture()
def mock_textual_ner():
    """Patch tonic_textual so it can be imported without installation."""
    client = MagicMock()
    client.redact.return_value = _make_redaction_result(
        "[NAME_GIVEN] lives at [LOCATION_ADDRESS]",
        [_FakeReplacement("NAME_GIVEN"), _FakeReplacement("LOCATION_ADDRESS")],
    )
    client.redact_json.return_value = _make_redaction_result(
        '{"name": "[NAME_GIVEN]"}'
    )
    client.redact_html.return_value = _make_redaction_result(
        "<p>[NAME_GIVEN] lives here</p>"
    )
    client.start_file_redaction.return_value = "job-123"
    client.download_redacted_file.return_value = b"%PDF-redacted"

    ner_cls = MagicMock(return_value=client)

    # Build a fake tonic_textual package hierarchy.
    fake_redact_api = SimpleNamespace(TextualNer=ner_cls)
    fake_enums_pii_type = SimpleNamespace(PiiType=_FakePiiType)
    fake_enums = SimpleNamespace(pii_type=fake_enums_pii_type)
    fake_tonic_textual = SimpleNamespace(
        redact_api=fake_redact_api,
        enums=fake_enums,
    )

    with patch.dict(
        "sys.modules",
        {
            "tonic_textual": fake_tonic_textual,
            "tonic_textual.redact_api": fake_redact_api,
            "tonic_textual.enums": fake_enums,
            "tonic_textual.enums.pii_type": fake_enums_pii_type,
        },
    ):
        yield ner_cls, client


@pytest.fixture()
def tools(mock_textual_ner):
    """Return the list of FunctionTools with a mocked SDK client."""
    from openai_agents_tonic_textual.base import textual_tools

    return textual_tools(api_key="test-key")


def _invoke(tool, args_json: str) -> str:
    """Synchronously invoke a FunctionTool's on_invoke_tool handler."""
    import asyncio

    from agents.tool_context import ToolContext

    ctx = ToolContext(
        context=None,
        tool_name=tool.name,
        tool_call_id="call-test",
        tool_arguments=args_json,
    )
    result = asyncio.get_event_loop().run_until_complete(
        tool.on_invoke_tool(ctx, args_json)
    )
    return result


def _get_tool(tools, name: str):
    """Find a tool by name from the tools list."""
    for t in tools:
        if t.name == name:
            return t
    raise KeyError(f"No tool named {name}")


# ---------------------------------------------------------------------------
# textual_tools() factory tests
# ---------------------------------------------------------------------------


class TestFactory:
    def test_returns_six_tools(self, tools):
        assert len(tools) == 6

    def test_tool_names(self, tools):
        names = {t.name for t in tools}
        assert names == {
            "redact_text",
            "redact_json",
            "redact_html",
            "redact_file",
            "extract_entities",
            "list_pii_types",
        }

    def test_all_are_function_tools(self, tools):
        from agents import FunctionTool

        for t in tools:
            assert isinstance(t, FunctionTool)

    def test_explicit_api_key(self, mock_textual_ner):
        ner_cls, _ = mock_textual_ner
        from openai_agents_tonic_textual.base import textual_tools

        textual_tools(api_key="explicit-key")
        ner_cls.assert_called_once_with(api_key="explicit-key")

    def test_env_var_fallback(self, mock_textual_ner):
        ner_cls, _ = mock_textual_ner
        from openai_agents_tonic_textual.base import textual_tools

        with patch.dict(os.environ, {"TONIC_TEXTUAL_API_KEY": "env-key"}):
            textual_tools()
        ner_cls.assert_called_once_with(api_key="env-key")

    def test_base_url_passed(self, mock_textual_ner):
        ner_cls, _ = mock_textual_ner
        from openai_agents_tonic_textual.base import textual_tools

        textual_tools(api_key="k", base_url="https://custom.host")
        ner_cls.assert_called_once_with(
            api_key="k", base_url="https://custom.host"
        )

    def test_missing_sdk_raises(self):
        """If tonic_textual is not installed the error message is helpful."""
        with patch.dict("sys.modules", {"tonic_textual": None}):
            import importlib

            from openai_agents_tonic_textual import base

            importlib.reload(base)
            with pytest.raises(ImportError, match="pip install tonic-textual"):
                base.textual_tools(api_key="x")


# ---------------------------------------------------------------------------
# redact_text
# ---------------------------------------------------------------------------


class TestRedactText:
    def test_basic_redaction(self, tools, mock_textual_ner):
        _, client = mock_textual_ner
        tool = _get_tool(tools, "redact_text")
        result = _invoke(tool, json.dumps({"text": "John Smith lives at 123 Main St"}))
        assert result == "[NAME_GIVEN] lives at [LOCATION_ADDRESS]"
        client.redact.assert_called_once()

    def test_empty_input(self, tools):
        tool = _get_tool(tools, "redact_text")
        assert "Error" in _invoke(tool, json.dumps({"text": ""}))
        assert "Error" in _invoke(tool, json.dumps({"text": "   "}))

    def test_json_redirect(self, tools):
        tool = _get_tool(tools, "redact_text")
        result = _invoke(tool, json.dumps({"text": '{"name": "John"}'}))
        assert "Error" in result
        assert "redact_json" in result

    def test_html_redirect(self, tools):
        tool = _get_tool(tools, "redact_text")
        result = _invoke(tool, json.dumps({"text": "<html><body>John</body></html>"}))
        assert "Error" in result
        assert "redact_html" in result

    def test_generator_kwargs_passed(self, mock_textual_ner):
        _, client = mock_textual_ner
        from openai_agents_tonic_textual.base import textual_tools

        tools = textual_tools(
            api_key="k",
            generator_default="Synthesis",
            generator_config={"NAME_GIVEN": "Off"},
        )
        tool = _get_tool(tools, "redact_text")
        _invoke(tool, json.dumps({"text": "hello"}))
        client.redact.assert_called_once_with(
            "hello",
            generator_default="Synthesis",
            generator_config={"NAME_GIVEN": "Off"},
        )


# ---------------------------------------------------------------------------
# redact_json
# ---------------------------------------------------------------------------


class TestRedactJson:
    def test_basic_redaction(self, tools, mock_textual_ner):
        _, client = mock_textual_ner
        tool = _get_tool(tools, "redact_json")
        result = _invoke(tool, json.dumps({"json_string": '{"name": "John Smith"}'}))
        assert result == '{"name": "[NAME_GIVEN]"}'
        client.redact_json.assert_called_once()

    def test_empty_input(self, tools):
        tool = _get_tool(tools, "redact_json")
        assert "Error" in _invoke(tool, json.dumps({"json_string": ""}))

    def test_invalid_json_redirect(self, tools):
        tool = _get_tool(tools, "redact_json")
        result = _invoke(tool, json.dumps({"json_string": "this is not json"}))
        assert "Error" in result
        assert "redact_text" in result


# ---------------------------------------------------------------------------
# redact_html
# ---------------------------------------------------------------------------


class TestRedactHtml:
    def test_basic_redaction(self, tools, mock_textual_ner):
        _, client = mock_textual_ner
        tool = _get_tool(tools, "redact_html")
        result = _invoke(tool, json.dumps({"html": "<p>John Smith lives here</p>"}))
        assert result == "<p>[NAME_GIVEN] lives here</p>"
        client.redact_html.assert_called_once()

    def test_empty_input(self, tools):
        tool = _get_tool(tools, "redact_html")
        assert "Error" in _invoke(tool, json.dumps({"html": ""}))

    def test_json_redirect(self, tools):
        tool = _get_tool(tools, "redact_html")
        result = _invoke(tool, json.dumps({"html": '{"name": "John"}'}))
        assert "Error" in result
        assert "redact_json" in result


# ---------------------------------------------------------------------------
# redact_file
# ---------------------------------------------------------------------------


class TestRedactFile:
    def test_txt_redirect(self, tools):
        tool = _get_tool(tools, "redact_file")
        result = _invoke(tool, json.dumps({"file_path": "/tmp/data.txt"}))
        assert "Error" in result
        assert "redact_text" in result

    def test_json_redirect(self, tools):
        tool = _get_tool(tools, "redact_file")
        result = _invoke(tool, json.dumps({"file_path": "/tmp/data.json"}))
        assert "Error" in result
        assert "redact_json" in result

    def test_html_redirect(self, tools):
        tool = _get_tool(tools, "redact_file")
        result = _invoke(tool, json.dumps({"file_path": "/tmp/data.html"}))
        assert "Error" in result
        assert "redact_html" in result

    def test_unsupported_extension(self, tools):
        tool = _get_tool(tools, "redact_file")
        result = _invoke(tool, json.dumps({"file_path": "/tmp/data.docx"}))
        assert "Error" in result
        assert "unsupported" in result

    def test_file_not_found(self, tools):
        tool = _get_tool(tools, "redact_file")
        result = _invoke(tool, json.dumps({"file_path": "/tmp/nonexistent_abc123.pdf"}))
        assert "Error" in result
        assert "not found" in result

    def test_successful_redaction(self, tools, mock_textual_ner):
        _, client = mock_textual_ner
        tool = _get_tool(tools, "redact_file")

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(b"%PDF-original")
            tmp_path = f.name

        expected_output = tmp_path.replace(".pdf", "_redacted.pdf")
        try:
            result = _invoke(tool, json.dumps({"file_path": tmp_path}))
            assert result == expected_output
            client.start_file_redaction.assert_called_once()
            client.download_redacted_file.assert_called_once()

            assert os.path.exists(expected_output)
            with open(expected_output, "rb") as fh:
                assert fh.read() == b"%PDF-redacted"
        finally:
            os.unlink(tmp_path)
            if os.path.exists(expected_output):
                os.unlink(expected_output)


# ---------------------------------------------------------------------------
# list_pii_types
# ---------------------------------------------------------------------------


class TestListPiiTypes:
    def test_returns_all_types(self, tools):
        tool = _get_tool(tools, "list_pii_types")
        result = _invoke(tool, "{}")
        assert "NAME_GIVEN" in result
        assert "EMAIL_ADDRESS" in result
        assert "PHONE_NUMBER" in result
        assert ", " in result


# ---------------------------------------------------------------------------
# extract_entities
# ---------------------------------------------------------------------------


class TestExtractEntities:
    def test_basic_extraction(self, tools, mock_textual_ner):
        _, client = mock_textual_ner
        r1 = _FakeReplacement("NAME_GIVEN", text="John", start=0, end=4, score=0.99)
        r2 = _FakeReplacement("LOCATION_ADDRESS", text="123 Main St", start=14, end=25, score=0.95)
        client.redact.return_value = _make_redaction_result(
            "[NAME_GIVEN] lives at [LOCATION_ADDRESS]", [r1, r2]
        )
        tool = _get_tool(tools, "extract_entities")
        result = _invoke(tool, json.dumps({"text": "John lives at 123 Main St"}))
        parsed = json.loads(result)
        assert len(parsed) == 2
        assert parsed[0]["label"] == "NAME_GIVEN"
        assert parsed[0]["text"] == "John"
        assert parsed[0]["start"] == 0
        assert parsed[0]["end"] == 4
        assert parsed[0]["score"] == 0.99
        assert parsed[1]["label"] == "LOCATION_ADDRESS"

    def test_empty_input(self, tools):
        tool = _get_tool(tools, "extract_entities")
        assert "Error" in _invoke(tool, json.dumps({"text": ""}))

    def test_json_redirect(self, tools):
        tool = _get_tool(tools, "extract_entities")
        result = _invoke(tool, json.dumps({"text": '{"name": "John"}'}))
        assert "Error" in result
        assert "JSON" in result

    def test_html_redirect(self, tools):
        tool = _get_tool(tools, "extract_entities")
        result = _invoke(
            tool, json.dumps({"text": "<html><body>John</body></html>"})
        )
        assert "Error" in result
        assert "HTML" in result

    def test_no_entities(self, tools, mock_textual_ner):
        _, client = mock_textual_ner
        client.redact.return_value = _make_redaction_result("hello world", [])
        tool = _get_tool(tools, "extract_entities")
        result = _invoke(tool, json.dumps({"text": "hello world"}))
        parsed = json.loads(result)
        assert parsed == []


# ---------------------------------------------------------------------------
# Input guardrail
# ---------------------------------------------------------------------------


class TestInputGuardrail:
    def test_guardrail_triggers_on_pii(self, mock_textual_ner):
        _, client = mock_textual_ner
        client.redact.return_value = _make_redaction_result(
            "[NAME_GIVEN] lives at [LOCATION_ADDRESS]",
            [_FakeReplacement("NAME_GIVEN"), _FakeReplacement("LOCATION_ADDRESS")],
        )
        from openai_agents_tonic_textual.base import textual_input_guardrail

        guardrail = textual_input_guardrail(api_key="test-key")
        assert guardrail.get_name() == "tonic_textual_pii"

        # Simulate running the guardrail function directly.
        from agents import Agent, RunContextWrapper

        ctx = RunContextWrapper(context=None)
        agent = Agent(name="test")
        result = guardrail.guardrail_function(
            ctx, agent, "John Smith lives at 123 Main St"
        )
        assert result.tripwire_triggered is True
        assert result.output_info["pii_detected"] is True
        assert result.output_info["entity_count"] == 2
        assert "[NAME_GIVEN]" in result.output_info["redacted_text"]

    def test_guardrail_passes_clean_text(self, mock_textual_ner):
        _, client = mock_textual_ner
        client.redact.return_value = _make_redaction_result(
            "Hello world, how are you?", []
        )
        from openai_agents_tonic_textual.base import textual_input_guardrail

        guardrail = textual_input_guardrail(api_key="test-key")

        from agents import Agent, RunContextWrapper

        ctx = RunContextWrapper(context=None)
        agent = Agent(name="test")
        result = guardrail.guardrail_function(
            ctx, agent, "Hello world, how are you?"
        )
        assert result.tripwire_triggered is False
        assert result.output_info["pii_detected"] is False

    def test_guardrail_entity_filtering(self, mock_textual_ner):
        _, client = mock_textual_ner
        client.redact.return_value = _make_redaction_result(
            "[NAME_GIVEN] at [EMAIL_ADDRESS]",
            [_FakeReplacement("NAME_GIVEN"), _FakeReplacement("EMAIL_ADDRESS")],
        )
        from openai_agents_tonic_textual.base import textual_input_guardrail

        # Only trigger on EMAIL_ADDRESS, not NAME_GIVEN
        guardrail = textual_input_guardrail(
            api_key="test-key", entities=["EMAIL_ADDRESS"]
        )

        from agents import Agent, RunContextWrapper

        ctx = RunContextWrapper(context=None)
        agent = Agent(name="test")
        result = guardrail.guardrail_function(
            ctx, agent, "John at john@example.com"
        )
        assert result.tripwire_triggered is True
        assert result.output_info["entity_count"] == 1

    def test_guardrail_entity_filtering_none_match(self, mock_textual_ner):
        _, client = mock_textual_ner
        client.redact.return_value = _make_redaction_result(
            "[NAME_GIVEN] lives here",
            [_FakeReplacement("NAME_GIVEN")],
        )
        from openai_agents_tonic_textual.base import textual_input_guardrail

        # Only watch for SSN -- NAME_GIVEN should not trigger
        guardrail = textual_input_guardrail(
            api_key="test-key", entities=["US_SSN"]
        )

        from agents import Agent, RunContextWrapper

        ctx = RunContextWrapper(context=None)
        agent = Agent(name="test")
        result = guardrail.guardrail_function(ctx, agent, "John lives here")
        assert result.tripwire_triggered is False

    def test_guardrail_empty_input(self, mock_textual_ner):
        from openai_agents_tonic_textual.base import textual_input_guardrail

        guardrail = textual_input_guardrail(api_key="test-key")

        from agents import Agent, RunContextWrapper

        ctx = RunContextWrapper(context=None)
        agent = Agent(name="test")
        result = guardrail.guardrail_function(ctx, agent, "   ")
        assert result.tripwire_triggered is False

    def test_guardrail_blocking_by_default(self, mock_textual_ner):
        from openai_agents_tonic_textual.base import textual_input_guardrail

        guardrail = textual_input_guardrail(api_key="test-key")
        assert guardrail.run_in_parallel is False

    def test_guardrail_parallel_option(self, mock_textual_ner):
        from openai_agents_tonic_textual.base import textual_input_guardrail

        guardrail = textual_input_guardrail(
            api_key="test-key", run_in_parallel=True
        )
        assert guardrail.run_in_parallel is True


# ---------------------------------------------------------------------------
# Output guardrail
# ---------------------------------------------------------------------------


class TestOutputGuardrail:
    def test_guardrail_triggers_on_pii(self, mock_textual_ner):
        _, client = mock_textual_ner
        client.redact.return_value = _make_redaction_result(
            "Contact [NAME_GIVEN] at [EMAIL_ADDRESS]",
            [_FakeReplacement("NAME_GIVEN"), _FakeReplacement("EMAIL_ADDRESS")],
        )
        from openai_agents_tonic_textual.base import textual_output_guardrail

        guardrail = textual_output_guardrail(api_key="test-key")
        assert guardrail.get_name() == "tonic_textual_pii_output"

        from agents import Agent, RunContextWrapper

        ctx = RunContextWrapper(context=None)
        agent = Agent(name="test")
        result = guardrail.guardrail_function(
            ctx, agent, "Contact John at john@example.com"
        )
        assert result.tripwire_triggered is True
        assert result.output_info["pii_detected"] is True
        assert result.output_info["entity_count"] == 2
        assert "[NAME_GIVEN]" in result.output_info["redacted_text"]

    def test_guardrail_passes_clean_output(self, mock_textual_ner):
        _, client = mock_textual_ner
        client.redact.return_value = _make_redaction_result(
            "The answer is 42.", []
        )
        from openai_agents_tonic_textual.base import textual_output_guardrail

        guardrail = textual_output_guardrail(api_key="test-key")

        from agents import Agent, RunContextWrapper

        ctx = RunContextWrapper(context=None)
        agent = Agent(name="test")
        result = guardrail.guardrail_function(ctx, agent, "The answer is 42.")
        assert result.tripwire_triggered is False
        assert result.output_info["pii_detected"] is False

    def test_guardrail_entity_filtering(self, mock_textual_ner):
        _, client = mock_textual_ner
        client.redact.return_value = _make_redaction_result(
            "[NAME_GIVEN] at [US_SSN]",
            [_FakeReplacement("NAME_GIVEN"), _FakeReplacement("US_SSN")],
        )
        from openai_agents_tonic_textual.base import textual_output_guardrail

        # Only trigger on US_SSN
        guardrail = textual_output_guardrail(
            api_key="test-key", entities=["US_SSN"]
        )

        from agents import Agent, RunContextWrapper

        ctx = RunContextWrapper(context=None)
        agent = Agent(name="test")
        result = guardrail.guardrail_function(
            ctx, agent, "John at 123-45-6789"
        )
        assert result.tripwire_triggered is True
        assert result.output_info["entity_count"] == 1

    def test_guardrail_entity_filtering_none_match(self, mock_textual_ner):
        _, client = mock_textual_ner
        client.redact.return_value = _make_redaction_result(
            "[NAME_GIVEN] says hello",
            [_FakeReplacement("NAME_GIVEN")],
        )
        from openai_agents_tonic_textual.base import textual_output_guardrail

        guardrail = textual_output_guardrail(
            api_key="test-key", entities=["US_SSN"]
        )

        from agents import Agent, RunContextWrapper

        ctx = RunContextWrapper(context=None)
        agent = Agent(name="test")
        result = guardrail.guardrail_function(ctx, agent, "John says hello")
        assert result.tripwire_triggered is False

    def test_guardrail_empty_output(self, mock_textual_ner):
        from openai_agents_tonic_textual.base import textual_output_guardrail

        guardrail = textual_output_guardrail(api_key="test-key")

        from agents import Agent, RunContextWrapper

        ctx = RunContextWrapper(context=None)
        agent = Agent(name="test")
        result = guardrail.guardrail_function(ctx, agent, "   ")
        assert result.tripwire_triggered is False

    def test_guardrail_stringifies_output(self, mock_textual_ner):
        """Output guardrail should handle non-string output by converting to str."""
        _, client = mock_textual_ner
        client.redact.return_value = _make_redaction_result(
            "{'name': '[NAME_GIVEN]'}",
            [_FakeReplacement("NAME_GIVEN")],
        )
        from openai_agents_tonic_textual.base import textual_output_guardrail

        guardrail = textual_output_guardrail(api_key="test-key")

        from agents import Agent, RunContextWrapper

        ctx = RunContextWrapper(context=None)
        agent = Agent(name="test")
        result = guardrail.guardrail_function(
            ctx, agent, {"name": "John Smith"}
        )
        assert result.tripwire_triggered is True


# ---------------------------------------------------------------------------
# Public API re-exports
# ---------------------------------------------------------------------------


class TestPublicApi:
    def test_textual_tools_importable(self, mock_textual_ner):
        from openai_agents_tonic_textual import textual_tools

        assert callable(textual_tools)

    def test_textual_input_guardrail_importable(self, mock_textual_ner):
        from openai_agents_tonic_textual import textual_input_guardrail

        assert callable(textual_input_guardrail)

    def test_textual_output_guardrail_importable(self, mock_textual_ner):
        from openai_agents_tonic_textual import textual_output_guardrail

        assert callable(textual_output_guardrail)
