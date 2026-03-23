"""Integration tests for Tonic Textual guardrails.

These tests require TONIC_TEXTUAL_API_KEY to be set in the environment.
They make real API calls to the Tonic Textual service.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from agents import Agent, GuardrailFunctionOutput

from openai_agents_tonic_textual import (
    textual_input_guardrail,
    textual_output_guardrail,
)


def _make_context():
    """Create a minimal RunContextWrapper mock."""
    return MagicMock()


def _make_agent():
    """Create a minimal Agent for guardrail invocation."""
    return Agent(name="test", instructions="test")


# ---------------------------------------------------------------------------
# Input guardrail
# ---------------------------------------------------------------------------


class TestInputGuardrail:
    def test_trips_on_pii(self):
        guardrail = textual_input_guardrail()
        result: GuardrailFunctionOutput = guardrail.guardrail_function(
            _make_context(),
            _make_agent(),
            "My name is John Smith and my SSN is 123-45-6789",
        )
        assert result.tripwire_triggered is True
        assert result.output_info["pii_detected"] is True
        assert result.output_info["entity_count"] > 0
        assert isinstance(result.output_info["redacted_text"], str)
        assert "John Smith" not in result.output_info["redacted_text"]

    def test_passes_clean_text(self):
        guardrail = textual_input_guardrail()
        result: GuardrailFunctionOutput = guardrail.guardrail_function(
            _make_context(),
            _make_agent(),
            "The weather is nice today.",
        )
        assert result.tripwire_triggered is False
        assert result.output_info["pii_detected"] is False

    def test_entity_filter(self):
        guardrail = textual_input_guardrail(entities=["US_SSN"])
        # Text with a name but no SSN -- should not trip.
        result: GuardrailFunctionOutput = guardrail.guardrail_function(
            _make_context(),
            _make_agent(),
            "My name is John Smith.",
        )
        assert result.tripwire_triggered is False

    def test_entity_filter_match(self):
        guardrail = textual_input_guardrail(entities=["EMAIL_ADDRESS"])
        result: GuardrailFunctionOutput = guardrail.guardrail_function(
            _make_context(),
            _make_agent(),
            "Email me at john@example.com please.",
        )
        assert result.tripwire_triggered is True
        assert result.output_info["entity_count"] >= 1


# ---------------------------------------------------------------------------
# Output guardrail
# ---------------------------------------------------------------------------


class TestOutputGuardrail:
    def test_trips_on_pii(self):
        guardrail = textual_output_guardrail()
        result: GuardrailFunctionOutput = guardrail.guardrail_function(
            _make_context(),
            _make_agent(),
            "The user's name is John Smith and email is john@example.com",
        )
        assert result.tripwire_triggered is True
        assert result.output_info["pii_detected"] is True
        assert result.output_info["entity_count"] > 0
        assert isinstance(result.output_info["redacted_text"], str)

    def test_passes_clean_text(self):
        guardrail = textual_output_guardrail()
        result: GuardrailFunctionOutput = guardrail.guardrail_function(
            _make_context(),
            _make_agent(),
            "Here is the information you requested.",
        )
        assert result.tripwire_triggered is False
        assert result.output_info["pii_detected"] is False

    def test_entity_filter(self):
        guardrail = textual_output_guardrail(entities=["CREDIT_CARD"])
        # Text with a name but no credit card -- should not trip.
        result: GuardrailFunctionOutput = guardrail.guardrail_function(
            _make_context(),
            _make_agent(),
            "The user's name is John Smith.",
        )
        assert result.tripwire_triggered is False
