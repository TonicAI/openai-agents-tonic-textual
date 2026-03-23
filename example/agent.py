"""OpenAI Agents SDK agent with Tonic Textual PII tools and guardrails.

This example creates an agent that can:
- Redact PII from plain text, JSON, and HTML
- Redact PII from binary files (PDF, JPG, PNG, CSV, TSV)
- Extract PII entities from text
- List all supported PII entity types
- Optionally block PII in user input and/or agent output via guardrails

Supports OpenAI, Anthropic, and other providers via the ``litellm/`` model prefix.

Usage:
    uv run agent.py "Redact: John Smith, john@example.com"
    uv run agent.py "Extract entities from: John Smith, john@example.com"
    uv run agent.py --guardrails "What PII types can you detect?"
    uv run agent.py --model litellm/anthropic/claude-sonnet-4-20250514 "Redact sample.pdf"
"""

from __future__ import annotations

import asyncio
import sys

from agents import (
    Agent,
    InputGuardrailTripwireTriggered,
    OutputGuardrailTripwireTriggered,
    Runner,
)

from openai_agents_tonic_textual import (
    textual_input_guardrail,
    textual_output_guardrail,
    textual_tools,
)

DEFAULT_MODEL = "gpt-4.1-mini"

SYSTEM_PROMPT = """\
You are a helpful assistant with access to Tonic Textual PII tools.

When asked to redact text, choose the correct tool based on the input format:
- Plain text -> redact_text
- JSON strings -> redact_json
- HTML content -> redact_html
- Binary files (PDF, JPG, PNG, CSV, TSV) -> redact_file

When asked to find or inspect PII without modifying the text, use extract_entities.
When asked what PII types are supported, use list_pii_types.

Always explain what you did and what PII was found or redacted.
"""


def main() -> None:
    args = sys.argv[1:]

    if not args or args == ["--help"]:
        print("Usage: uv run agent.py [--model MODEL] [--guardrails] <prompt>")
        print()
        print("Options:")
        print("  --model MODEL   Model to use (default: gpt-4.1-mini)")
        print("                  Use litellm/ prefix for non-OpenAI providers")
        print("  --guardrails    Enable input and output PII guardrails")
        print()
        print("Examples:")
        print(
            '  uv run agent.py "Redact: My name is John Smith, email john@example.com"'
        )
        print('  uv run agent.py "Extract entities from: John Smith, john@example.com"')
        print('  uv run agent.py --guardrails "What PII types can you detect?"')
        print('  uv run agent.py --model gpt-4.1-nano "Redact sample.pdf"')
        print(
            '  uv run agent.py --model litellm/anthropic/claude-sonnet-4-20250514 "Redact this: Call me at 555-1234"'
        )
        sys.exit(1)

    model = DEFAULT_MODEL
    guardrails = False

    while args and args[0].startswith("--"):
        if args[0] == "--model":
            if len(args) < 2:
                print("Error: --model requires a model name.")
                sys.exit(1)
            model = args[1]
            args = args[2:]
        elif args[0] == "--guardrails":
            guardrails = True
            args = args[1:]
        else:
            print(f"Error: unknown option {args[0]}")
            sys.exit(1)

    if not args:
        print("Error: no prompt provided.")
        sys.exit(1)

    prompt = " ".join(args)

    # Build agent kwargs.
    agent_kwargs: dict = {
        "name": "PII Assistant",
        "instructions": SYSTEM_PROMPT,
        "model": model,
        "tools": textual_tools(),
    }

    if guardrails:
        agent_kwargs["input_guardrails"] = [textual_input_guardrail()]
        agent_kwargs["output_guardrails"] = [textual_output_guardrail()]

    agent = Agent(**agent_kwargs)

    print(f"Model: {model}")
    print(f"Guardrails: {'enabled' if guardrails else 'disabled'}")
    print(f"Prompt: {prompt}\n")

    asyncio.run(run_agent(agent, prompt))


async def run_agent(agent: Agent, prompt: str) -> None:
    try:
        result = await Runner.run(agent, prompt)
        print(f"Agent: {result.final_output}")
    except InputGuardrailTripwireTriggered as exc:
        info = exc.guardrail_result.output.output_info
        print("Input guardrail triggered -- PII detected in your prompt.")
        print(f"  Entities found: {info.get('entity_count', '?')}")
        print(f"  Redacted input: {info.get('redacted_text', 'N/A')}")
        sys.exit(1)
    except OutputGuardrailTripwireTriggered as exc:
        info = exc.guardrail_result.output.output_info
        print("Output guardrail triggered -- PII detected in agent response.")
        print(f"  Entities found: {info.get('entity_count', '?')}")
        print(f"  Redacted output: {info.get('redacted_text', 'N/A')}")
        sys.exit(1)


if __name__ == "__main__":
    main()
