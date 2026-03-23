# Example: OpenAI Agents SDK with Tonic Textual

A self-contained example of an OpenAI Agents SDK agent that uses Tonic Textual to redact, synthesize, and extract PII from text and files. Supports OpenAI, Anthropic, and other providers via [LiteLLM](https://docs.litellm.ai/). Optionally enables input and output guardrails that block PII before it reaches the LLM or the user.

## Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/)
- A [Tonic Textual](https://textual.tonic.ai) API key
- An API key for at least one LLM provider

## Setup

```bash
cd example/

export TONIC_TEXTUAL_API_KEY="your-textual-api-key"

# Set one or more of these depending on which model you want to use:
export OPENAI_API_KEY="your-openai-key"       # for gpt-4.1-mini (default)
export ANTHROPIC_API_KEY="your-anthropic-key"  # for claude models
```

## Run

Redact PII from plain text:

```bash
uv run agent.py "Redact this: My name is John Smith and my email is john@example.com"
```

Extract PII entities from text:

```bash
uv run agent.py "Extract entities from: My name is John Smith and my email is john@example.com"
```

List all supported PII types:

```bash
uv run agent.py "What PII types can you detect?"
```

Use a different model with `--model` (prefix with `litellm/` for non-OpenAI providers):

```bash
uv run agent.py --model gpt-4.1-nano "Redact this: Call me at 555-123-4567"
uv run agent.py --model litellm/anthropic/claude-sonnet-4-20250514 "Redact this: Call me at 555-123-4567"
```

Enable input and output PII guardrails with `--guardrails`:

```bash
uv run agent.py --guardrails "Redact this: My SSN is 123-45-6789"
```

Process a PDF file (place a PDF in this directory first):

```bash
uv run agent.py "Redact the file sample.pdf"
```

Combine options:

```bash
uv run agent.py --model gpt-4.1-nano --guardrails "Extract entities from: Jane Doe, jane@corp.com"
```

The `--model` flag accepts any OpenAI model name directly, or any [LiteLLM model string](https://docs.litellm.ai/docs/providers) with the `litellm/` prefix.

## What's happening

The agent has access to six tools:

| Tool | Purpose |
|------|---------|
| `redact_text` | Redact PII in plain text |
| `redact_json` | Redact PII in JSON strings, preserving keys and structure |
| `redact_html` | Redact PII in HTML content, preserving markup |
| `redact_file` | Redact PII in binary files (PDF, JPG, PNG, CSV, TSV) |
| `extract_entities` | Extract detected PII entities with type, value, location, and confidence |
| `list_pii_types` | List all supported PII entity types |

The LLM decides which tool to call based on your prompt.

### Guardrails

When `--guardrails` is passed, two additional safety layers are enabled:

| Guardrail | When it runs | What it does |
|-----------|-------------|--------------|
| **Input guardrail** | Before the agent sees user input | Scans the prompt for PII and blocks the run if any is found |
| **Output guardrail** | After the agent produces a response | Scans the response for PII and blocks delivery if any is found |

If a guardrail trips, the agent prints the number of PII entities detected and a redacted version of the flagged text.
