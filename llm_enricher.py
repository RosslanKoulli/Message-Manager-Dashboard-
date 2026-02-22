"""
scorers/llm_enricher.py — Generative AI Layer: Claude API for CRITICAL Messages Only

This module is deliberately narrow in scope. It does NOT score messages —
scoring is entirely handled by the four non-generative layers. Its only job
is to generate human-readable OUTPUT for messages that have already been
determined to be CRITICAL by the ensemble scorer.

WHY ONLY CRITICAL MESSAGES:
  The non-generative pipeline scores all messages efficiently in milliseconds.
  Calling an LLM for every message would be:
    - Expensive: 33 messages/day × 30 days = ~1000 API calls/month
    - Slow: adds 1-3 seconds latency to every message
    - Unnecessary: a 92/100 scoring message already captured the urgency signals

  For CRITICAL messages (typically 2–5 per day), the LLM call adds enormous
  value because it produces:
    1. A natural-language summary that explains WHY this matters
    2. A specific suggested action ("Reply to Marcus and approve the rollback")
    3. Estimated time to resolve
  
  These are things rules and ML models genuinely can't produce — they require
  generation, not classification.

WHAT THE LLM RECEIVES:
  We send the full message content PLUS the scoring breakdown from the
  non-generative layers. This means Claude acts as an interpreter of signals
  that have already been detected, rather than re-detecting them from scratch.
  The prompt is structured to elicit specific JSON output only.

API COST MANAGEMENT:
  - We cap body length at 800 characters to limit token usage
  - We use claude-haiku (cheapest, still very capable for this task) by default
  - Results are cached: if the same external_id comes in again, we don't re-call
  - The cache is in-memory for simplicity; in production use Redis
"""

import json
import time
from typing import Optional
from dataclasses import dataclass

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

from models import RawMessage, ScoreBreakdown


# ─── CONFIG ───────────────────────────────────────────────────────────────────

# Use Haiku for speed and cost efficiency on this focused task.
# The non-generative pipeline already did the hard work of determining urgency;
# we just need Claude to articulate it clearly.
LLM_MODEL = "claude-haiku-4-5-20251001"

# Maximum body length sent to the API — truncation saves tokens
MAX_BODY_CHARS = 800

# Simple in-memory result cache: message_id → LLMEnrichmentResult
# Prevents redundant API calls if a CRITICAL message is re-processed
_cache: dict = {}


# ─── OUTPUT SCHEMA ────────────────────────────────────────────────────────────

@dataclass
class LLMEnrichmentResult:
    summary: str          # One-line explanation of WHY this is critical (max 20 words)
    suggested_action: str # Specific action for the manager: "Reply", "Escalate", "Approve X"
    estimated_minutes: int # Estimated time investment for the manager
    risk_if_ignored: str   # What happens if this is left unaddressed
    raw_response: dict     # Full Claude response for auditability


# ─── PROMPT BUILDER ───────────────────────────────────────────────────────────

def _build_prompt(message: RawMessage, breakdown: ScoreBreakdown) -> str:
    """
    Builds a structured prompt that gives Claude the message content AND
    the scoring context from the non-generative layers.
    
    We explicitly tell Claude what signals were detected so it can write
    a summary that references the actual reasons for urgency, rather than
    having to re-detect them from scratch.
    
    The JSON-only output instruction is critical — it prevents Claude from
    wrapping the response in markdown or explanation text, which would break
    our JSON parser.
    """

    # Format the signal reasons into a readable list for the prompt
    signal_context = "\n".join(f"  - {r}" for r in breakdown.signal_reasons[:5])
    tfidf_terms = ", ".join(t[0] for t in breakdown.tfidf_top_terms[:4]) if breakdown.tfidf_top_terms else "none"
    embedding_matches = ""
    if breakdown.embedding_matches:
        top_match = breakdown.embedding_matches[0]
        embedding_matches = f"Most similar historical message: \"{top_match.get('text', '')}\" (similarity: {top_match.get('similarity', 0):.2f})"

    return f"""You are a triage assistant for a busy engineering manager. A message has been flagged as CRITICAL by our automated scoring system (score: {breakdown.final_score:.0f}/100).

The automated system detected these urgency signals:
{signal_context if signal_context else "  - No specific patterns detected (elevated via semantic similarity)"}

High-signal terms found: {tfidf_terms}
{embedding_matches}

Now read the actual message and produce a brief, actionable summary.

--- MESSAGE ---
Source: {message.source.value}
From: {message.sender}
Title: {message.title}
Body: {message.body[:MAX_BODY_CHARS]}{"..." if len(message.body) > MAX_BODY_CHARS else ""}
--- END MESSAGE ---

Respond ONLY with valid JSON. No markdown, no explanation outside the JSON.

{{
  "summary": "<one sentence, max 20 words, explaining WHY this is critical and what's at risk>",
  "suggested_action": "<specific action for the manager, e.g. 'Reply to Marcus and approve the rollback' or 'Call Claire before noon to confirm headcount numbers'>",
  "estimated_minutes": <integer: how many minutes of manager time this will take>,
  "risk_if_ignored": "<one sentence: what goes wrong if the manager does nothing today>"
}}"""


# ─── MAIN ENRICHMENT FUNCTION ─────────────────────────────────────────────────

def enrich_critical_message(
    message: RawMessage,
    breakdown: ScoreBreakdown,
    api_key: Optional[str] = None,
) -> Optional[LLMEnrichmentResult]:
    """
    Calls the Claude API to generate human-readable enrichment for a CRITICAL message.
    
    Returns None if:
      - The Anthropic SDK isn't installed
      - No API key is available
      - The API call fails (we fail gracefully — the dashboard still shows
        the non-generative scoring breakdown instead)
    
    Results are cached by message ID to prevent duplicate API calls.
    
    IMPORTANT: This function should only be called AFTER the ensemble scorer
    has confirmed the message is CRITICAL (band == TriageBand.CRITICAL).
    Calling it for non-critical messages is wasteful.
    """
    # Check cache first
    if message.id in _cache:
        return _cache[message.id]

    if not ANTHROPIC_AVAILABLE:
        print("[LLMEnricher] anthropic package not installed — skipping LLM enrichment")
        return None

    import os
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        print("[LLMEnricher] No ANTHROPIC_API_KEY found — skipping LLM enrichment")
        return None

    client = anthropic.Anthropic(api_key=key)
    prompt = _build_prompt(message, breakdown)

    try:
        start = time.time()
        response = client.messages.create(
            model=LLM_MODEL,
            max_tokens=300,   # We only need a small JSON response
            messages=[{"role": "user", "content": prompt}],
        )
        elapsed = time.time() - start
        print(f"[LLMEnricher] API call completed in {elapsed:.2f}s for message '{message.id}'")

        raw_text = response.content[0].text.strip()

        # Parse the JSON response
        # We strip any accidental markdown fences that Claude might add
        raw_text = raw_text.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw_text)

        result = LLMEnrichmentResult(
            summary=parsed.get("summary", message.title),
            suggested_action=parsed.get("suggested_action", "Review and respond"),
            estimated_minutes=int(parsed.get("estimated_minutes", 5)),
            risk_if_ignored=parsed.get("risk_if_ignored", ""),
            raw_response=parsed,
        )

        # Cache the result
        _cache[message.id] = result
        return result

    except json.JSONDecodeError as e:
        print(f"[LLMEnricher] JSON parse error: {e} — raw response: {raw_text[:200]}")
        return None

    except Exception as e:
        # Broad exception catch is intentional here — we never want LLM failure
        # to crash the scoring pipeline. The dashboard degrades gracefully.
        print(f"[LLMEnricher] API error: {type(e).__name__}: {e}")
        return None
