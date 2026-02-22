"""
scorers/signal_scorer.py — Layer 1: Rule-Based Signal Detection

This is the fastest layer in the pipeline. It runs first (before any ML models)
and requires zero training data. It uses two complementary techniques:

  1. Weighted keyword group matching — regex patterns organised into semantic
     groups (INCIDENT, DEADLINE, etc.), each with a calibrated weight.

  2. spaCy NLP enrichment — goes beyond simple keyword matching by understanding
     grammatical context. For example:
       - "deadline missed"    → URGENT  (missed is a past-tense verb acting on deadline)
       - "we set a deadline"  → less urgent (deadline is the object of a neutral verb)
       - Named entity detection catches client names, monetary amounts, dates.

Why this layer exists separately from embeddings:
  Embeddings are great at semantic similarity but can miss very specific
  domain signals like "£12,000 invoice", "PROJ-891 is P1", or "@here rollback
  needed". These patterns are better caught by targeted rules.

Max score from this layer: 25 points
"""

import re
import math
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import List, Tuple

# We import spaCy lazily so the module is still importable even if spaCy
# isn't installed (useful for testing with mock data).
try:
    import spacy
    _nlp = spacy.load("en_core_web_sm")
    SPACY_AVAILABLE = True
except (ImportError, OSError):
    SPACY_AVAILABLE = False
    _nlp = None

from models import RawMessage, MessageSource


# ── KEYWORD SIGNAL GROUPS ────────────────────────────────────────────────────
#
# Each group has:
#   weight   — how much this group contributes to the score (0–10)
#   patterns — list of regex patterns. Only the FIRST match per group counts,
#              so overlapping patterns don't double-score.
#
# Weights are calibrated so that hitting multiple groups accumulates naturally
# up to the 25-point cap, rather than a single group maxing out the score.

SIGNAL_GROUPS = {
    "incident": {
        "weight": 10,
        "patterns": [
            r"\b(outage|down|degraded|unavailable)\b",
            r"\bproduction\b.{0,30}\b(fail|broke|crash|error)\b",
            r"\b(incident|sev[-\s]?[1-3]|p0|p1)\b",
            r"\brollback\b",
            r"\b(data.?loss|breach|security.?issue)\b",
        ]
    },
    "escalation": {
        "weight": 9,
        "patterns": [
            r"\bescalat(e|ed|ing|ion)\b",
            r"\b(ceo|cto|vp|exec(utive)?|board)\b",
            r"\bclient.{0,20}(angry|upset|threaten|complain|cancel)\b",
            r"\b(legal|lawsuit|compliance)\b",
        ]
    },
    "blocker": {
        "weight": 8,
        "patterns": [
            r"\b(block(ed|ing|er)|stuck|cannot proceed|waiting on you)\b",
            r"\bteam.{0,20}(wait|halt|stop)\b",
            r"\bsign.?off.{0,15}(needed|required|waiting)\b",
        ]
    },
    "deadline": {
        "weight": 7,
        "patterns": [
            r"\b(overdue|past.?due|missed.{0,10}deadline)\b",
            r"\b(asap|urgent|immediately|right now|time.sensitive)\b",
            r"\bby\s+(eod|eow|cob|today|tomorrow|monday|tuesday|wednesday|thursday|friday)\b",
            r"\b(due|deadline).{0,15}(today|tomorrow|this\s+week)\b",
        ]
    },
    "decision": {
        "weight": 7,
        "patterns": [
            r"\b(approv(e|al)|sign.?off|authoris(e|ation)|greenlight)\b",
            r"\bneed(s)?\s+your\s+(decision|input|review|go.ahead)\b",
            r"\bwaiting\s+(on|for)\s+you\b",
            r"\bcan\s+you\s+(approve|confirm|decide|review)\b",
        ]
    },
    "financial": {
        "weight": 6,
        "patterns": [
            r"[£$€]\s*[\d,]+",                      # Monetary amounts
            r"\b(invoice|budget|contract|purchase.order|po\s+#)\b",
            r"\b(overspend|cost.overrun|financial.risk)\b",
        ]
    },
    "direct_mention": {
        "weight": 5,
        "patterns": [
            # Slack/Teams @mentions
            r"@(here|channel|everyone)\b",
            r"@[A-Za-z0-9_]+",               # Any @mention (context scorer sets is_vip_sender)
        ]
    },
}

# ── JIRA PRIORITY MAPPING ────────────────────────────────────────────────────
# Jira tickets come with a built-in priority field — map these to score boosts
JIRA_PRIORITY_SCORES = {
    "highest": 10,
    "critical": 10,
    "high":     6,
    "medium":   3,
    "low":      0,
    "lowest":   0,
}

# ── spaCy DEPENDENCY PATTERNS ────────────────────────────────────────────────
# These patterns look at the grammatical role of urgency words, not just presence.
# A "deadline" as the subject of "approach" or "miss" is more urgent than
# "deadline" as the object of "set" or "discuss".
URGENT_VERB_CONTEXTS = {
    # verb -> urgency boost when a known urgency noun depends on it
    "miss":       3,
    "breach":     4,
    "violate":    4,
    "exceed":     2,
    "approach":   2,
    "overdue":    3,
    "fail":       3,
    "crash":      4,
    "break":      3,
}

URGENCY_NOUNS = {"deadline", "sla", "contract", "target", "milestone", "budget", "limit"}


@dataclass
class SignalResult:
    score: float
    reasons: List[str]
    matched_groups: List[str]
    spacy_boost: float
    top_entities: List[str]


def score(message: RawMessage) -> SignalResult:
    """
    Main entry point. Scores a single RawMessage and returns a SignalResult
    with the numeric score and human-readable reasons.

    Score is capped at 25.
    """
    combined_text = f"{message.title} {message.body}".lower()
    reasons = []
    matched_groups = []
    total = 0.0

    # ── STEP 1: Keyword group matching ──────────────────────────────────────
    for group_name, group in SIGNAL_GROUPS.items():
        for pattern in group["patterns"]:
            match = re.search(pattern, combined_text, re.IGNORECASE)
            if match:
                total += group["weight"]
                matched_groups.append(group_name)
                reasons.append(
                    f"Matched [{group_name.upper()}] signal: '{match.group(0).strip()}'"
                )
                break  # Only count each group once — avoid pattern pile-on

    # ── STEP 2: Source-specific structured signals ───────────────────────────
    # These come from structured API data, not text, so they're more reliable.
    
    if message.source == MessageSource.JIRA:
        priority = str(message.metadata.get("priority", "")).lower()
        boost = JIRA_PRIORITY_SCORES.get(priority, 0)
        if boost > 0:
            total += boost
            reasons.append(f"Jira ticket priority: {priority.upper()} (+{boost})")

    if message.source == MessageSource.GITHUB:
        ci_status = message.metadata.get("ci_status", "")
        if ci_status in ("failed", "error"):
            total += 4
            reasons.append("GitHub CI/CD pipeline failure detected")

    # ── STEP 3: spaCy grammatical context analysis ───────────────────────────
    # Only runs if spaCy loaded successfully. Falls back gracefully if not.
    spacy_boost = 0.0
    entities = []

    if SPACY_AVAILABLE and _nlp is not None:
        # We only process the first 500 chars to keep inference fast
        doc = _nlp(f"{message.title} {message.body}"[:500])

        # 3a. Dependency-aware urgency detection
        for token in doc:
            verb_lemma = token.lemma_.lower()
            if verb_lemma in URGENT_VERB_CONTEXTS:
                # Check if any child of this verb is an urgency-related noun
                for child in token.children:
                    if child.lemma_.lower() in URGENCY_NOUNS:
                        boost = URGENT_VERB_CONTEXTS[verb_lemma]
                        spacy_boost += boost
                        reasons.append(
                            f"Grammatical urgency: '{child.text} {token.text}' "
                            f"(verb-noun dependency, +{boost})"
                        )

        # 3b. Named entity extraction — surfaces money, dates, organisations
        for ent in doc.ents:
            if ent.label_ == "MONEY":
                entities.append(f"Financial amount: {ent.text}")
                spacy_boost += 2
            elif ent.label_ == "DATE":
                entities.append(f"Date mentioned: {ent.text}")
                # Dates alone are moderate signals; deadline proximity is handled by recency scorer
            elif ent.label_ == "ORG" and ent.text.lower() not in {"slack", "jira", "github", "teams"}:
                entities.append(f"Organisation mentioned: {ent.text}")

        total += min(spacy_boost, 8)  # Cap the spaCy bonus to avoid over-inflation

    final = min(round(total, 2), 25.0)

    return SignalResult(
        score=final,
        reasons=reasons,
        matched_groups=matched_groups,
        spacy_boost=spacy_boost,
        top_entities=entities,
    )
