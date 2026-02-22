"""
pipeline.py — The Triage Pipeline Orchestrator

This is the central coordinator. It takes a RawMessage, runs it through all
five scoring layers in the correct order, combines the scores using calibrated
weights, assigns a TriageBand, and optionally calls Claude for CRITICAL messages.

EXECUTION ORDER:
  1. Signal Scorer    (fast, always runs)   → catches obvious urgency patterns
  2. TF-IDF Scorer    (fast, always runs)   → catches domain-unusual terms
  3. Context Scorer   (fast, always runs)   → sender + platform signals
  4. Recency Scorer   (fast, always runs)   → time decay + deadline proximity
  5. Embedding Scorer (medium, ~10ms)       → semantic similarity via kNN
  6. LLM Enricher     (slow, ~1.5s)         → CRITICAL messages only

SCORE COMBINATION:
  The final score is a WEIGHTED SUM of all layer contributions.
  
  Weights are tuned so that:
    - No single layer can push a message to CRITICAL alone
    - The LLM layer is excluded from scoring (it only generates summaries)
    - The embedding layer has the highest weight because it's the most
      semantically sophisticated non-generative signal
  
  Layer weights (all scale to their own max):
    Signal:    25pt max   (rule-based urgency keywords + structured data)
    TF-IDF:    20pt max   (domain-unusual terms in YOUR corpus)
    Context:   15pt max   (sender/platform/addressing signals)
    Recency:   10pt max   (time decay + deadline proximity)
    Embedding: 30pt max   (semantic similarity to labelled examples)
    ─────────────────────
    TOTAL:    100pt max

TRIAGE BANDS:
  CRITICAL  >= 70  →  Act now. LLM enrichment triggered.
  HIGH      >= 45  →  Review today.
  MEDIUM    >= 25  →  Be aware.
  LOW        < 25  →  FYI / archive.

CATEGORY INFERENCE:
  Even without the LLM, we assign a category to each message based on which
  signal groups and embedding predictions fired. This drives the category
  badge in the dashboard UI (INCIDENT, DECISION, DEADLINE, etc.).
"""

import os
import asyncio
from typing import Optional, List
from datetime import datetime

from models import RawMessage, ScoredMessage, ScoreBreakdown, TriageBand, MessageSource
from scorers import signal_scorer, tfidf_scorer, context_recency
from scorers import embedding_scorer, llm_enricher
from scorers.tfidf_scorer import ingest_document


# ─── BAND THRESHOLDS ─────────────────────────────────────────────────────────

BAND_THRESHOLDS = {
    TriageBand.CRITICAL: 70.0,
    TriageBand.HIGH:     45.0,
    TriageBand.MEDIUM:   25.0,
    TriageBand.LOW:       0.0,
}


def _assign_band(score: float) -> TriageBand:
    """Maps a 0–100 numeric score to a TriageBand."""
    if score >= BAND_THRESHOLDS[TriageBand.CRITICAL]:
        return TriageBand.CRITICAL
    elif score >= BAND_THRESHOLDS[TriageBand.HIGH]:
        return TriageBand.HIGH
    elif score >= BAND_THRESHOLDS[TriageBand.MEDIUM]:
        return TriageBand.MEDIUM
    else:
        return TriageBand.LOW


# ─── CATEGORY INFERENCE ───────────────────────────────────────────────────────

# Maps signal group names to message categories shown in the dashboard
SIGNAL_GROUP_TO_CATEGORY = {
    "incident":       "incident",
    "escalation":     "escalation",
    "blocker":        "blocker",
    "deadline":       "deadline",
    "decision":       "decision",
    "financial":      "financial",
    "direct_mention": "mention",
}


def _infer_category(
    signal_result,
    embedding_result,
    message: RawMessage,
) -> str:
    """
    Infers a human-readable category from the scoring signals.
    
    Priority order: signal groups > embedding prediction > source-specific defaults.
    This means rule-based signals take precedence (they're more specific) but the
    embedding prediction provides a good fallback when no rules fired.
    """
    # Check signal groups in priority order
    for group in ["incident", "escalation", "blocker", "deadline", "decision", "financial"]:
        if group in signal_result.matched_groups:
            return SIGNAL_GROUP_TO_CATEGORY[group]

    # Fall back to embedding's predicted band (which encodes category implicitly)
    if embedding_result.predicted_band:
        if embedding_result.predicted_band == "CRITICAL":
            return "urgent"
        elif embedding_result.predicted_band == "HIGH":
            return "attention_needed"

    # Source-specific defaults
    if message.source == MessageSource.JIRA:
        return "jira_update"
    elif message.source == MessageSource.GITHUB:
        return "code_review"

    return "fyi"


# ─── MAIN PIPELINE FUNCTION ───────────────────────────────────────────────────

def run(
    message: RawMessage,
    vip_senders: Optional[List[str]] = None,
    enable_llm: bool = True,
    api_key: Optional[str] = None,
) -> ScoredMessage:
    """
    Runs a RawMessage through the complete triage pipeline.
    
    Args:
        message:      The normalised incoming message from any source.
        vip_senders:  List of sender identifiers to treat as VIP (from manager_config).
        enable_llm:   Set to False to skip LLM enrichment entirely (useful for testing
                      or batch re-scoring without API costs).
        api_key:      Anthropic API key. Falls back to ANTHROPIC_API_KEY env var.
    
    Returns:
        ScoredMessage with all scores, breakdown, band, category, and optional LLM fields.
    
    IMPORTANT NOTES:
      - This function is synchronous. In your FastAPI app, wrap it in
        asyncio.to_thread() when called from an async endpoint.
      - The TF-IDF corpus is updated AFTER scoring (see ingest_document call at the end).
        Order matters: score first, then add to corpus, to avoid the message inflating
        its own IDF values.
    """

    # ── LAYER 1: Signal Scorer ───────────────────────────────────────────────
    sig = signal_scorer.score(message)

    # ── LAYER 2: TF-IDF Scorer ──────────────────────────────────────────────
    tfidf = tfidf_scorer.score(message)

    # ── LAYER 3: Context Scorer ─────────────────────────────────────────────
    ctx = context_recency.score_context(message, vip_senders=vip_senders)

    # ── LAYER 4: Recency Scorer ─────────────────────────────────────────────
    rec = context_recency.score_recency(message)

    # ── LAYER 5: Embedding Scorer ────────────────────────────────────────────
    emb = embedding_scorer.score(message)

    # ── COMBINE SCORES ───────────────────────────────────────────────────────
    # Each layer contributes up to its own maximum:
    #   signal:    0–25
    #   tfidf:     0–20
    #   context:   0–15
    #   recency:   0–10
    #   embedding: 0–30
    # Total max: 100
    final_score = (
        sig.score +
        tfidf.score +
        ctx.score +
        rec.score +
        emb.score
    )
    final_score = round(min(final_score, 100.0), 2)

    # ── ASSIGN BAND ──────────────────────────────────────────────────────────
    band = _assign_band(final_score)

    # ── BUILD SCORE BREAKDOWN ─────────────────────────────────────────────────
    # The breakdown is persisted in the DB and shown in the dashboard's
    # "Why did this score X?" transparency panel.
    breakdown = ScoreBreakdown(
        signal_score=sig.score,
        tfidf_score=tfidf.score,
        embedding_score=emb.score,
        context_score=ctx.score,
        recency_score=rec.score,
        final_score=final_score,
        signal_reasons=sig.reasons + ctx.reasons,
        tfidf_top_terms=tfidf.top_terms,
        embedding_matches=emb.neighbours,
    )

    # ── INFER CATEGORY ───────────────────────────────────────────────────────
    category = _infer_category(sig, emb, message)

    # ── LLM ENRICHMENT (CRITICAL ONLY) ───────────────────────────────────────
    llm_summary = None
    llm_action = None
    llm_raw = None

    if band == TriageBand.CRITICAL and enable_llm:
        llm_result = llm_enricher.enrich_critical_message(
            message=message,
            breakdown=breakdown,
            api_key=api_key,
        )
        if llm_result:
            llm_summary = llm_result.summary
            llm_action  = llm_result.suggested_action
            llm_raw     = llm_result.raw_response
            # Add the full risk context to the reasons list for the UI
            breakdown.signal_reasons.append(
                f"AI assessment: {llm_result.risk_if_ignored}"
            )

    # ── UPDATE TF-IDF CORPUS ─────────────────────────────────────────────────
    # AFTER scoring — critical that this comes last to avoid self-inflation
    ingest_document(f"{message.title} {message.body}")

    return ScoredMessage(
        raw=message,
        band=band,
        breakdown=breakdown,
        category=category,
        llm_summary=llm_summary,
        llm_action=llm_action,
        llm_raw=llm_raw,
    )


def batch_run(
    messages: List[RawMessage],
    vip_senders: Optional[List[str]] = None,
    enable_llm: bool = True,
) -> List[ScoredMessage]:
    """
    Scores a list of messages and returns them sorted by priority score descending.
    
    LLM enrichment is applied to CRITICAL messages only, in a second pass after
    all non-generative scoring is complete. This means the non-generative pipeline
    runs at full speed for all messages, and only then do we make the (slow) LLM
    calls for the few messages that truly need them.
    
    This is also where you'd add parallel LLM calls if you have multiple CRITICAL
    messages — asyncio.gather() over the llm_enricher calls.
    """
    # Non-generative scoring pass: fast, all messages
    scored = []
    for msg in messages:
        result = run(msg, vip_senders=vip_senders, enable_llm=False)
        scored.append(result)

    # LLM enrichment pass: slow, CRITICAL messages only
    if enable_llm:
        critical_count = 0
        for result in scored:
            if result.band == TriageBand.CRITICAL:
                critical_count += 1
                llm_result = llm_enricher.enrich_critical_message(
                    message=result.raw,
                    breakdown=result.breakdown,
                )
                if llm_result:
                    result.llm_summary = llm_result.summary
                    result.llm_action  = llm_result.suggested_action
                    result.llm_raw     = llm_result.raw_response

        print(f"[Pipeline] Scored {len(scored)} messages. "
              f"{critical_count} CRITICAL → LLM enriched.")

    # Sort by final score descending
    scored.sort(key=lambda s: s.breakdown.final_score, reverse=True)
    return scored


def explain(scored: ScoredMessage) -> str:
    """
    Generates a human-readable explanation of why a message received its score.
    
    This is the "show your working" function — intended for the dashboard's
    "Why did this score X?" tooltip/panel. It's completely rule-based,
    built from the scoring breakdown, so it's 100% auditable and transparent.
    
    This directly addresses the hackathon's Ethical Considerations stretch goal:
    transparency and trust in AI-generated insights.
    """
    b = scored.breakdown
    lines = [
        f"FINAL SCORE: {b.final_score:.0f}/100 → {scored.band.value}",
        f"CATEGORY: {scored.category}",
        "",
        "SCORE BREAKDOWN:",
        f"  Semantic similarity (embedding):  {b.embedding_score:5.1f} / 30",
        f"  Urgency signals (rules + spaCy):  {b.signal_score:5.1f} / 25",
        f"  Domain terms (TF-IDF):            {b.tfidf_score:5.1f} / 20",
        f"  Sender & platform context:        {b.context_score:5.1f} / 15",
        f"  Recency & deadline proximity:     {b.recency_score:5.1f} / 10",
        "",
    ]

    if b.signal_reasons:
        lines.append("SIGNALS DETECTED:")
        for reason in b.signal_reasons[:5]:
            lines.append(f"  · {reason}")

    if b.tfidf_top_terms:
        terms_str = ", ".join(f"'{t}' ({w:.3f})" for t, w in b.tfidf_top_terms[:3])
        lines.append(f"\nHIGH-IDF TERMS: {terms_str}")

    if b.embedding_matches:
        lines.append("\nSIMILAR HISTORICAL MESSAGES:")
        for match in b.embedding_matches[:3]:
            lines.append(
                f"  · [{match['band']}] \"{match['text']}\" "
                f"(similarity: {match['similarity']:.2f})"
            )

    if scored.llm_summary:
        lines.append(f"\nAI SUMMARY: {scored.llm_summary}")
        lines.append(f"SUGGESTED ACTION: {scored.llm_action}")

    return "\n".join(lines)
