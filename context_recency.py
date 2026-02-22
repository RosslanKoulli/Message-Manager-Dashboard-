"""
scorers/context_recency.py — Layers 4 & 5: Context Scorer + Recency Scorer

These two layers are pure rule-based and run in microseconds.
They don't require any ML models — just structured data about WHO sent
the message, FROM WHERE, and WHEN.

LAYER 4: Context Scorer (0–15 points)
  Answers: "Who sent this, and does that matter?"
  
  The core insight is that importance is heavily context-dependent.
  An email sent directly to the manager from the CEO is categorically
  different from the same email CC'd to a mailing list of 200 people.
  
  Signals scored:
    - VIP sender match (configured by manager)
    - Source platform weight (email/teams > jira > slack/github)
    - Whether manager is directly addressed vs. mass CC'd
    - Whether manager is the sole recipient (most intentional)

LAYER 5: Recency Scorer (0–10 points)
  Answers: "How time-sensitive is this right now?"
  
  Two sub-signals:
    a) Message age: older messages should gradually fall in the feed.
       We use exponential decay so a 1-hour-old message still scores ~9pts
       but a 48-hour-old message scores ~1pt.
       
    b) Deadline proximity: if the message or its linked Jira ticket has a
       deadline, the closer we are to that deadline, the more the score
       is boosted. An overdue item gets a hard maximum boost.

Combined max from this file: 25 points
"""

import math
from datetime import datetime, timezone
from typing import Optional, List
from dataclasses import dataclass

from models import RawMessage, MessageSource


# ─── CONTEXT SCORER CONFIG ────────────────────────────────────────────────────

# Base score contribution for each source platform.
# These reflect how intentional/direct communication on each platform tends to be.
# Email and Teams are typically more deliberate; GitHub notifications are often automated.
SOURCE_BASE_SCORES = {
    MessageSource.EMAIL:  8,
    MessageSource.TEAMS:  7,
    MessageSource.JIRA:   6,
    MessageSource.SLACK:  6,
    MessageSource.GITHUB: 4,
}

# Default VIP senders (overridden by manager_config in production)
# These would be loaded from the database at runtime, not hardcoded
DEFAULT_VIP_SENDERS: List[str] = []


@dataclass
class ContextResult:
    score: float            # 0–15
    reasons: List[str]


@dataclass
class RecencyResult:
    score: float            # 0–10
    hours_old: float
    deadline_boost: float
    is_overdue: bool


# ─── CONTEXT SCORER ───────────────────────────────────────────────────────────

def score_context(
    message: RawMessage,
    vip_senders: Optional[List[str]] = None,
) -> ContextResult:
    """
    Scores the message based on WHO sent it and WHICH CHANNEL it came from.
    
    This layer is what makes the system personalised — a manager who works
    closely with a specific client or executive can add them to VIP senders
    and all their messages will automatically bubble up.
    
    Max: 15 points
    """
    if vip_senders is None:
        vip_senders = DEFAULT_VIP_SENDERS

    score = 0.0
    reasons = []

    # ── Platform base score ──────────────────────────────────────────────────
    base = SOURCE_BASE_SCORES.get(message.source, 5)
    score += base
    reasons.append(f"Platform: {message.source.value} (base +{base})")

    # ── VIP sender ───────────────────────────────────────────────────────────
    # We normalise both sides to lowercase for robust matching.
    # In production, you'd also match against display names, not just emails.
    sender_lower = message.sender.lower()
    for vip in vip_senders:
        if vip.lower() in sender_lower:
            score += 10
            reasons.append(f"VIP sender match: '{message.sender}' (+10)")
            break  # Only apply VIP boost once

    # ── Direct addressing ────────────────────────────────────────────────────
    # A message where the manager is in the TO: field (not CC) or is @mentioned
    # directly is more intentional than a mass notification.
    if message.addressed_directly:
        score += 4
        reasons.append("Manager directly addressed (TO: / @mention) (+4)")

    # ── Sole recipient ───────────────────────────────────────────────────────
    # If the manager is the ONLY person receiving this message, it was sent
    # specifically for them. This is a very strong signal.
    if message.recipient_count == 1:
        score += 3
        reasons.append("Sole recipient — message sent only to manager (+3)")
    elif message.recipient_count <= 3:
        score += 1
        reasons.append(f"Small recipient group ({message.recipient_count} people) (+1)")

    # Cap at 15 (we don't want context alone to overwhelm the ML signals)
    return ContextResult(score=min(round(score, 2), 15.0), reasons=reasons)


# ─── RECENCY SCORER ───────────────────────────────────────────────────────────

# Decay constant: controls how fast score drops with age.
# With λ=0.08: 1hr → ~9.2pts, 8hr → ~5.3pts, 24hr → ~1.5pts, 48hr → ~0.2pts
# You can tune this constant — higher λ = faster decay = system prefers very new messages
DECAY_LAMBDA = 0.08


def score_recency(message: RawMessage) -> RecencyResult:
    """
    Applies exponential time decay to the message's age.
    
    Formula: score = MAX_PTS × e^(-λ × hours_old)
    
    Where e is Euler's number (~2.718). The exponential decay ensures that:
      - Very recent messages (< 1 hour) retain almost full recency score
      - The score drops smoothly and naturally, not in discrete steps
      - Very old messages approach 0 but never go negative
    
    Separately, deadline proximity applies a hard boost on top of the decay,
    because a 2-day-old message with a deadline in 1 hour is still urgent.
    
    Max: 10 points
    """
    now = datetime.now(timezone.utc)

    # Normalise timestamp to UTC (handle naive datetimes from some APIs)
    msg_time = message.timestamp
    if msg_time.tzinfo is None:
        msg_time = msg_time.replace(tzinfo=timezone.utc)

    hours_old = max((now - msg_time).total_seconds() / 3600.0, 0.0)

    # Exponential decay for message age
    time_score = 10.0 * math.exp(-DECAY_LAMBDA * hours_old)

    # ── Deadline proximity boost ──────────────────────────────────────────────
    deadline_boost = 0.0
    is_overdue = False

    if message.deadline is not None:
        deadline = message.deadline
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)

        hours_until_deadline = (deadline - now).total_seconds() / 3600.0

        if hours_until_deadline < 0:
            # Overdue — hard maximum boost regardless of message age
            deadline_boost = 5.0
            is_overdue = True
        elif hours_until_deadline < 2:
            deadline_boost = 4.5
        elif hours_until_deadline < 6:
            deadline_boost = 3.5
        elif hours_until_deadline < 24:
            deadline_boost = 2.0
        elif hours_until_deadline < 72:
            deadline_boost = 0.8

    final_score = min(time_score + deadline_boost, 10.0)

    return RecencyResult(
        score=round(final_score, 2),
        hours_old=round(hours_old, 1),
        deadline_boost=round(deadline_boost, 2),
        is_overdue=is_overdue,
    )
