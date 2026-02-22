"""
models.py — Shared data models for the Mission Control triage pipeline.

Every message that enters the system, regardless of source (email, Jira, Teams, etc.),
gets normalised into a RawMessage. After scoring, it becomes a ScoredMessage.
Using dataclasses keeps things explicit and easy to serialise to/from the database.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
from enum import Enum


class TriageBand(str, Enum):
    """
    The four output bands of the triage system.
    These map directly to the dashboard UI colours and sections.
    
    Thresholds (out of 100):
      CRITICAL >= 70  — act now
      HIGH     >= 45  — review today
      MEDIUM   >= 25  — be aware
      LOW       < 25  — FYI / auto-archive
    """
    CRITICAL = "CRITICAL"
    HIGH     = "HIGH"
    MEDIUM   = "MEDIUM"
    LOW      = "LOW"


class MessageSource(str, Enum):
    EMAIL  = "email"
    JIRA   = "jira"
    TEAMS  = "teams"
    SLACK  = "slack"
    GITHUB = "github"


@dataclass
class RawMessage:
    """
    The normalised representation of any incoming message.
    Every source connector must produce one of these.
    
    Fields intentionally kept flat — no nested source-specific objects —
    so that every scorer layer can treat all messages identically.
    Extra source-specific data (e.g. Jira priority, GitHub CI status)
    goes into the `metadata` dict.
    """
    id:                 str              # UUID, generated at ingestion
    source:             MessageSource
    sender:             str              # Display name or email address
    title:              str              # Subject line, Jira summary, etc.
    body:               str              # Plain text body (HTML stripped)
    timestamp:          datetime         # When the message was sent/created
    deadline:           Optional[datetime] = None   # Extracted deadline if any
    recipient_count:    int              = 1        # 1 = sent only to manager
    addressed_directly: bool             = True     # @mentioned or TO: (not just CC)
    is_vip_sender:      bool             = False    # Set by context scorer
    metadata:           dict             = field(default_factory=dict)


@dataclass
class ScoreBreakdown:
    """
    Stores each layer's contribution to the final score.
    This is persisted in the DB and shown in the dashboard's
    "why did this score high?" transparency panel — which directly
    addresses the hackathon's Ethical Considerations stretch goal.
    """
    signal_score:   float = 0.0   # Rule-based keyword/pattern layer (0–25)
    tfidf_score:    float = 0.0   # TF-IDF rarity signal layer (0–20)
    embedding_score: float = 0.0  # Semantic similarity via kNN (0–30)
    context_score:  float = 0.0   # Sender/source/recipient signals (0–15)
    recency_score:  float = 0.0   # Time-decay + deadline proximity (0–10)
    final_score:    float = 0.0   # Weighted sum of all above (0–100)

    # Human-readable explanation of each layer's contribution.
    # Built up incrementally by each scorer so the dashboard can show:
    # "Scored high because: [matched INCIDENT keywords] + [similar to 3 known urgent Jira tickets]"
    signal_reasons:    list = field(default_factory=list)
    tfidf_top_terms:   list = field(default_factory=list)  # Top TF-IDF terms that fired
    embedding_matches: list = field(default_factory=list)  # Nearest labelled examples


@dataclass
class ScoredMessage:
    """
    The fully scored and categorised message ready for the dashboard.
    
    For CRITICAL messages, the llm_summary and llm_action fields are populated
    by a Claude API call. For everything else they remain None — the dashboard
    falls back to showing the top signal_reasons as the explanation instead.
    """
    raw:            RawMessage
    band:           TriageBand
    breakdown:      ScoreBreakdown
    category:       str                    # e.g. "incident", "decision", "deadline", "fyi"

    # LLM-populated fields — only for CRITICAL messages
    llm_summary:    Optional[str] = None   # One-line human-readable summary of WHY this matters
    llm_action:     Optional[str] = None   # Suggested action: "Reply", "Escalate", "Approve", etc.
    llm_raw:        Optional[dict] = None  # Full LLM response stored for auditability

    scored_at:      datetime = field(default_factory=datetime.utcnow)
    is_read:        bool = False
    is_actioned:    bool = False
