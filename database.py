"""
database.py — Database Layer

Uses SQLAlchemy Core (not ORM) for direct SQL control and performance.
All schema creation, queries, and helper functions live here.

Setup:
  1. Create a PostgreSQL database: createdb mission_control
  2. Set DATABASE_URL in your .env: postgresql://user:pass@localhost/mission_control
  3. Call init_db() once on startup — it creates all tables idempotently.

Why SQLAlchemy Core instead of ORM:
  For a hackathon dashboard the query patterns are simple and predictable.
  Core gives us raw SQL control, explicit column types, and no hidden N+1
  query surprises — which matters when we're inserting dozens of scored
  messages per poll cycle.
"""

import os
import uuid
import json
from datetime import datetime, timezone
from contextlib import contextmanager
from typing import Optional, List, Dict, Any

from sqlalchemy import (
    create_engine, MetaData, Table, Column, Index,
    String, Text, Float, Boolean, Integer, DateTime,
    Enum as SAEnum, JSON, text, insert, update, select, and_, desc
)
from sqlalchemy.pool import NullPool

from models import TriageBand, MessageSource

# ── ENGINE ────────────────────────────────────────────────────────────────────

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost/mission_control"
)

# NullPool: don't maintain a connection pool. In a long-running FastAPI app
# you'd use QueuePool instead, but NullPool keeps things predictable for demos.
engine = create_engine(DATABASE_URL, poolclass=NullPool, echo=False)
metadata = MetaData()

# ── TABLE DEFINITIONS ─────────────────────────────────────────────────────────

# sources — one row per connected integration
sources = Table("sources", metadata,
    Column("id",                String(36),  primary_key=True, default=lambda: str(uuid.uuid4())),
    Column("source_type",       String(20),  nullable=False),   # email, jira, teams, slack, github
    Column("display_name",      String(100), nullable=False),
    Column("credentials",       JSON,        nullable=True),    # encrypted in production
    Column("poll_interval_mins",Integer,     default=5),
    Column("is_enabled",        Boolean,     default=True),
    Column("synced_at",         DateTime(timezone=True), nullable=True),
    Column("last_error",        Text,        nullable=True),
    Column("created_at",        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)),
)

# raw_messages — one row per ingested message, before scoring
raw_messages = Table("raw_messages", metadata,
    Column("id",                String(36),  primary_key=True, default=lambda: str(uuid.uuid4())),
    Column("source_id",         String(36),  nullable=False),   # FK → sources.id
    Column("external_id",       String(200), nullable=False),   # Native ID from source
    Column("sender",            String(200), nullable=True),
    Column("title",             Text,        nullable=True),
    Column("body",              Text,        nullable=True),
    Column("recipients",        JSON,        nullable=True),
    Column("metadata",          JSON,        nullable=True),    # Priority, labels, etc.
    Column("message_ts",        DateTime(timezone=True), nullable=True),
    Column("deadline",          DateTime(timezone=True), nullable=True),
    Column("ingested_at",       DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)),
)

# scored_messages — one row per scored message (1:1 with raw_messages)
scored_messages = Table("scored_messages", metadata,
    Column("id",                String(36),  primary_key=True, default=lambda: str(uuid.uuid4())),
    Column("raw_message_id",    String(36),  nullable=False),   # FK → raw_messages.id
    Column("source_type",       String(20),  nullable=True),    # Denormalised for fast queries
    Column("sender",            String(200), nullable=True),    # Denormalised for fast queries
    Column("title",             Text,        nullable=True),    # Denormalised for fast queries
    Column("body",              Text,        nullable=True),    # Denormalised for fast queries
    Column("message_ts",        DateTime(timezone=True), nullable=True),

    # Scores
    Column("final_score",       Float,       nullable=False),
    Column("triage_band",       String(20),  nullable=False),   # CRITICAL/HIGH/MEDIUM/LOW
    Column("llm_score",         Float,       default=0.0),
    Column("signal_score",      Float,       default=0.0),
    Column("tfidf_score",       Float,       default=0.0),
    Column("embedding_score",   Float,       default=0.0),
    Column("context_score",     Float,       default=0.0),
    Column("recency_score",     Float,       default=0.0),

    # Category and scoring explanation
    Column("category",          String(50),  nullable=True),
    Column("signal_reasons",    JSON,        nullable=True),    # List of reason strings
    Column("embedding_matches", JSON,        nullable=True),    # Top-3 kNN neighbours

    # LLM enrichment (CRITICAL only)
    Column("llm_summary",       Text,        nullable=True),
    Column("llm_action",        Text,        nullable=True),
    Column("llm_raw",           JSON,        nullable=True),

    # Manager interaction state
    Column("is_read",           Boolean,     default=False),
    Column("is_actioned",       Boolean,     default=False),
    Column("scored_at",         DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)),
)

# score_feedback — manager corrections that feed back into the embedding library
score_feedback = Table("score_feedback", metadata,
    Column("id",                String(36),  primary_key=True, default=lambda: str(uuid.uuid4())),
    Column("scored_message_id", String(36),  nullable=False),
    Column("system_band",       String(20),  nullable=False),
    Column("manager_band",      String(20),  nullable=False),
    Column("created_at",        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)),
)

# daily_digest — AI-generated daily briefings
daily_digest = Table("daily_digest", metadata,
    Column("id",                String(36),  primary_key=True, default=lambda: str(uuid.uuid4())),
    Column("generated_at",      DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)),
    Column("period_start",      DateTime(timezone=True), nullable=True),
    Column("period_end",        DateTime(timezone=True), nullable=True),
    Column("top_risk",          Text,        nullable=True),
    Column("patterns_detected", Text,        nullable=True),
    Column("proactive_rec",     Text,        nullable=True),
    Column("message_count",     Integer,     default=0),
    Column("critical_count",    Integer,     default=0),
)

# manager_config — single-row configuration for the manager
manager_config = Table("manager_config", metadata,
    Column("id",                String(36),  primary_key=True, default="default"),
    Column("vip_senders",       JSON,        default=list),
    Column("source_weights",    JSON,        default=dict),
    Column("poll_interval_mins",Integer,     default=5),
    Column("llm_threshold",     Float,       default=15.0),
    Column("management_style",  String(50),  default="data-driven"),
    Column("updated_at",        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)),
)

# ── INDEXES ───────────────────────────────────────────────────────────────────
# These dramatically speed up the most common dashboard queries.

Index("ix_scored_band_ts",    scored_messages.c.triage_band, scored_messages.c.message_ts.desc())
Index("ix_scored_ts",         scored_messages.c.message_ts.desc())
Index("ix_scored_read",       scored_messages.c.is_read)
Index("ix_raw_ext_id",        raw_messages.c.external_id, raw_messages.c.source_id, unique=True)

# ── SETUP ─────────────────────────────────────────────────────────────────────

def init_db():
    """
    Creates all tables if they don't exist. Safe to call on every startup.
    Also seeds the manager_config row if missing.
    """
    metadata.create_all(engine)

    # Ensure the manager_config singleton exists
    with engine.connect() as conn:
        existing = conn.execute(
            select(manager_config).where(manager_config.c.id == "default")
        ).fetchone()
        if not existing:
            conn.execute(insert(manager_config).values(
                id="default",
                vip_senders=[],
                source_weights={},
                poll_interval_mins=5,
                llm_threshold=15.0,
                management_style="data-driven",
                updated_at=datetime.now(timezone.utc),
            ))
            conn.commit()

    print("[DB] Schema ready.")


@contextmanager
def get_conn():
    """Context manager for a single database connection. Always commits or rolls back."""
    conn = engine.connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ── DEDUP CHECK ───────────────────────────────────────────────────────────────

def message_already_ingested(source_id: str, external_id: str) -> bool:
    """
    Returns True if we've already seen this message from this source.
    Uses the unique index on (external_id, source_id) for O(1) lookup.
    This is the deduplication guard — prevents re-scoring the same message
    every time the poller runs.
    """
    with get_conn() as conn:
        row = conn.execute(
            select(raw_messages.c.id).where(
                and_(
                    raw_messages.c.external_id == external_id,
                    raw_messages.c.source_id   == source_id,
                )
            )
        ).fetchone()
        return row is not None


# ── INSERT ────────────────────────────────────────────────────────────────────

def insert_raw_message(
    source_id: str,
    external_id: str,
    sender: str,
    title: str,
    body: str,
    message_ts: datetime,
    recipients: Optional[list] = None,
    deadline: Optional[datetime] = None,
    metadata: Optional[dict] = None,
) -> str:
    """Inserts a raw message and returns its generated UUID."""
    msg_id = str(uuid.uuid4())
    with get_conn() as conn:
        conn.execute(insert(raw_messages).values(
            id=msg_id,
            source_id=source_id,
            external_id=external_id,
            sender=sender,
            title=title,
            body=body,
            message_ts=message_ts,
            recipients=recipients or [],
            deadline=deadline,
            metadata=metadata or {},
            ingested_at=datetime.now(timezone.utc),
        ))
    return msg_id


def insert_scored_message(
    raw_message_id: str,
    scored,  # ScoredMessage from pipeline
    source_type: str,
) -> str:
    """
    Persists a scored message. Takes the ScoredMessage dataclass from pipeline.py
    and flattens it into the DB schema.
    """
    row_id = str(uuid.uuid4())
    b = scored.breakdown
    with get_conn() as conn:
        conn.execute(insert(scored_messages).values(
            id=row_id,
            raw_message_id=raw_message_id,
            source_type=source_type,
            sender=scored.raw.sender,
            title=scored.raw.title,
            body=scored.raw.body,
            message_ts=scored.raw.timestamp,

            final_score=b.final_score,
            triage_band=scored.band.value,
            signal_score=b.signal_score,
            tfidf_score=b.tfidf_score,
            embedding_score=b.embedding_score,
            context_score=b.context_score,
            recency_score=b.recency_score,

            category=scored.category,
            signal_reasons=b.signal_reasons,
            embedding_matches=b.embedding_matches,

            llm_summary=scored.llm_summary,
            llm_action=scored.llm_action,
            llm_raw=scored.llm_raw,

            is_read=False,
            is_actioned=False,
            scored_at=datetime.now(timezone.utc),
        ))
    return row_id


# ── QUERIES ───────────────────────────────────────────────────────────────────

def get_feed(
    limit: int = 50,
    band_filter: Optional[str] = None,
    source_filter: Optional[str] = None,
    unread_only: bool = False,
) -> List[Dict]:
    """
    Returns the main feed for the dashboard, newest first.
    Supports optional filtering by band and source.
    
    This is the primary query called on every page load and poll.
    The (triage_band, message_ts) index makes band filtering very fast.
    """
    with get_conn() as conn:
        q = select(scored_messages).order_by(
            # Primary sort: final_score descending (highest priority first)
            scored_messages.c.final_score.desc(),
            # Secondary: most recent first within same score band
            scored_messages.c.message_ts.desc()
        ).limit(limit)

        if band_filter:
            q = q.where(scored_messages.c.triage_band == band_filter.upper())
        if source_filter:
            q = q.where(scored_messages.c.source_type == source_filter.lower())
        if unread_only:
            q = q.where(scored_messages.c.is_read == False)

        rows = conn.execute(q).fetchall()
        return [dict(row._mapping) for row in rows]


def get_latest_digest() -> Optional[Dict]:
    """Returns the most recently generated daily digest."""
    with get_conn() as conn:
        row = conn.execute(
            select(daily_digest).order_by(daily_digest.c.generated_at.desc()).limit(1)
        ).fetchone()
        return dict(row._mapping) if row else None


def mark_message_read(message_id: str) -> None:
    """Marks a scored message as read."""
    with get_conn() as conn:
        conn.execute(
            update(scored_messages)
            .where(scored_messages.c.id == message_id)
            .values(is_read=True)
        )


def insert_feedback(scored_message_id: str, system_band: str, manager_band: str) -> None:
    """Records a manager band correction for the learning loop."""
    with get_conn() as conn:
        conn.execute(insert(score_feedback).values(
            id=str(uuid.uuid4()),
            scored_message_id=scored_message_id,
            system_band=system_band,
            manager_band=manager_band,
            created_at=datetime.now(timezone.utc),
        ))


def get_sources() -> List[Dict]:
    """Returns all configured sources."""
    with get_conn() as conn:
        rows = conn.execute(
            select(sources).order_by(sources.c.created_at)
        ).fetchall()
        # Strip credentials from response (never send tokens to frontend)
        result = []
        for row in rows:
            d = dict(row._mapping)
            d.pop('credentials', None)
            result.append(d)
        return result


def update_source_sync(source_id: str, error: Optional[str] = None) -> None:
    """Updates the last sync time and optional error for a source."""
    with get_conn() as conn:
        conn.execute(
            update(sources)
            .where(sources.c.id == source_id)
            .values(
                synced_at=datetime.now(timezone.utc),
                last_error=error,
            )
        )


def get_config() -> Dict:
    """Returns the manager config row."""
    with get_conn() as conn:
        row = conn.execute(
            select(manager_config).where(manager_config.c.id == "default")
        ).fetchone()
        return dict(row._mapping) if row else {}


def update_config(patch: Dict) -> None:
    """Patches the manager config."""
    patch['updated_at'] = datetime.now(timezone.utc)
    with get_conn() as conn:
        conn.execute(
            update(manager_config)
            .where(manager_config.c.id == "default")
            .values(**patch)
        )


def insert_digest(
    top_risk: str,
    patterns_detected: str,
    proactive_rec: str,
    period_start: datetime,
    period_end: datetime,
    message_count: int,
    critical_count: int,
) -> str:
    """Saves a newly generated daily digest."""
    row_id = str(uuid.uuid4())
    with get_conn() as conn:
        conn.execute(insert(daily_digest).values(
            id=row_id,
            generated_at=datetime.now(timezone.utc),
            period_start=period_start,
            period_end=period_end,
            top_risk=top_risk,
            patterns_detected=patterns_detected,
            proactive_rec=proactive_rec,
            message_count=message_count,
            critical_count=critical_count,
        ))
    return row_id


def get_messages_for_digest(hours: int = 24) -> List[Dict]:
    """
    Returns scored messages from the last N hours — used as input
    to the daily digest LLM prompt.
    """
    from datetime import timedelta
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    with get_conn() as conn:
        rows = conn.execute(
            select(
                scored_messages.c.source_type,
                scored_messages.c.sender,
                scored_messages.c.title,
                scored_messages.c.triage_band,
                scored_messages.c.final_score,
                scored_messages.c.category,
                scored_messages.c.llm_summary,
            )
            .where(scored_messages.c.message_ts >= cutoff)
            .order_by(scored_messages.c.final_score.desc())
            .limit(100)
        ).fetchall()
        return [dict(row._mapping) for row in rows]
