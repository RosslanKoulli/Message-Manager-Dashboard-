"""
scheduler.py — Background Job Scheduler

Uses APScheduler to run:
  1. Source polling jobs   — one per enabled source, every N minutes
  2. Daily digest job      — once per day, generates the AI Mission Briefing
  3. Score decay job       — every hour, recalculates recency scores
                             (so CRITICAL messages don't stay critical forever)

Architecture:
  The scheduler runs in a background thread within the same FastAPI process.
  Each source has its own independent job so a slow/failing source doesn't
  delay ingestion from others.

  Job execution flow per source:
    Connector.fetch_new() → pipeline.run() → database.insert_scored_message()
                                           ↓ (if CRITICAL)
                                     llm_enricher.enrich()

  The scheduler reads poll_interval_mins from manager_config at startup and
  rebuilds jobs whenever the config changes (via reschedule_source_jobs()).
"""

import os
import sys
import traceback
from datetime import datetime, timezone, timedelta
from typing import Dict, List

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.jobstores.memory import MemoryJobStore

# Add parent directory to path so we can import triage modules
sys.path.insert(0, os.path.dirname(__file__))

import database as db
from triage.models import RawMessage, MessageSource
from triage import pipeline
from triage.scorers import llm_enricher, embedding_scorer


# ── SCHEDULER SINGLETON ───────────────────────────────────────────────────────

_scheduler = BackgroundScheduler(
    jobstores={"default": MemoryJobStore()},
    job_defaults={"coalesce": True, "max_instances": 1},
    timezone="UTC",
)


# ── SOURCE CONNECTORS ─────────────────────────────────────────────────────────
# In a production app these would be in separate connector modules.
# Here they're simplified stubs that return RawMessage objects.
# Replace the fetch_*() functions with real API calls from the connectors
# you built in the previous conversation.

def fetch_email(source: Dict) -> List[RawMessage]:
    """Fetches new emails via IMAP/Graph API. Stub — wire up real connector."""
    # TODO: from connectors.email_connector import fetch_emails
    # return fetch_emails(source['credentials'])
    return []


def fetch_jira(source: Dict) -> List[RawMessage]:
    """Fetches updated Jira issues. Stub — wire up real connector."""
    # TODO: from connectors.jira_connector import fetch_issues
    # return fetch_issues(source['credentials'])
    return []


def fetch_teams(source: Dict) -> List[RawMessage]:
    """Fetches Teams channel messages. Stub — wire up real connector."""
    return []


def fetch_slack(source: Dict) -> List[RawMessage]:
    return []


def fetch_github(source: Dict) -> List[RawMessage]:
    return []


FETCHERS = {
    "email":  fetch_email,
    "jira":   fetch_jira,
    "teams":  fetch_teams,
    "slack":  fetch_slack,
    "github": fetch_github,
}


# ── CORE JOB: POLL ONE SOURCE ─────────────────────────────────────────────────

def poll_source(source_id: str):
    """
    Polls a single source for new messages, scores them, and persists results.

    This is called by APScheduler on the interval configured per source.
    It's intentionally scoped to one source so failures are isolated.

    Flow:
      1. Load source config from DB
      2. Fetch new messages from the external API
      3. Deduplicate (skip already-ingested messages)
      4. Run pipeline on new messages (non-generative scoring)
      5. Run LLM enrichment on any CRITICAL results
      6. Persist to DB
      7. Update source sync timestamp
      8. Push CRITICAL messages via WebSocket (imported from main.py)
    """
    try:
        # Load source config
        sources = db.get_sources()
        source = next((s for s in sources if s['id'] == source_id), None)
        if not source or not source.get('is_enabled'):
            return

        # Load manager config for VIP senders etc.
        config = db.get_config()
        vip_senders = config.get('vip_senders', [])

        # Fetch new messages from the external API
        fetcher = FETCHERS.get(source['source_type'])
        if not fetcher:
            return

        raw_messages = fetcher(source)
        print(f"[Scheduler] {source['display_name']}: fetched {len(raw_messages)} raw messages")

        new_count = 0
        critical_messages = []

        for raw_msg in raw_messages:
            # Dedup check — skip if already processed
            if db.message_already_ingested(source_id, raw_msg.id):
                continue

            # Insert raw message first
            raw_db_id = db.insert_raw_message(
                source_id=source_id,
                external_id=raw_msg.id,
                sender=raw_msg.sender,
                title=raw_msg.title,
                body=raw_msg.body,
                message_ts=raw_msg.timestamp,
                recipients=raw_msg.metadata.get('recipients'),
                deadline=raw_msg.deadline,
                metadata=raw_msg.metadata,
            )

            # Score with non-generative pipeline first (no LLM yet)
            scored = pipeline.run(
                message=raw_msg,
                vip_senders=vip_senders,
                enable_llm=False,   # We do LLM in a second pass below
            )

            # If CRITICAL, queue for LLM enrichment
            if scored.band.value == 'CRITICAL':
                critical_messages.append((raw_db_id, raw_msg, scored))
            else:
                # Persist non-critical message immediately
                db.insert_scored_message(
                    raw_message_id=raw_db_id,
                    scored=scored,
                    source_type=source['source_type'],
                )

            new_count += 1

        # LLM enrichment pass for CRITICAL messages
        # We do this after the fast scoring loop so the UI can receive
        # non-critical messages immediately without waiting for LLM calls.
        for raw_db_id, raw_msg, scored in critical_messages:
            llm_result = llm_enricher.enrich_critical_message(
                message=raw_msg,
                breakdown=scored.breakdown,
            )
            if llm_result:
                scored.llm_summary = llm_result.summary
                scored.llm_action  = llm_result.suggested_action
                scored.llm_raw     = llm_result.raw_response

            scored_db_id = db.insert_scored_message(
                raw_message_id=raw_db_id,
                scored=scored,
                source_type=source['source_type'],
            )

            # Push to WebSocket clients (imported lazily to avoid circular import)
            _push_critical_to_ws(scored_db_id, scored, source['source_type'])

        # Update sync timestamp
        db.update_source_sync(source_id, error=None)

        if new_count > 0:
            print(f"[Scheduler] {source['display_name']}: stored {new_count} new messages "
                  f"({len(critical_messages)} CRITICAL with LLM enrichment)")

    except Exception as e:
        # Never let a scheduler job crash silently — log and mark source as errored
        err_msg = f"{type(e).__name__}: {e}"
        print(f"[Scheduler] ERROR polling {source_id}: {err_msg}")
        traceback.print_exc()
        try:
            db.update_source_sync(source_id, error=err_msg)
        except Exception:
            pass


def _push_critical_to_ws(scored_db_id: str, scored, source_type: str):
    """
    Sends a CRITICAL message to all connected WebSocket clients.
    Imported lazily from main.py to avoid circular imports.
    """
    try:
        from main import broadcast_new_message
        import asyncio
        message_payload = {
            "id":         scored_db_id,
            "source":     source_type,
            "sender":     scored.raw.sender,
            "title":      scored.raw.title,
            "band":       scored.band.value,
            "category":   scored.category,
            "llm_summary": scored.llm_summary,
            "llm_action":  scored.llm_action,
            "timestamp":  scored.raw.timestamp.isoformat(),
            "is_read":    False,
            "breakdown": {
                "final_score":     scored.breakdown.final_score,
                "signal_score":    scored.breakdown.signal_score,
                "tfidf_score":     scored.breakdown.tfidf_score,
                "embedding_score": scored.breakdown.embedding_score,
                "context_score":   scored.breakdown.context_score,
                "recency_score":   scored.breakdown.recency_score,
                "signal_reasons":  scored.breakdown.signal_reasons,
            }
        }
        # Run async broadcast in the scheduler's sync context
        loop = asyncio.new_event_loop()
        loop.run_until_complete(broadcast_new_message(message_payload))
        loop.close()
    except Exception:
        pass  # WS push failure must never interrupt ingestion


# ── DAILY DIGEST JOB ──────────────────────────────────────────────────────────

def generate_daily_digest():
    """
    Runs once per day (default: 7am UTC).
    Collects the last 24 hours of scored messages and asks Claude to:
      - Identify the single biggest risk or pattern
      - Surface any anomalies (quiet projects, repeated blockers, etc.)
      - Provide a proactive recommendation for the next day

    This powers the "Mission Briefing" strip at the top of the dashboard.
    """
    print("[Scheduler] Generating daily digest...")

    try:
        messages = db.get_messages_for_digest(hours=24)
        if not messages:
            print("[Scheduler] No messages in last 24h — skipping digest")
            return

        period_end   = datetime.now(timezone.utc)
        period_start = period_end - timedelta(hours=24)

        critical_msgs  = [m for m in messages if m['triage_band'] == 'CRITICAL']
        high_msgs      = [m for m in messages if m['triage_band'] == 'HIGH']

        # Build a compact summary for the LLM prompt
        summary_lines = []
        for m in messages[:40]:   # Cap at 40 to keep prompt focused
            summary_lines.append(
                f"[{m['triage_band']}] ({m['source_type']}) {m['title']}"
                + (f" — {m['llm_summary']}" if m.get('llm_summary') else "")
            )

        prompt = f"""You are summarising a day of communications for an engineering manager.

Here are today's {len(messages)} messages, ranked by priority:

{chr(10).join(summary_lines)}

Provide exactly this JSON structure (respond ONLY with JSON, no markdown):
{{
  "top_risk": "<one sentence: the single most important thing the manager should know>",
  "patterns_detected": "<one sentence: any emerging pattern, repeated issue, or unusual silence>",
  "proactive_rec": "<one sentence: what the manager should proactively do tomorrow>"
}}"""

        # Call Claude
        try:
            import anthropic, json
            client = anthropic.Anthropic()
            resp = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}]
            )
            raw = resp.content[0].text.strip().replace("```json","").replace("```","").strip()
            parsed = json.loads(raw)
        except Exception as e:
            print(f"[Scheduler] Digest LLM call failed: {e}")
            # Fallback: generate a rule-based briefing from the data
            top = messages[0] if messages else None
            parsed = {
                "top_risk": f"{top['title']}" if top else "No critical issues today.",
                "patterns_detected": f"{len(critical_msgs)} critical, {len(high_msgs)} high-priority messages today.",
                "proactive_rec": "Review critical items before your first meeting.",
            }

        db.insert_digest(
            top_risk=parsed.get("top_risk", ""),
            patterns_detected=parsed.get("patterns_detected", ""),
            proactive_rec=parsed.get("proactive_rec", ""),
            period_start=period_start,
            period_end=period_end,
            message_count=len(messages),
            critical_count=len(critical_msgs),
        )

        print(f"[Scheduler] Digest complete. {len(messages)} messages, {len(critical_msgs)} critical.")

    except Exception as e:
        print(f"[Scheduler] ERROR in digest job: {e}")
        traceback.print_exc()


# ── SCORE DECAY JOB ───────────────────────────────────────────────────────────

def refresh_recency_scores():
    """
    Runs every hour. Re-runs the recency scorer on all messages less than
    48 hours old and updates their final scores + triage bands in the DB.

    This ensures messages gradually lose urgency as they age, so a message
    that was CRITICAL this morning correctly becomes HIGH or MEDIUM by evening
    if nothing was done about it and no deadline is imminent.
    """
    print("[Scheduler] Refreshing recency scores...")
    try:
        from triage.scorers.context_recency import score_recency
        from triage.models import TriageBand

        cutoff = datetime.now(timezone.utc) - timedelta(hours=48)
        feed = db.get_feed(limit=200)  # Only re-score recent messages
        recent = [m for m in feed if m.get('message_ts') and
                  datetime.fromisoformat(str(m['message_ts'])).replace(tzinfo=timezone.utc) > cutoff]

        from triage.models import RawMessage, MessageSource
        from sqlalchemy import update as sa_update

        updated = 0
        with db.get_conn() as conn:
            for msg in recent:
                # Reconstruct a minimal RawMessage just for recency scoring
                mock_raw = RawMessage(
                    id=msg['id'],
                    source=MessageSource(msg.get('source_type', 'email')),
                    sender=msg.get('sender', ''),
                    title=msg.get('title', ''),
                    body='',
                    timestamp=datetime.fromisoformat(str(msg['message_ts'])).replace(tzinfo=timezone.utc),
                )
                new_recency = score_recency(mock_raw)

                # Recalculate total by replacing old recency score
                old_recency = msg.get('recency_score', 0)
                old_total   = msg.get('final_score', 0)
                new_total   = max(0, min(100, old_total - old_recency + new_recency.score))

                # Reassign band
                if new_total >= 70:   new_band = 'CRITICAL'
                elif new_total >= 45: new_band = 'HIGH'
                elif new_total >= 25: new_band = 'MEDIUM'
                else:                 new_band = 'LOW'

                if abs(new_total - old_total) > 0.5:  # Only update if meaningfully changed
                    conn.execute(
                        sa_update(db.scored_messages)
                        .where(db.scored_messages.c.id == msg['id'])
                        .values(
                            recency_score=new_recency.score,
                            final_score=new_total,
                            triage_band=new_band,
                        )
                    )
                    updated += 1

        print(f"[Scheduler] Recency refresh: updated {updated}/{len(recent)} messages")

    except Exception as e:
        print(f"[Scheduler] ERROR in recency refresh: {e}")
        traceback.print_exc()


# ── JOB MANAGEMENT ────────────────────────────────────────────────────────────

def schedule_source_jobs():
    """
    Reads all enabled sources from the DB and schedules a polling job for each.
    Called once at startup and whenever a new source is added or removed.
    """
    sources = db.get_sources()
    for source in sources:
        if not source.get('is_enabled'):
            continue
        interval = source.get('poll_interval_mins', 5)
        job_id = f"poll_{source['id']}"

        # Replace existing job if it exists
        if _scheduler.get_job(job_id):
            _scheduler.remove_job(job_id)

        _scheduler.add_job(
            poll_source,
            trigger=IntervalTrigger(minutes=interval),
            id=job_id,
            kwargs={"source_id": source['id']},
            name=f"Poll {source['display_name']}",
            replace_existing=True,
        )
        print(f"[Scheduler] Scheduled job '{job_id}' every {interval} min")


def reschedule_source_jobs():
    """
    Called when source config changes. Removes all existing source poll jobs
    and recreates them from the current DB state.
    """
    for job in _scheduler.get_jobs():
        if job.id.startswith("poll_"):
            _scheduler.remove_job(job.id)
    schedule_source_jobs()


def start(app=None):
    """
    Starts the scheduler. Call this from FastAPI's lifespan startup event.
    
    Args:
        app: The FastAPI app instance (used to register shutdown handler).
    """
    # Schedule source polling jobs
    schedule_source_jobs()

    # Daily digest at 7am UTC
    _scheduler.add_job(
        generate_daily_digest,
        trigger=CronTrigger(hour=7, minute=0),
        id="daily_digest",
        name="Daily Digest",
        replace_existing=True,
    )

    # Hourly recency score refresh
    _scheduler.add_job(
        refresh_recency_scores,
        trigger=IntervalTrigger(hours=1),
        id="recency_refresh",
        name="Recency Score Refresh",
        replace_existing=True,
    )

    # Also generate a digest immediately on startup so the dashboard
    # has a briefing from the moment the manager opens it.
    _scheduler.add_job(
        generate_daily_digest,
        trigger="date",  # Run once immediately
        id="digest_startup",
        name="Startup Digest",
    )

    _scheduler.start()
    print("[Scheduler] Started. Jobs:")
    for job in _scheduler.get_jobs():
        print(f"  · {job.id}: {job.name}")


def stop():
    """Gracefully shuts down the scheduler. Called in FastAPI shutdown event."""
    if _scheduler.running:
        _scheduler.shutdown(wait=False)
        print("[Scheduler] Stopped.")
