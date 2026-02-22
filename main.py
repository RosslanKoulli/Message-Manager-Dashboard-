"""
main.py — FastAPI Application Entry Point

This ties everything together:
  - Serves the dashboard HTML/CSS/JS as static files
  - Exposes REST API endpoints the dashboard calls
  - Runs a WebSocket for real-time CRITICAL message push
  - Starts the APScheduler on startup
  - Initialises the database schema

Run with:
  uvicorn main:app --reload --port 8000

Then open: http://localhost:8000

Directory structure expected:
  mission_control/
  ├── main.py            ← this file
  ├── database.py
  ├── scheduler.py
  ├── dashboard/
  │   ├── index.html
  │   ├── style.css
  │   └── app.js
  └── triage/
      ├── pipeline.py
      ├── models.py
      └── scorers/

Environment variables (.env file):
  DATABASE_URL=postgresql://user:pass@localhost/mission_control
  ANTHROPIC_API_KEY=
"""

import os
import sys
import json
import asyncio
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from typing import Optional, List, Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from dotenv import load_dotenv
load_dotenv()

# ── PATH SETUP ────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import database as db
import scheduler as sched


# ── WEBSOCKET MANAGER ─────────────────────────────────────────────────────────

class ConnectionManager:
    """
    Manages all active WebSocket connections.
    
    When a CRITICAL message arrives from the scheduler, it calls
    broadcast_new_message() which pushes to all connected dashboard tabs.
    This means the manager sees the alert appear instantly without refreshing.
    """

    def __init__(self):
        self.active: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.add(ws)
        print(f"[WS] Client connected. Total: {len(self.active)}")

    def disconnect(self, ws: WebSocket):
        self.active.discard(ws)
        print(f"[WS] Client disconnected. Total: {len(self.active)}")

    async def broadcast(self, payload: dict):
        """Send a JSON payload to all connected clients."""
        if not self.active:
            return
        message = json.dumps(payload)
        dead = set()
        for ws in self.active:
            try:
                await ws.send_text(message)
            except Exception:
                dead.add(ws)
        for ws in dead:
            self.active.discard(ws)


ws_manager = ConnectionManager()


async def broadcast_new_message(message_data: dict):
    """
    Called by the scheduler when a new CRITICAL message is scored.
    Wraps the message in a typed payload for the frontend.
    """
    await ws_manager.broadcast({
        "type": "new_message",
        "message": message_data,
    })


# ── APP LIFESPAN ──────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup/shutdown lifecycle handler.
    FastAPI runs the code before `yield` on startup and after `yield` on shutdown.
    """
    print("[Startup] Initialising Mission Control...")

    # 1. Create DB tables (idempotent — safe to run every time)
    db.init_db()

    # 2. Start background scheduler (polling + digest jobs)
    sched.start(app=app)

    print("[Startup] Ready.")
    yield  # ← Application runs here

    # Shutdown
    sched.stop()
    print("[Shutdown] Complete.")


# ── APP SETUP ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Mission Control — Radar",
    description="AI-powered manager dashboard with hybrid triage scoring",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/api/docs",
)

# Allow requests from the dashboard served on the same origin (and localhost:3000 for dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── STATIC FILES ──────────────────────────────────────────────────────────────

# Serve the dashboard's HTML/CSS/JS from the dashboard/ folder
DASHBOARD_DIR = os.path.join(BASE_DIR, "dashboard")
if os.path.exists(DASHBOARD_DIR):
    app.mount("/static", StaticFiles(directory=DASHBOARD_DIR), name="static")


@app.get("/", include_in_schema=False)
async def serve_dashboard():
    """Serves the main dashboard HTML."""
    index_path = os.path.join(DASHBOARD_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse({"message": "Dashboard not found. Place index.html in ./dashboard/"}, status_code=404)


# ── PYDANTIC REQUEST MODELS ───────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    corrected_band: str   # "CRITICAL", "HIGH", "MEDIUM", "LOW"

class ConfigPatch(BaseModel):
    poll_interval_mins: Optional[int]   = None
    management_style:   Optional[str]   = None
    llm_threshold:      Optional[float] = None

class VipAddRequest(BaseModel):
    email: str


# ── API ROUTES ────────────────────────────────────────────────────────────────

@app.get("/api/feed")
async def get_feed(
    limit:       int            = Query(50, ge=1, le=200),
    band:        Optional[str]  = Query(None),
    source:      Optional[str]  = Query(None),
    unread_only: bool           = Query(False),
):
    """
    Returns the main message feed, sorted by priority score descending.
    Called by the dashboard on load and on every poll interval.
    
    Optional query params:
      ?band=CRITICAL       Filter to one triage band
      ?source=email        Filter to one source type
      ?unread_only=true    Only unread messages
    """
    try:
        messages = db.get_feed(
            limit=limit,
            band_filter=band,
            source_filter=source,
            unread_only=unread_only,
        )
        # Convert datetime objects to ISO strings for JSON serialisation
        for m in messages:
            for key in ('message_ts', 'scored_at'):
                if m.get(key) and hasattr(m[key], 'isoformat'):
                    m[key] = m[key].isoformat()

        return {"messages": messages, "total": len(messages)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.patch("/api/messages/{message_id}/read")
async def mark_read(message_id: str):
    """Marks a message as read. Called when the manager opens the detail drawer."""
    db.mark_message_read(message_id)
    return {"ok": True}


@app.post("/api/messages/{message_id}/feedback")
async def submit_feedback(message_id: str, body: FeedbackRequest):
    """
    Records a manager correction to a triage band.
    
    Two things happen:
      1. The feedback is saved to score_feedback table (for analytics)
      2. The corrected message is added to the embedding library so
         future similar messages are scored more accurately (learning loop)
    """
    # Find the original message to get its content and current band
    feed = db.get_feed(limit=1000)
    msg = next((m for m in feed if m['id'] == message_id), None)
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found")

    # Save to DB
    db.insert_feedback(
        scored_message_id=message_id,
        system_band=msg['triage_band'],
        manager_band=body.corrected_band,
    )

    # Update the embedding library — this is the live learning loop
    # The band correction is converted to a score (midpoint of the band range)
    band_to_score = {"CRITICAL": 85, "HIGH": 57, "MEDIUM": 35, "LOW": 12}
    corrected_score = band_to_score.get(body.corrected_band.upper(), 50)
    corrected_text  = f"{msg.get('title', '')} {msg.get('body', '')[:300]}"

    from triage.scorers.embedding_scorer import add_feedback_example
    add_feedback_example(
        text=corrected_text,
        actual_score=corrected_score,
        actual_band=body.corrected_band.upper(),
    )

    print(f"[API] Feedback: message {message_id} corrected from "
          f"{msg['triage_band']} → {body.corrected_band}")

    return {"ok": True}


@app.get("/api/sources")
async def get_sources():
    """Returns all connected source integrations with status info."""
    try:
        sources = db.get_sources()
        for s in sources:
            if s.get('synced_at') and hasattr(s['synced_at'], 'isoformat'):
                s['synced_at'] = s['synced_at'].isoformat()
            if s.get('created_at') and hasattr(s['created_at'], 'isoformat'):
                s['created_at'] = s['created_at'].isoformat()
        return {"sources": sources}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/sources/{source_id}/sync")
async def trigger_sync(source_id: str):
    """
    Manually triggers an immediate poll for a specific source.
    Called when the manager clicks "Sync now" in the Sources tab.
    Runs in a background thread so it doesn't block the response.
    """
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, sched.poll_source, source_id)
    return {"ok": True, "message": "Sync triggered"}


@app.get("/api/digest/latest")
async def get_latest_digest():
    """Returns the most recent daily digest for the Mission Briefing strip."""
    try:
        digest = db.get_latest_digest()
        if not digest:
            return {"top_risk": "No briefing yet — check back after the first sync.", "generated_at": None}
        if digest.get('generated_at') and hasattr(digest['generated_at'], 'isoformat'):
            digest['generated_at'] = digest['generated_at'].isoformat()
        return digest
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/config")
async def get_config():
    """Returns the manager configuration."""
    config = db.get_config()
    if config.get('updated_at') and hasattr(config['updated_at'], 'isoformat'):
        config['updated_at'] = config['updated_at'].isoformat()
    return config


@app.patch("/api/config")
async def patch_config(body: ConfigPatch):
    """Updates the manager configuration."""
    patch = {k: v for k, v in body.dict().items() if v is not None}
    if not patch:
        return {"ok": True}
    db.update_config(patch)
    # If poll interval changed, reschedule all source jobs
    if 'poll_interval_mins' in patch:
        sched.reschedule_source_jobs()
    return {"ok": True}


@app.post("/api/config/vip")
async def add_vip(body: VipAddRequest):
    """Adds an email to the VIP senders list."""
    config = db.get_config()
    vips = config.get('vip_senders') or []
    email = body.email.strip().lower()
    if email not in vips:
        vips.append(email)
        db.update_config({"vip_senders": vips})
    return {"ok": True, "vip_senders": vips}


@app.delete("/api/config/vip/{email}")
async def remove_vip(email: str):
    """Removes an email from the VIP senders list."""
    config = db.get_config()
    vips = [v for v in (config.get('vip_senders') or []) if v != email.lower()]
    db.update_config({"vip_senders": vips})
    return {"ok": True, "vip_senders": vips}


@app.get("/api/health")
async def health():
    """Health check endpoint. Returns service status and last sync time."""
    try:
        # Quick DB connectivity check
        db.get_config()
        db_ok = True
    except Exception:
        db_ok = False

    jobs = sched._scheduler.get_jobs()
    return {
        "status":    "ok" if db_ok else "degraded",
        "db":        "connected" if db_ok else "error",
        "scheduler": f"{len(jobs)} jobs running",
        "time":      datetime.now(timezone.utc).isoformat(),
    }


# ── WEBSOCKET ENDPOINT ────────────────────────────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket connection for real-time CRITICAL message push.
    
    The frontend connects to this on page load. When the scheduler scores
    a new CRITICAL message, it calls broadcast_new_message() which sends
    a payload to all connected clients, causing the dashboard to immediately
    show the new message without waiting for the next poll cycle.
    
    Heartbeat: we send a ping every 30s to keep the connection alive through
    proxies and load balancers that close idle connections.
    """
    await ws_manager.connect(websocket)
    try:
        # Send an immediate confirmation so the frontend knows it's connected
        await websocket.send_json({"type": "connected", "message": "Radar WebSocket ready"})

        # Keep connection alive with periodic pings
        while True:
            try:
                # Wait for messages from client (acknowledgements, etc.)
                # Timeout after 30s and send a heartbeat ping
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                # Echo back any ping messages
                if data == "ping":
                    await websocket.send_text("pong")
            except asyncio.TimeoutError:
                # Send heartbeat to keep connection alive
                await websocket.send_json({"type": "heartbeat"})

    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception:
        ws_manager.disconnect(websocket)
