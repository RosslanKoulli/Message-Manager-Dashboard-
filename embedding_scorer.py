"""
scorers/embedding_scorer.py — Layer 3: Semantic Similarity via Sentence Embeddings + kNN

This is the semantic understanding heart of the non-generative pipeline.

WHAT SENTENCE EMBEDDINGS ARE:
  A sentence embedding model (we use `all-MiniLM-L6-v2` from sentence-transformers)
  takes any piece of text and converts it into a fixed-length numerical vector
  (384 numbers). The key property: texts with SIMILAR MEANING end up CLOSE TOGETHER
  in this 384-dimensional space, regardless of the exact words used.

  Example:
    "the server is completely down"    → vector A
    "production infrastructure crashed" → vector B
    "we can't access the database"     → vector C
    "meeting rescheduled to 3pm"       → vector D

    cosine_similarity(A, B) ≈ 0.89  (very similar meaning)
    cosine_similarity(A, C) ≈ 0.75  (related meaning)
    cosine_similarity(A, D) ≈ 0.12  (unrelated)

  This is fundamentally different from TF-IDF, which would see A and B as
  completely different documents because they share almost no words.

HOW kNN RETRIEVAL WORKS HERE:
  k-Nearest Neighbours is the simplest possible "model" — it has no parameters
  to learn. Instead it stores a library of labelled examples and at inference
  time finds the k most similar examples to the query.

  Our labelled library = a set of past messages that were manually scored.
  When a new message arrives:
    1. Embed it → 384-dimensional vector
    2. Find the 5 most similar vectors in the labelled library (by cosine similarity)
    3. The new message's score = weighted average of those 5 neighbours' scores,
       where closer neighbours (higher cosine similarity) count more

  WHY kNN IS GOOD FOR THIS USE CASE:
    - Zero retraining required. Adding a new labelled example instantly improves
      the system. Just embed it and add it to the library.
    - Interpretable: "scored high because it's similar to these 3 past incidents"
    - Handles novel phrasing well — if someone writes "backend completely borked"
      the embedding will still find it similar to "server is down" examples.
    - The model itself is tiny (22MB), runs on CPU in <10ms per message.

  IMPORTANT: The embedding model is NOT generative. It's a pure encoder —
  a fixed mathematical function. No text is generated. It cannot produce
  misleading or hallucinated content. It simply maps text to a vector.

Max score from this layer: 30 points
"""

import json
import os
import math
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field

try:
    import numpy as np
    from sentence_transformers import SentenceTransformer
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False
    np = None

from models import RawMessage


# ─── CONSTANTS ────────────────────────────────────────────────────────────────

MODEL_NAME = "all-MiniLM-L6-v2"   # 22MB, 384-dim, fast on CPU, strong quality
K_NEIGHBOURS = 5                   # How many neighbours to retrieve
MIN_SIMILARITY_THRESHOLD = 0.35    # Below this, we consider messages "unrelated"


# ─── EXAMPLE LIBRARY ──────────────────────────────────────────────────────────

# Seed labelled examples. In production, these grow as the manager provides
# feedback through the dashboard ("this should have been CRITICAL, not MEDIUM").
# Each example: (text, importance_score_0_to_100, triage_band_label)

SEED_EXAMPLES: List[Tuple[str, float, str]] = [
    # CRITICAL examples (score 70–100)
    ("Production API is down, all users affected, please escalate immediately", 95, "CRITICAL"),
    ("Server outage in production environment, customer data may be at risk", 92, "CRITICAL"),
    ("Payment processing failing for 20% of transactions, revenue impact is significant", 88, "CRITICAL"),
    ("Security breach detected, unauthorized access to production database", 97, "CRITICAL"),
    ("CEO needs your sign-off on Q3 board presentation before noon today", 85, "CRITICAL"),
    ("Client is threatening to cancel contract if we don't resolve this by EOD", 83, "CRITICAL"),
    ("Backend team completely blocked on deployment, rollback needed now", 80, "CRITICAL"),
    ("Critical bug in payment flow, sev1 incident declared, need your approval", 91, "CRITICAL"),
    ("Data loss incident reported in customer records table, DBA alerted", 96, "CRITICAL"),
    ("Legal compliance deadline missed, regulatory audit starts tomorrow", 89, "CRITICAL"),

    # HIGH examples (score 45–69)
    ("Sprint deadline at risk, need your decision on scope cut before standup", 65, "HIGH"),
    ("Team is waiting for your approval on the architecture decision", 62, "HIGH"),
    ("CI pipeline failing repeatedly, blocking three engineers from merging", 58, "HIGH"),
    ("Client onboarding delayed by technical issue, they are getting frustrated", 63, "HIGH"),
    ("Budget approval needed for the new tooling before end of quarter", 55, "HIGH"),
    ("Key engineer out sick, sprint may miss its targets without reassignment", 52, "HIGH"),
    ("PR review required for the authentication changes before deployment", 48, "HIGH"),
    ("Weekly sync agenda needs your input by tomorrow morning", 46, "HIGH"),

    # MEDIUM examples (score 25–44)
    ("Design review feedback for new onboarding flow, low urgency", 35, "MEDIUM"),
    ("Update on project status — all on track, FYI", 28, "MEDIUM"),
    ("Quarterly OKR check-in scheduled for next week", 30, "MEDIUM"),
    ("New hire starting Monday, please welcome them to the team", 26, "MEDIUM"),
    ("Documentation for the new API endpoints is ready for review", 32, "MEDIUM"),
    ("Monthly analytics report attached for your reference", 27, "MEDIUM"),

    # LOW examples (score 0–24)
    ("Re: team lunch Friday — still on, see you at 12:30", 5, "LOW"),
    ("Sharing an interesting article about distributed systems", 8, "LOW"),
    ("Meeting notes from yesterday's retrospective", 12, "LOW"),
    ("Auto-notification: your Jira board was updated", 3, "LOW"),
    ("FYI: office closed on bank holiday Monday", 6, "LOW"),
    ("Newsletter: engineering blog roundup for this month", 4, "LOW"),
]


# ─── EMBEDDING LIBRARY ────────────────────────────────────────────────────────

@dataclass
class LabelledExample:
    text: str
    score: float           # 0–100 ground-truth importance
    band: str              # "CRITICAL", "HIGH", "MEDIUM", "LOW"
    vector: Optional[any] = None   # Populated at runtime


class EmbeddingLibrary:
    """
    Stores labelled examples with their pre-computed embeddings.
    On startup, all seed examples are embedded. New examples can be added
    at runtime (when the manager provides feedback via the dashboard UI).

    The library is intentionally kept simple — for a hackathon scale
    (hundreds of examples) a simple linear scan over numpy arrays is
    fast enough. At tens of thousands of examples you'd switch to
    a vector database like Chroma, Qdrant, or Weaviate.
    """

    def __init__(self, model: Optional[any] = None):
        self.model = model
        self.examples: List[LabelledExample] = []
        self._matrix = None          # numpy matrix of all vectors, for fast batch cosine
        self._matrix_dirty = True    # Rebuild matrix on next retrieval

    def _embed(self, text: str):
        """Encodes text to a 384-dim vector. Returns None if model unavailable."""
        if self.model is None or not EMBEDDINGS_AVAILABLE:
            return None
        return self.model.encode(text, normalize_embeddings=True)

    def add(self, text: str, score: float, band: str) -> None:
        """Add a new labelled example. Embedding is computed immediately."""
        vector = self._embed(text)
        self.examples.append(LabelledExample(text=text, score=score, band=band, vector=vector))
        self._matrix_dirty = True

    def _build_matrix(self):
        """
        Stacks all example vectors into a 2D numpy matrix (n_examples × 384).
        This allows computing all cosine similarities in a single dot product
        operation, which is MUCH faster than looping over individual examples.
        
        cosine_similarity(query, examples_matrix) = query @ matrix.T
        (This works because both query and examples are L2-normalised,
        so the dot product IS the cosine similarity.)
        """
        if not EMBEDDINGS_AVAILABLE:
            return
        vectors = [e.vector for e in self.examples if e.vector is not None]
        if vectors:
            self._matrix = np.stack(vectors, axis=0)  # Shape: (n, 384)
        self._matrix_dirty = False

    def find_neighbours(self, query_vector, k: int = K_NEIGHBOURS) -> List[Tuple[LabelledExample, float]]:
        """
        Finds the k most similar examples to the query vector.
        Returns list of (example, similarity_score) sorted by similarity descending.
        """
        if not EMBEDDINGS_AVAILABLE or self._matrix is None:
            return []

        if self._matrix_dirty:
            self._build_matrix()

        # Single matrix multiplication = all cosine similarities at once
        # query_vector shape: (384,)  →  similarities shape: (n,)
        similarities = self._matrix @ query_vector

        # Get top-k indices
        if len(similarities) <= k:
            top_indices = np.argsort(similarities)[::-1]
        else:
            top_indices = np.argpartition(similarities, -k)[-k:]
            top_indices = top_indices[np.argsort(similarities[top_indices])[::-1]]

        results = []
        for idx in top_indices:
            sim = float(similarities[idx])
            if sim >= MIN_SIMILARITY_THRESHOLD:
                results.append((self.examples[idx], sim))

        return results


# ─── MODULE-LEVEL SINGLETONS ──────────────────────────────────────────────────

_model = None
_library: Optional[EmbeddingLibrary] = None


def _get_model():
    global _model
    if _model is None and EMBEDDINGS_AVAILABLE:
        # This blocks on first call (~1-2 seconds to load the model).
        # In a real app, call this in the startup event so it doesn't block requests.
        print(f"[EmbeddingScorer] Loading model '{MODEL_NAME}'...")
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def get_library() -> EmbeddingLibrary:
    global _library
    if _library is None:
        model = _get_model()
        _library = EmbeddingLibrary(model=model)
        # Seed with labelled examples (embedded in one batch for speed)
        if model and EMBEDDINGS_AVAILABLE:
            texts = [ex[0] for ex in SEED_EXAMPLES]
            vectors = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
            for (text, score, band), vec in zip(SEED_EXAMPLES, vectors):
                ex = LabelledExample(text=text, score=score, band=band, vector=vec)
                _library.examples.append(ex)
            _library._matrix_dirty = True
            print(f"[EmbeddingScorer] Library seeded with {len(SEED_EXAMPLES)} examples")
    return _library


# ─── SCORER ───────────────────────────────────────────────────────────────────

@dataclass
class EmbeddingResult:
    score: float                              # 0–30 contribution
    neighbours: List[dict]                    # Nearest labelled examples (for transparency UI)
    predicted_band: Optional[str]             # Band predicted by kNN vote
    confidence: float                         # How consistent the neighbours are (0–1)


def score(message: RawMessage) -> EmbeddingResult:
    """
    Embeds the message and retrieves its k nearest labelled neighbours.
    
    The final score is a SIMILARITY-WEIGHTED AVERAGE of the neighbours' scores:
      weighted_score = Σ(neighbour.score × similarity) / Σ(similarity)
    
    This means a neighbour with 0.95 similarity influences the result far more
    than one with 0.40 similarity. Neighbours below the minimum threshold are
    excluded entirely.
    
    Returns a 0–30 contribution score.
    """
    if not EMBEDDINGS_AVAILABLE:
        return EmbeddingResult(score=0.0, neighbours=[], predicted_band=None, confidence=0.0)

    library = get_library()
    model = _get_model()

    if model is None or not library.examples:
        return EmbeddingResult(score=0.0, neighbours=[], predicted_band=None, confidence=0.0)

    # Embed the incoming message (title + first 400 chars of body)
    text = f"{message.title}. {message.body[:400]}"
    query_vec = model.encode(text, normalize_embeddings=True)

    # Retrieve k nearest neighbours
    neighbours = library.find_neighbours(query_vec, k=K_NEIGHBOURS)

    if not neighbours:
        return EmbeddingResult(score=0.0, neighbours=[], predicted_band=None, confidence=0.0)

    # Weighted average score
    total_weight = sum(sim for _, sim in neighbours)
    if total_weight == 0:
        return EmbeddingResult(score=0.0, neighbours=[], predicted_band=None, confidence=0.0)

    weighted_score = sum(ex.score * sim for ex, sim in neighbours) / total_weight

    # kNN band vote — majority vote among neighbours (ties broken by weighted sim)
    band_votes: Dict[str, float] = {}
    for ex, sim in neighbours:
        band_votes[ex.band] = band_votes.get(ex.band, 0) + sim
    predicted_band = max(band_votes, key=band_votes.get)

    # Confidence: how consistent the neighbours are (1.0 = all same band, 0 = split)
    top_band_weight = band_votes[predicted_band]
    confidence = top_band_weight / total_weight

    # Build transparency output for dashboard
    neighbour_info = [
        {
            "text": ex.text[:80] + "..." if len(ex.text) > 80 else ex.text,
            "score": ex.score,
            "band": ex.band,
            "similarity": round(sim, 3),
        }
        for ex, sim in neighbours[:3]  # Show top 3 in UI
    ]

    # Scale weighted_score (0–100) to our contribution range (0–30)
    # We also dampen by confidence: low-confidence kNN results contribute less
    contribution = (weighted_score / 100.0) * 30.0 * (0.5 + 0.5 * confidence)

    return EmbeddingResult(
        score=round(min(contribution, 30.0), 2),
        neighbours=neighbour_info,
        predicted_band=predicted_band,
        confidence=round(confidence, 3),
    )


def add_feedback_example(text: str, actual_score: float, actual_band: str) -> None:
    """
    Called when a manager corrects a triage score in the dashboard.
    Adds the corrected message as a new labelled example, immediately improving
    future predictions — no retraining required.
    
    This is the "Learning & Innovation" stretch goal in action.
    """
    library = get_library()
    library.add(text=text, score=actual_score, band=actual_band)
    print(f"[EmbeddingScorer] Added feedback example: band={actual_band}, score={actual_score}")
