"""
scorers/tfidf_scorer.py — Layer 2: TF-IDF Domain-Specificity Scorer

TF-IDF stands for Term Frequency–Inverse Document Frequency.

WHAT IT MEASURES:
  A word is "important" to a document if it appears often IN THAT DOCUMENT
  but rarely across the entire corpus of documents.

  TF  (Term Frequency)         = how often the word appears in THIS message
  IDF (Inverse Doc Frequency)  = log(total_messages / messages_containing_word)

  The IDF part is the clever bit: common words like "the", "please", "regards"
  get a low IDF because they appear in almost everything. Rare domain-specific
  words like "rollback", "sev1", "outage", "P0" get a HIGH IDF because they
  only appear in a small fraction of messages — which means when they DO appear,
  they're significant.

HOW WE USE IT FOR SCORING:
  Rather than full document retrieval (traditional TF-IDF use case), we use it
  as an "unusualness detector". We:
    1. Build a TF-IDF matrix from all historical messages in our DB
    2. For a new incoming message, compute its TF-IDF vector
    3. Measure how much the message's high-scoring terms deviate from baseline
       → A message where "outage" has a very high TF-IDF weight is unusual
         and therefore more likely to be important
    4. We also maintain a set of "urgency vocabulary" — known high-signal terms
       and their IDF values — and boost the score if the message's unique terms
       overlap with this vocabulary

WHY THIS COMPLEMENTS THE SIGNAL SCORER:
  The signal scorer uses fixed regex patterns. TF-IDF dynamically learns from
  YOUR corpus what's unusual. If your team uses "prod" instead of "production",
  TF-IDF will learn that "prod" combined with "fail" is unusual in your specific
  corpus and score it high — without you having to write a custom regex.

Max score from this layer: 20 points
"""

import math
import re
import pickle
import os
from collections import Counter
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field

from models import RawMessage


# ─── CONSTANTS ───────────────────────────────────────────────────────────────

# Words to ignore entirely — too common to be meaningful signals
STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "was", "are", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "i", "you", "he", "she",
    "we", "they", "it", "this", "that", "these", "those", "my", "your",
    "our", "hi", "hello", "thanks", "thank", "regards", "please", "let",
    "know", "just", "get", "also", "some", "any", "all", "been", "into",
    "as", "up", "out", "about", "if", "so", "not", "no", "yes", "ok",
}

# Pre-defined urgency vocabulary with estimated IDF boosts.
# In production, these would be learned from labelled data, but this
# hardcoded set gives us a strong starting point on day one.
# These are terms that, when rare in YOUR corpus but present in a message,
# strongly indicate urgency.
URGENCY_VOCABULARY: Dict[str, float] = {
    "outage":       2.5,  "rollback":    2.5,  "incident":    2.0,
    "degraded":     2.0,  "sev1":        3.0,  "sev2":        2.5,
    "p0":           3.0,  "p1":          2.5,  "critical":    1.5,
    "blocker":      2.0,  "blocked":     1.8,  "escalate":    2.0,
    "escalation":   2.0,  "overdue":     1.8,  "breach":      2.5,
    "compliance":   2.0,  "legal":       2.0,  "lawsuit":     3.0,
    "cancel":       1.5,  "churn":       1.8,  "refund":      1.5,
    "revenue":      1.3,  "loss":        1.5,  "failed":      1.5,
    "crashed":      2.0,  "unresponsive":2.0,  "data-loss":   3.0,
    "breach":       3.0,  "exploit":     3.0,  "vulnerability":2.5,
    "asap":         1.5,  "urgent":      1.5,  "immediately": 1.5,
}


# ─── TF-IDF CORPUS ────────────────────────────────────────────────────────────

class TFIDFCorpus:
    """
    A lightweight in-memory TF-IDF corpus that grows as messages are ingested.
    
    This is intentionally simpler than sklearn's TfidfVectorizer because we
    don't need full document retrieval — we only need per-token IDF values and
    the ability to score new documents against the learned vocabulary.

    In production, you'd persist this to disk (via pickle) and reload it on
    startup so the IDF values survive restarts and improve over time.
    """

    def __init__(self, save_path: Optional[str] = None):
        self.save_path = save_path
        self.doc_count: int = 0                        # Total documents seen
        self.doc_freq: Counter = Counter()             # df(t): how many docs contain term t
        self.idf_cache: Dict[str, float] = {}         # Cached IDF values
        self._dirty = False                            # Whether cache needs rebuild

    def tokenise(self, text: str) -> List[str]:
        """
        Converts raw text to a list of clean lowercase tokens.
        We keep domain-specific tokens intact (e.g. "sev-1" → "sev-1")
        and split on whitespace and punctuation.
        """
        text = text.lower()
        # Keep alphanumeric, hyphens (for "sev-1", "P0"), and underscores
        tokens = re.findall(r"[a-z0-9](?:[a-z0-9\-_]*[a-z0-9])?", text)
        return [t for t in tokens if t not in STOP_WORDS and len(t) > 2]

    def add_document(self, text: str) -> None:
        """
        Adds a document to the corpus, updating document frequencies.
        Call this for every message ingested — even old historical ones.
        The more documents in the corpus, the better the IDF values.
        """
        tokens = set(self.tokenise(text))  # set: each token counted once per doc
        for token in tokens:
            self.doc_freq[token] += 1
        self.doc_count += 1
        self._dirty = True

    def idf(self, term: str) -> float:
        """
        Computes Inverse Document Frequency for a term.
        Formula: log((1 + N) / (1 + df(t))) + 1
        
        The +1 smoothing prevents division by zero for unseen terms and
        gives unseen terms an IDF of log(2)+1 ≈ 1.69 rather than infinity.
        Unseen terms (words that never appeared in our corpus) get a HIGH IDF
        because they're maximally unusual — which is what we want.
        """
        if self._dirty:
            self.idf_cache.clear()
            self._dirty = False

        if term not in self.idf_cache:
            df = self.doc_freq.get(term, 0)
            self.idf_cache[term] = math.log((1 + self.doc_count) / (1 + df)) + 1

        return self.idf_cache[term]

    def score_document(self, text: str) -> Tuple[float, List[Tuple[str, float]]]:
        """
        Scores a document against the corpus and returns:
          - overall_score: sum of (tf × idf) for terms that overlap with
            the urgency vocabulary, normalised to [0, 1]
          - top_terms: list of (term, tfidf_weight) sorted by importance
        
        The key insight: we don't score every term — we only score terms that
        appear in URGENCY_VOCABULARY or that have very high IDF (i.e. are very
        rare in the corpus). This focuses the score on genuinely unusual and
        domain-important words.
        """
        tokens = self.tokenise(text)
        if not tokens:
            return 0.0, []

        # Compute TF (raw count / total tokens for this doc)
        tf_counts = Counter(tokens)
        doc_len = len(tokens)

        scored_terms = []
        for term, count in tf_counts.items():
            tf = count / doc_len
            idf_val = self.idf(term)

            # Only include terms that are either:
            #   a) In our urgency vocabulary, OR
            #   b) Have a very high IDF (very rare in corpus — IDF > 3.0)
            urgency_boost = URGENCY_VOCABULARY.get(term, 0.0)
            if urgency_boost > 0 or idf_val > 3.0:
                weight = tf * idf_val * (1 + urgency_boost)
                scored_terms.append((term, round(weight, 4)))

        scored_terms.sort(key=lambda x: x[1], reverse=True)

        # Normalise: sum of top-10 scores, log-scaled to avoid single-term dominance
        if not scored_terms:
            return 0.0, []

        raw_sum = sum(w for _, w in scored_terms[:10])
        # log scaling: diminishing returns as more terms fire
        normalised = math.log1p(raw_sum) / math.log1p(10)  # ≈ 0–1

        return min(normalised, 1.0), scored_terms[:5]

    def save(self) -> None:
        if self.save_path:
            with open(self.save_path, "wb") as f:
                pickle.dump({"doc_count": self.doc_count, "doc_freq": self.doc_freq}, f)

    @classmethod
    def load(cls, path: str) -> "TFIDFCorpus":
        corpus = cls(save_path=path)
        if os.path.exists(path):
            with open(path, "rb") as f:
                data = pickle.load(f)
            corpus.doc_count = data["doc_count"]
            corpus.doc_freq = data["doc_freq"]
        return corpus


# ─── SCORER ───────────────────────────────────────────────────────────────────

@dataclass
class TFIDFResult:
    score: float               # 0–20 contribution to final score
    top_terms: List[Tuple[str, float]]   # Terms that drove the score
    normalised_signal: float   # Raw 0–1 signal before scaling to 20pts


# Module-level corpus instance — shared across all calls within a process.
# In a real app you'd initialise this in your app factory (FastAPI startup event)
# and inject it via dependency injection.
_corpus: Optional[TFIDFCorpus] = None


def get_corpus() -> TFIDFCorpus:
    """Returns the module-level corpus, initialising it if needed."""
    global _corpus
    if _corpus is None:
        save_path = os.environ.get("TFIDF_CORPUS_PATH", "tfidf_corpus.pkl")
        _corpus = TFIDFCorpus.load(save_path)
    return _corpus


def ingest_document(text: str) -> None:
    """
    Call this for every new message ingested — this is how the corpus grows
    and the IDF values become more accurate over time.
    
    The corpus saves itself every 100 documents to avoid data loss on restart.
    """
    corpus = get_corpus()
    corpus.add_document(text)
    if corpus.doc_count % 100 == 0:
        corpus.save()


def score(message: RawMessage) -> TFIDFResult:
    """
    Scores a message using TF-IDF against the accumulated corpus.
    Returns a 0–20 contribution score.
    
    NOTE: You should call ingest_document() AFTER scoring — otherwise the
    message's own terms inflate its IDF, which would be cheating.
    The correct order is: score first, then add to corpus.
    """
    corpus = get_corpus()
    text = f"{message.title} {message.body}"

    if corpus.doc_count < 10:
        # Not enough corpus data yet — fall back to pure urgency vocabulary matching.
        # This handles the cold-start problem on day one when there's no history.
        tokens = corpus.tokenise(text)
        urgency_hits = [(t, URGENCY_VOCABULARY[t]) for t in tokens if t in URGENCY_VOCABULARY]
        urgency_hits.sort(key=lambda x: x[1], reverse=True)
        raw = sum(v for _, v in urgency_hits[:5]) / 15.0  # Normalise against max possible
        return TFIDFResult(
            score=round(min(raw * 20, 20.0), 2),
            top_terms=urgency_hits[:5],
            normalised_signal=min(raw, 1.0),
        )

    normalised, top_terms = corpus.score_document(text)
    
    # Scale to 0–20 contribution range
    final_score = round(normalised * 20.0, 2)

    return TFIDFResult(
        score=final_score,
        top_terms=top_terms,
        normalised_signal=normalised,
    )
