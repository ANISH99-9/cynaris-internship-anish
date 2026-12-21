"""
Fast, multilingual (English + Hindi) extractive text summarizer.

Engine design:
  - `lead_n`: Simple positional baseline (first N sentences) used for ablation.
  - `tfidf_textrank` (default): Combines:
      1. TF-IDF sentence vectors (language-specific stopwords for EN & HI)
      2. TextRank (damped PageRank on cosine-similarity sentence graph)
      3. Smooth positional & length-adequacy prior
      4. Maximal Marginal Relevance (MMR) redundancy suppression
      5. Original-order reconstruction for coherent 3–5 sentence flow.
  - Zero hallucination: every output sentence comes verbatim from source text.
  - Sub-20ms typical CPU latency (well under the 2,000ms acceptance SLA).
"""

from __future__ import annotations

import math
import re
from typing import List, Set, Tuple

import numpy as np

from .metrics import tokenize

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")

ENGLISH_STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "was", "are", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "may", "might", "must", "shall", "can", "that", "which", "who", "whom", "this",
    "these", "those", "it", "its", "they", "them", "their", "we", "our", "you",
    "your", "he", "him", "his", "she", "her", "not", "no", "nor", "so", "than",
    "too", "very", "just", "also", "into", "over", "after", "before", "between",
    "under", "through", "during", "while", "where", "when", "why", "how", "all",
    "both", "each", "few", "more", "most", "other", "some", "such", "only", "own",
    "same", "about", "above", "below", "up", "down", "out", "off", "again", "then",
}

HINDI_STOPWORDS: Set[str] = {
    "का", "की", "के", "को", "में", "से", "पर", "और", "या", "है", "हैं", "था",
    "थे", "थी", "यह", "ये", "वह", "वे", "इस", "इन", "उस", "उन", "भी", "ही",
    "तो", "ने", "कर", "करता", "करती", "करते", "किया", "गया", "गई", "गए", "होता",
    "होती", "होते", "होगा", "होगी", "हो", "जाता", "जाती", "जाते", "एक", "लिए",
    "साथ", "तक", "तथा", "एवं", "जो", "जब", "तब", "क्योंकि", "लेकिन", "परंतु",
    "कि", "अपने", "अपनी", "अन्य", "कई", "बहुत", "द्वारा", "रूप", "बाद", "पहले",
}


def split_sentences(text: str) -> List[str]:
    """Split English or Hindi (Devanagari danda '।') text into sentences."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    parts = [s.strip() for s in _SENT_SPLIT_RE.split(cleaned) if s.strip()]
    return parts


def _content_tokens(sentence: str, language: str) -> List[str]:
    stops = HINDI_STOPWORDS if language == "hi" else ENGLISH_STOPWORDS
    toks = tokenize(sentence)
    filtered = [t for t in toks if t not in stops and len(t) > 1]
    return filtered if filtered else toks


def _build_tfidf_matrix(sentences: List[str], language: str) -> np.ndarray:
    tokenized = [_content_tokens(s, language) for s in sentences]
    n_docs = len(tokenized)
    vocab = {}
    df = {}
    for toks in tokenized:
        seen = set()
        for t in toks:
            if t not in vocab:
                vocab[t] = len(vocab)
            if t not in seen:
                df[t] = df.get(t, 0) + 1
                seen.add(t)

    if not vocab:
        return np.zeros((n_docs, 1), dtype=np.float64)

    mat = np.zeros((n_docs, len(vocab)), dtype=np.float64)
    for i, toks in enumerate(tokenized):
        if not toks:
            continue
        tf = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        for t, count in tf.items():
            # Sublinear TF + smoothed IDF
            idf = math.log((1.0 + n_docs) / (1.0 + df[t])) + 1.0
            mat[i, vocab[t]] = (1.0 + math.log(count)) * idf

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return mat / norms


def _textrank_scores(sim: np.ndarray, damping: float = 0.85, iters: int = 40) -> np.ndarray:
    n = sim.shape[0]
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    adj = sim.copy()
    np.fill_diagonal(adj, 0.0)
    row_sums = adj.sum(axis=1, keepdims=True)
    trans = np.divide(adj, row_sums, out=np.full_like(adj, 1.0 / n), where=row_sums > 0)

    scores = np.full(n, 1.0 / n, dtype=np.float64)
    for _ in range(iters):
        scores = (1.0 - damping) / n + damping * (trans.T @ scores)
    max_s = scores.max()
    return scores / max_s if max_s > 0 else scores


def _choose_target_count(total_sents: int, min_sentences: int, max_sentences: int) -> int:
    if total_sents <= min_sentences:
        return total_sents
    # Target ~35-40% compression clamped to [min_sentences, max_sentences]
    ideal = int(round(total_sents * 0.40))
    return max(min_sentences, min(max_sentences, ideal, total_sents))


def summarize_text(
    text: str,
    language: str = "en",
    min_sentences: int = 3,
    max_sentences: int = 5,
    method: str = "tfidf_textrank",
    mmr_lambda: float = 0.88,
) -> Tuple[str, int, str]:
    """
    Generate a concise extractive summary preserving source sentence order.

    Returns:
        (summary_text, sentence_count, actual_method_used)
    """
    sentences = split_sentences(text)
    if not sentences:
        return "", 0, method

    k = _choose_target_count(len(sentences), min_sentences, max_sentences)
    if len(sentences) <= k:
        return " ".join(sentences), len(sentences), method

    if method == "lead_n":
        # Strictly Lead-3 baseline matching Week 1 for apples-to-apples comparison
        chosen = sentences[: min(min_sentences, len(sentences))]
        return " ".join(chosen), len(chosen), "lead_n"

    # Build normalized TF-IDF vectors and pairwise cosine similarity matrix
    tfidf = _build_tfidf_matrix(sentences, language=language)
    sim = np.clip(tfidf @ tfidf.T, 0.0, 1.0)

    # Combine TextRank centrality + doc-centroid relevance + smooth positional prior
    # (opening lead and late-article takeaway sentences carry high salience in news)
    tr = _textrank_scores(sim)
    centroid = tfidf.mean(axis=0)
    c_norm = np.linalg.norm(centroid)
    centroid_sim = (tfidf @ (centroid / c_norm)) if c_norm > 0 else np.zeros(len(sentences))
    if centroid_sim.max() > 0:
        centroid_sim = centroid_sim / centroid_sim.max()

    n = len(sentences)
    pos_prior = np.array(
        [
            1.0 if i == 0 else (0.85 if i == 1 else (0.65 if i == n - 2 else max(0.35, 1.0 - (i / n) * 0.55)))
            for i in range(n)
        ],
        dtype=np.float64,
    )

    # Slight length normalization avoiding tiny fragments
    word_counts = np.array([len(tokenize(s)) for s in sentences], dtype=np.float64)
    len_weight = np.clip(word_counts / 10.0, 0.55, 1.0)

    relevance = (0.35 * tr + 0.45 * centroid_sim + 0.20 * pos_prior) * len_weight

    # Greedy Maximal Marginal Relevance (MMR) selection to avoid repetition
    selected: List[int] = []
    remaining = set(range(n))

    while len(selected) < k and remaining:
        best_idx = -1
        best_val = -1e9
        for idx in sorted(remaining):
            if not selected:
                mmr = float(relevance[idx])
            else:
                redundancy = float(max(sim[idx, s] for s in selected))
                mmr = mmr_lambda * float(relevance[idx]) - (1.0 - mmr_lambda) * redundancy
            if mmr > best_val:
                best_val = mmr
                best_idx = idx
        selected.append(best_idx)
        remaining.remove(best_idx)

    # Restore narrative flow order
    selected.sort()
    summary = " ".join(sentences[i] for i in selected)
    return summary, len(selected), "tfidf_textrank"
