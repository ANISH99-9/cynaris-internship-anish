"""
Unicode-aware ROUGE-1, ROUGE-2, and ROUGE-L evaluator (Lin, 2004).
Supports both English (Latin) and Hindi (Devanagari Unicode range U+0900-U+097F).
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

_TOKEN_RE = re.compile(r"[\u0900-\u097F]+|[A-Za-z0-9]+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    """Extract lowercase alphanumeric and Devanagari word tokens."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _ngram_counts(tokens: List[str], n: int) -> Dict[Tuple[str, ...], int]:
    counts: Dict[Tuple[str, ...], int] = {}
    for i in range(len(tokens) - n + 1):
        ng = tuple(tokens[i : i + n])
        counts[ng] = counts.get(ng, 0) + 1
    return counts


def _lcs_length(seq_a: List[str], seq_b: List[str]) -> int:
    m, n = len(seq_a), len(seq_b)
    if m == 0 or n == 0:
        return 0
    prev = [0] * (n + 1)
    for tok_a in seq_a:
        curr = [0] * (n + 1)
        for j, tok_b in enumerate(seq_b, 1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[n]


def _prf(overlap: int, cand_total: int, ref_total: int) -> Dict[str, float]:
    precision = overlap / cand_total if cand_total else 0.0
    recall = overlap / ref_total if ref_total else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_rouge(candidate: str, reference: str) -> Dict[str, Dict[str, float]]:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L precision, recall, and F1."""
    cand_toks = tokenize(candidate)
    ref_toks = tokenize(reference)

    c1, r1 = _ngram_counts(cand_toks, 1), _ngram_counts(ref_toks, 1)
    ov1 = sum(min(c1.get(k, 0), v) for k, v in r1.items())

    c2, r2 = _ngram_counts(cand_toks, 2), _ngram_counts(ref_toks, 2)
    ov2 = sum(min(c2.get(k, 0), v) for k, v in r2.items())

    lcs = _lcs_length(cand_toks, ref_toks)

    return {
        "rouge1": _prf(ov1, sum(c1.values()), sum(r1.values())),
        "rouge2": _prf(ov2, sum(c2.values()), sum(r2.values())),
        "rougeL": _prf(lcs, len(cand_toks), len(ref_toks)),
    }
