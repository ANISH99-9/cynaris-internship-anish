"""
Optional HuggingFace Transformers backend hook (English + Hindi/Indic).

Disabled by default so the REST API stays deterministic, offline-ready,
and strictly under 2 seconds on standard CPU laptops.
Set `ENABLE_HF_BACKEND=1` (with internet access or cached weights) to use:
  - English (`en`): `sshleifer/distilbart-cnn-12-6`
  - Hindi   (`hi`): `ai4bharat/IndicBART` (regional-language alignment)
"""

from __future__ import annotations

import os
from typing import Optional

HF_ENABLED = os.getenv("ENABLE_HF_BACKEND", "0") == "1"
_PIPELINES = {}


def try_hf_summarize(
    text: str,
    language: str = "en",
    min_length: int = 45,
    max_length: int = 130,
) -> Optional[str]:
    """Return an abstractive summary via HuggingFace if explicitly enabled."""
    if not HF_ENABLED:
        return None
    try:
        from transformers import pipeline  # type: ignore

        model_name = (
            "ai4bharat/IndicBART"
            if language == "hi"
            else "sshleifer/distilbart-cnn-12-6"
        )
        if model_name not in _PIPELINES:
            _PIPELINES[model_name] = pipeline("summarization", model=model_name)
        result = _PIPELINES[model_name](
            text, min_length=min_length, max_length=max_length, do_sample=False
        )
        return result[0]["summary_text"].strip()
    except Exception:
        # Caller falls back gracefully to fast CPU tfidf_textrank engine
        return None
