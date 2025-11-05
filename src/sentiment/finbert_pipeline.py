"""
FinBERT Sentiment Pipeline
Computes daily sentiment scores for given texts using ProsusAI/finbert.

Usage:
- load_finbert()
- score_texts(model, tokenizer, texts) -> list of scores in [-1,1]
- aggregate_daily(texts_by_date) -> pd.Series of daily sentiment
"""

from typing import List, Dict
import numpy as np
import pandas as pd

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
except Exception:
    torch = None
    AutoTokenizer = None
    AutoModelForSequenceClassification = None


FINBERT_MODEL = "ProsusAI/finbert"


def load_finbert():
    if torch is None:
        raise RuntimeError("Transformers/PyTorch not available. Please install requirements.")
    tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL)
    model.eval()
    return model, tokenizer


def score_texts(model, tokenizer, texts: List[str]) -> List[float]:
    if len(texts) == 0:
        return []
    scores = []
    for t in texts:
        if not t or not isinstance(t, str):
            scores.append(0.0)
            continue
        enc = tokenizer(t, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            out = model(**enc)
            probs = torch.softmax(out.logits, dim=-1).cpu().numpy().squeeze()
            # FinBERT labels: 0->negative, 1->neutral, 2->positive
            score = float(probs[2] - probs[0])  # positive - negative in [-1,1]
            scores.append(score)
    return scores


def aggregate_daily(texts_by_date: Dict[pd.Timestamp, List[str]]) -> pd.Series:
    """
    Aggregate sentiment per day given mapping of date -> list of texts.
    Returns a Series indexed by date with mean sentiment per day.
    """
    if len(texts_by_date) == 0:
        return pd.Series(dtype=float)
    model, tokenizer = load_finbert()
    rows = []
    for dt, texts in texts_by_date.items():
        scores = score_texts(model, tokenizer, texts)
        mean_score = float(np.mean(scores)) if len(scores) > 0 else 0.0
        rows.append((pd.Timestamp(dt), mean_score))
    df = pd.DataFrame(rows, columns=["date", "sentiment"]).set_index("date").sort_index()
    return df["sentiment"]