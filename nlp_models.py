"""
nlp_models.py - Core NLP pipelines and helper functions for MyTravelHelper.
Author: Luong Quoc Trung (25127536 - 25C04)
"""

import re
from transformers import pipeline

# Model IDs (lightweight, free, CPU-friendly)
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
ZEROSHOT_MODEL = "cross-encoder/nli-distilroberta-base"
NER_MODEL = "dslim/bert-base-NER"

DEFAULT_ASPECTS = ["price", "service", "rooms", "food", "location"]
DEFAULT_INTENTS = [
    "find a hotel",
    "book a tour",
    "ask for directions",
    "book a flight",
    "recommend a restaurant",
]
DEFAULT_TOPICS = ["food", "accommodation", "price", "transportation", "service", "attractions"]

# Simple regex patterns to supplement CoNLL-03 NER with time expressions
TIME_PATTERN = re.compile(
    r"\b("
    r"today|tomorrow|tonight|yesterday|"
    r"(?:next|this|last)\s+(?:week|weekend|month|year|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"\d{1,2}\s+(?:days?|nights?|weeks?|months?)|"
    r"\d{4}-\d{2}-\d{2}|"
    r"\d{1,2}/\d{1,2}(?:/\d{2,4})?|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}(?:st|nd|rd|th)?"
    r")\b",
    flags=re.IGNORECASE,
)


def load_pipelines():
    """Load the three local Hugging Face pipelines."""
    sentiment_pipe = pipeline("text-classification", model=SENTIMENT_MODEL)
    zeroshot_pipe = pipeline("zero-shot-classification", model=ZEROSHOT_MODEL)
    ner_pipe = pipeline("token-classification", model=NER_MODEL, aggregation_strategy="simple")
    return sentiment_pipe, zeroshot_pipe, ner_pipe


def analyze_sentiment(text: str, sentiment_pipe) -> dict:
    """Analyze overall sentiment (positive, neutral, negative) of a text."""
    if not text or not text.strip():
        return {"label": "neutral", "score": 0.0}
    result = sentiment_pipe(text.strip(), truncation=True, max_length=512)[0]
    return {
        "label": result["label"].lower(),
        "score": round(float(result["score"]), 4),
    }


def _split_clauses(text: str) -> list[str]:
    """Split a review into shorter clauses so contrasting sentiments stay separated."""
    parts = re.split(r"[.!?;]+|\b(?:but|however|though|although|while)\b", text, flags=re.IGNORECASE)
    return [p.strip(" ,") for p in parts if p and len(p.strip(" ,")) >= 3]


def analyze_aspect_sentiment(
    text: str,
    aspects: list[str],
    sentiment_pipe,
    zeroshot_pipe,
    aspect_threshold: float = 0.35,
) -> list[dict]:
    """
    Perform aspect-based sentiment analysis:
    1. Split review into clauses.
    2. Match each clause to candidate aspects using zero-shot classification.
    3. Run sentiment analysis on the matched clauses for each aspect.
    """
    if not text or not text.strip() or not aspects:
        return []

    clauses = _split_clauses(text)
    if not clauses:
        clauses = [text.strip()]

    aspect_clauses: dict[str, list[str]] = {a: [] for a in aspects}
    for clause in clauses:
        zs = zeroshot_pipe(clause, candidate_labels=aspects, multi_label=True)
        for label, score in zip(zs["labels"], zs["scores"]):
            if score >= aspect_threshold:
                aspect_clauses[label].append(clause)

    results = []
    for aspect in aspects:
        matched = aspect_clauses[aspect]
        if matched:
            combined = ". ".join(matched)
            sent = analyze_sentiment(combined, sentiment_pipe)
            results.append(
                {
                    "aspect": aspect,
                    "sentiment": sent["label"],
                    "score": sent["score"],
                    "evidence": combined,
                }
            )
    return results


def classify_intent_and_entities(
    text: str,
    candidate_intents: list[str],
    zeroshot_pipe,
    ner_pipe,
) -> dict:
    """Classify user request intent and extract named + time entities."""
    if not text or not text.strip():
        return {"intent": None, "intent_score": 0.0, "all_intents": [], "entities": []}

    clean_text = text.strip()
    if candidate_intents:
        zs = zeroshot_pipe(clean_text, candidate_labels=candidate_intents, multi_label=False)
        all_intents = [
            {"intent": lbl, "score": round(float(sc), 4)}
            for lbl, sc in zip(zs["labels"], zs["scores"])
        ]
        top_intent = zs["labels"][0]
        top_score = round(float(zs["scores"][0]), 4)
    else:
        all_intents = []
        top_intent = None
        top_score = 0.0

    ner_raw = ner_pipe(clean_text)
    entities = [
        {
            "entity": item["entity_group"],
            "word": item["word"],
            "score": round(float(item["score"]), 4),
        }
        for item in ner_raw
    ]

    for match in TIME_PATTERN.finditer(clean_text):
        entities.append(
            {
                "entity": "TIME",
                "word": match.group(0),
                "score": 1.0,
            }
        )

    return {
        "intent": top_intent,
        "intent_score": top_score,
        "all_intents": all_intents,
        "entities": entities,
    }


def detect_topics(
    text: str,
    candidate_topics: list[str],
    zeroshot_pipe,
    threshold: float = 0.45,
) -> list[dict]:
    """Detect multiple topics mentioned in a travel review."""
    if not text or not text.strip() or not candidate_topics:
        return []

    zs = zeroshot_pipe(text.strip(), candidate_labels=candidate_topics, multi_label=True)
    return [
        {
            "topic": label,
            "score": round(float(score), 4),
            "mentioned": score >= threshold,
        }
        for label, score in zip(zs["labels"], zs["scores"])
    ]
