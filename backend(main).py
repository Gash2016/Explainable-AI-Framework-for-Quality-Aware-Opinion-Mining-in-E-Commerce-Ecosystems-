Python 
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import pipeline
import shap
import numpy as np
import re
from typing import List, Dict

app = FastAPI(title="XAI Quality-Aware Opinion Mining API")

# Allow frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Load Pre-trained Sentiment Transformer (lightweight & fast for deployment)
MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
sentiment_pipe = pipeline(
    "text-classification",
    model=MODEL_NAME,
    top_k=None,
    truncation=True,
    max_length=512
)

# Initialize SHAP Explainer for token-level attribution
explainer = shap.Explainer(sentiment_pipe)

# Domain-specific e-commerce aspect lexicon
ASPECT_KEYWORDS = {
    "Quality & Build": ["quality", "build", "material", "durable", "broken", "cheap", "sturdy", "defective"],
    "Shipping & Delivery": ["shipping", "delivery", "arrived", "late", "fast", "packaging", "damaged", "box"],
    "Price & Value": ["price", "cost", "worth", "expensive", "cheap", "value", "money", "refund"],
    "Customer Service": ["support", "service", "seller", "response", "return", "rude", "helpful"],
    "Usability & Fit": ["easy", "size", "fit", "comfortable", "battery", "screen", "work", "install"]
}

class ReviewInput(BaseModel):
    text: str
    rating: int  # 1 to 5 stars

def compute_quality_score(text: str, rating: int, sentiment_label: str, confidence: float) -> Dict:
    """
    Quality-Aware Filtering Module:
    Checks review informativeness, spam patterns, and rating-text consistency.
    """
    words = text.strip().split()
    word_count = len(words)
    reasons = []
    score = 100.0

    # Rule 1: Length & Informativeness
    if word_count < 5:
        score -= 40
        reasons.append("Too short (< 5 words); low information density.")
    elif word_count < 10:
        score -= 15
        reasons.append("Brief review; limited aspect coverage.")

    # Rule 2: Spam / Repetitive characters or ALL CAPS
    if re.search(r'(.)\1{4,}', text):
        score -= 25
        reasons.append("Contains repetitive character spam.")
    if len(text) > 10 and text.isupper():
        score -= 20
        reasons.append("Excessive capitalization (potential spam/rant).")

    # Rule 3: Rating vs. Text Sentiment Consistency
    if rating >= 4 and sentiment_label == "NEGATIVE" and confidence > 0.75:
        score -= 35
        reasons.append("Inconsistency detected: High star rating (4-5) with strongly negative text.")
    elif rating <= 2 and sentiment_label == "POSITIVE" and confidence > 0.75:
        score -= 35
        reasons.append("Inconsistency detected: Low star rating (1-2) with strongly positive text.")

    score = max(0.0, min(100.0, score))
    tier = "High Quality" if score >= 75 else ("Moderate Quality" if score >= 45 else "Low / Suspicious")

    return {
        "quality_score": round(score, 1),
        "quality_tier": tier,
        "flags": reasons if reasons else ["Passed all quality and consistency checks."]
    }

def extract_aspects(text: str) -> List[Dict]:
    """Sentence-level aspect extraction and localized sentiment scoring."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    aspect_results = {}

    for sent in sentences:
        sent_lower = sent.lower()
        for aspect, keywords in ASPECT_KEYWORDS.items():
            if any(re.search(rf'\b{kw}\b', sent_lower) for kw in keywords):
                pred = sentiment_pipe(sent)[0]
                top_pred = max(pred, key=lambda x: x["score"])
                if aspect not in aspect_results:
                    aspect_results[aspect] = {
                        "aspect": aspect,
                        "sentiment": top_pred["label"],
                        "confidence": round(top_pred["score"] * 100, 1),
                        "evidence": sent
                    }
    return list(aspect_results.values())

@app.post("/api/analyze")
def analyze_review(payload: ReviewInput):
    text = payload.text.strip()
    if not text:
        return {"error": "Review text cannot be empty."}

    # 1. Global Sentiment Prediction
    preds = sentiment_pipe(text)[0]
    top_pred = max(preds, key=lambda x: x["score"])
    label = top_pred["label"]  # POSITIVE or NEGATIVE
    confidence = float(top_pred["score"])

    # 2. Quality-Aware Screening
    quality = compute_quality_score(text, payload.rating, label, confidence)

    # 3. Aspect-Based Opinion Mining
    aspects = extract_aspects(text)

    # 4. Explainable AI: SHAP Token Attributions
    shap_values = explainer([text])
    # Extract attribution toward the predicted class (index 1 = POSITIVE, 0 = NEGATIVE)
    class_idx = 1 if label == "POSITIVE" else 0
    tokens = shap_values.data[0].tolist()
    values = shap_values.values[0][:, class_idx].tolist()

    # Normalize attribution weights for UI rendering (-1 to +1)
    max_abs = max([abs(v) for v in values], default=1.0) or 1.0
    explanations = [
        {
            "token": tok,
            "weight": round(float(val / max_abs), 3),
            "raw_shap": round(float(val), 4)
        }
        for tok, val in zip(tokens, values)
        if tok.strip() != ""
    ]

    return {
        "sentiment": label,
        "confidence": round(confidence * 100, 2),
        "quality_assessment": quality,
        "aspects": aspects,
        "xai_attributions": explanations
    }

@app.get("/health")
def health_check():
    return {"status": "online", "model": MODEL_NAME}
