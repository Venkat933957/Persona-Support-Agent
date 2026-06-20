import json

from src.config import (
    CONFIDENCE_THRESHOLD,
    SENSITIVE_KEYWORDS,
    MAX_DISSATISFACTION_COUNT
)

def is_sensitive(query):

    query = query.lower()

    return any(
        word in query
        for word in SENSITIVE_KEYWORDS
    )

def should_escalate(
    query,
    retrieved_docs,
    dissatisfaction_count=0
):

    if not retrieved_docs:
        return True

    best_score = max(
        item["score"]
        for item in retrieved_docs
    )

    if best_score < CONFIDENCE_THRESHOLD:
        return True

    if dissatisfaction_count >= MAX_DISSATISFACTION_COUNT:
        return True

    if is_sensitive(query):
        return True

    return False

def generate_handoff_summary(
    persona,
    issue,
    history,
    docs,
    attempted_steps=None
):

    if attempted_steps is None:
        attempted_steps = []

    data = {
        "persona": persona,
        "issue": issue,
        "conversation_history": history,
        "documents_used": [
            d["source"]
            for d in docs
        ],
        "attempted_steps":
        attempted_steps,
        "recommendation":
        "Human support review required"
    }

    return json.dumps(
        data,
        indent=2
    )