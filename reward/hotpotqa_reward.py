"""
Rule-based reward function for HotpotQA.

Registered via veRL config:
  reward.custom_reward_function.path = reward/hotpotqa_reward.py
  reward.custom_reward_function.name = compute_score

Returns a float in [0.0, 1.0]:
  - 1.0  → exact match after normalisation
  - 0.0–1.0 → token-level F1 (soft reward when EM fails)

Both metrics follow the official SQuAD / HotpotQA evaluation script conventions:
  lowercase, strip articles (a/an/the), collapse whitespace, strip punctuation.
"""

import re
import string
from typing import Any


# ---------------------------------------------------------------------------
# Normalisation helpers (standard SQuAD / HotpotQA eval convention)
# ---------------------------------------------------------------------------

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)


def _normalize(text: str) -> str:
    """Lowercase, strip articles, collapse whitespace, strip punctuation."""
    text = text.lower()
    text = _ARTICLES.sub(" ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join(text.split())
    return text


def _tokenize(text: str) -> list[str]:
    return _normalize(text).split()


# ---------------------------------------------------------------------------
# Exact Match
# ---------------------------------------------------------------------------

def exact_match(prediction: str, ground_truth: str) -> float:
    return 1.0 if _normalize(prediction) == _normalize(ground_truth) else 0.0


# ---------------------------------------------------------------------------
# Token-level F1
# ---------------------------------------------------------------------------

def token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = _tokenize(prediction)
    gt_tokens = _tokenize(ground_truth)

    if not pred_tokens or not gt_tokens:
        return 1.0 if pred_tokens == gt_tokens else 0.0

    # Count overlapping tokens (multiset intersection)
    pred_counts: dict[str, int] = {}
    for t in pred_tokens:
        pred_counts[t] = pred_counts.get(t, 0) + 1

    gt_counts: dict[str, int] = {}
    for t in gt_tokens:
        gt_counts[t] = gt_counts.get(t, 0) + 1

    common = sum(min(pred_counts.get(t, 0), gt_counts[t]) for t in gt_counts)

    if common == 0:
        return 0.0

    precision = common / len(pred_tokens)
    recall = common / len(gt_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1


# ---------------------------------------------------------------------------
# Main entry point called by veRL RewardManager
# ---------------------------------------------------------------------------

def compute_score(
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    """
    Args:
        solution_str:  The model's generated response (raw string).
        ground_truth:  Gold answer string from reward_model.ground_truth.
        extra_info:    Optional metadata dict from the parquet row.

    Returns:
        float in [0.0, 1.0].
        Uses Exact Match as the primary signal; falls back to token F1
        so the model gets a gradient signal even for partially correct answers.
    """
    if not solution_str or not solution_str.strip():
        return 0.0

    # Extract the first non-empty line as the answer
    # (model might produce "answer\n\nexplanation" or just "answer")
    candidate = solution_str.strip().split("\n")[0].strip()

    em = exact_match(candidate, ground_truth)
    if em == 1.0:
        return 1.0

    # Soft reward: token F1 scaled to [0, 0.5) so EM is always better
    f1 = token_f1(candidate, ground_truth)
    return f1 * 0.5


# ---------------------------------------------------------------------------
# CLI test: python reward/hotpotqa_reward.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cases = [
        ("Paris", "Paris", 1.0),
        ("paris", "Paris", 1.0),          # case-insensitive EM
        ("The Eiffel Tower", "Eiffel Tower", 1.0),  # strip article
        ("Eiffel Tower in Paris", "Eiffel Tower", None),  # partial → F1
        ("completely wrong", "Paris", 0.0),
        ("", "Paris", 0.0),
    ]
    print(f"{'Prediction':<30} {'Ground truth':<20} {'Score':>6}")
    print("-" * 60)
    for pred, gt, expected in cases:
        score = compute_score(pred, gt)
        status = ""
        if expected is not None:
            status = "OK" if abs(score - expected) < 1e-6 else f"FAIL (expected {expected})"
        print(f"{pred:<30} {gt:<20} {score:>6.3f}  {status}")
