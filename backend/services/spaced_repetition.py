"""SM-2 spaced repetition algorithm for KnowledgeOS Quiz Generator.

The SM-2 algorithm (SuperMemo 2) is the industry-standard spaced repetition
algorithm used by Anki, Duolingo, and other learning systems. It schedules
review intervals based on learner recall quality ratings:

  again (0) → review again soon (interval=1 day, ease reduced)
  hard  (3) → recalled with difficulty (interval grows slowly)
  good  (4) → recalled correctly (standard interval growth)
  easy  (5) → recalled effortlessly (accelerated interval + ease bonus)

References
----------
- Wozniak, P.A. (1990). Optimization of learning. Poznan University of Technology.
- https://www.supermemo.com/en/blog/application-of-a-computer-to-improve-the-results-obtained-in-working-with-the-supermemo-method
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


# Rating → SM-2 quality score mapping
_RATING_TO_Q: dict[str, int] = {
    "again": 0,
    "hard": 3,
    "good": 4,
    "easy": 5,
}

_MIN_EASE = 1.3
_MAX_EASE = 5.0


def sm2_update(
    rating: str,
    current_ease: float = 2.5,
    current_interval: int = 1,
    current_repetitions: int = 0,
) -> tuple[int, float, str]:
    """
    Apply one SM-2 review cycle.

    Parameters
    ----------
    rating:
        One of ``"again"``, ``"hard"``, ``"good"``, ``"easy"``.
    current_ease:
        Current ease factor (default 2.5, range [1.3, 5.0]).
    current_interval:
        Current review interval in days.
    current_repetitions:
        Number of successful repetitions so far.

    Returns
    -------
    (new_interval_days, new_ease_factor, next_review_iso_date)
    """
    q = _RATING_TO_Q.get(rating, 4)

    if q < 3:
        # Lapse — reset repetitions, short interval
        new_repetitions = 0
        new_interval = 1
    else:
        new_repetitions = current_repetitions + 1
        if new_repetitions == 1:
            new_interval = 1
        elif new_repetitions == 2:
            new_interval = 6
        else:
            new_interval = round(current_interval * current_ease)

    # Ease factor update formula
    new_ease = current_ease + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
    new_ease = max(_MIN_EASE, min(_MAX_EASE, new_ease))

    next_review = datetime.now(timezone.utc) + timedelta(days=new_interval)
    return new_interval, round(new_ease, 4), next_review.strftime("%Y-%m-%d")
