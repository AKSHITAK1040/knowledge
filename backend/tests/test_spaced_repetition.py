"""Tests for the SM-2 spaced repetition service."""

from __future__ import annotations

import pytest
from backend.services.spaced_repetition import sm2_update


class TestSM2Update:
    """Test SM-2 spaced repetition algorithm correctness."""

    def test_again_resets_to_one_day(self):
        interval, ease, date = sm2_update("again")
        assert interval == 1
        assert isinstance(date, str)
        assert len(date) == 10  # YYYY-MM-DD

    def test_good_first_repetition(self):
        interval, ease, date = sm2_update("good", current_repetitions=0)
        assert interval == 1

    def test_good_second_repetition(self):
        interval, ease, date = sm2_update("good", current_repetitions=1)
        assert interval == 6

    def test_good_third_repetition(self):
        interval, ease, date = sm2_update(
            "good", current_ease=2.5, current_interval=6, current_repetitions=2
        )
        assert interval == round(6 * 2.5)

    def test_easy_increases_ease(self):
        _, ease, _ = sm2_update("easy", current_ease=2.5)
        assert ease > 2.5

    def test_hard_decreases_ease(self):
        _, ease, _ = sm2_update("hard", current_ease=2.5)
        assert ease < 2.5

    def test_ease_floor(self):
        _, ease, _ = sm2_update("again", current_ease=1.3)
        assert ease >= 1.3

    def test_ease_ceiling(self):
        _, ease, _ = sm2_update("easy", current_ease=5.0)
        assert ease <= 5.0

    def test_date_format(self):
        _, _, date = sm2_update("good")
        # YYYY-MM-DD
        parts = date.split("-")
        assert len(parts) == 3
        assert len(parts[0]) == 4

    def test_all_ratings_return_positive_interval(self):
        for rating in ("again", "hard", "good", "easy"):
            interval, _, _ = sm2_update(rating)
            assert interval >= 1
