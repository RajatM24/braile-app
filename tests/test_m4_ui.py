"""Headless-safe tests for the UI helpers in ``src.m4_ui``."""

from __future__ import annotations

import src.m4_ui as ui


def test_clamp_font_size_enforces_bounds() -> None:
    assert ui.clamp_font_size(1) == 12
    assert ui.clamp_font_size(24) == 24
    assert ui.clamp_font_size(99) == 36


def test_marathi_is_available_in_language_selector() -> None:
    assert "Marathi (Bharati)" in ui._LANGUAGE_LABELS
    assert ui._LANGUAGE_CODES["Marathi (Bharati)"] == "mr"
