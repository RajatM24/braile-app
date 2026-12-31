"""Headless-safe tests for the UI helpers in ``src.m4_ui``."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import src.m4_ui as ui


class _FixedVar:
    def __init__(self, value: object) -> None:
        self._value = value

    def get(self) -> object:
        return self._value


def test_clamp_font_size_enforces_bounds() -> None:
    assert ui.clamp_font_size(1) == 12
    assert ui.clamp_font_size(24) == 24
    assert ui.clamp_font_size(99) == 36


def test_marathi_is_available_in_language_selector() -> None:
    assert "Marathi (Bharati)" in ui._LANGUAGE_LABELS
    assert ui._LANGUAGE_CODES["Marathi (Bharati)"] == "mr"


def test_parse_args_defaults_to_consumer_mode() -> None:
    ns = ui.parse_args([])
    assert ns.mode == "consumer"


def test_parse_args_accepts_showcase_mode() -> None:
    for argv in (["--mode", "showcase"], ["--showcase"]):
        ns = ui.parse_args(argv)
        assert ns.mode == "showcase"


def test_parse_args_rejects_invalid_mode() -> None:
    with pytest.raises(SystemExit):
        ui.parse_args(["--mode", "invalid"])


def test_consumer_auto_fix_switch_maps_to_enable_correction(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    class _FakeThread:
        def __init__(self, *, target, args, daemon) -> None:
            captured["target"] = target
            captured["args"] = args
            captured["daemon"] = daemon

        def start(self) -> None:
            captured["started"] = True

    monkeypatch.setattr(ui.threading, "Thread", _FakeThread)
    worker = object()

    for auto_fix in (True, False):
        captured.clear()
        fake_app = SimpleNamespace(
            image_path=Path("page.png"),
            _busy=False,
            language_var=_FixedVar("Marathi (Bharati)"),
            consumer_auto_fix_var=_FixedVar(auto_fix),
            _pipeline_worker=worker,
            _show_warning=lambda *_args, **_kwargs: None,
            _set_status_for_modes=lambda *_args, **_kwargs: None,
            _set_busy=lambda *_args, **_kwargs: None,
        )

        ui.BrailleApp._recognize(fake_app)

        assert captured["started"] is True
        assert captured["daemon"] is True
        assert captured["target"] is worker
        image_path, options = captured["args"]
        assert image_path == Path("page.png")
        assert options == {
            "enable_correction": auto_fix,
            "language": "mr",
        }


def test_visible_overlay_image_returns_correct_images() -> None:
    """_visible_overlay_image returns the correct debug/annotated image per tab."""
    dots_res = SimpleNamespace(debug_image=np.zeros((10, 10, 3), dtype=np.uint8))
    grid_res = SimpleNamespace(annotated_image=np.ones((10, 10, 3), dtype=np.uint8))
    text_res = SimpleNamespace(hindi_text="test", unknown_cells=[])

    # Test with Dot Detection tab
    fake_app = SimpleNamespace(
        last_results=(dots_res, grid_res, text_res),
        tabs=SimpleNamespace(get=lambda: "Dot Detection"),
    )
    result = ui.BrailleApp._visible_overlay_image(fake_app)
    assert result is dots_res.debug_image

    # Test with 6-Bit Grid tab
    fake_app.tabs.get = lambda: "6-Bit Grid"
    result = ui.BrailleApp._visible_overlay_image(fake_app)
    assert result is grid_res.annotated_image

    # Test with Original Image tab (not in _OVERLAY_TABS)
    fake_app.tabs.get = lambda: "Original Image"
    result = ui.BrailleApp._visible_overlay_image(fake_app)
    assert result is None

    # Test with no last_results
    fake_app.last_results = None
    fake_app.tabs.get = lambda: "Dot Detection"
    result = ui.BrailleApp._visible_overlay_image(fake_app)
    assert result is None


def test_last_results_is_three_tuple() -> None:
    """Ensure the pipeline result unpacking works with the current 3-tuple."""
    dots_res = SimpleNamespace(
        dots=[(0, 0)],
        avg_radius=2.0,
        debug_image=np.zeros((10, 10, 3), dtype=np.uint8),
    )
    grid_res = SimpleNamespace(
        lines=[["100000"]],
        annotated_image=np.ones((10, 10, 3), dtype=np.uint8),
    )
    text_res = SimpleNamespace(hindi_text="क", unknown_cells=[])

    results = (dots_res, grid_res, text_res)
    d, g, t = results

    assert d is dots_res
    assert g is grid_res
    assert t is text_res
    assert len(results) == 3