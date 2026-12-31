"""Headless-safe tests for the UI helpers in ``src.m4_ui``."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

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
            _set_status=lambda *_args, **_kwargs: None,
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
