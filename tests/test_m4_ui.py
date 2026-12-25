"""Headless-safe tests for the dual-mode UI helpers in ``src.m4_ui``."""

from __future__ import annotations

import pytest

import src.m4_ui as ui


def test_parse_args_defaults_to_consumer_mode() -> None:
    args = ui.parse_args([])
    assert args.mode == "consumer"


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--mode", "showcase"], "showcase"),
        (["--mode", "consumer"], "consumer"),
        (["--showcase"], "showcase"),
    ],
)
def test_parse_args_accepts_supported_modes(
    argv: list[str], expected: str
) -> None:
    args = ui.parse_args(argv)
    assert args.mode == expected


def test_parse_args_rejects_invalid_mode() -> None:
    with pytest.raises(SystemExit):
        ui.parse_args(["--mode", "invalid"])


def test_consumer_mode_forces_all_optimal_flags() -> None:
    flags = ui.resolve_algorithm_flags(
        "consumer",
        use_dipole_pairing=False,
        use_physical_lattice=False,
        enable_correction=False,
    )
    assert flags == {
        "use_dipole_pairing": True,
        "use_physical_lattice": True,
        "enable_correction": True,
    }


def test_showcase_mode_preserves_user_toggle_flags() -> None:
    flags = ui.resolve_algorithm_flags(
        "showcase",
        use_dipole_pairing=True,
        use_physical_lattice=False,
        enable_correction=True,
    )
    assert flags == {
        "use_dipole_pairing": True,
        "use_physical_lattice": False,
        "enable_correction": True,
    }


def test_clamp_font_size_enforces_bounds() -> None:
    assert ui.clamp_font_size(1) == 12
    assert ui.clamp_font_size(24) == 24
    assert ui.clamp_font_size(99) == 36


# Prank helper tests -------------------------------------------------------


def test_prank_copy_matches_requested_message() -> None:
    """The harmless UI-only prank shows the requested two blink messages."""

    assert ui._PRANK_HEADLINE == "⚠ YOUR DEVICE HAS BEEN HACKED ⚠"
    assert ui._PRANK_SIGNATURE == "by TEJ"
