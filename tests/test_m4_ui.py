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


def test_consumer_auto_fix_on_enables_safe_correction() -> None:
    flags = ui.resolve_algorithm_flags(
        "consumer",
        use_dipole_pairing=False,
        use_physical_lattice=False,
        enable_correction=False,
        consumer_auto_fix=True,
    )
    assert flags == {
        "use_dipole_pairing": True,
        "use_physical_lattice": True,
        "enable_correction": True,
    }
    assert (
        ui.resolve_correction_mode(
            "consumer",
            consumer_auto_fix=True,
            showcase_mode="rules",
        )
        == "safe"
    )


def test_consumer_auto_fix_off_disables_correction_only() -> None:
    flags = ui.resolve_algorithm_flags(
        "consumer",
        use_dipole_pairing=False,
        use_physical_lattice=False,
        enable_correction=True,
        consumer_auto_fix=False,
    )
    assert flags == {
        "use_dipole_pairing": True,
        "use_physical_lattice": True,
        "enable_correction": False,
    }
    assert (
        ui.resolve_correction_mode(
            "consumer",
            consumer_auto_fix=False,
            showcase_mode="rules",
        )
        == "safe"
    )


def test_showcase_correction_settings_are_independent() -> None:
    flags = ui.resolve_algorithm_flags(
        "showcase",
        use_dipole_pairing=True,
        use_physical_lattice=True,
        enable_correction=False,
        consumer_auto_fix=True,
    )
    assert flags["enable_correction"] is False
    assert (
        ui.resolve_correction_mode(
            "showcase",
            consumer_auto_fix=False,
            showcase_mode="safe",
        )
        == "safe"
    )
    assert (
        ui.resolve_correction_mode(
            "showcase",
            consumer_auto_fix=True,
            showcase_mode="rules",
        )
        == "rules"
    )


def test_showcase_mode_selector_lists_only_rules_and_safe() -> None:
    assert ui._CORRECTION_MODE_LABELS == ("Rules", "Safe (1A)")
    assert ui._CORRECTION_MODE_TO_CODE == {
        "Rules": "rules",
        "Safe (1A)": "safe",
    }
    assert ui._DEFAULT_CORRECTION_MODE_LABEL == "Safe (1A)"


@pytest.mark.parametrize("mode", ["full", "invalid"])
def test_resolve_correction_mode_rejects_unknown_showcase_mode(
    mode: str,
) -> None:
    with pytest.raises(ValueError, match="Unsupported correction mode"):
        ui.resolve_correction_mode("showcase", showcase_mode=mode)


def test_marathi_is_available_in_language_selector() -> None:
    assert "Marathi (Bharati)" in ui._LANGUAGE_LABELS
    assert ui._LANGUAGE_CODES["Marathi (Bharati)"] == "mr"
