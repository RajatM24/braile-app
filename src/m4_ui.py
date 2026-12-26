"""Module 4: offline CustomTkinter desktop app for Hindi Braille OCR.

The app has two views over one shared state:

* **Consumer View** (default): a clean, low-vision-friendly layout with large
  Open Image / Read Page buttons, a simple preview, a spacious output box and
  accessibility controls.  Recognition always uses the optimal algorithm
  settings.
* **Showcase View** (``--mode showcase``): the full IEEE research layout with
  overlay tabs, ablation toggles, unknown-cell details and stage timings.

Users can switch views live from the top bar or with ``Ctrl+Shift+R`` without
losing the loaded image, results, language, font size or theme.

The module is deliberately import-safe: importing :mod:`src.m4_ui` only loads
libraries and helper functions.  A Tk window is created exclusively when
:func:`launch_app` or :func:`main` is called, which keeps headless pytest runs
clean.

Threading model
---------------
OCR (and, later, TTS/audio playback) can take seconds, so it runs in daemon
``threading.Thread`` workers.  Workers never touch Tk widgets directly; every
widget update is marshalled back to the Tk main loop with ``after(0, ...)``.
"""

from __future__ import annotations

import argparse
import sys
import threading
import tkinter as tk
import tkinter.font as tkfont
from collections.abc import Callable
from pathlib import Path

if __package__ in (None, ""):
    # Allow `python src/m4_ui.py` from any working directory as well as
    # `python -m src.m4_ui` from the repository root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image

from src.contracts import (
    DotDetectionResult,
    GridResult,
    TranslationResult,
)
from src.m3_corrector import has_ngram_model, validate_correction_mode
from src.m5_tts import play_wav
from src.pipeline import run_pipeline_timed

__all__ = ["BrailleApp", "launch_app", "main", "parse_args"]

_IMAGE_FILETYPES = [
    ("Braille images", "*.png *.jpg *.jpeg *.bmp"),
    ("PNG images", "*.png"),
    ("JPEG images", "*.jpg *.jpeg"),
    ("Bitmap images", "*.bmp"),
    ("All files", "*.*"),
]

_SAVE_TEXT_FILETYPES = [
    ("Text files", "*.txt"),
    ("All files", "*.*"),
]

_SAVE_OVERLAY_FILETYPES = [
    ("PNG images", "*.png"),
    ("All files", "*.*"),
]

_MAX_PREVIEW_WIDTH = 620
_MAX_PREVIEW_HEIGHT = 500
_PLACEHOLDER_TEXT = "No image loaded"
_WARNING_COLOR = ("#B45309", "#FBBF24")
_ERROR_COLOR = ("#B91C1C", "#F87171")

_LANGUAGE_LABELS = (
    "Hindi (Bharati)",
    "Marathi (Bharati)",
    "English (Grade 1)",
    "Russian (Grade 1)",
)
_LANGUAGE_CODES = {
    "Hindi (Bharati)": "hi",
    "Marathi (Bharati)": "mr",
    "English (Grade 1)": "en",
    "Russian (Grade 1)": "ru",
}
_DEFAULT_LANGUAGE_LABEL = _LANGUAGE_LABELS[0]

_MODE_CONSUMER = "consumer"
_MODE_SHOWCASE = "showcase"
_MODES = (_MODE_CONSUMER, _MODE_SHOWCASE)
_DEFAULT_MODE = _MODE_CONSUMER

_FONT_MIN_SIZE = 12
_FONT_MAX_SIZE = 36
_FONT_STEP = 2
_DEFAULT_FONT_SIZE = 24

_OVERLAY_TABS = ("Dot Detection", "6-Bit Grid")

_CORRECTION_MODE_LABELS = ("Rules", "Safe (1A)")
_CORRECTION_MODE_TO_CODE = {
    "Rules": "rules",
    "Safe (1A)": "safe",
}
_DEFAULT_CORRECTION_MODE_LABEL = "Safe (1A)"


# ---------------------------------------------------------------------------
# CLI and pure helpers
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for launching the desktop app."""

    parser = argparse.ArgumentParser(
        description="Offline Braille OCR desktop app with Consumer and Showcase views."
    )
    parser.add_argument(
        "--mode",
        choices=_MODES,
        default=_DEFAULT_MODE,
        help="Start in the clean consumer view (default) or full showcase view.",
    )
    parser.add_argument(
        "--showcase",
        dest="mode",
        action="store_const",
        const=_MODE_SHOWCASE,
        help="Convenience shorthand for '--mode showcase'.",
    )
    return parser.parse_args(argv)


def _validate_mode(mode: str) -> str:
    """Return a valid view mode or raise a readable ``ValueError``."""

    if mode not in _MODES:
        raise ValueError(
            f"Unsupported mode {mode!r}. Expected one of: {', '.join(_MODES)}."
        )
    return mode


def resolve_algorithm_flags(
    mode: str,
    use_dipole_pairing: bool,
    use_physical_lattice: bool,
    enable_correction: bool,
    *,
    consumer_auto_fix: bool = True,
) -> dict[str, bool]:
    """Resolve effective OCR flags for *mode*.

    Consumer mode always forces the two optimal detection stages on and uses
    its own "Auto-fix uncertain dots" switch for correction.  Showcase mode
    respects the user's independent live ablation-toggle values.
    """

    mode = _validate_mode(mode)
    if mode == _MODE_CONSUMER:
        return {
            "use_dipole_pairing": True,
            "use_physical_lattice": True,
            "enable_correction": bool(consumer_auto_fix),
        }
    return {
        "use_dipole_pairing": bool(use_dipole_pairing),
        "use_physical_lattice": bool(use_physical_lattice),
        "enable_correction": bool(enable_correction),
    }


def resolve_correction_mode(
    mode: str,
    *,
    consumer_auto_fix: bool = True,
    showcase_mode: str = "safe",
) -> str:
    """Resolve the correction mode code for *mode*.

    Consumer View only uses ``"safe"`` (Level 1A).  Showcase View uses its own
    independent selector value.
    """

    mode = _validate_mode(mode)
    if mode == _MODE_CONSUMER:
        return "safe"
    return validate_correction_mode(showcase_mode)


def clamp_font_size(size: int) -> int:
    """Clamp an output-font size to the supported readability range."""

    return max(_FONT_MIN_SIZE, min(_FONT_MAX_SIZE, int(size)))


# ---------------------------------------------------------------------------
# Pure image helpers (kept separate so they are easy to reason about/test)
# ---------------------------------------------------------------------------


def _read_bgr_image(path: Path) -> np.ndarray:
    """Read an image through Path so non-ASCII Windows paths also work."""

    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise OSError(f"Could not read image file: {path}") from exc

    if not raw:
        raise ValueError(f"Image file is empty: {path}")

    buffer = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"Could not decode image file: {path}")
    return image


def _to_pil(image: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR / grayscale ``ndarray`` to a PIL RGB image."""

    array = np.asarray(image)
    if array.size == 0:
        raise ValueError("Cannot display an empty image")

    if array.ndim == 2:
        array = cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
    elif array.ndim == 3:
        channels = array.shape[2]
        if channels == 1:
            array = cv2.cvtColor(array[:, :, 0], cv2.COLOR_GRAY2RGB)
        elif channels == 4:
            array = cv2.cvtColor(array, cv2.COLOR_BGRA2RGB)
        elif channels == 3:
            array = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError(f"Unsupported image channel count: {channels}")
    else:
        raise ValueError(f"Unsupported image shape: {array.shape}")

    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)

    return Image.fromarray(array, mode="RGB")


def _fit_size(
    width: int,
    height: int,
    max_width: int = _MAX_PREVIEW_WIDTH,
    max_height: int = _MAX_PREVIEW_HEIGHT,
) -> tuple[int, int]:
    """Return an aspect-ratio-preserving size that fits inside the bounds."""

    if width <= 0 or height <= 0:
        return (1, 1)

    scale = min(max_width / float(width), max_height / float(height))
    # Small scans benefit from a little enlargement, but never stretch past 2x.
    scale = min(scale, 2.0)
    return (max(1, int(round(width * scale))), max(1, int(round(height * scale))))


def _clear_tk_label_image(label: ctk.CTkLabel) -> None:
    """Clear the underlying tkinter image option of a CustomTkinter label.

    ``CTkLabel.configure(image=None)`` does not clear the inner
    ``tkinter.Label`` image reference.  If the old ``CTkImage`` is then
    garbage-collected, Tk destroys its ``pyimageN`` while the label still
    points at it, and the next configure call raises ``TclError``.
    """

    inner_label = getattr(label, "_label", None)
    if inner_label is not None:
        inner_label.configure(image="")


def _clear_preview(
    label: ctk.CTkLabel,
    preview_images: dict[str, ctk.CTkImage],
    name: str,
    text: str,
) -> None:
    """Reset one preview label and release its cached CTkImage."""

    label.configure(image=None, text=text)
    _clear_tk_label_image(label)
    preview_images.pop(name, None)


def _apply_ctk_image(label: ctk.CTkLabel, image: ctk.CTkImage) -> None:
    """Show a cached CTkImage on a label without leaving a stale Tk image."""

    label.configure(image=image)
    label.configure(text="")


def _devanagari_font(size: int, weight: str = "normal") -> ctk.CTkFont:
    """Pick an installed Devanagari-capable family, falling back gracefully."""

    candidates = (
        "Nirmala UI",
        "Noto Sans Devanagari",
        "Mangal",
        "Arial Unicode MS",
        "Segoe UI",
    )
    try:
        available = set(tkfont.families())
    except tk.TclError:  # pragma: no cover - no display / Tk not initialised
        available = set()

    for family in candidates:
        if family in available:
            return ctk.CTkFont(family=family, size=size, weight=weight)
    return ctk.CTkFont(size=size, weight=weight)


# ---------------------------------------------------------------------------
# Desktop application
# ---------------------------------------------------------------------------


class BrailleApp(ctk.CTk):
    """Main window for the offline Braille OCR and Hindi speech workflow."""

    def __init__(self, initial_mode: str = _DEFAULT_MODE) -> None:
        super().__init__()

        ctk.set_appearance_mode("System")

        self._mode = _validate_mode(initial_mode)
        self._dark_mode = ctk.get_appearance_mode().lower() == "dark"

        self.title("Hindi Bharati Braille OCR & Offline Speech")
        self.geometry("1280x820")
        self.minsize(1080, 720)

        self.image_path: Path | None = None
        self.last_results: (
            tuple[DotDetectionResult, GridResult, TranslationResult, Path | None] | None
        ) = None
        self.last_wav: Path | None = None
        self._original_image: np.ndarray | None = None
        self._preview_images: dict[str, ctk.CTkImage] = {}
        self._busy = False
        self._has_output = False
        self._closing = False
        self._recognized_text = ""
        self._last_timings: dict[str, float] | None = None
        self._font_size = _DEFAULT_FONT_SIZE
        self._output_fonts: list[ctk.CTkFont] = []
        self._status_text = {mode: "Ready" for mode in _MODES}

        self.dipole_var = ctk.BooleanVar(value=True)
        self.lattice_var = ctk.BooleanVar(value=True)
        self.correction_var = ctk.BooleanVar(value=True)
        self.consumer_auto_fix_var = ctk.BooleanVar(value=True)
        self.showcase_correction_mode_var = tk.StringVar(
            value=_DEFAULT_CORRECTION_MODE_LABEL
        )
        self.language_var = tk.StringVar(value=_DEFAULT_LANGUAGE_LABEL)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_header()
        self._build_status_bar()
        self._build_views()
        self.language_var.trace_add("write", self._on_language_var_changed)
        self.correction_var.trace_add("write", self._on_correction_var_changed)
        self._bind_shortcuts()
        self._apply_mode_layout()
        self._refresh_mode_widgets()

    # -- layout -----------------------------------------------------------

    def _build_header(self) -> None:
        header = ctk.CTkFrame(self, corner_radius=0)
        header.pack(side="top", fill="x")

        top = ctk.CTkFrame(header, fg_color="transparent")
        top.pack(fill="x")

        title_stack = ctk.CTkFrame(top, fg_color="transparent")
        title_stack.pack(side="left", fill="x", expand=True)

        self.title_label = ctk.CTkLabel(
            title_stack,
            text="",
            font=ctk.CTkFont(size=22, weight="bold"),
        )
        self.title_label.pack(anchor="w", padx=18, pady=(14, 2))

        self.subtitle_label = ctk.CTkLabel(
            title_stack,
            text="",
            font=ctk.CTkFont(size=12),
            text_color=("#4B5563", "#9CA3AF"),
        )
        self.subtitle_label.pack(anchor="w", padx=18, pady=(0, 10))

        accessibility = ctk.CTkFrame(top, fg_color="transparent")
        accessibility.pack(side="right", padx=14, pady=(14, 2))

        self.font_decrease_button = ctk.CTkButton(
            accessibility,
            text="A-",
            width=42,
            command=lambda: self._adjust_font_size(-_FONT_STEP),
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.font_decrease_button.pack(side="left", padx=3)

        self.font_increase_button = ctk.CTkButton(
            accessibility,
            text="A+",
            width=42,
            command=lambda: self._adjust_font_size(_FONT_STEP),
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.font_increase_button.pack(side="left", padx=3)

        self.theme_button = ctk.CTkButton(
            accessibility,
            text="Dark" if self._dark_mode else "Light",
            width=70,
            command=self._toggle_theme,
            font=ctk.CTkFont(size=12),
        )
        self.theme_button.pack(side="left", padx=3)

        self.mode_button = ctk.CTkButton(
            accessibility,
            text="Research View",
            width=130,
            command=self._toggle_mode,
            fg_color="transparent",
            font=ctk.CTkFont(size=12),
        )
        self.mode_button.pack(side="left", padx=3)

        self.audio_warning_label = ctk.CTkLabel(
            header,
            text="",
            anchor="w",
            justify="left",
            wraplength=1180,
            text_color=_WARNING_COLOR,
            font=ctk.CTkFont(size=12),
        )
        self.audio_warning_label.pack(fill="x", padx=18, pady=(0, 8))

    def _build_status_bar(self) -> None:
        status_bar = ctk.CTkFrame(self, corner_radius=0)
        status_bar.pack(side="bottom", fill="x")

        self.status_label = ctk.CTkLabel(
            status_bar,
            text="Ready",
            anchor="w",
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.status_label.pack(side="left", padx=16, pady=8)

        self.technical_status = ctk.CTkFrame(status_bar, fg_color="transparent")

        self.dots_label = ctk.CTkLabel(
            self.technical_status,
            text="Dots: 0",
            anchor="e",
            font=ctk.CTkFont(size=12),
        )
        self.dots_label.pack(side="left", padx=8, pady=8)

        self.cells_label = ctk.CTkLabel(
            self.technical_status,
            text="Cells: 0",
            anchor="e",
            font=ctk.CTkFont(size=12),
        )
        self.cells_label.pack(side="left", padx=8, pady=8)

        self.runtime_label = ctk.CTkLabel(
            self.technical_status,
            text="Runtime: —",
            anchor="e",
            font=ctk.CTkFont(size=12),
        )
        self.runtime_label.pack(side="left", padx=8, pady=8)

        self.stage_label = ctk.CTkLabel(
            self.technical_status,
            text="m1 — / m2 — / m3 —",
            anchor="e",
            font=ctk.CTkFont(size=12),
        )
        self.stage_label.pack(side="left", padx=(8, 16), pady=8)

    def _build_views(self) -> None:
        self.view_host = ctk.CTkFrame(self, fg_color="transparent")
        self.view_host.pack(
            side="top", fill="both", expand=True, padx=14, pady=(10, 8)
        )
        self._build_consumer_view()
        self._build_showcase_view()

    def _build_consumer_view(self) -> None:
        view = ctk.CTkFrame(self.view_host, fg_color="transparent")
        self.consumer_view = view

        primary = ctk.CTkFrame(view, fg_color="transparent")
        primary.pack(anchor="w", fill="x", pady=(0, 10))

        self.consumer_load_button = ctk.CTkButton(
            primary,
            text="Open Image",
            width=200,
            height=48,
            command=self._choose_image,
            font=ctk.CTkFont(size=15, weight="bold"),
        )
        self.consumer_load_button.pack(side="left", padx=(0, 8))

        self.consumer_recognize_button = ctk.CTkButton(
            primary,
            text="Read Page",
            width=200,
            height=48,
            command=self._recognize,
            font=ctk.CTkFont(size=15, weight="bold"),
        )
        self.consumer_recognize_button.pack(side="left", padx=(0, 8))

        self.consumer_replay_button = ctk.CTkButton(
            primary,
            text="Audio (On Hold)",
            width=200,
            height=48,
            command=self._replay_audio,
            state="disabled",
            font=ctk.CTkFont(size=15),
        )
        self.consumer_replay_button.pack(side="left", padx=(0, 8))

        secondary = ctk.CTkFrame(view, fg_color="transparent")
        secondary.pack(anchor="w", fill="x", pady=(0, 10))

        language_label = ctk.CTkLabel(
            secondary,
            text="Language:",
            font=ctk.CTkFont(size=12),
        )
        language_label.pack(side="left", padx=(0, 6))

        self.consumer_language_menu = ctk.CTkOptionMenu(
            secondary,
            values=list(_LANGUAGE_LABELS),
            variable=self.language_var,
            width=180,
            font=ctk.CTkFont(size=12),
            dropdown_font=ctk.CTkFont(size=12),
        )
        self.consumer_language_menu.pack(side="left", padx=(0, 10))

        self.consumer_copy_button = ctk.CTkButton(
            secondary,
            text="Copy Text",
            width=120,
            height=32,
            command=self._copy_text,
            font=ctk.CTkFont(size=12),
        )
        self.consumer_copy_button.pack(side="left", padx=4)

        self.consumer_save_text_button = ctk.CTkButton(
            secondary,
            text="Save Text (.txt)",
            width=140,
            height=32,
            command=self._save_text,
            font=ctk.CTkFont(size=12),
        )
        self.consumer_save_text_button.pack(side="left", padx=4)

        self.consumer_auto_fix_switch = ctk.CTkSwitch(
            secondary,
            text="Auto-fix uncertain dots",
            variable=self.consumer_auto_fix_var,
            font=ctk.CTkFont(size=12),
        )
        self.consumer_auto_fix_switch.pack(side="left", padx=(12, 0))

        content = ctk.CTkFrame(view, fg_color="transparent")
        content.pack(fill="both", expand=True)
        content.grid_rowconfigure(0, weight=1)
        content.grid_columnconfigure(0, weight=3)
        content.grid_columnconfigure(1, weight=2)

        preview_frame = ctk.CTkFrame(content)
        preview_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        preview_frame.grid_rowconfigure(1, weight=1)
        preview_frame.grid_columnconfigure(0, weight=1)

        preview_title = ctk.CTkLabel(
            preview_frame,
            text="Page Preview",
            anchor="w",
            font=ctk.CTkFont(size=15, weight="bold"),
        )
        preview_title.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 4))

        self.consumer_preview_label = ctk.CTkLabel(
            preview_frame,
            text=_PLACEHOLDER_TEXT,
            font=ctk.CTkFont(size=13),
            text_color=("#6B7280", "#9CA3AF"),
        )
        self.consumer_preview_label.grid(
            row=1, column=0, sticky="nsew", padx=8, pady=8
        )

        right = ctk.CTkFrame(content)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        output_title = ctk.CTkLabel(
            right,
            text="Recognized Output",
            anchor="w",
            font=ctk.CTkFont(size=15, weight="bold"),
        )
        output_title.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 4))

        self.consumer_output_text = ctk.CTkTextbox(
            right,
            wrap="word",
            font=self._new_output_font(),
            height=400,
        )
        self.consumer_output_text.grid(
            row=1, column=0, sticky="nsew", padx=12, pady=(0, 12)
        )
        self.consumer_output_text.configure(state="disabled")

    def _build_showcase_view(self) -> None:
        view = ctk.CTkFrame(self.view_host, fg_color="transparent")
        self.showcase_view = view

        controls = ctk.CTkFrame(view, fg_color="transparent")
        controls.pack(anchor="w", fill="x", pady=(0, 8))

        self.load_button = ctk.CTkButton(
            controls,
            text="Load Braille Image",
            width=150,
            command=self._choose_image,
        )
        self.load_button.pack(side="left", padx=4)

        self.recognize_button = ctk.CTkButton(
            controls,
            text="Recognize Text",
            width=150,
            command=self._recognize,
        )
        self.recognize_button.pack(side="left", padx=4)

        self.replay_button = ctk.CTkButton(
            controls,
            text="Audio (On Hold)",
            width=150,
            command=self._replay_audio,
            state="disabled",
        )
        self.replay_button.pack(side="left", padx=4)

        self.copy_button = ctk.CTkButton(
            controls,
            text="Copy Text",
            width=140,
            command=self._copy_text,
        )
        self.copy_button.pack(side="left", padx=4)

        self.save_text_button = ctk.CTkButton(
            controls,
            text="Save Text (.txt)",
            width=140,
            command=self._save_text,
        )
        self.save_text_button.pack(side="left", padx=4)

        self.save_overlay_button = ctk.CTkButton(
            controls,
            text="Save Overlay (.png)",
            width=160,
            command=self._save_overlay,
            state="disabled",
        )
        self.save_overlay_button.pack(side="left", padx=4)

        self._build_settings(view)
        self._build_showcase_main(view)

    def _build_settings(self, parent: ctk.CTkFrame) -> None:
        """Build the compact IEEE ablation toggle panel."""

        settings = ctk.CTkFrame(parent, fg_color=("#E5E7EB", "#1F2937"))
        settings.pack(anchor="w", fill="x", pady=(0, 8))
        settings.grid_columnconfigure(0, weight=1)
        settings.grid_columnconfigure(1, weight=1)

        title = ctk.CTkLabel(
            settings,
            text="Algorithm Settings (IEEE Ablation Toggles)",
            anchor="w",
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        title.grid(
            row=0, column=0, columnspan=2, sticky="ew", padx=10, pady=(8, 2)
        )

        self.dipole_checkbox = ctk.CTkCheckBox(
            settings,
            text="Dipole Highlight/Shadow Pairing (m1)",
            variable=self.dipole_var,
            font=ctk.CTkFont(size=12),
        )
        self.dipole_checkbox.grid(
            row=1, column=0, sticky="w", padx=12, pady=(2, 2)
        )

        self.lattice_checkbox = ctk.CTkCheckBox(
            settings,
            text="Physical-Pitch Lattice Grid (m2)",
            variable=self.lattice_var,
            font=ctk.CTkFont(size=12),
        )
        self.lattice_checkbox.grid(
            row=1, column=1, sticky="w", padx=12, pady=(2, 2)
        )

        self.correction_checkbox = ctk.CTkCheckBox(
            settings,
            text="1-Bit Hindi Context Autocorrect (m3)",
            variable=self.correction_var,
            command=self._update_showcase_correction_controls,
            font=ctk.CTkFont(size=12),
        )
        self.correction_checkbox.grid(
            row=2, column=0, sticky="w", padx=12, pady=(2, 2)
        )

        correction_mode_row = ctk.CTkFrame(settings, fg_color="transparent")
        correction_mode_row.grid(
            row=2, column=1, sticky="w", padx=12, pady=(2, 2)
        )
        correction_mode_label = ctk.CTkLabel(
            correction_mode_row,
            text="Correction Mode:",
            font=ctk.CTkFont(size=12),
        )
        correction_mode_label.pack(side="left", padx=(0, 6))

        self.correction_mode_selector = ctk.CTkSegmentedButton(
            correction_mode_row,
            values=list(_CORRECTION_MODE_LABELS),
            variable=self.showcase_correction_mode_var,
            height=26,
            font=ctk.CTkFont(size=12),
        )
        self.correction_mode_selector.pack(side="left")

        self.ngram_status_label = ctk.CTkLabel(
            settings,
            text="N-gram table: Rules Fallback",
            anchor="w",
            font=ctk.CTkFont(size=11),
            text_color=("#4B5563", "#9CA3AF"),
        )
        self.ngram_status_label.grid(
            row=3, column=0, sticky="w", padx=12, pady=(2, 10)
        )

        language_row = ctk.CTkFrame(settings, fg_color="transparent")
        language_row.grid(
            row=3, column=1, sticky="w", padx=12, pady=(2, 10)
        )

        language_label = ctk.CTkLabel(
            language_row,
            text="Language:",
            font=ctk.CTkFont(size=12),
        )
        language_label.pack(side="left", padx=(0, 6))

        self.language_menu = ctk.CTkOptionMenu(
            language_row,
            values=list(_LANGUAGE_LABELS),
            variable=self.language_var,
            width=190,
            font=ctk.CTkFont(size=12),
            dropdown_font=ctk.CTkFont(size=12),
        )
        self.language_menu.pack(side="left")

    def _build_showcase_main(self, parent: ctk.CTkFrame) -> None:
        main = ctk.CTkFrame(parent, fg_color="transparent")
        main.pack(fill="both", expand=True)
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(0, weight=3)
        main.grid_columnconfigure(1, weight=2)

        self.tabs = ctk.CTkTabview(main, command=self._on_tab_changed)
        self.tabs.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        self.preview_labels: dict[str, ctk.CTkLabel] = {}
        for name in ("Original Image", "Dot Detection", "6-Bit Grid"):
            tab = self.tabs.add(name)
            tab.grid_rowconfigure(0, weight=1)
            tab.grid_columnconfigure(0, weight=1)
            label = ctk.CTkLabel(
                tab,
                text=_PLACEHOLDER_TEXT,
                font=ctk.CTkFont(size=13),
                text_color=("#6B7280", "#9CA3AF"),
            )
            label.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
            self.preview_labels[name] = label

        right = ctk.CTkFrame(main)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=3)
        right.grid_rowconfigure(3, weight=2)

        output_title = ctk.CTkLabel(
            right,
            text="Recognized Output",
            anchor="w",
            font=ctk.CTkFont(size=15, weight="bold"),
        )
        output_title.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 4))

        self.output_text = ctk.CTkTextbox(
            right,
            wrap="word",
            font=self._new_output_font(),
            height=260,
        )
        self.output_text.grid(
            row=1, column=0, sticky="nsew", padx=12, pady=(0, 10)
        )
        self.output_text.configure(state="disabled")

        cells_title = ctk.CTkLabel(
            right,
            text="Reconstructed 6-bit Cells",
            anchor="w",
            font=ctk.CTkFont(size=15, weight="bold"),
        )
        cells_title.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 4))

        self.cells_text = ctk.CTkTextbox(
            right,
            wrap="none",
            font=ctk.CTkFont(family="Consolas", size=13),
            height=170,
        )
        self.cells_text.grid(
            row=3, column=0, sticky="nsew", padx=12, pady=(0, 8)
        )
        self.cells_text.configure(state="disabled")

        self.unknown_label = ctk.CTkLabel(
            right,
            text="Unknown cells: 0",
            anchor="w",
            justify="left",
            wraplength=430,
            font=ctk.CTkFont(size=12),
            text_color=("#4B5563", "#9CA3AF"),
        )
        self.unknown_label.grid(
            row=4, column=0, sticky="ew", padx=12, pady=(0, 12)
        )

    def _new_output_font(self) -> ctk.CTkFont:
        """Create and track a recognized-output font for live resizing."""

        font = _devanagari_font(self._font_size)
        self._output_fonts.append(font)
        return font

    # -- mode, accessibility and shortcuts --------------------------------

    def _on_language_var_changed(self, *_args: object) -> None:
        self._refresh_ngram_status()

    def _on_correction_var_changed(self, *_args: object) -> None:
        self._update_showcase_correction_controls()

    def _refresh_ngram_status(self) -> None:
        label = getattr(self, "ngram_status_label", None)
        if label is None:
            return
        code = _LANGUAGE_CODES.get(self.language_var.get(), "hi")
        status = "Installed" if has_ngram_model(code) else "Rules Fallback"
        label.configure(text=f"N-gram table ({code}): {status}")

    def _update_showcase_correction_controls(self) -> None:
        selector = getattr(self, "correction_mode_selector", None)
        if selector is None:
            return
        state = "normal" if bool(self.correction_var.get()) else "disabled"
        selector.configure(state=state)

    def _apply_mode_layout(self) -> None:
        self.consumer_view.pack_forget()
        self.showcase_view.pack_forget()
        if self._mode == _MODE_CONSUMER:
            self.consumer_view.pack(fill="both", expand=True)
        else:
            self.showcase_view.pack(fill="both", expand=True)

    def _refresh_mode_widgets(self) -> None:
        if self._mode == _MODE_CONSUMER:
            self.title_label.configure(text="Braille Reader")
            self.subtitle_label.configure(
                text=(
                    "Open a Braille page to read its text. "
                    "Simple, clear, and accessible."
                )
            )
            self.mode_button.configure(text="Research View")
            self.technical_status.pack_forget()
        else:
            self.title_label.configure(
                text="Hindi Bharati Braille OCR & Offline Speech"
            )
            self.subtitle_label.configure(
                text=(
                    "Load a Braille page and recognize text "
                    "in the selected language."
                )
            )
            self.mode_button.configure(text="Simple View")
            self.technical_status.pack(side="right", fill="y")

        self.status_label.configure(text=self._status_text[self._mode])
        selected_language = self.language_var.get()
        self.consumer_language_menu.set(selected_language)
        self.language_menu.set(selected_language)
        self._refresh_ngram_status()
        self._update_showcase_correction_controls()
        self._update_button_states()

    def _toggle_mode(self) -> None:
        self._mode = (
            _MODE_SHOWCASE if self._mode == _MODE_CONSUMER else _MODE_CONSUMER
        )
        self._apply_mode_layout()
        self._refresh_mode_widgets()

    def _adjust_font_size(self, delta: int) -> None:
        new_size = clamp_font_size(self._font_size + delta)
        if new_size == self._font_size:
            return
        self._font_size = new_size
        for font in self._output_fonts:
            font.configure(size=new_size)

    def _toggle_theme(self) -> None:
        self._dark_mode = not self._dark_mode
        theme = "Dark" if self._dark_mode else "Light"
        ctk.set_appearance_mode(theme)
        self.theme_button.configure(text=theme)

    def _bind_shortcuts(self) -> None:
        bindings: tuple[tuple[tuple[str, ...], Callable[[], None]], ...] = (
            (("<Control-o>", "<Control-O>"), self._choose_image),
            (("<Control-Return>",), self._recognize),
            (("<Control-Shift-c>", "<Control-Shift-C>"), self._copy_text),
            (("<Control-s>", "<Control-S>"), self._save_text),
            (("<Control-Shift-r>", "<Control-Shift-R>"), self._toggle_mode),
        )
        for sequences, callback in bindings:
            for sequence in sequences:
                self.bind(
                    sequence,
                    lambda _event=None, cb=callback: self._run_shortcut(cb),
                )

    def _run_shortcut(self, callback: Callable[[], None]) -> str:
        callback()
        return "break"

    # -- widget-state helpers --------------------------------------------

    def _dispatch(self, callback, *args) -> None:
        """Schedule a widget update on the Tk main thread from a worker."""

        if self._closing:
            return
        try:
            self.after(0, callback, *args)
        except tk.TclError:  # pragma: no cover - window already destroyed
            pass

    def _set_status(self, text: str) -> None:
        for mode in _MODES:
            self._status_text[mode] = text
        self.status_label.configure(text=text)

    def _set_status_for_modes(self, consumer_text: str, showcase_text: str) -> None:
        self._status_text[_MODE_CONSUMER] = consumer_text
        self._status_text[_MODE_SHOWCASE] = showcase_text
        self.status_label.configure(text=self._status_text[self._mode])

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._update_button_states()

    def _update_button_states(self) -> None:
        load_state = "disabled" if self._busy else "normal"
        recognize_state = (
            "normal"
            if (not self._busy and self.image_path is not None)
            else "disabled"
        )
        output_state = (
            "normal" if (not self._busy and self._has_output) else "disabled"
        )
        overlay_state = (
            "normal"
            if (not self._busy and self._visible_overlay_image() is not None)
            else "disabled"
        )

        for button in (self.load_button, self.consumer_load_button):
            button.configure(state=load_state)
        for button in (self.recognize_button, self.consumer_recognize_button):
            button.configure(state=recognize_state)
        for button in (self.replay_button, self.consumer_replay_button):
            button.configure(state="disabled")
        for button in (
            self.copy_button,
            self.save_text_button,
            self.consumer_copy_button,
            self.consumer_save_text_button,
        ):
            button.configure(state=output_state)
        self.save_overlay_button.configure(state=overlay_state)

    def _set_textbox(self, textbox: ctk.CTkTextbox, content: str) -> None:
        textbox.configure(state="normal")
        textbox.delete("1.0", "end")
        textbox.insert("1.0", content)
        textbox.configure(state="disabled")

    def _show_warning(self, message: str, *, error: bool = False) -> None:
        color = _ERROR_COLOR if error else _WARNING_COLOR
        self.audio_warning_label.configure(text=message, text_color=color)

    def _set_counts(self, dots: int, cells: int, runtime_ms: float | None) -> None:
        self.dots_label.configure(text=f"Dots: {dots}")
        self.cells_label.configure(text=f"Cells: {cells}")
        self.runtime_label.configure(
            text=f"Runtime: {runtime_ms:.1f} ms"
            if runtime_ms is not None
            else "Runtime: —"
        )

    def _set_stage_timings(self, timings: dict[str, float] | None) -> None:
        self._last_timings = timings
        if timings:
            m1_ms = float(timings.get("m1_ms", 0.0))
            m2_ms = float(timings.get("m2_ms", 0.0))
            m3_ms = float(timings.get("m3_ms", 0.0))
            text = f"m1 {m1_ms:.1f} / m2 {m2_ms:.1f} / m3 {m3_ms:.1f} ms"
        else:
            text = "m1 — / m2 — / m3 —"
        self.stage_label.configure(text=text)

    def _set_preview(self, name: str, image: np.ndarray | None) -> None:
        label = self.preview_labels[name]
        consumer_label = (
            getattr(self, "consumer_preview_label", None)
            if name == "Original Image"
            else None
        )
        if image is None:
            _clear_preview(
                label, self._preview_images, name, _PLACEHOLDER_TEXT
            )
            if consumer_label is not None:
                _clear_preview(
                    consumer_label,
                    self._preview_images,
                    name,
                    _PLACEHOLDER_TEXT,
                )
            return

        try:
            pil_image = _to_pil(image)
        except (ValueError, cv2.error):
            _clear_preview(
                label, self._preview_images, name, "Preview unavailable"
            )
            if consumer_label is not None:
                _clear_preview(
                    consumer_label,
                    self._preview_images,
                    name,
                    "Preview unavailable",
                )
            return

        width, height = _fit_size(*pil_image.size)
        ctk_image = ctk.CTkImage(
            light_image=pil_image,
            dark_image=pil_image,
            size=(width, height),
        )
        # Configure the image first and keep the previous CTkImage alive in
        # ``_preview_images`` until the label has switched to the new Tk photo.
        _apply_ctk_image(label, ctk_image)
        if consumer_label is not None:
            _apply_ctk_image(consumer_label, ctk_image)
        # Keep a Python reference so Tk does not garbage-collect the image.
        self._preview_images[name] = ctk_image

    def _clear_results(self) -> None:
        self.last_results = None
        self.last_wav = None
        self._last_timings = None
        self._recognized_text = ""
        self._has_output = False
        self._set_textbox(self.consumer_output_text, "")
        self._set_textbox(self.output_text, "")
        self._set_textbox(self.cells_text, "")
        self._show_unknown_cells([])
        self._show_warning("")
        self._set_counts(0, 0, None)
        self._set_stage_timings(None)
        self._update_button_states()

    # -- button actions ---------------------------------------------------

    def _choose_image(self) -> None:
        selected = filedialog_ask_image(self)
        if not selected:
            return

        path = Path(selected)
        try:
            original = _read_bgr_image(path)
        except (OSError, ValueError) as exc:
            self._set_status_for_modes("Could not open image", f"Error: {exc}")
            self._show_warning(f"Could not load image: {exc}", error=True)
            return

        self.image_path = path
        self._original_image = original
        self._clear_results()
        self._set_preview("Original Image", original)
        self._set_preview("Dot Detection", None)
        self._set_preview("6-Bit Grid", None)
        self._set_status_for_modes("Ready", "Ready")
        self._show_warning("")
        self._update_button_states()

    def _recognize(self) -> None:
        if self.image_path is None or self._busy:
            return

        image_path = self.image_path
        language = _LANGUAGE_CODES.get(self.language_var.get(), "hi")
        if self._mode == _MODE_CONSUMER:
            auto_fix = bool(self.consumer_auto_fix_var.get())
            flags = resolve_algorithm_flags(
                _MODE_CONSUMER,
                use_dipole_pairing=True,
                use_physical_lattice=True,
                enable_correction=True,
                consumer_auto_fix=auto_fix,
            )
            correction_mode = resolve_correction_mode(
                _MODE_CONSUMER,
                consumer_auto_fix=auto_fix,
            )
        else:
            flags = resolve_algorithm_flags(
                _MODE_SHOWCASE,
                bool(self.dipole_var.get()),
                bool(self.lattice_var.get()),
                bool(self.correction_var.get()),
            )
            selected_mode_label = self.showcase_correction_mode_var.get()
            showcase_mode = _CORRECTION_MODE_TO_CODE.get(
                selected_mode_label, "safe"
            )
            correction_mode = resolve_correction_mode(
                _MODE_SHOWCASE,
                showcase_mode=showcase_mode,
            )
        options: dict[str, object] = {
            **flags,
            "language": language,
            "correction_mode": correction_mode,
        }
        self._show_warning("")
        self._set_status_for_modes("Reading page...", "Processing...")
        self._set_busy(True)

        worker = threading.Thread(
            target=self._pipeline_worker,
            args=(image_path, options),
            daemon=True,
        )
        worker.start()

    def _pipeline_worker(
        self,
        image_path: Path,
        options: dict[str, object],
    ) -> None:
        """Run OCR with the effective toggles off the Tk thread.

        Audio is currently on hold, so ``skip_tts=True`` keeps the app fully
        usable without a Piper voice model on disk.
        """

        try:
            results, timings = run_pipeline_timed(
                image_path=image_path,
                skip_tts=True,
                **options,
            )
        except Exception as pipeline_exc:  # noqa: BLE001 - UI must stay alive
            self._dispatch(self._pipeline_failed, pipeline_exc)
            return

        total_ms = float(timings.get("total_ms", 0.0))
        self._dispatch(
            self._pipeline_finished,
            results,
            total_ms,
            None,
            "",
            timings,
        )

    def _show_unknown_cells(self, unknown_cells: list[str]) -> None:
        unknown = list(unknown_cells)
        if unknown:
            preview = ", ".join(unknown[:12])
            suffix = " ..." if len(unknown) > 12 else ""
            self.unknown_label.configure(
                text=f"Unknown cells: {len(unknown)}\n{preview}{suffix}"
            )
        else:
            self.unknown_label.configure(text="Unknown cells: 0")

    def _show_results(
        self,
        dots_res: DotDetectionResult,
        grid_res: GridResult,
        text_res: TranslationResult,
        total_ms: float,
    ) -> None:
        self._set_preview("Original Image", self._original_image)
        self._set_preview("Dot Detection", dots_res.debug_image)
        self._set_preview("6-Bit Grid", grid_res.annotated_image)

        hindi_text = text_res.hindi_text or ""
        has_text = bool(hindi_text.strip())
        self._recognized_text = hindi_text
        display_text = hindi_text if has_text else "(no text recognized)"
        self._set_textbox(self.consumer_output_text, display_text)
        self._set_textbox(self.output_text, display_text)
        self._has_output = has_text

        cells = "\n".join(" ".join(line) for line in grid_res.lines)
        self._set_textbox(
            self.cells_text,
            cells if cells.strip() else "(no cells reconstructed)",
        )

        self._show_unknown_cells(text_res.unknown_cells)

        cell_count = sum(
            1 for line in grid_res.lines for cell in line if cell != "000000"
        )
        self._set_counts(len(dots_res.dots), cell_count, total_ms)

    def _pipeline_finished(
        self,
        results: tuple[
            DotDetectionResult, GridResult, TranslationResult, Path | None
        ],
        total_ms: float,
        wav_path: Path | None,
        audio_warning: str,
        timings: dict[str, float] | None = None,
    ) -> None:
        self._set_busy(False)
        self.last_results = results
        self.last_wav = wav_path
        dots_res, grid_res, text_res, _wav = results

        self._show_results(dots_res, grid_res, text_res, total_ms)
        self._set_stage_timings(timings)

        if audio_warning:
            self._show_warning(audio_warning)
            self._set_status_for_modes("Done", "Done (audio unavailable)")
        else:
            self._show_warning("")
            self._set_status_for_modes("Done", "Done")

        self._update_button_states()

    def _pipeline_failed(self, exc: Exception) -> None:
        self._set_busy(False)
        self._set_status_for_modes("Could not read page", f"Error: {exc}")
        self._show_warning(f"Processing failed: {exc}", error=True)
        self._update_button_states()

    def _replay_audio(self) -> None:
        wav_path = self.last_wav
        if (
            self._busy
            or wav_path is None
            or not wav_path.is_file()
            or wav_path.stat().st_size <= 0
        ):
            self._show_warning(
                "Hindi audio is currently on hold. OCR results are shown below."
            )
            self._update_button_states()
            return

        self._show_warning("")
        self._set_status("Playing audio...")
        self._set_busy(True)
        worker = threading.Thread(
            target=self._play_worker,
            args=(wav_path,),
            daemon=True,
        )
        worker.start()

    def _play_worker(self, wav_path: Path) -> None:
        try:
            play_wav(wav_path)
        except Exception as exc:  # noqa: BLE001 - audio must never crash the app
            self._dispatch(self._play_failed, exc)
            return
        self._dispatch(self._play_finished)

    def _play_finished(self) -> None:
        self._set_busy(False)
        self._set_status("Done")
        self._show_warning("")

    def _play_failed(self, exc: Exception) -> None:
        self._set_busy(False)
        self._set_status(f"Error: {exc}")
        self._show_warning(f"Could not play Hindi audio: {exc}", error=True)
        self._update_button_states()

    def _copy_text(self) -> None:
        text = self._recognized_text.strip()
        if not text:
            self._set_status("Nothing to copy")
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self._set_status("Copied text")

    def _save_text(self) -> None:
        text = self._recognized_text
        if not text.strip():
            self._set_status("Nothing to save")
            return

        selected = filedialog_save_text(self)
        if not selected:
            return

        path = Path(selected)
        try:
            path.write_text(text, encoding="utf-8")
        except OSError as exc:
            self._set_status("Could not save text")
            self._show_warning(f"Could not save text: {exc}", error=True)
            return
        self._set_status(f"Saved: {path.name}")

    def _visible_overlay_image(self) -> np.ndarray | None:
        if self.last_results is None:
            return None
        active_tab = self.tabs.get()
        if active_tab not in _OVERLAY_TABS:
            return None
        dots_res, grid_res, _text_res, _wav = self.last_results
        if active_tab == "Dot Detection":
            return dots_res.debug_image
        return grid_res.annotated_image

    def _save_overlay(self) -> None:
        image = self._visible_overlay_image()
        if image is None:
            self._set_status("No overlay available")
            return

        selected = filedialog_save_overlay(self)
        if not selected:
            return

        path = Path(selected)
        try:
            ok, encoded = cv2.imencode(".png", image)
            if not ok:
                raise ValueError("PNG encoding failed")
            path.write_bytes(encoded.tobytes())
        except (OSError, ValueError, cv2.error) as exc:
            self._set_status("Could not save overlay")
            self._show_warning(f"Could not save overlay: {exc}", error=True)
            return
        self._set_status(f"Saved overlay: {path.name}")

    def _on_tab_changed(self, _value: str | None = None) -> None:
        self._update_button_states()

    def _on_close(self) -> None:
        self._closing = True
        self.destroy()


def _ask_image_path(app: BrailleApp) -> str:
    """Thin dialog wrapper kept at module scope so tests can monkeypatch it."""

    from tkinter import filedialog

    return filedialog.askopenfilename(
        parent=app,
        title="Choose a Braille page image",
        filetypes=_IMAGE_FILETYPES,
    )


def _ask_save_text_path(app: BrailleApp) -> str:
    """Ask for a destination ``.txt`` file for recognized text."""

    from tkinter import filedialog

    return filedialog.asksaveasfilename(
        parent=app,
        title="Save recognized text",
        defaultextension=".txt",
        filetypes=_SAVE_TEXT_FILETYPES,
    )


def _ask_save_overlay_path(app: BrailleApp) -> str:
    """Ask for a destination PNG file for the visible overlay."""

    from tkinter import filedialog

    return filedialog.asksaveasfilename(
        parent=app,
        title="Save overlay image",
        defaultextension=".png",
        filetypes=_SAVE_OVERLAY_FILETYPES,
    )


# Public aliases used by handlers; tests may monkeypatch these symbols.
filedialog_ask_image = _ask_image_path
filedialog_save_text = _ask_save_text_path
filedialog_save_overlay = _ask_save_overlay_path


def _launch_app(initial_mode: str = _DEFAULT_MODE) -> None:
    ctk.set_appearance_mode("System")
    ctk.set_default_color_theme("blue")
    app = BrailleApp(initial_mode=initial_mode)
    app.mainloop()


def launch_app() -> None:
    """Launch the Hindi Bharati Braille desktop application."""

    _launch_app(_DEFAULT_MODE)


def main(argv: list[str] | None = None) -> None:
    """Parse CLI options and launch the app in the requested view."""

    args = parse_args(argv)
    _launch_app(args.mode)


if __name__ == "__main__":
    main()
