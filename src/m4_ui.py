"""Module 4: offline CustomTkinter desktop app for Hindi Braille OCR.

The app provides a clean, low-vision-friendly layout with large Open Image /
Read Page buttons, a simple preview, a spacious output box and accessibility
controls.  Recognition always uses the optimal algorithm settings.

The module is deliberately import-safe: importing :mod:`src.m4_ui` only loads
libraries and helper functions.  A Tk window is created exclusively when
:func:`launch_app` or :func:`main` is called, which keeps headless pytest runs
clean.

Threading model
---------------
OCR can take seconds, so it runs in daemon ``threading.Thread`` workers.
Workers never touch Tk widgets directly; every widget update is marshalled back
to the Tk main loop with ``after(0, ...)``.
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
from src.pipeline import run_pipeline_timed

__all__ = ["BrailleApp", "launch_app", "main", "parse_args"]

PipelineResult = tuple[DotDetectionResult, GridResult, TranslationResult]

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

_FONT_MIN_SIZE = 12
_FONT_MAX_SIZE = 36
_FONT_STEP = 2
_DEFAULT_FONT_SIZE = 24


# ---------------------------------------------------------------------------
# CLI and pure helpers
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for launching the desktop app."""

    parser = argparse.ArgumentParser(
        description="Offline Braille OCR desktop app."
    )
    return parser.parse_args(argv)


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
    """Main window for the offline Braille OCR workflow."""

    def __init__(self) -> None:
        super().__init__()

        ctk.set_appearance_mode("System")

        self._dark_mode = ctk.get_appearance_mode().lower() == "dark"

        self.title("Hindi Bharati Braille OCR")
        self.geometry("1280x820")
        self.minsize(1080, 720)

        self.image_path: Path | None = None
        self.last_results: PipelineResult | None = None
        self._original_image: np.ndarray | None = None
        self._preview_images: dict[str, ctk.CTkImage] = {}
        self._busy = False
        self._has_output = False
        self._closing = False
        self._recognized_text = ""
        self._font_size = _DEFAULT_FONT_SIZE
        self._output_fonts: list[ctk.CTkFont] = []

        self.consumer_auto_fix_var = ctk.BooleanVar(value=True)
        self.language_var = tk.StringVar(value=_DEFAULT_LANGUAGE_LABEL)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_header()
        self._build_status_bar()
        self._build_consumer_view()
        self._bind_shortcuts()
        self._update_button_states()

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
            text="Braille Reader",
            font=ctk.CTkFont(size=22, weight="bold"),
        )
        self.title_label.pack(anchor="w", padx=18, pady=(14, 2))

        self.subtitle_label = ctk.CTkLabel(
            title_stack,
            text=(
                "Open a Braille page to read its text. "
                "Simple, clear, and accessible."
            ),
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

        self.warning_label = ctk.CTkLabel(
            header,
            text="",
            anchor="w",
            justify="left",
            wraplength=1180,
            text_color=_WARNING_COLOR,
            font=ctk.CTkFont(size=12),
        )
        self.warning_label.pack(fill="x", padx=18, pady=(0, 8))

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

    def _build_consumer_view(self) -> None:
        view = ctk.CTkFrame(self, fg_color="transparent")
        view.pack(
            side="top", fill="both", expand=True, padx=14, pady=(10, 8)
        )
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
        self.preview_labels = {"Original Image": self.consumer_preview_label}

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

    def _new_output_font(self) -> ctk.CTkFont:
        """Create and track a recognized-output font for live resizing."""

        font = _devanagari_font(self._font_size)
        self._output_fonts.append(font)
        return font

    # -- accessibility and shortcuts --------------------------------------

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
        self.status_label.configure(text=text)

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

        self.consumer_load_button.configure(state=load_state)
        self.consumer_recognize_button.configure(state=recognize_state)
        for button in (
            self.consumer_copy_button,
            self.consumer_save_text_button,
        ):
            button.configure(state=output_state)

    def _set_textbox(self, textbox: ctk.CTkTextbox, content: str) -> None:
        textbox.configure(state="normal")
        textbox.delete("1.0", "end")
        textbox.insert("1.0", content)
        textbox.configure(state="disabled")

    def _show_warning(self, message: str, *, error: bool = False) -> None:
        color = _ERROR_COLOR if error else _WARNING_COLOR
        self.warning_label.configure(text=message, text_color=color)

    def _set_preview(self, name: str, image: np.ndarray | None) -> None:
        label = self.preview_labels[name]
        if image is None:
            _clear_preview(
                label, self._preview_images, name, _PLACEHOLDER_TEXT
            )
            return

        try:
            pil_image = _to_pil(image)
        except (ValueError, cv2.error):
            _clear_preview(
                label, self._preview_images, name, "Preview unavailable"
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
        # Keep a Python reference so Tk does not garbage-collect the image.
        self._preview_images[name] = ctk_image

    def _clear_results(self) -> None:
        self.last_results = None
        self._recognized_text = ""
        self._has_output = False
        self._set_textbox(self.consumer_output_text, "")
        self._show_warning("")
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
            self._set_status("Could not open image")
            self._show_warning(f"Could not load image: {exc}", error=True)
            return

        self.image_path = path
        self._original_image = original
        self._clear_results()
        self._set_preview("Original Image", original)
        self._set_status("Ready")
        self._show_warning("")
        self._update_button_states()

    def _recognize(self) -> None:
        if self.image_path is None or self._busy:
            return

        image_path = self.image_path
        language = _LANGUAGE_CODES.get(self.language_var.get(), "hi")
        auto_fix = bool(self.consumer_auto_fix_var.get())
        options: dict[str, object] = {
            "enable_correction": auto_fix,
            "language": language,
        }
        self._show_warning("")
        self._set_status("Reading page...")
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
        """Run OCR off the Tk thread."""

        try:
            results, _timings = run_pipeline_timed(
                image_path=image_path,
                **options,
            )
        except Exception as pipeline_exc:  # noqa: BLE001 - UI must stay alive
            self._dispatch(self._pipeline_failed, pipeline_exc)
            return

        self._dispatch(self._pipeline_finished, results)

    def _show_results(self, text_res: TranslationResult) -> None:
        self._set_preview("Original Image", self._original_image)

        hindi_text = text_res.hindi_text or ""
        has_text = bool(hindi_text.strip())
        self._recognized_text = hindi_text
        display_text = hindi_text if has_text else "(no text recognized)"
        self._set_textbox(self.consumer_output_text, display_text)
        self._has_output = has_text

    def _pipeline_finished(
        self,
        results: PipelineResult,
    ) -> None:
        self._set_busy(False)
        self.last_results = results
        _dots_res, _grid_res, text_res = results

        self._show_results(text_res)
        self._show_warning("")
        self._set_status("Done")

        self._update_button_states()

    def _pipeline_failed(self, exc: Exception) -> None:
        self._set_busy(False)
        self._set_status("Could not read page")
        self._show_warning(f"Processing failed: {exc}", error=True)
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


# Public aliases used by handlers; tests may monkeypatch these symbols.
filedialog_ask_image = _ask_image_path
filedialog_save_text = _ask_save_text_path


def _launch_app() -> None:
    ctk.set_appearance_mode("System")
    ctk.set_default_color_theme("blue")
    app = BrailleApp()
    app.mainloop()


def launch_app() -> None:
    """Launch the Hindi Bharati Braille OCR desktop application."""

    _launch_app()


def main(argv: list[str] | None = None) -> None:
    """Parse CLI options and launch the app."""

    parse_args(argv)
    _launch_app()


if __name__ == "__main__":
    main()
