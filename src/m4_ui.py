"""Module 4: offline CustomTkinter desktop app for Hindi Braille OCR.

The module is deliberately import-safe: importing :mod:`src.m4_ui` only loads
libraries and helper functions.  A Tk window is created exclusively when
:func:`launch_app` is called, which keeps headless pytest runs clean.

The three IEEE ablation toggles (m1 dipole pairing, m2 physical lattice, m3
1-bit autocorrect) and the language selector (Hindi / English / Russian
Grade 1) are exposed in the header.  Audio/TTS is currently on hold, so OCR
runs through ``run_pipeline(..., skip_tts=True)`` and the playback button
stays disabled.

Threading model
---------------
OCR (and, later, TTS/audio playback) can take seconds, so it runs in daemon
``threading.Thread`` workers.  Workers never touch Tk widgets directly; every
widget update is marshalled back to the Tk main loop with ``after(0, ...)``.
"""

from __future__ import annotations

import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image

from src.contracts import (
    DotDetectionResult,
    GridResult,
    TranslationResult,
)
from src.m5_tts import play_wav
from src.pipeline import run_pipeline

__all__ = ["BrailleApp", "launch_app"]

_IMAGE_FILETYPES = [
    ("Braille images", "*.png *.jpg *.jpeg *.bmp"),
    ("PNG images", "*.png"),
    ("JPEG images", "*.jpg *.jpeg"),
    ("Bitmap images", "*.bmp"),
    ("All files", "*.*"),
]

_MAX_PREVIEW_WIDTH = 620
_MAX_PREVIEW_HEIGHT = 500
_PLACEHOLDER_TEXT = "No image loaded"
_WARNING_COLOR = ("#B45309", "#FBBF24")
_ERROR_COLOR = ("#B91C1C", "#F87171")

_LANGUAGE_LABELS = (
    "Hindi (Bharati)",
    "English (Grade 1)",
    "Russian (Grade 1)",
)
_LANGUAGE_CODES = {
    "Hindi (Bharati)": "hi",
    "English (Grade 1)": "en",
    "Russian (Grade 1)": "ru",
}
_DEFAULT_LANGUAGE_LABEL = _LANGUAGE_LABELS[0]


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

    def __init__(self) -> None:
        super().__init__()

        ctk.set_appearance_mode("System")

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

        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_header()
        self._build_status_bar()
        self._build_main_area()
        self._update_button_states()

    # -- layout -----------------------------------------------------------

    def _build_header(self) -> None:
        header = ctk.CTkFrame(self, corner_radius=0)
        header.pack(side="top", fill="x")

        title = ctk.CTkLabel(
            header,
            text="Hindi Bharati Braille OCR & Offline Speech",
            font=ctk.CTkFont(size=22, weight="bold"),
        )
        title.pack(anchor="w", padx=18, pady=(14, 2))

        subtitle = ctk.CTkLabel(
            header,
            text="Load a Braille page and recognize text in the selected language.",
            font=ctk.CTkFont(size=12),
            text_color=("#4B5563", "#9CA3AF"),
        )
        subtitle.pack(anchor="w", padx=18, pady=(0, 10))

        controls = ctk.CTkFrame(header, fg_color="transparent")
        controls.pack(anchor="w", padx=14, pady=(0, 6))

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

        self._build_settings(header)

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

    def _build_settings(self, parent: ctk.CTkFrame) -> None:
        """Build the compact IEEE ablation toggle panel."""

        settings = ctk.CTkFrame(parent, fg_color=("#E5E7EB", "#1F2937"))
        settings.pack(anchor="w", fill="x", padx=14, pady=(0, 8))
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

        self.dipole_var = ctk.BooleanVar(value=True)
        self.dipole_checkbox = ctk.CTkCheckBox(
            settings,
            text="Dipole Highlight/Shadow Pairing (m1)",
            variable=self.dipole_var,
            font=ctk.CTkFont(size=12),
        )
        self.dipole_checkbox.grid(
            row=1, column=0, sticky="w", padx=12, pady=(2, 2)
        )

        self.lattice_var = ctk.BooleanVar(value=True)
        self.lattice_checkbox = ctk.CTkCheckBox(
            settings,
            text="Physical-Pitch Lattice Grid (m2)",
            variable=self.lattice_var,
            font=ctk.CTkFont(size=12),
        )
        self.lattice_checkbox.grid(
            row=1, column=1, sticky="w", padx=12, pady=(2, 2)
        )

        self.correction_var = ctk.BooleanVar(value=True)
        self.correction_checkbox = ctk.CTkCheckBox(
            settings,
            text="1-Bit Hindi Context Autocorrect (m3)",
            variable=self.correction_var,
            font=ctk.CTkFont(size=12),
        )
        self.correction_checkbox.grid(
            row=2, column=0, sticky="w", padx=12, pady=(2, 10)
        )

        language_row = ctk.CTkFrame(settings, fg_color="transparent")
        language_row.grid(
            row=2, column=1, sticky="w", padx=12, pady=(2, 10)
        )

        language_label = ctk.CTkLabel(
            language_row,
            text="Language:",
            font=ctk.CTkFont(size=12),
        )
        language_label.pack(side="left", padx=(0, 6))

        self.language_var = tk.StringVar(value=_DEFAULT_LANGUAGE_LABEL)
        self.language_menu = ctk.CTkOptionMenu(
            language_row,
            values=list(_LANGUAGE_LABELS),
            variable=self.language_var,
            width=190,
            font=ctk.CTkFont(size=12),
            dropdown_font=ctk.CTkFont(size=12),
        )
        self.language_menu.pack(side="left")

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

        self.runtime_label = ctk.CTkLabel(
            status_bar,
            text="Runtime: —",
            anchor="e",
            font=ctk.CTkFont(size=12),
        )
        self.runtime_label.pack(side="right", padx=16, pady=8)

        self.cells_label = ctk.CTkLabel(
            status_bar,
            text="Cells: 0",
            anchor="e",
            font=ctk.CTkFont(size=12),
        )
        self.cells_label.pack(side="right", padx=12, pady=8)

        self.dots_label = ctk.CTkLabel(
            status_bar,
            text="Dots: 0",
            anchor="e",
            font=ctk.CTkFont(size=12),
        )
        self.dots_label.pack(side="right", padx=12, pady=8)

    def _build_main_area(self) -> None:
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.pack(side="top", fill="both", expand=True, padx=14, pady=(10, 8))
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(0, weight=3)
        main.grid_columnconfigure(1, weight=2)

        self.tabs = ctk.CTkTabview(main)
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
            font=_devanagari_font(24),
            height=260,
        )
        self.output_text.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 10))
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
        self.cells_text.grid(row=3, column=0, sticky="nsew", padx=12, pady=(0, 8))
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
        self.unknown_label.grid(row=4, column=0, sticky="ew", padx=12, pady=(0, 12))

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
        self.load_button.configure(state="disabled" if self._busy else "normal")
        self.recognize_button.configure(
            state="normal"
            if (not self._busy and self.image_path is not None)
            else "disabled"
        )
        self.replay_button.configure(state="disabled")
        self.copy_button.configure(
            state="normal" if (not self._busy and self._has_output) else "disabled"
        )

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

    def _set_preview(self, name: str, image: np.ndarray | None) -> None:
        label = self.preview_labels[name]
        if image is None:
            _clear_preview(label, self._preview_images, name, _PLACEHOLDER_TEXT)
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
        label.configure(image=ctk_image)
        label.configure(text="")
        # Keep a Python reference so Tk does not garbage-collect the image.
        self._preview_images[name] = ctk_image

    def _clear_results(self) -> None:
        self.last_results = None
        self.last_wav = None
        self._has_output = False
        self._set_textbox(self.output_text, "")
        self._set_textbox(self.cells_text, "")
        self.unknown_label.configure(text="Unknown cells: 0")
        self._show_warning("")
        self._set_counts(0, 0, None)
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
            self._set_status(f"Error: {exc}")
            self._show_warning(f"Could not load image: {exc}", error=True)
            return

        self.image_path = path
        self._original_image = original
        self._clear_results()
        self._set_preview("Original Image", original)
        self._set_preview("Dot Detection", None)
        self._set_preview("6-Bit Grid", None)
        self._set_status("Ready")
        self._show_warning("")
        self._update_button_states()

    def _recognize(self) -> None:
        if self.image_path is None or self._busy:
            return

        image_path = self.image_path
        language = _LANGUAGE_CODES.get(self.language_var.get(), "hi")
        options: dict[str, object] = {
            "use_dipole_pairing": bool(self.dipole_var.get()),
            "use_physical_lattice": bool(self.lattice_var.get()),
            "enable_correction": bool(self.correction_var.get()),
            "language": language,
        }
        self._show_warning("")
        self._set_status("Processing...")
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
        """Run OCR with the selected toggles off the Tk thread.

        Audio is currently on hold, so ``skip_tts=True`` keeps the app fully
        usable without a Piper voice model on disk.
        """

        started_at = time.perf_counter()

        try:
            results = run_pipeline(
                image_path=image_path,
                skip_tts=True,
                **options,
            )
        except Exception as pipeline_exc:  # noqa: BLE001 - UI must stay alive
            self._dispatch(self._pipeline_failed, pipeline_exc)
            return

        total_ms = float((time.perf_counter() - started_at) * 1000.0)
        self._dispatch(
            self._pipeline_finished,
            results,
            total_ms,
            None,
            "",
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
        self._set_textbox(
            self.output_text,
            hindi_text if has_text else "(no text recognized)",
        )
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
    ) -> None:
        self._set_busy(False)
        self.last_results = results
        self.last_wav = wav_path
        dots_res, grid_res, text_res, _wav = results

        self._show_results(dots_res, grid_res, text_res, total_ms)

        if audio_warning:
            self._show_warning(audio_warning)
            self._set_status("Done (audio unavailable)")
        else:
            self._show_warning("")
            self._set_status("Done")

        self._update_button_states()

    def _pipeline_failed(self, exc: Exception) -> None:
        self._set_busy(False)
        self._set_status(f"Error: {exc}")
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
        text = self.output_text.get("1.0", "end-1c").strip()
        if not text:
            self._set_status("Nothing to copy")
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self._set_status("Copied text")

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


# Public alias used by ``_choose_image``; tests may monkeypatch this symbol.
filedialog_ask_image = _ask_image_path


def launch_app() -> None:
    """Launch the Hindi Bharati Braille desktop application."""

    ctk.set_appearance_mode("System")
    ctk.set_default_color_theme("blue")
    app = BrailleApp()
    app.mainloop()


if __name__ == "__main__":
    launch_app()
