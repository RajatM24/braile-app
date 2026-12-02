# Project Rules — Hindi Bharati Braille OCR & Offline TTS

## 1. Locked Plugs, Free Internals
- You have FULL freedom inside the current user's assigned file: write as many lines, helper functions, classes, or algorithms as needed for high accuracy.
- NEVER modify `src/contracts.py` or another teammate's module file in `src/`.
- The public entry function in each module MUST keep the exact function name, input parameters, and return types defined in `src/contracts.py`.

## 2. Shared Data Standard
- Braille dot numbering is ALWAYS standard 6-dot order:
  1 (top-left), 2 (mid-left), 3 (bot-left), 4 (top-right), 5 (mid-right), 6 (bot-right).
- Each Braille cell is a 6-character string of `'0'` and `'1'` (e.g., `"100000"` = dot 1 raised).
- A space between words is `"000000"`.
- All Hindi text returned must be standard UTF-8 Devanagari Unicode.

## 3. Automated Testing & Environment Rules
- Always write comprehensive `pytest` tests in the matching `tests/test_*.py` file.
- After generating or editing code, ALWAYS run `pytest` and fix any failures before finishing.
- Never hardcode personal laptop paths (`C:\Users\...` or `/home/...`); always use `pathlib.Path`.
- Use Piper TTS (`PiperVoice.load` and `voice.synthesize_wav`) for offline Hindi speech—never use `pyttsx3` or online APIs.
- If you add any new third-party library, add it to `requirements.txt`.
