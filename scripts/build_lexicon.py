#!/usr/bin/env python3
"""Build a compact frequency-backed word lexicon for m3 token repair.

Usage::

    python scripts/build_lexicon.py \
        --lang mr \
        --input /path/to/marathi_corpus.txt \
        --output src/data/lexicon_mr.json.gz

The input corpus is read locally and is not copied into the repository.  The
resulting gzipped JSON payload contains ``schema_version: 1``, the exact
``language`` code, and a deterministic ``words`` mapping of Devanagari word
types to positive integer counts.  Only standard-library modules are used.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

SUPPORTED_LANGUAGES = ("mr",)
SCHEMA_VERSION = 1

# Devanagari letters and combining marks, excluding danda (U+0964/U+0965)
# and Devanagari digits (U+0966..U+096F).
_WORD_RE = re.compile(r"[\u0900-\u0963\u0971-\u097F]+")


def count_words(texts: Iterable[str]) -> Counter[str]:
    """Count Devanagari word forms over *texts*."""

    counts: Counter[str] = Counter()
    for raw_text in texts:
        counts.update(_WORD_RE.findall(raw_text))
    return counts


def build_payload(
    language: str,
    texts: Iterable[str],
    *,
    min_count: int = 1,
) -> dict[str, object]:
    """Build a schema-version-1 lexicon payload for *language*."""

    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language {language!r}. "
            f"Supported: {', '.join(SUPPORTED_LANGUAGES)}."
        )
    if min_count < 1:
        raise ValueError("min_count must be at least 1")

    counts = count_words(texts)
    words = {
        word: int(count)
        for word, count in sorted(counts.items())
        if count >= min_count
    }
    if not words:
        raise ValueError("Corpus is empty after Devanagari word extraction.")

    return {
        "schema_version": SCHEMA_VERSION,
        "language": language,
        "words": words,
    }


def write_payload(output_path: Path, payload: dict[str, object]) -> Path:
    """Write *payload* as deterministic compact gzipped UTF-8 JSON."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    with destination.open("wb") as handle:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=handle,
            compresslevel=9,
            mtime=0,
        ) as archive:
            archive.write(raw)
    return destination


def build_lexicon(
    language: str,
    input_paths: Sequence[Path],
    output_path: Path,
    *,
    min_count: int = 1,
) -> dict[str, object]:
    """Read corpus files, build a lexicon payload and write it out."""

    texts = [
        Path(input_path).read_text(encoding="utf-8")
        for input_path in input_paths
    ]
    payload = build_payload(language, texts, min_count=min_count)
    write_payload(output_path, payload)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a gzipped frequency-backed word lexicon for m3."
    )
    parser.add_argument(
        "--lang",
        required=True,
        choices=SUPPORTED_LANGUAGES,
        help="Exact language code stamped into the lexicon metadata.",
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        type=Path,
        help="One or more UTF-8 text corpus files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Destination .json.gz path "
            "(default: src/data/lexicon_<lang>.json.gz)."
        ),
    )
    parser.add_argument(
        "--min-count",
        type=int,
        default=1,
        help="Prune words observed fewer than this many times (default: 1).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.min_count < 1:
        raise SystemExit("--min-count must be at least 1")
    output = (
        Path("src/data") / f"lexicon_{args.lang}.json.gz"
        if args.output is None
        else args.output
    )
    payload = build_lexicon(
        args.lang,
        args.input,
        output,
        min_count=args.min_count,
    )
    words = payload["words"]
    assert isinstance(words, dict)
    print(f"Wrote {output} ({len(words)} words)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
