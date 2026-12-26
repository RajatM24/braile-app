#!/usr/bin/env python3
"""Build a compact per-language character N-gram model for m3 correction.

Usage::

    python scripts/build_ngram_model.py \
        --lang hi \
        --input path/to/corpus.txt \
        --output src/data/ngram_hi.json.gz

The resulting gzipped JSON payload contains ``schema_version: 1``, the exact
``language`` code, and smoothed natural-log unigram, bigram and trigram
probabilities.  Only standard-library modules are used.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

SUPPORTED_LANGUAGES = ("hi", "mr", "en", "ru")
SCHEMA_VERSION = 1
SMOOTHING_ALPHA = 0.5


def normalise_text(text: str) -> str:
    """Collapse all whitespace runs to single spaces and trim the edges."""

    return " ".join(text.split())


def count_ngrams(
    texts: Iterable[str],
) -> tuple[Counter[str], Counter[str], Counter[str]]:
    """Count character 1/2/3-grams over normalised texts."""

    unigrams: Counter[str] = Counter()
    bigrams: Counter[str] = Counter()
    trigrams: Counter[str] = Counter()

    for raw_text in texts:
        text = normalise_text(raw_text)
        if not text:
            continue
        unigrams.update(text)
        bigrams.update(text[i : i + 2] for i in range(len(text) - 1))
        trigrams.update(text[i : i + 3] for i in range(len(text) - 2))

    return unigrams, bigrams, trigrams


def _log_conditional(
    count: int,
    denominator: int,
    vocabulary_size: int,
    alpha: float,
) -> float:
    probability = (count + alpha) / (denominator + alpha * vocabulary_size)
    return math.log(probability)


def build_payload(
    language: str,
    texts: Iterable[str],
    *,
    min_count: int = 1,
) -> dict[str, object]:
    """Build a schema-version-1 N-gram payload for *language*."""

    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language {language!r}. "
            f"Supported: {', '.join(SUPPORTED_LANGUAGES)}."
        )

    unigram_counts, bigram_counts, trigram_counts = count_ngrams(texts)
    if not unigram_counts:
        raise ValueError("Corpus is empty after whitespace normalisation.")

    vocabulary_size = max(1, len(unigram_counts))
    total_unigrams = sum(unigram_counts.values())

    unigrams = {
        character: _log_conditional(
            count, total_unigrams, vocabulary_size, SMOOTHING_ALPHA
        )
        for character, count in sorted(unigram_counts.items())
        if count >= min_count
    }
    bigrams = {
        bigram: _log_conditional(
            count,
            unigram_counts[bigram[0]],
            vocabulary_size,
            SMOOTHING_ALPHA,
        )
        for bigram, count in sorted(bigram_counts.items())
        if count >= min_count
    }
    trigrams = {
        trigram: _log_conditional(
            count,
            bigram_counts[trigram[:2]],
            vocabulary_size,
            SMOOTHING_ALPHA,
        )
        for trigram, count in sorted(trigram_counts.items())
        if count >= min_count
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "language": language,
        "unigrams": unigrams,
        "bigrams": bigrams,
        "trigrams": trigrams,
    }


def write_payload(output_path: Path, payload: dict[str, object]) -> Path:
    """Write *payload* as compact gzipped UTF-8 JSON and return the path."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(destination, "wt", encoding="utf-8", compresslevel=9) as handle:
        json.dump(
            payload,
            handle,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    return destination


def build_ngram_model(
    language: str,
    input_paths: Sequence[Path],
    output_path: Path,
    *,
    min_count: int = 1,
) -> dict[str, object]:
    """Read corpus files, build a payload and write it to *output_path*."""

    texts = [
        Path(input_path).read_text(encoding="utf-8")
        for input_path in input_paths
    ]
    payload = build_payload(language, texts, min_count=min_count)
    write_payload(output_path, payload)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a gzipped character N-gram table for m3 correction."
    )
    parser.add_argument(
        "--lang",
        required=True,
        choices=SUPPORTED_LANGUAGES,
        help="Exact language code stamped into the model metadata.",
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
            "(default: src/data/ngram_<lang>.json.gz)."
        ),
    )
    parser.add_argument(
        "--min-count",
        type=int,
        default=1,
        help="Prune n-grams observed fewer than this many times (default: 1).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.min_count < 1:
        raise SystemExit("--min-count must be at least 1")
    output = (
        Path("src/data") / f"ngram_{args.lang}.json.gz"
        if args.output is None
        else Path(args.output)
    )
    payload = build_ngram_model(
        args.lang,
        args.input,
        output,
        min_count=args.min_count,
    )
    print(
        f"Wrote {output} for {args.lang}: "
        f"{len(payload['unigrams'])} unigrams, "
        f"{len(payload['bigrams'])} bigrams, "
        f"{len(payload['trigrams'])} trigrams"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
