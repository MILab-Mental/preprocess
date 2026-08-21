#!/usr/bin/env python3
"""Sentence-level splitting with local Qwen3-ASR-0.6B and forced alignment.

This is the multilingual counterpart of sentence_level_split_funasr.py.  It
keeps the same command-line interface and sentence-file format, but uses
Qwen3-ASR plus Qwen3-ForcedAligner for recognition and timestamps.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

from sentence_level_split_funasr import (
    MIN_SENTENCE_DURATION,
    Sentence,
    clean_text,
    merge_short_chinese_sentences,
    normalize_language,
    split_text,
    write_outputs,
)


SCRIPT_DIR = Path(__file__).resolve().parent
ASR_MODEL = SCRIPT_DIR / "video_pre" / "models" / "Qwen3-ASR-0.6B"
FORCED_ALIGNER = SCRIPT_DIR / "video_pre" / "models" / "Qwen3-ForcedAligner-0.6B"
WORD = re.compile(r"[\w\u3400-\u9fff\uf900-\ufaff]+", re.UNICODE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split media into Qwen3-ASR sentence time ranges")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--language", default=None, help="ASR language, e.g. Chinese or English; auto if omitted")
    parser.add_argument("--hotword", action="append", default=[], help="accepted for compatibility; Qwen3-ASR does not support hotwords")
    parser.add_argument("--max-single-segment-time", type=int, default=30000, help="accepted for compatibility")
    parser.add_argument("--max-duration", type=float, default=18.0)
    parser.add_argument("--max-characters", type=int, default=160)
    parser.add_argument("--ffmpeg", default="ffmpeg", help="accepted for compatibility")
    return parser.parse_args()


def qwen_language(value: str | None) -> str | None:
    """Map the legacy FunASR language aliases to Qwen3-ASR language names."""
    if not value:
        return None
    aliases = {
        "zh": "Chinese", "zh-cn": "Chinese", "chinese": "Chinese", "中文": "Chinese",
        "en": "English", "english": "English", "英文": "English",
        "ja": "Japanese", "japanese": "Japanese", "日文": "Japanese",
        "ko": "Korean", "korean": "Korean", "韩文": "Korean",
        "yue": "Cantonese", "cantonese": "Cantonese", "粤语": "Cantonese",
    }
    return aliases.get(value.lower(), value)


def content_length(text: str) -> int:
    return sum(len(match.group(0)) for match in WORD.finditer(text))


def is_cjk(text: str) -> bool:
    return bool(re.fullmatch(r"[\u3400-\u9fff\uf900-\ufaff]+", text))


def aligned_text(spans: list[tuple[str, float, float]]) -> str:
    """Reconstruct readable text when Qwen merges adjacent Latin ASR chunks."""
    words: list[str] = []
    for text, _, _ in spans:
        if not words or is_cjk(text) or is_cjk(words[-1]):
            words.append(text)
        else:
            words.append(" " + text)
    return "".join(words)


def split_span_range_by_duration(
    spans: list[tuple[str, float, float]], max_duration: float,
) -> list[list[tuple[str, float, float]]]:
    groups: list[list[tuple[str, float, float]]] = []
    current: list[tuple[str, float, float]] = []
    for span in spans:
        if current and span[2] - current[0][1] > max_duration:
            groups.append(current)
            current = []
        current.append(span)
    if current:
        groups.append(current)
    return groups


def merge_short_sentences_bounded(
    sentences: list[Sentence], min_duration: float, max_duration: float,
) -> list[Sentence]:
    """Apply the original short-segment rule without exceeding the hard limit."""
    merged: list[Sentence] = []
    for sentence in sentences:
        if (
            merged
            and sentence.end - sentence.start < min_duration
            and sentence.end - merged[-1].start <= max_duration
        ):
            previous = merged[-1]
            separator = " " if previous.text and sentence.text and not is_cjk(previous.text[-1]) else ""
            merged[-1] = Sentence(previous.start, sentence.end, previous.text + separator + sentence.text)
        else:
            merged.append(sentence)
    return merged


def sentences_from_alignment(
    text: str,
    alignment: object,
    max_duration: float,
    max_characters: int,
) -> list[Sentence]:
    """Map punctuation-delimited text to Qwen forced-aligner word/character spans."""
    items = list(getattr(alignment, "items", alignment or []))
    spans: list[tuple[str, float, float]] = []
    for item in items:
        item_text = str(getattr(item, "text", ""))
        start = float(getattr(item, "start_time", math.nan))
        end = float(getattr(item, "end_time", math.nan))
        if item_text and math.isfinite(start) and math.isfinite(end) and end > start:
            spans.append((item_text, start, end))
    if not spans:
        return []

    sentences: list[Sentence] = []
    span_index = 0
    for sentence_text in split_text(text, max_characters):
        if span_index >= len(spans):
            break
        target = max(1, content_length(sentence_text))
        start_index = span_index
        covered = 0
        while span_index < len(spans) and covered < target:
            covered += max(1, content_length(spans[span_index][0]))
            span_index += 1
        end_index = max(start_index, span_index - 1)
        range_spans = spans[start_index:end_index + 1]
        groups = split_span_range_by_duration(range_spans, max_duration)
        for group in groups:
            start, end = group[0][1], group[-1][2]
            if end > start:
                lacks_latin_spaces = len(sentence_text) > 20 and bool(re.search(r"[A-Za-z]", sentence_text)) and " " not in sentence_text
                group_text = aligned_text(group) if len(groups) > 1 or lacks_latin_spaces else sentence_text
                sentences.append(Sentence(start, end, group_text))
    return sentences


def main() -> int:
    args = parse_args()
    input_path = args.input.resolve()
    output = (args.output or input_path.with_suffix(".sentences.txt")).resolve()
    if not input_path.is_file() or not ASR_MODEL.is_dir() or not FORCED_ALIGNER.is_dir():
        print(
            f"ERROR: input or bundled Qwen3-ASR models do not exist: {input_path}\n"
            f"  ASR: {ASR_MODEL}\n  aligner: {FORCED_ALIGNER}",
            file=sys.stderr,
        )
        return 2
    if args.hotword:
        print("WARNING: --hotword is ignored by Qwen3-ASR", file=sys.stderr)
    try:
        import torch
        from qwen_asr import Qwen3ASRModel

        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available; use --device cpu")
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        device_map = "cuda:0" if device == "cuda" else "cpu"
        print(f"Loading Qwen3-ASR model={ASR_MODEL} device={device_map}", file=sys.stderr)
        model = Qwen3ASRModel.from_pretrained(
            str(ASR_MODEL),
            dtype=dtype,
            device_map=device_map,
            max_inference_batch_size=1,
            max_new_tokens=1024,
            forced_aligner=str(FORCED_ALIGNER),
            forced_aligner_kwargs={"dtype": dtype, "device_map": device_map},
        )
        requested_language = qwen_language(args.language)
        result = model.transcribe(
            audio=str(input_path),
            language=requested_language,
            return_time_stamps=True,
        )[0]
        text = clean_text(result.text)
        sentences = sentences_from_alignment(text, result.time_stamps, args.max_duration, args.max_characters)
        language_label = result.language or normalize_language(args.language) or "auto"
        sentences = merge_short_chinese_sentences(sentences, language_label)
        sentences = merge_short_sentences_bounded(sentences, MIN_SENTENCE_DURATION, args.max_duration)
        write_outputs(output, sentences, language_label, "Qwen3-ASR + Qwen3-ForcedAligner")
        print(f"input: {input_path}\nlanguage: {language_label}\ntext: {text}\nsentences: {len(sentences)}\noutput: {output}")
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
