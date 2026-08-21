#!/usr/bin/env python3
"""Sentence-level splitting with Fun-ASR-Nano-2512.

Fun-ASR-Nano-2512's official API returns transcription text, while timestamp
support depends on the installed FunASR/model revision.  This script therefore
uses the official FunASR AutoModel and FSMN-VAD APIs, consumes timestamps when
available, and otherwise maps punctuation-delimited text onto VAD speech
intervals.  The latter is an explicit approximation, not forced alignment.
"""

from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
FUNASR_MODEL = SCRIPT_DIR / "video_pre" / "models" / "Fun-ASR-Nano-2512"
VAD_MODEL = SCRIPT_DIR / "video_pre" / "models" / "fsmn-vad"
remote_code = SCRIPT_DIR / "video_pre" / "model.py"

MIN_SENTENCE_DURATION = 2.0


SENTENCE_END = re.compile(r"(?:[.!?。！？…]|\.{3,})[\"'”’）)】』」》]*$")
HARD_END = re.compile(r"[；;][\"'”’）)】』」》]*$")
SPACE = re.compile(r"\s+")
LANGUAGE_NAMES = {
    "zh": "中文", "zh-cn": "中文", "chinese": "中文",
    "en": "英文", "english": "英文", "ja": "日文", "japanese": "日文",
}


@dataclass(frozen=True)
class Sentence:
    start: float
    end: float
    text: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split media into Fun-ASR sentence time ranges")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--language", default=None, help="Fun-ASR language, e.g. 中文 or 英文; auto if omitted")
    parser.add_argument("--hotword", action="append", default=[], help="repeatable official Fun-ASR hotword")
    parser.add_argument("--max-single-segment-time", type=int, default=30000)
    parser.add_argument("--max-duration", type=float, default=18.0)
    parser.add_argument("--max-characters", type=int, default=160)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    return parser.parse_args()


def clean_text(text: str) -> str:
    text = re.sub(r"<\|[^|]*\|>", "", text)
    text = SPACE.sub(" ", text).strip()
    return re.sub(r"\s+([,.!?;:。！？；，、：])", r"\1", text)


def text_units(text: str) -> list[str]:
    return [x for x in re.findall(r"[\u3400-\u9fff\uf900-\ufaff]|[^\s]", text) if x.strip()]


def is_chinese_text(text: str) -> bool:
    units = [unit for unit in text_units(text) if not unicodedata.category(unit).startswith(("P", "S"))]
    chinese_units = sum(bool(re.fullmatch(r"[\u3400-\u9fff\uf900-\ufaff]", unit)) for unit in units)
    return bool(chinese_units and chinese_units >= len(units) / 2)


def merge_short_chinese_sentences(sentences: list[Sentence], language: str | None) -> list[Sentence]:
    """Merge Chinese sentences with at most five non-punctuation characters."""
    if not sentences or (language not in ("中文", "zh", "zh-cn", "chinese") and
                         not is_chinese_text("".join(sentence.text for sentence in sentences))):
        return sentences

    merged: list[Sentence] = []
    for sentence in sentences:
        content_length = sum(
            not char.isspace() and not unicodedata.category(char).startswith(("P", "S"))
            for char in sentence.text
        )
        if merged and content_length <= 5:
            previous = merged[-1]
            merged[-1] = Sentence(previous.start, sentence.end, previous.text + sentence.text)
        else:
            merged.append(sentence)
    return merged


def join_sentence_text(left: str, right: str) -> str:
    """Join adjacent sentence text without losing English word separation."""
    separator = " " if re.search(r"[A-Za-z0-9]", left) and re.search(r"[A-Za-z0-9]", right) else ""
    return f"{left}{separator}{right}"


def merge_short_sentences(
    sentences: list[Sentence], min_duration: float = MIN_SENTENCE_DURATION
) -> list[Sentence]:
    """Merge sentences shorter than min_duration into an adjacent sentence."""
    if len(sentences) <= 1:
        return sentences

    start_index = 0
    merged: list[Sentence] = []
    if sentences[0].end - sentences[0].start < min_duration:
        first, second = sentences[0], sentences[1]
        merged.append(Sentence(first.start, second.end, join_sentence_text(first.text, second.text)))
        start_index = 2
    else:
        merged.append(sentences[0])
        start_index = 1

    for sentence in sentences[start_index:]:
        if sentence.end - sentence.start < min_duration:
            previous = merged[-1]
            merged[-1] = Sentence(
                previous.start,
                sentence.end,
                join_sentence_text(previous.text, sentence.text),
            )
        else:
            merged.append(sentence)
    return merged


def split_text(text: str, max_characters: int) -> list[str]:
    chunks: list[str] = []
    for piece in re.split(r"(?<=[.!?。！？…；;])\s*", text):
        piece = clean_text(piece)
        if not piece:
            continue
        units = text_units(piece)
        for offset in range(0, len(units), max_characters):
            chunk = "".join(units[offset:offset + max_characters])
            # Restore natural word separation for languages that use spaces.
            if re.search(r"[A-Za-z]", piece) and offset == 0 and len(units) <= max_characters:
                chunk = piece
            chunks.append(clean_text(chunk))
    return chunks


def extract_audio(input_path: Path, ffmpeg: str, directory: Path) -> Path:
    output = directory / "input.wav"
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(input_path),
               "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(output)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return output


def normalize_language(value: str | None) -> str | None:
    return LANGUAGE_NAMES.get(value.lower(), value) if value else None


def normalize_intervals(raw: object) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                start, end = float(item[0]) / 1000.0, float(item[1]) / 1000.0
                if math.isfinite(start) and math.isfinite(end) and end > start:
                    intervals.append((max(0.0, start), end))
    return intervals


def get_vad_intervals(model, audio_path: Path) -> list[tuple[float, float]]:
    if callable(getattr(model.vad_model, "generate", None)):
        vad_result = model.vad_model.generate(input=str(audio_path), cache={}, is_final=True)
    else:
        # FunASR 1.4.0 stores FsmnVADStreaming here. AutoModel's official
        # long-audio path invokes it through this same inference entry point.
        vad_result = model.inference(
            [str(audio_path)], model=model.vad_model, kwargs=model.vad_kwargs,
            is_final=True,
        )
    if not vad_result:
        return []
    return normalize_intervals(vad_result[0].get("value", []))


def parse_timestamp_units(result: dict) -> list[tuple[float, float]]:
    raw = result.get("timestamp", result.get("timestamps", [])) or []
    output = []
    for item in raw:
        if isinstance(item, dict):
            start = float(item.get("start_time", 0.0))
            end = float(item.get("end_time", 0.0))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            # FunASR list timestamps are milliseconds; dict timestamps are seconds.
            start, end = float(item[0]) / 1000.0, float(item[1]) / 1000.0
        else:
            continue
        if math.isfinite(start) and math.isfinite(end) and end > start:
            output.append((start, end))
    return output


def allocate_by_intervals(texts: list[str], intervals: list[tuple[float, float]]) -> list[Sentence]:
    if not texts or not intervals:
        return []
    total_units = max(1, sum(len(text_units(text)) for text in texts))
    timeline = [(start, end) for start, end in intervals if end > start]
    total_time = sum(end - start for start, end in timeline)
    sentences: list[Sentence] = []
    cursor = 0.0
    for text in texts:
        fraction = len(text_units(text)) / total_units
        target_start = cursor
        target_end = min(total_time, cursor + total_time * fraction)
        cursor = target_end
        def map_time(position: float) -> float:
            remaining = position
            for start, end in timeline:
                duration = end - start
                if remaining <= duration:
                    return start + remaining
                remaining -= duration
            return timeline[-1][1]
        start, end = map_time(target_start), map_time(target_end)
        if end <= start:
            end = min(timeline[-1][1], start + 0.001)
        sentences.append(Sentence(start, end, text))
    return sentences


def use_available_timestamps(text: str, timestamps: list[tuple[float, float]], max_duration: float, max_characters: int) -> list[Sentence]:
    units = text_units(text)
    if not units or len(units) != len(timestamps):
        return []
    result: list[Sentence] = []
    start_index = 0
    for index, unit in enumerate(units):
        boundary = SENTENCE_END.search(unit) or HARD_END.search(unit)
        duration = timestamps[index][1] - timestamps[start_index][0]
        if boundary or duration >= max_duration or index - start_index + 1 >= max_characters:
            result.append(Sentence(timestamps[start_index][0], timestamps[index][1], "".join(units[start_index:index + 1])))
            start_index = index + 1
    if start_index < len(units):
        result.append(Sentence(timestamps[start_index][0], timestamps[-1][1], "".join(units[start_index:])))
    return result


def write_outputs(path: Path, sentences: list[Sentence], language: str, timing: str) -> None:
    lines = ["# sentence-level transcription", f"# language={language}", "# time base: media audio timeline, seconds", f"# timing={timing}", "# format: start_sec\tend_sec\ttext"]
    lines.extend(f"{s.start:.3f}\t{s.end:.3f}\t{s.text}" for s in sentences)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    input_path = args.input.resolve()
    output = (args.output or input_path.with_suffix(".sentences.txt")).resolve()
    if not input_path.is_file() or not FUNASR_MODEL.is_dir() or not VAD_MODEL.is_dir():
        print(f"ERROR: input or bundled FunASR model does not exist: {input_path}", file=sys.stderr)
        return 2
    try:
        import torch
        from funasr import AutoModel
        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model_device = "cuda:0" if device == "cuda" else "cpu"
        print(f"Loading Fun-ASR model={FUNASR_MODEL} device={model_device}", file=sys.stderr)
        model_kwargs = {
            "model": str(FUNASR_MODEL),
            "hub": "hf",
            "trust_remote_code": True,
            "vad_model": str(VAD_MODEL),
            "vad_kwargs": {"max_single_segment_time": args.max_single_segment_time},
            "device": model_device,
            "disable_update": True,
        }
        if remote_code.is_file():
            model_kwargs["remote_code"] = str(remote_code)
        model = AutoModel(**model_kwargs)
        temp_context = tempfile.TemporaryDirectory(prefix="funasr-")
        audio_path = extract_audio(input_path, args.ffmpeg, Path(temp_context.name))
        vad_intervals = get_vad_intervals(model, audio_path)
        config = {"input": [str(audio_path)], "cache": {}, "batch_size": 1, "itn": True}
        language = normalize_language(args.language)
        if language:
            config["language"] = language
        if args.hotword:
            config["hotwords"] = args.hotword
        result = model.generate(**config)[0]
        text = clean_text(str(result.get("text", "")))
        language_label = language or "auto"
        timestamps = parse_timestamp_units(result)
        sentences = use_available_timestamps(text, timestamps, args.max_duration, args.max_characters)
        timing = "Fun-ASR timestamp"
        if not sentences:
            texts = split_text(text, args.max_characters)
            sentences = allocate_by_intervals(texts, vad_intervals)
            timing = "FSMN-VAD + punctuation/text-length approximation"
        sentences = merge_short_chinese_sentences(sentences, language_label)
        sentences = merge_short_sentences(sentences)
        write_outputs(output, sentences, language_label, timing)
        print(f"input: {input_path}\nlanguage: {language_label}\nsentences: {len(sentences)}\noutput: {output}")
        temp_context.cleanup()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
