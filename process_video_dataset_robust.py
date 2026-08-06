#!/usr/bin/env python3
"""Recursively preprocess a video dataset with parallel workers.

The input tree is never modified.  For every input video, the processed
video and landmark file are written under the same relative path in the
output tree.  Labels and splits are deliberately outside this tool's scope.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CNN_DETECTOR = SCRIPT_DIR / "video_pre" / "models" / "mmod_human_face_detector.dat"
VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mkv", ".mov", ".webm", ".flv", ".mpg", ".mpeg", ".m4v", ".ts", ".vob"
}
IGNORED_DIRS = {".git", ".cache", ".ipynb_checkpoints", "__pycache__", "processedResults"}


@dataclass(frozen=True)
class Result:
    relative_path: str
    status: str
    message: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recursively preprocess a video dataset")
    parser.add_argument("--input", required=True, type=Path, help="input dataset directory")
    parser.add_argument("--output", required=True, type=Path, help="output directory")
    parser.add_argument("--workers", type=int, default=8, help="worker count; with --split defaults to GPU count")
    parser.add_argument("--limit", type=int, default=0, help="process only the first N videos")
    parser.add_argument("--include-hidden", action="store_true")
    parser.add_argument("--face-predictor", type=Path, help="optional 68-point dlib predictor")
    parser.add_argument("--cnn-detector", type=Path, default=DEFAULT_CNN_DETECTOR, help="dlib CNN detector; GPU dlib is used by default")
    parser.add_argument("--mean-face", type=Path, help="optional 68-point mean face numpy file")
    parser.add_argument("--landmark-stride", type=int, default=1, help="face detection interval in frames; robust rotation fallback runs on sampled frames")
    parser.add_argument("--detector-upsample", type=int, default=1, help="dlib detector upsample count; robust mode defaults to 1")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffmpeg-threads", type=int, default=1)
    parser.add_argument("--split", action="store_true", help="run ASR and face preprocessing in parallel, then split both outputs")
    parser.add_argument("--language", help="ASR language code, for example zh or en; omit for auto-detection")
    parser.add_argument("--asr-device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--gpus", help="comma-separated GPU IDs for --split, for example 0,1,2")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--audio-sample-rate", type=int, default=16000, help="sample rate for split WAV audio")
    parser.add_argument("--force", action="store_true", help="reprocess files with existing outputs")
    return parser.parse_args()


def discover(root: Path, include_hidden: bool, excluded_root: Path | None = None) -> list[Path]:
    paths = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        if excluded_root is not None:
            try:
                path.relative_to(excluded_root)
                continue
            except ValueError:
                pass
        parts = path.relative_to(root).parts
        if not include_hidden and any(part.startswith(".") for part in parts):
            continue
        if any(part in IGNORED_DIRS for part in parts):
            continue
        paths.append(path)
    return sorted(paths, key=lambda path: path.relative_to(root).as_posix())


def output_paths(output: Path, relative_path: Path) -> tuple[Path, Path]:
    return (
        output / "videos" / relative_path.with_suffix(".mp4"),
        output / "landmark" / relative_path.with_suffix(".pkl"),
    )


def split_outputs_complete(
    output_root: Path,
    relative_path: Path,
    split_txt: Path,
) -> bool:
    """Return whether all final split artifacts for one input video exist."""
    if not split_txt.is_file():
        return False
    try:
        sentences = read_sentence_times(split_txt)
    except (OSError, ValueError, RuntimeError):
        return False
    if not sentences:
        return False

    roots = (
        output_root / "videos",
        output_root / "audios",
        output_root / "landmark",
    )
    suffixes = (".mp4", ".wav", ".pkl")
    for index in range(1, len(sentences) + 1):
        filename = f"{relative_path.stem}-s{index:04d}"
        for root, suffix in zip(roots, suffixes):
            path = root / relative_path.parent / f"{filename}{suffix}"
            if not path.is_file() or path.stat().st_size == 0:
                return False
    return True


def face_command(
    input_path: Path,
    output: Path,
    relative_path: Path,
    predictor: Path | None,
    cnn_detector: Path | None,
    mean_face: Path | None,
    landmark_stride: int,
    detector_upsample: int,
    ffmpeg: str,
    ffmpeg_threads: int,
) -> list[str]:
    command = [
        sys.executable, str(SCRIPT_DIR / "process_video_data_robust.py"),
        "--input", str(input_path), "--output", str(output),
        "--relative-path", relative_path.as_posix(),
        "--ffmpeg", ffmpeg, "--ffmpeg-threads", str(ffmpeg_threads),
        "--landmark-stride", str(landmark_stride),
        "--detector-upsample", str(detector_upsample),
    ]
    if predictor:
        command.extend(["--face-predictor", str(predictor)])
    if cnn_detector:
        command.extend(["--cnn-detector", str(cnn_detector)])
    if mean_face:
        command.extend(["--mean-face", str(mean_face)])
    return command


def probe_fps(path: Path, ffprobe: str = "ffprobe") -> float:
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=avg_frame_rate,r_frame_rate", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise RuntimeError(f"no video stream found in {path}")
    value = streams[0].get("avg_frame_rate") or streams[0].get("r_frame_rate")
    if not value or value in {"0/0", "N/A"}:
        raise RuntimeError(f"no usable FPS found in {path}")
    fps = float(Fraction(value))
    if not math.isfinite(fps) or fps <= 0:
        raise RuntimeError(f"invalid FPS {value} in {path}")
    return fps


def probe_media(path: Path, ffprobe: str = "ffprobe") -> tuple[float, bool]:
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-show_entries", "stream=codec_type", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    duration = float(payload.get("format", {}).get("duration", 0.0))
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError(f"no usable duration found in {path}")
    has_audio = any(stream.get("codec_type") == "audio" for stream in payload.get("streams", []))
    return duration, has_audio


def write_fixed_sentence_times(path: Path, duration: float, segment_duration: float = 5.0) -> list[tuple[float, float]]:
    """Create fixed intervals, merging a final remainder shorter than 5 seconds."""
    if duration <= 0 or segment_duration <= 0:
        raise ValueError("duration and segment_duration must be positive")
    full_segments = int(duration // segment_duration)
    remainder = duration - full_segments * segment_duration
    if full_segments == 0:
        sentences = [(0.0, duration)]
    elif remainder > 1e-6:
        sentences = [
            (index * segment_duration, (index + 1) * segment_duration)
            for index in range(max(0, full_segments - 1))
        ]
        sentences.append(((full_segments - 1) * segment_duration, duration))
    else:
        sentences = [
            (index * segment_duration, min((index + 1) * segment_duration, duration))
            for index in range(full_segments)
        ]
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# fixed 5-second fallback; final remainder merged into the last segment\n"]
    lines.extend(f"{start:.6f}\t{end:.6f}\tfixed-segment-{index:04d}\n" for index, (start, end) in enumerate(sentences, 1))
    path.write_text("".join(lines), encoding="utf-8")
    return sentences


def read_sentence_times(path: Path) -> list[tuple[float, float]]:
    sentences = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t", 2)
        if len(fields) != 3:
            raise RuntimeError(f"invalid sentence record at {path}:{line_number}")
        start, end = float(fields[0]), float(fields[1])
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise RuntimeError(f"invalid sentence time at {path}:{line_number}")
        sentences.append((start, end))
    return sentences


def split_processed_video(
    input_video: Path,
    output_root: Path,
    relative_path: Path,
    sentences: list[tuple[float, float]],
    ffmpeg: str,
) -> list[Path]:
    split_root = output_root / "videos"
    split_root.mkdir(parents=True, exist_ok=True)
    outputs = []
    for index, (start, end) in enumerate(sentences, 1):
        output_path = split_root / relative_path.parent / f"{relative_path.stem}-s{index:04d}.mp4"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(f".tmp.{os.getpid()}.{index}.mp4")
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{start:.6f}", "-i", str(input_video),
            "-t", f"{max(end - start, 0.001):.6f}",
            "-map", "0:v?", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            str(temporary),
        ]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            temporary.replace(output_path)
        except (OSError, subprocess.CalledProcessError) as exc:
            if temporary.exists():
                temporary.unlink()
            detail = getattr(exc, "stderr", "")
            raise RuntimeError(f"failed to split {input_video} at sentence {index}: {detail.strip()}") from exc
        outputs.append(output_path)
    return outputs


def split_landmarks(
    input_landmarks: Path,
    output_root: Path,
    relative_path: Path,
    sentences: list[tuple[float, float]],
    fps: float,
) -> list[Path]:
    with input_landmarks.open("rb") as stream:
        landmarks = pickle.load(stream)
    if not hasattr(landmarks, "__len__") or not hasattr(landmarks, "__getitem__"):
        raise RuntimeError(f"expected a landmark sequence in {input_landmarks}")
    split_root = output_root / "landmark"
    split_root.mkdir(parents=True, exist_ok=True)
    outputs = []
    for index, (start, end) in enumerate(sentences, 1):
        first = max(0, math.floor(start * fps))
        last = min(len(landmarks), max(first, math.ceil(end * fps)))
        output_path = split_root / relative_path.parent / f"{relative_path.stem}-s{index:04d}.pkl"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("wb") as stream:
            pickle.dump(landmarks[first:last], stream, protocol=pickle.HIGHEST_PROTOCOL)
        outputs.append(output_path)
    return outputs


def split_audio(
    input_media: Path,
    output_root: Path,
    relative_path: Path,
    sentences: list[tuple[float, float]],
    ffmpeg: str,
    sample_rate: int,
    silent_audio: bool = False,
) -> list[Path]:
    if sample_rate <= 0:
        raise ValueError("--audio-sample-rate must be positive")
    audio_root = output_root / "audios"
    audio_root.mkdir(parents=True, exist_ok=True)
    outputs = []
    for index, (start, end) in enumerate(sentences, 1):
        output_path = audio_root / relative_path.parent / f"{relative_path.stem}-s{index:04d}.wav"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(f".tmp.{os.getpid()}.{index}.wav")
        if silent_audio:
            command = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", f"anullsrc=r={sample_rate}:cl=mono",
                "-t", f"{max(end - start, 0.001):.6f}",
                "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(temporary),
            ]
        else:
            command = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{start:.6f}", "-i", str(input_media),
                "-t", f"{max(end - start, 0.001):.6f}",
                "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(sample_rate),
                "-c:a", "pcm_s16le", str(temporary),
            ]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            temporary.replace(output_path)
        except (OSError, subprocess.CalledProcessError) as exc:
            if temporary.exists():
                temporary.unlink()
            detail = getattr(exc, "stderr", "")
            raise RuntimeError(f"failed to split audio {input_media} at sentence {index}: {detail.strip()}") from exc
        outputs.append(output_path)
    return outputs


def write_output_lists(output_root: Path, split: bool) -> None:
    videos_root = output_root / "videos"
    if split:
        video_pattern = re.compile(r"-s\d{4}\.mp4$", re.IGNORECASE)
        video_paths = sorted(
            (path for path in videos_root.rglob("*.mp4") if video_pattern.search(path.name)),
            key=lambda path: path.relative_to(videos_root).as_posix(),
        )
        audio_root = output_root / "audios"
        landmark_root = output_root / "landmark"
        complete_video_paths = [
            path for path in video_paths
            if (audio_root / path.relative_to(videos_root)).with_suffix(".wav").is_file()
            and (landmark_root / path.relative_to(videos_root)).with_suffix(".pkl").is_file()
        ]
        audio_pattern = re.compile(r"-s\d{4}\.wav$", re.IGNORECASE)
        audio_paths = sorted(
            (
                audio_root / path.relative_to(videos_root)
                for path in complete_video_paths
                if audio_pattern.search(path.with_suffix(".wav").name)
            ),
            key=lambda path: path.relative_to(audio_root).as_posix(),
        ) if audio_root.is_dir() else []
        (output_root / "video.list").write_text(
            "".join(f"{path.relative_to(videos_root).as_posix()}\n" for path in complete_video_paths),
            encoding="utf-8",
        )
        (output_root / "audio.list").write_text(
            "".join(f"{path.relative_to(audio_root).as_posix()}\n" for path in audio_paths),
            encoding="utf-8",
        )
    else:
        video_paths = sorted(
            videos_root.rglob("*.mp4"),
            key=lambda path: path.relative_to(videos_root).as_posix(),
        )
        (output_root / "video.list").write_text(
            "".join(f"{path.relative_to(videos_root).as_posix()}\n" for path in video_paths),
            encoding="utf-8",
        )


def timing_summary(timings: dict[str, float], total: float) -> str:
    names = ("asr", "face", "metadata", "video_split", "audio_split", "landmark_split")
    values = " ".join(f"{name}={timings.get(name, 0.0):.3f}s" for name in names)
    return f"TIMING {values} total={total:.3f}s"


def collect_process_output(process: subprocess.Popen, started: float) -> tuple[str, float]:
    output, _ = process.communicate()
    return output, time.perf_counter() - started


def remove_temporary_outputs(video_path: Path, landmark_path: Path) -> None:
    for path in (video_path, landmark_path):
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def archive_failed_video(input_path: Path, input_root: Path, output_root: Path) -> None:
    """Copy a failed input video to the output tree for later inspection."""
    relative_path = input_path.relative_to(input_root)
    archive_path = output_root / "fail_videos" / relative_path
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = archive_path.with_name(f".{archive_path.name}.tmp.{os.getpid()}")
    try:
        shutil.copy2(input_path, temporary_path)
        temporary_path.replace(archive_path)
    except Exception:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass
        raise


def process_one(
    input_path: Path,
    relative_path: Path,
    output: Path,
    force: bool,
    predictor: Path | None,
    cnn_detector: Path | None,
    mean_face: Path | None,
    landmark_stride: int,
    detector_upsample: int,
    ffmpeg: str,
    ffmpeg_threads: int,
    ffprobe: str,
    split: bool,
    language: str | None,
    asr_device: str,
    gpu_id: int | None,
    audio_sample_rate: int,
) -> tuple[Result, str]:
    total_started = time.perf_counter()
    timings: dict[str, float] = {}
    split_log = ""
    if split:
        split_txt = output / "split" / relative_path.with_suffix(".sentences.txt")
        if not force and split_outputs_complete(output, relative_path, split_txt):
            summary = timing_summary(timings, time.perf_counter() - total_started)
            return (
                Result(relative_path.as_posix(), "skipped", f"split outputs already exist; {summary}"),
                "SKIP: split outputs already exist\n" + summary + "\n",
            )
        media_duration, has_audio = probe_media(input_path, ffprobe)
        temporary_output = output / ".split_tmp"
        split_command = [
            sys.executable, str(SCRIPT_DIR / "sentence_level_split_funasr.py"),
            "--input", str(input_path), "--output", str(split_txt),
            "--device", asr_device, "--ffmpeg", ffmpeg,
        ]
        if language:
            split_command.extend(["--language", language])
        asr_env = os.environ.copy()
        if asr_device == "cuda" and gpu_id is not None:
            asr_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        face_env = os.environ.copy()
        if gpu_id is not None:
            face_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        video_output, landmark_output = output_paths(temporary_output, relative_path)
        face_done = not force and video_output.is_file() and landmark_output.is_file()
        asr_done = not force and split_txt.is_file()
        asr_started = time.perf_counter() if not asr_done else None
        asr_process = None
        if not asr_done and has_audio:
            asr_process = subprocess.Popen(
                split_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=asr_env,
            )
        face_started = time.perf_counter() if not face_done else None
        face_process = None if face_done else subprocess.Popen(
            face_command(
                input_path, temporary_output, relative_path, predictor, cnn_detector, mean_face,
                landmark_stride, detector_upsample, ffmpeg, ffmpeg_threads,
            ),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=face_env,
        )
        with ThreadPoolExecutor(max_workers=2) as collector:
            asr_future = collector.submit(collect_process_output, asr_process, asr_started) if asr_process else None
            face_future = collector.submit(collect_process_output, face_process, face_started) if face_process else None
            if asr_done:
                asr_output = "ASR: skipped; output exists\n"
            elif not has_audio:
                asr_output = "ASR: skipped; no audio stream; fixed 5-second fallback\n"
            else:
                asr_output, timings["asr"] = asr_future.result()
            if face_done:
                face_output = "FACE: skipped; outputs exist\n"
            else:
                face_output, timings["face"] = face_future.result()
        split_log = asr_output + face_output
        split_log += timing_summary(timings, time.perf_counter() - total_started) + "\n"
        if (asr_process and asr_process.returncode) or (face_process and face_process.returncode):
            remove_temporary_outputs(video_output, landmark_output)
            return Result(relative_path.as_posix(), "failed", timing_summary(timings, time.perf_counter() - total_started)), split_log
        if not split_txt.is_file() or not video_output.is_file() or not landmark_output.is_file():
            remove_temporary_outputs(video_output, landmark_output)
            return Result(relative_path.as_posix(), "failed", f"ASR/face output is missing; {timing_summary(timings, time.perf_counter() - total_started)}"), split_log
        try:
            sentences = read_sentence_times(split_txt) if split_txt.is_file() else []
            if not sentences:
                sentences = write_fixed_sentence_times(split_txt, media_duration)
                split_log += f"SPLIT: fixed 5-second fallback; sentences={len(sentences)}\n"
            metadata_started = time.perf_counter()
            fps = probe_fps(input_path, ffprobe)
            timings["metadata"] = time.perf_counter() - metadata_started
            video_split_started = time.perf_counter()
            split_processed_video(video_output, output, relative_path, sentences, ffmpeg)
            timings["video_split"] = time.perf_counter() - video_split_started
            audio_split_started = time.perf_counter()
            split_audio(
                input_path, output, relative_path, sentences, ffmpeg, audio_sample_rate,
                silent_audio=not has_audio,
            )
            timings["audio_split"] = time.perf_counter() - audio_split_started
            landmark_split_started = time.perf_counter()
            split_landmarks(landmark_output, output, relative_path, sentences, fps)
            timings["landmark_split"] = time.perf_counter() - landmark_split_started
        except Exception as exc:
            summary = timing_summary(timings, time.perf_counter() - total_started)
            remove_temporary_outputs(video_output, landmark_output)
            return Result(relative_path.as_posix(), "failed", f"{exc}; {summary}"), split_log + summary + "\n"
        remove_temporary_outputs(video_output, landmark_output)
        summary = timing_summary(timings, time.perf_counter() - total_started)
        return Result(relative_path.as_posix(), "ok", f"split {len(sentences)} sentences; {summary}"), split_log + summary + "\n"

    video_output, landmark_output = output_paths(output, relative_path)
    if not force and video_output.is_file() and landmark_output.is_file():
        summary = timing_summary(timings, time.perf_counter() - total_started)
        return Result(relative_path.as_posix(), "skipped", f"outputs already exist; {summary}"), split_log + f"SKIP: outputs already exist\n{summary}\n"

    face_started = time.perf_counter()
    completed = subprocess.run(
        face_command(
            input_path, output, relative_path, predictor, cnn_detector, mean_face,
            landmark_stride, detector_upsample, ffmpeg, ffmpeg_threads,
        ),
        capture_output=True,
        text=True,
    )
    timings["face"] = time.perf_counter() - face_started
    log = split_log + completed.stdout + completed.stderr
    summary = timing_summary(timings, time.perf_counter() - total_started)
    log += summary + "\n"
    if completed.returncode:
        return Result(relative_path.as_posix(), "failed", f"exit code {completed.returncode}; {summary}"), log
    return Result(relative_path.as_posix(), "ok", summary), log


def main() -> int:
    args = parse_args()
    input_root = args.input.resolve()
    output_root = args.output.resolve()
    if not input_root.is_dir():
        raise SystemExit(f"input directory does not exist: {input_root}")
    if args.workers < 0:
        raise SystemExit("--workers must be non-negative")
    if args.limit < 0:
        raise SystemExit("--limit must be non-negative")
    for path in (args.face_predictor, args.cnn_detector, args.mean_face):
        if path is not None and not path.is_file():
            raise SystemExit(f"file does not exist: {path}")

    paths = discover(input_root, args.include_hidden, output_root)
    if args.limit:
        paths = paths[:args.limit]
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "videos").mkdir(exist_ok=True)
    (output_root / "landmark").mkdir(exist_ok=True)
    (output_root / "fail_videos").mkdir(exist_ok=True)
    logs_root = output_root / "logs"
    logs_root.mkdir(exist_ok=True)
    relative_paths = [path.relative_to(input_root) for path in paths]

    if args.split and args.asr_device == "auto":
        try:
            import torch
            args.asr_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ModuleNotFoundError:
            args.asr_device = "cpu"

    if args.split:
        if args.gpus:
            try:
                gpu_ids = [int(item.strip()) for item in args.gpus.split(",") if item.strip()]
            except ValueError as exc:
                raise SystemExit(f"invalid --gpus value: {args.gpus}") from exc
            if not gpu_ids:
                raise SystemExit("--gpus must contain at least one GPU ID")
        elif args.asr_device == "cuda":
            try:
                import torch
                gpu_count = torch.cuda.device_count()
            except ModuleNotFoundError as exc:
                raise SystemExit("--split with CUDA requires PyTorch; install torch or use --asr-device cpu") from exc
            if gpu_count < 1:
                raise SystemExit("no CUDA GPU detected; use --asr-device cpu or pass a valid CUDA environment")
            gpu_ids = list(range(gpu_count))
        else:
            gpu_ids = [0]
        worker_count = args.workers or len(gpu_ids)
        if args.workers > len(gpu_ids):
            print("worker count exceeds GPU count; GPUs will be shared round-robin", flush=True)
    else:
        gpu_ids = []
        worker_count = args.workers or max(1, min(8, os.cpu_count() or 1))
    args.gpu_ids = gpu_ids
    print(f"Discovered {len(paths)} videos under {input_root}")
    results: list[Result] = []
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = {
            pool.submit(
                process_one, path, relative_path, output_root, args.force,
                args.face_predictor, args.cnn_detector, args.mean_face,
                args.landmark_stride, args.detector_upsample,
                args.ffmpeg, args.ffmpeg_threads, args.ffprobe, args.split,
                args.language, args.asr_device,
                args.gpu_ids[index % len(args.gpu_ids)] if args.split else None,
                args.audio_sample_rate,
            ): (path, relative_path)
            for index, (path, relative_path) in enumerate(zip(paths, relative_paths))
        }
        for index, future in enumerate(as_completed(futures), 1):
            input_path, relative_path = futures[future]
            try:
                result, log = future.result()
            except Exception as exc:
                result, log = Result(relative_path.as_posix(), "failed", repr(exc)), f"{type(exc).__name__}: {exc}\n"
            if result.status == "failed":
                try:
                    archive_failed_video(input_path, input_root, output_root)
                    log += f"FAILED VIDEO: copied to fail_videos/{relative_path.as_posix()}\n"
                except Exception as exc:
                    result = Result(
                        result.relative_path,
                        result.status,
                        f"{result.message}; failed video archive error: {exc}",
                    )
                    log += f"FAILED VIDEO ARCHIVE ERROR: {type(exc).__name__}: {exc}\n"
            results.append(result)
            log_path = logs_root / relative_path.with_suffix(".log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(log, encoding="utf-8")
            print(f"[{index}/{len(paths)}] {result.status}: {result.relative_path} | {result.message}", flush=True)

    write_output_lists(output_root, args.split)
    results.sort(key=lambda item: item.relative_path)
    failed = [item for item in results if item.status == "failed"]
    failed_path = logs_root / "failed.tsv"
    if failed:
        failed_path.write_text(
            "relative_path\terror\n" + "".join(f"{item.relative_path}\t{item.message}\n" for item in failed),
            encoding="utf-8",
        )
    elif failed_path.exists():
        failed_path.unlink()
    print(f"Finished: {len(results) - len(failed)} succeeded/skipped, {len(failed)} failed")
    print(f"Outputs: {output_root}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
