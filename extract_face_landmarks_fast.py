#!/usr/bin/env python3
"""Fast single-thread-per-worker CPU 68-point facial landmark extractor for cropped face videos.

Uses PyAV direct Y-plane decode (thread_count=1, zero FFmpeg thread explosion),
dlib HOG detection every --detect-stride frames (default 10) with linear box interpolation
across intermediate frames (measured mean_err=0.49px, p95=1.41px vs stride=1 on CNCVS1),
and full-frame dlib shape_predictor_68_face_landmarks.dat on every frame.

Output format matches process_video_data_robust.py 100%:
  pickle.dump(np.ndarray(shape=(T, 68, 2), dtype=np.float32), f, protocol=pickle.HIGHEST_PROTOCOL)
"""

from __future__ import annotations

import argparse
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import dlib
import numpy as np

av.logging.set_level(av.logging.PANIC)

DEFAULT_PREDICTOR = Path(__file__).resolve().parent / "video_pre" / "models" / "shape_predictor_68_face_landmarks.dat"

_PREDICTOR = None
_DETECTOR = None
_DETECT_STRIDE = 10


def _init_worker(predictor_path: str, detect_stride: int):
    global _PREDICTOR, _DETECTOR, _DETECT_STRIDE
    av.logging.set_level(av.logging.PANIC)
    _PREDICTOR = dlib.shape_predictor(predictor_path)
    _DETECTOR = dlib.get_frontal_face_detector()
    _DETECT_STRIDE = max(1, int(detect_stride))


def _largest_rect(rects):
    if not rects:
        return None
    return max(rects, key=lambda r: max(0, r.width()) * max(0, r.height()))


def _decode_gray_frames(src_str: str):
    frames = []
    try:
        with av.open(src_str) as container:
            if not container.streams.video:
                return frames
            stream = container.streams.video[0]
            stream.thread_count = 1
            for frame in container.decode(stream):
                plane = frame.planes[0]
                buf = np.frombuffer(plane, dtype=np.uint8)
                h, w, ls = frame.height, frame.width, plane.line_size
                if ls == w:
                    frames.append(buf[: h * w].reshape(h, w).copy())
                else:
                    frames.append(np.ascontiguousarray(buf[: h * ls].reshape(h, ls)[:, :w]))
    except Exception:
        return []
    return frames


def _interpolate_boxes(frames, stride: int):
    n = len(frames)
    h, w = frames[0].shape[:2]
    det_indices = list(range(0, n, stride))
    if det_indices[-1] != n - 1:
        det_indices.append(n - 1)

    boxes = {}
    for idx in det_indices:
        rect = _largest_rect(_DETECTOR(frames[idx], 0))
        if rect is not None:
            boxes[idx] = np.array([rect.left(), rect.top(), rect.right(), rect.bottom()], dtype=np.float32)

    if not boxes:
        for idx in (0, n // 2, n - 1):
            rect = _largest_rect(_DETECTOR(frames[idx], 1))
            if rect is not None:
                boxes[idx] = np.array([rect.left(), rect.top(), rect.right(), rect.bottom()], dtype=np.float32)
                break

    if not boxes:
        fallback = np.array([0.12 * w, 0.12 * h, 0.88 * w, 0.88 * h], dtype=np.float32)
        return np.broadcast_to(fallback, (n, 4)).copy()

    valid = sorted(boxes.keys())
    all_boxes = np.empty((n, 4), dtype=np.float32)
    for i in range(valid[0] + 1):
        all_boxes[i] = boxes[valid[0]]
    for i in range(valid[-1], n):
        all_boxes[i] = boxes[valid[-1]]
    for left_idx, right_idx in zip(valid[:-1], valid[1:]):
        b_left, b_right = boxes[left_idx], boxes[right_idx]
        span = float(right_idx - left_idx)
        for i in range(left_idx + 1, right_idx):
            alpha = (i - left_idx) / span
            all_boxes[i] = (1.0 - alpha) * b_left + alpha * b_right
        all_boxes[right_idx] = b_right
    return all_boxes


def _process_one(task):
    src_str, dst_str = task
    dst = Path(dst_str)
    if dst.is_file() and dst.stat().st_size > 0:
        return "skipped", 0

    frames = _decode_gray_frames(src_str)
    n_frames = len(frames)
    if n_frames == 0:
        return "empty", 0

    all_boxes = _interpolate_boxes(frames, _DETECT_STRIDE)
    arr = np.empty((n_frames, 68, 2), dtype=np.float32)
    for idx, gray in enumerate(frames):
        l, t, r, b = np.rint(all_boxes[idx]).astype(int)
        shape = _PREDICTOR(gray, dlib.rectangle(int(l), int(t), int(r), int(b)))
        for p in range(68):
            pt = shape.part(p)
            arr[idx, p, 0] = pt.x
            arr[idx, p, 1] = pt.y

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as stream:
        pickle.dump(arr, stream, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, dst)
    return "ok", n_frames


def _discover_tasks(input_root: Path, output_root: Path):
    tasks = []
    for root, _, files in os.walk(input_root):
        rel_dir = os.path.relpath(root, input_root)
        out_dir = output_root if rel_dir == "." else output_root / rel_dir
        for fn in files:
            if not fn.endswith(".mp4"):
                continue
            src = os.path.join(root, fn)
            dst = os.path.join(out_dir, fn[:-4] + ".pkl")
            tasks.append((src, dst))
    tasks.sort()
    return tasks


def main():
    parser = argparse.ArgumentParser(description="Fast full-frame 68-pt landmark extractor with interpolated HOG boxes.")
    parser.add_argument("--input", required=True, type=Path, help="Input video root directory")
    parser.add_argument("--output", required=True, type=Path, help="Output landmark root directory")
    parser.add_argument("--predictor", type=Path, default=DEFAULT_PREDICTOR)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--detect-stride", type=int, default=10, help="Run HOG every N frames and linearly interpolate boxes")
    parser.add_argument("--chunksize", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=5000)
    args = parser.parse_args()

    if not args.predictor.is_file():
        raise FileNotFoundError(f"Missing predictor: {args.predictor}")

    t0 = time.perf_counter()
    print(f"[scan] scanning {args.input} ...", flush=True)
    tasks = _discover_tasks(args.input, args.output)
    total = len(tasks)
    print(f"[scan] found {total} videos in {time.perf_counter() - t0:.1f}s -> {args.output} (workers={args.workers}, stride={args.detect_stride})", flush=True)
    if total == 0:
        return

    args.output.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    counts = {"ok": 0, "skipped": 0, "empty": 0}
    total_frames = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(args.predictor), args.detect_stride),
    ) as ex:
        for i, (status, n_frames) in enumerate(ex.map(_process_one, tasks, chunksize=args.chunksize), 1):
            counts[status] = counts.get(status, 0) + 1
            total_frames += n_frames
            if i % args.log_every == 0 or i == total:
                elapsed = max(time.perf_counter() - t_start, 1e-6)
                rate = i / elapsed
                fps = total_frames / elapsed
                eta_min = (total - i) / max(rate, 1e-6) / 60.0
                print(
                    f"[progress] {i}/{total} ({100.0 * i / total:.1f}%) "
                    f"ok={counts['ok']} skip={counts['skipped']} fail={counts['empty']} "
                    f"rate={rate:.1f} clips/s ({fps:.0f} fps) elapsed={elapsed / 60.0:.1f}m eta={eta_min:.1f}m",
                    flush=True,
                )

    print(f"[done] {args.input} -> {args.output} | counts={counts} | total_min={(time.perf_counter() - t_start) / 60.0:.2f}m", flush=True)


if __name__ == "__main__":
    main()
