#!/usr/bin/env python3
"""Detect 68-point landmarks and write an aligned face video for one clip."""

from __future__ import annotations

import argparse
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

STABLE_POINT_IDS = np.array([33, 36, 39, 42, 45], dtype=np.int32)
ROBUST_DETECTION_ANGLES = (0.0, -15.0, 15.0, -30.0, 30.0, -45.0, 45.0)
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_ROOT = PROJECT_ROOT / "video_pre" / "models"
DEFAULT_CNN_DETECTOR = DEFAULT_MODEL_ROOT / "mmod_human_face_detector.dat"
PROFILE_TIMINGS = {}


def parse_args():
    parser = argparse.ArgumentParser(description="Detect landmarks and crop an aligned face video")
    parser.add_argument("--input", required=True, type=Path, help="one input video")
    parser.add_argument("--output", required=True, type=Path, help="output root; creates landmark/ and videos/")
    parser.add_argument("--face-predictor", type=Path, default=DEFAULT_MODEL_ROOT / "shape_predictor_68_face_landmarks.dat")
    parser.add_argument(
        "--cnn-detector",
        type=Path,
        default=DEFAULT_CNN_DETECTOR,
        help="dlib CNN detector; GPU dlib is used when this model is available",
    )
    parser.add_argument("--mean-face", type=Path, default=DEFAULT_MODEL_ROOT / "20words_mean_face.npy")
    parser.add_argument(
        "--relative-path",
        type=Path,
        help="relative output path used by the dataset runner; defaults to the input filename",
    )
    parser.add_argument("--canvas-size", type=int, default=256)
    parser.add_argument("--output-size", type=int, default=112)
    parser.add_argument("--smoothing-window", type=int, default=13)
    parser.add_argument("--side-margin", type=float, default=0.12)
    parser.add_argument("--forehead-margin", type=float, default=0.35)
    parser.add_argument("--chin-margin", type=float, default=0.05)
    parser.add_argument("--crf", type=int, default=20)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffmpeg-threads", type=int, default=1)
    parser.add_argument(
        "--landmark-stride",
        type=int,
        default=10,
        help="run face detection every N frames; robust mode defaults to 10",
    )
    parser.add_argument(
        "--detector-upsample",
        type=int,
        default=1,
        help="dlib detector upsample count; robust mode defaults to 1",
    )
    parser.add_argument("--profile", action="store_true", help="print detailed per-stage timing")
    parser.add_argument(
        "--one-pass", dest="one_pass", action="store_true", default=False,
        help="decode the input once; align online using the latest detected landmarks",
    )
    parser.add_argument(
        "--two-pass", dest="one_pass", action="store_false",
        help="decode the input twice to retain full-sequence interpolation and smoothing",
    )
    args = parser.parse_args()
    # Use --cnn-detector none to explicitly select the CPU HOG detector.
    if str(args.cnn_detector).lower() in {"none", "null", "cpu"}:
        args.cnn_detector = None
    return args


def _rotated_frame(frame, angle):
    if angle == 0.0:
        return frame, None
    height, width = frame.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    return cv2.warpAffine(
        frame, matrix, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    ), matrix


def _map_points_to_original(points, matrix):
    if matrix is None:
        return points
    inverse = cv2.invertAffineTransform(matrix)
    homogeneous = np.concatenate(
        [points, np.ones((len(points), 1), dtype=np.float32)], axis=1,
    )
    return (homogeneous @ inverse.T).astype(np.float32)


def detect_landmarks(frame, detector, cnn_detector, predictor, detector_upsample):
    """Detect faces at several roll angles and map landmarks back to the frame."""
    best = None
    # The CNN detector is the normal path. HOG remains an explicit CPU fallback
    # when the caller disables CNN with --cnn-detector none; running both for
    # every rotated frame makes no-face clips needlessly expensive.
    detector_sources = [cnn_detector] if cnn_detector is not None else [detector]
    for angle in ROBUST_DETECTION_ANGLES:
        rotated, matrix = _rotated_frame(frame, angle)
        gray = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
        for source in detector_sources:
            started = time.perf_counter()
            try:
                if source is cnn_detector and cnn_detector is not None:
                    rectangles = [item.rect for item in source(gray, detector_upsample)]
                else:
                    rectangles = source(gray, detector_upsample)
            except Exception:
                rectangles = []
            PROFILE_TIMINGS["face_detector"] = PROFILE_TIMINGS.get("face_detector", 0.0) + time.perf_counter() - started
            if not rectangles:
                continue
            rectangle = max(rectangles, key=lambda rect: rect.width() * rect.height())
            started = time.perf_counter()
            try:
                shape = predictor(gray, rectangle)
            except Exception:
                continue
            PROFILE_TIMINGS["shape_predictor"] = PROFILE_TIMINGS.get("shape_predictor", 0.0) + time.perf_counter() - started
            points = np.asarray([(shape.part(i).x, shape.part(i).y) for i in range(68)], dtype=np.float32)
            points = _map_points_to_original(points, matrix)
            area = rectangle.width() * rectangle.height()
            if best is None or area > best[0]:
                best = (area, points)
            if angle == 0.0:
                return points
            break
    return None if best is None else best[1]


def interpolate_landmarks(landmarks):
    valid = [index for index, value in enumerate(landmarks) if value is not None]
    if not valid:
        raise RuntimeError("no face landmarks detected in any frame")
    result = list(landmarks)
    for index in range(valid[0]):
        result[index] = result[valid[0]]
    for index in range(valid[-1] + 1, len(result)):
        result[index] = result[valid[-1]]
    for left, right in zip(valid[:-1], valid[1:]):
        if right - left <= 1:
            continue
        start = np.asarray(result[left], dtype=np.float32)
        end = np.asarray(result[right], dtype=np.float32)
        for offset in range(1, right - left):
            alpha = offset / float(right - left)
            result[left + offset] = (1 - alpha) * start + alpha * end
    return np.stack(result).astype(np.float32)


def smooth_landmarks(landmarks, window):
    if window <= 1:
        return landmarks
    smoothed = np.empty_like(landmarks)
    half = window // 2
    for index in range(len(landmarks)):
        smoothed[index] = landmarks[max(0, index - half):min(len(landmarks), index + half + 1)].mean(axis=0)
    return smoothed


def crop_box(mean_face, side_margin, forehead_margin, chin_margin):
    x_min, y_min = mean_face.min(axis=0)
    x_max, y_max = mean_face.max(axis=0)
    width, height = max(x_max - x_min, 1), max(y_max - y_min, 1)
    x_min -= side_margin * width
    x_max += side_margin * width
    y_min -= forehead_margin * height
    y_max += chin_margin * height
    side = max(x_max - x_min, y_max - y_min)
    center = np.array([(x_min + x_max) / 2, (y_min + y_max) / 2])
    left, top = np.rint(center - side / 2).astype(int)
    return int(left), int(top), int(np.rint(left + side)), int(np.rint(top + side))


def crop_with_padding(image, box):
    left, top, right, bottom = box
    result = np.zeros((bottom - top, right - left, 3), dtype=image.dtype)
    source_left, source_top = max(left, 0), max(top, 0)
    source_right, source_bottom = min(right, image.shape[1]), min(bottom, image.shape[0])
    if source_right <= source_left or source_bottom <= source_top:
        raise RuntimeError("computed face crop is outside the aligned frame")
    result[source_top - top:source_bottom - top, source_left - left:source_right - left] = image[source_top:source_bottom, source_left:source_right]
    return result


class VideoWriter:
    def __init__(self, ffmpeg, output, width, height, fps, crf, threads):
        self.process = subprocess.Popen([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", str(crf), "-pix_fmt", "yuv420p", "-threads", str(threads),
            "-movflags", "+faststart", "-y", str(output)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame):
        if self.process.stdin is None:
            raise RuntimeError("ffmpeg stdin is closed")
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        if self.process.stdin is not None:
            self.process.stdin.close()
        error = self.process.stderr.read().decode("utf-8", errors="replace")
        code = self.process.wait()
        if code:
            raise RuntimeError(f"ffmpeg failed with code {code}: {error.strip()}")


def detect(input_path, predictor_path, cnn_path, landmark_stride, detector_upsample):
    if landmark_stride < 1:
        raise ValueError("--landmark-stride must be at least 1")
    if detector_upsample < 0:
        raise ValueError("--detector-upsample must be non-negative")
    detector = dlib.get_frontal_face_detector()
    cnn_detector = dlib.cnn_face_detection_model_v1(str(cnn_path)) if cnn_path else None
    predictor = dlib.shape_predictor(str(predictor_path))
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open {input_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    landmarks = []
    frame_index = 0
    while True:
        started = time.perf_counter()
        ok, frame = capture.read()
        PROFILE_TIMINGS["first_pass_decode"] = PROFILE_TIMINGS.get("first_pass_decode", 0.0) + time.perf_counter() - started
        if not ok:
            break
        if frame_index % landmark_stride == 0:
            landmarks.append(detect_landmarks(frame, detector, cnn_detector, predictor, detector_upsample))
        else:
            landmarks.append(None)
        frame_index += 1
    capture.release()
    if not landmarks:
        raise RuntimeError("decoded zero video frames")
    return landmarks, fps


def process(args):
    PROFILE_TIMINGS.clear()
    total_started = time.perf_counter()
    input_path = args.input.resolve()
    output_root = args.output.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    for path in (args.face_predictor, args.mean_face):
        if not path.is_file():
            raise FileNotFoundError(f"required model file not found: {path}")
    if args.cnn_detector and not args.cnn_detector.is_file():
        raise FileNotFoundError(f"CNN detector not found: {args.cnn_detector}")
    if args.one_pass:
        return process_one_pass(args, input_path, output_root)
    landmarks, fps = detect(
        input_path,
        args.face_predictor,
        args.cnn_detector,
        args.landmark_stride,
        args.detector_upsample,
    )
    relative_path = args.relative_path or Path(input_path.name)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("--relative-path must stay inside the output directory")
    landmark_path = output_root / "landmark" / relative_path.with_suffix(".pkl")
    video_path = output_root / "videos" / relative_path.with_suffix(".mp4")
    landmark_path.parent.mkdir(parents=True, exist_ok=True)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    interpolated = interpolate_landmarks(landmarks)
    PROFILE_TIMINGS["landmark_interpolate"] = time.perf_counter() - started
    started = time.perf_counter()
    with landmark_path.open("wb") as stream:
        pickle.dump(interpolated, stream, protocol=pickle.HIGHEST_PROTOCOL)
    PROFILE_TIMINGS["landmark_pickle_write"] = time.perf_counter() - started

    mean_face = np.load(args.mean_face).astype(np.float32)
    if mean_face.shape != (68, 2):
        raise ValueError(f"expected mean face shape (68, 2), got {mean_face.shape}")
    aligned_box = crop_box(mean_face, args.side_margin, args.forehead_margin, args.chin_margin)
    started = time.perf_counter()
    processed = smooth_landmarks(interpolated, args.smoothing_window)
    PROFILE_TIMINGS["landmark_smooth"] = time.perf_counter() - started
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not reopen {input_path}")
    temporary = video_path.with_suffix(f".tmp.{os.getpid()}.mp4")
    writer = VideoWriter(args.ffmpeg, temporary, args.output_size, args.output_size, fps, args.crf, args.ffmpeg_threads)
    frame_index = 0
    try:
        while True:
            read_started = time.perf_counter()
            ok, frame = capture.read()
            PROFILE_TIMINGS["second_pass_decode"] = PROFILE_TIMINGS.get("second_pass_decode", 0.0) + time.perf_counter() - read_started
            if not ok:
                break
            started = time.perf_counter()
            transform, _ = cv2.estimateAffinePartial2D(processed[frame_index, STABLE_POINT_IDS], mean_face[STABLE_POINT_IDS], method=cv2.RANSAC)
            if transform is None:
                raise RuntimeError(f"could not estimate face transform at frame {frame_index}")
            aligned = cv2.warpAffine(frame, transform, (args.canvas_size, args.canvas_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            face = crop_with_padding(aligned, aligned_box)
            PROFILE_TIMINGS["alignment_crop_resize"] = PROFILE_TIMINGS.get("alignment_crop_resize", 0.0) + time.perf_counter() - started
            started = time.perf_counter()
            writer.write(cv2.resize(face, (args.output_size, args.output_size), interpolation=cv2.INTER_AREA))
            PROFILE_TIMINGS["ffmpeg_pipe_write"] = PROFILE_TIMINGS.get("ffmpeg_pipe_write", 0.0) + time.perf_counter() - started
            frame_index += 1
        if frame_index == 0:
            raise RuntimeError("decoded zero video frames on second pass")
        started = time.perf_counter()
        writer.close()
        PROFILE_TIMINGS["ffmpeg_close_encode"] = time.perf_counter() - started
        os.replace(temporary, video_path)
    except Exception:
        if writer.process.poll() is None:
            writer.process.kill()
            writer.process.wait()
        if temporary.exists():
            temporary.unlink()
        raise
    finally:
        capture.release()
    PROFILE_TIMINGS["total"] = time.perf_counter() - total_started
    return video_path, landmark_path


def process_one_pass(args, input_path, output_root):
    """Process frames online, avoiding the second decode pass.

    A one-pass stream cannot interpolate or center-smooth using future frames,
    so frames between detections reuse the latest valid landmark set.
    """
    total_started = time.perf_counter()
    if args.landmark_stride < 1:
        raise ValueError("--landmark-stride must be at least 1")
    detector = dlib.get_frontal_face_detector()
    cnn_detector = dlib.cnn_face_detection_model_v1(str(args.cnn_detector)) if args.cnn_detector else None
    predictor = dlib.shape_predictor(str(args.face_predictor))
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open {input_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    relative_path = args.relative_path or Path(input_path.name)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("--relative-path must stay inside the output directory")
    landmark_path = output_root / "landmark" / relative_path.with_suffix(".pkl")
    video_path = output_root / "videos" / relative_path.with_suffix(".mp4")
    landmark_path.parent.mkdir(parents=True, exist_ok=True)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    mean_face = np.load(args.mean_face).astype(np.float32)
    if mean_face.shape != (68, 2):
        raise ValueError(f"expected mean face shape (68, 2), got {mean_face.shape}")
    aligned_box = crop_box(mean_face, args.side_margin, args.forehead_margin, args.chin_margin)
    temporary = video_path.with_suffix(f".tmp.{os.getpid()}.mp4")
    writer = VideoWriter(args.ffmpeg, temporary, args.output_size, args.output_size, fps, args.crf, args.ffmpeg_threads)
    landmarks = []
    last_landmark = None
    frame_index = 0
    try:
        while True:
            started = time.perf_counter()
            ok, frame = capture.read()
            PROFILE_TIMINGS["one_pass_decode"] = PROFILE_TIMINGS.get("one_pass_decode", 0.0) + time.perf_counter() - started
            if not ok:
                break
            if frame_index % args.landmark_stride == 0:
                started = time.perf_counter()
                last_landmark = detect_landmarks(frame, detector, cnn_detector, predictor, args.detector_upsample)
                PROFILE_TIMINGS["one_pass_detection"] = PROFILE_TIMINGS.get("one_pass_detection", 0.0) + time.perf_counter() - started
            if last_landmark is None:
                landmarks.append(None)
                frame_index += 1
                continue
            landmarks.append(last_landmark)
            started = time.perf_counter()
            transform, _ = cv2.estimateAffinePartial2D(
                last_landmark[STABLE_POINT_IDS], mean_face[STABLE_POINT_IDS], method=cv2.RANSAC,
            )
            if transform is None:
                raise RuntimeError(f"could not estimate face transform at frame {frame_index}")
            aligned = cv2.warpAffine(frame, transform, (args.canvas_size, args.canvas_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            face = crop_with_padding(aligned, aligned_box)
            resized = cv2.resize(face, (args.output_size, args.output_size), interpolation=cv2.INTER_AREA)
            PROFILE_TIMINGS["one_pass_alignment"] = PROFILE_TIMINGS.get("one_pass_alignment", 0.0) + time.perf_counter() - started
            started = time.perf_counter()
            writer.write(resized)
            PROFILE_TIMINGS["one_pass_pipe_write"] = PROFILE_TIMINGS.get("one_pass_pipe_write", 0.0) + time.perf_counter() - started
            frame_index += 1
        if not landmarks or last_landmark is None:
            raise RuntimeError("no face landmarks detected in any frame")
        started = time.perf_counter()
        complete = interpolate_landmarks(landmarks)
        PROFILE_TIMINGS["one_pass_landmark_interpolate"] = time.perf_counter() - started
        with landmark_path.open("wb") as stream:
            pickle.dump(complete, stream, protocol=pickle.HIGHEST_PROTOCOL)
        started = time.perf_counter()
        writer.close()
        PROFILE_TIMINGS["one_pass_ffmpeg_close"] = time.perf_counter() - started
        os.replace(temporary, video_path)
    except Exception:
        if writer.process.poll() is None:
            writer.process.kill()
            writer.process.wait()
        if temporary.exists():
            temporary.unlink()
        raise
    finally:
        capture.release()
    PROFILE_TIMINGS["total"] = time.perf_counter() - total_started
    return video_path, landmark_path


def main():
    args = parse_args()
    try:
        global cv2, dlib
        import cv2
        import dlib
    except ModuleNotFoundError as exc:
        print(
            f"ERROR: missing dependency {exc.name}; install opencv-python and dlib before processing videos",
            file=sys.stderr,
        )
        return 1
    try:
        video_path, landmark_path = process(args)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"video: {video_path}")
    print(f"landmark: {landmark_path}")
    if args.profile:
        for name, seconds in PROFILE_TIMINGS.items():
            print(f"PROFILE {name}={seconds:.6f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
