from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_NAME = "face_detection_yunet_2023mar.onnx"
_HAAR = None
_YUNET: dict[tuple[str, int, int], object] = {}


@dataclass(frozen=True)
class WebcamGuess:
    no_webcam: bool
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0
    face: tuple[int, int, int, int] | None = None

    def label(self) -> str:
        if self.no_webcam:
            return "вебки не видно"
        return f"{self.x},{self.y} {self.w}×{self.h}"


def model_path(root: Path) -> Path:
    return root / "assets" / "models" / MODEL_NAME


def detect_faces(frame: np.ndarray, model: Path | None = None) -> list[tuple[int, int, int, int]]:
    if model is not None and model.is_file():
        return _yunet_faces(frame, model)
    return _haar_faces(frame)


def stable_face(
    per_frame: list[list[tuple[int, int, int, int]]],
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int] | None:
    n_frames = len(per_frame)
    if n_frames == 0:
        return None
    need = max(2, (n_frames + 1) // 2)
    tol = max(30, int(frame_w * 0.04))
    clusters: list[list[tuple[int, tuple[int, int, int, int]]]] = []
    for frame_index, faces in enumerate(per_frame):
        for box in faces:
            if box[2] < 16 or box[3] < 16:
                continue
            placed = False
            for cluster in clusters:
                boxes = [item[1] for item in cluster]
                cx, cy = _center(box)
                mx, my = _center(_median_box(boxes))
                mw = _median_box(boxes)[2]
                if abs(cx - mx) <= tol and abs(cy - my) <= tol and abs(box[2] - mw) <= max(20, mw * 0.5):
                    cluster.append((frame_index, box))
                    placed = True
                    break
            if not placed:
                clusters.append([(frame_index, box)])
    best: tuple[int, int, int, int] | None = None
    best_hits = 0
    for cluster in clusters:
        hits = len({item[0] for item in cluster})
        if hits < need:
            continue
        box = _median_box([item[1] for item in cluster])
        if box[2] > frame_w * 0.45 or box[3] > frame_h * 0.5:
            continue
        if hits > best_hits:
            best = box
            best_hits = hits
    return best


def find_overlay_rect(
    frames: list[np.ndarray],
    face: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    if len(frames) < 2:
        return None
    stack = np.stack([frame for frame in frames if frame.shape == frames[0].shape])
    if stack.shape[0] < 2:
        return None
    gray = stack.astype(np.float32).mean(axis=3)
    std = gray.std(axis=0)
    med = np.median(gray, axis=0)
    gy = np.abs(np.diff(med, axis=0, prepend=med[:1]))
    gx = np.abs(np.diff(med, axis=1, prepend=med[:, :1]))
    horiz = (gy >= 28) & (std <= 14)
    vert = (gx >= 28) & (std <= 14)
    height, width = std.shape
    fx, fy, fw, fh = face
    x_lo = max(0, fx - fw * 3)
    x_hi = min(width, fx + fw * 4)
    y_lo = max(0, fy - fh * 3)
    y_hi = min(height, fy + fh * 4)

    def row_score(y: int, xa: int, xb: int) -> int:
        if xb <= xa or not (0 <= y < height):
            return 0
        return int(horiz[y, xa:xb].sum())

    def col_score(x: int, ya: int, yb: int) -> int:
        if yb <= ya or not (0 <= x < width):
            return 0
        return int(vert[ya:yb, x].sum())

    def first_strong(indices, score, need: int) -> int | None:
        for index in indices:
            if score(index) >= need:
                return index
        return None

    top = first_strong(range(y_lo, max(y_lo, fy)), lambda y: row_score(y, x_lo, x_hi), max(16, fw // 2))
    bottom = first_strong(
        range(y_hi - 1, min(y_hi, fy + fh) - 1, -1),
        lambda y: row_score(y, x_lo, x_hi),
        max(16, fw // 2),
    )
    left = first_strong(range(x_lo, max(x_lo, fx)), lambda x: col_score(x, y_lo, y_hi), max(12, fh // 3))
    right = first_strong(
        range(x_hi - 1, min(x_hi, fx + fw) - 1, -1),
        lambda x: col_score(x, y_lo, y_hi),
        max(12, fh // 3),
    )
    if None in (top, bottom, left, right):
        return None
    assert top is not None and bottom is not None and left is not None and right is not None
    top = first_strong(
        range(y_lo, max(y_lo, fy)),
        lambda y: row_score(y, left, right + 1),
        max(16, (right - left) // 4),
    )
    bottom = first_strong(
        range(y_hi - 1, min(y_hi, fy + fh) - 1, -1),
        lambda y: row_score(y, left, right + 1),
        max(16, (right - left) // 4),
    )
    if top is None or bottom is None:
        return None
    left = first_strong(
        range(x_lo, max(x_lo, fx)),
        lambda x: col_score(x, top, bottom + 1),
        max(12, (bottom - top) // 5),
    )
    right = first_strong(
        range(x_hi - 1, min(x_hi, fx + fw) - 1, -1),
        lambda x: col_score(x, top, bottom + 1),
        max(12, (bottom - top) // 5),
    )
    if None in (top, bottom, left, right):
        return None
    assert left is not None and right is not None
    if right <= left or bottom <= top:
        return None
    x, y = left, top
    w, h = right - left + 1, bottom - top + 1
    if w < fw or h < int(fh * 0.8):
        return None
    aspect = w / h
    if not 1.05 <= aspect <= 2.4:
        return None
    if x > fx + 4 or y > fy + 4 or x + w < fx + fw - 4 or y + h < fy + fh - 4:
        return None
    return clamp_box(x, y, w, h, width, height, face)


def fallback_aspect_box(
    face: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    fx, fy, fw, fh = face
    cam_h = max(int(round(fh / 0.42)), 48)
    cam_w = int(round(cam_h * 1.5))
    if cam_w < fw + 8:
        cam_w = fw + 8
        cam_h = max(48, int(round(cam_w / 1.5)))
    left = int(round(fx + fw / 2 - cam_w / 2))
    top = int(round(fy + fh / 2 - 0.40 * cam_h))
    return clamp_box(left, top, cam_w, cam_h, width, height, face)


def clamp_box(
    x: int,
    y: int,
    w: int,
    h: int,
    width: int,
    height: int,
    face: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    w = max(2, min(int(w), width))
    h = max(2, min(int(h), height))
    x = min(max(0, int(x)), max(0, width - w))
    y = min(max(0, int(y)), max(0, height - h))
    if face is not None:
        fx, fy, fw, fh = face
        if x > fx:
            x = max(0, min(fx, width - w))
        if y > fy:
            y = max(0, min(fy, height - h))
        if x + w < fx + fw:
            x = max(0, min(fx + fw - w, width - w))
        if y + h < fy + fh:
            y = max(0, min(fy + fh - h, height - h))
    x -= x % 2
    y -= y % 2
    if x + w > width:
        w = width - x
    if y + h > height:
        h = height - y
    w -= w % 2
    h -= h % 2
    return x, y, max(2, w), max(2, h)


def detect_webcam(
    frames: list[np.ndarray],
    *,
    face_finder=None,
    model: Path | None = None,
) -> WebcamGuess:
    if not frames:
        return WebcamGuess(True)
    height, width = frames[0].shape[:2]
    finder = face_finder or (lambda image: detect_faces(image, model))
    per_frame = [list(finder(frame)) for frame in frames]
    face = stable_face(per_frame, width, height)
    if face is None:
        return WebcamGuess(True)
    border = find_overlay_rect(frames, face)
    box = border if border is not None else fallback_aspect_box(face, width, height)
    x, y, w, h = box
    return WebcamGuess(False, x, y, w, h, face)


def annotate(frame: np.ndarray, guess: WebcamGuess) -> np.ndarray:
    out = frame.copy()
    if guess.no_webcam or guess.w < 2 or guess.h < 2:
        return out
    import cv2

    thickness = max(3, frame.shape[1] // 320)
    cv2.rectangle(
        out,
        (guess.x, guess.y),
        (guess.x + guess.w - 1, guess.y + guess.h - 1),
        (0, 255, 255),
        thickness,
    )
    return out


def save_preview(frame: np.ndarray, guess: WebcamGuess | None, dest: Path) -> None:
    import cv2

    image = frame if guess is None else annotate(frame, guess)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dest), image):
        raise OSError(dest)


def load_frames(paths: list[Path]) -> list[np.ndarray]:
    import cv2

    frames: list[np.ndarray] = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is not None:
            frames.append(image)
    return frames


def _center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    return box[0] + box[2] / 2, box[1] + box[3] / 2


def _median_box(boxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    mid = len(boxes) // 2
    xs = sorted(box[0] for box in boxes)
    ys = sorted(box[1] for box in boxes)
    ws = sorted(box[2] for box in boxes)
    hs = sorted(box[3] for box in boxes)
    return xs[mid], ys[mid], ws[mid], hs[mid]


def _haar_faces(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    global _HAAR
    import cv2

    if _HAAR is None:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _HAAR = cv2.CascadeClassifier(path)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found = _HAAR.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
    if found is None or len(found) == 0:
        return []
    return [(int(x), int(y), int(w), int(h)) for x, y, w, h in found]


def _yunet_faces(frame: np.ndarray, model: Path) -> list[tuple[int, int, int, int]]:
    import cv2

    height, width = frame.shape[:2]
    key = (str(model), width, height)
    detector = _YUNET.get(key)
    if detector is None:
        detector = cv2.FaceDetectorYN.create(str(model), "", (width, height), 0.6, 0.3, 20)
        _YUNET[key] = detector
    else:
        detector.setInputSize((width, height))
    _ok, faces = detector.detect(frame)
    if faces is None:
        return []
    return [(int(row[0]), int(row[1]), int(row[2]), int(row[3])) for row in faces]
