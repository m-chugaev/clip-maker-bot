import numpy as np

from clipmaker.webcam import (
    annotate,
    detect_faces,
    detect_webcam,
    fallback_aspect_box,
    find_overlay_rect,
    stable_face,
)


def _frames(box=(40, 160, 280, 180), size=(960, 540), n=8, seed=1):
    rng = np.random.default_rng(seed)
    width, height = size
    x, y, bw, bh = box
    frames = []
    for _ in range(n):
        frame = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
        interior = rng.integers(-6, 7, (bh, bw, 3)) + np.array([170, 130, 110])
        frame[y : y + bh, x : x + bw] = np.clip(interior, 0, 255).astype(np.uint8)
        thickness = 8
        frame[y : y + thickness, x : x + bw] = (20, 20, 20)
        frame[y + bh - thickness : y + bh, x : x + bw] = (20, 20, 20)
        frame[y : y + bh, x : x + thickness] = (20, 20, 20)
        frame[y : y + bh, x + bw - thickness : x + bw] = (20, 20, 20)
        frames.append(frame)
    face = (x + bw // 2 - 36, y + 28, 72, 80)
    return frames, face


def test_stable_face_requires_the_same_place():
    steady = [(100, 80, 70, 80)] * 8
    assert stable_face([[box] for box in steady], 960, 540) == (100, 80, 70, 80)
    moving = [[(index * 80, 40, 70, 80)] for index in range(8)]
    assert stable_face(moving, 960, 540) is None
    assert stable_face([[] for _ in range(8)], 960, 540) is None


def test_overlay_border_is_recovered_from_synthetic_frames():
    frames, face = _frames()
    found = find_overlay_rect(frames, face)
    assert found is not None
    x, y, w, h = found
    assert abs(x - 40) <= 12
    assert abs(y - 160) <= 12
    assert abs(w - 280) <= 16
    assert abs(h - 180) <= 16


def test_detector_uses_border_or_three_to_two_fallback():
    frames, face = _frames()
    guess = detect_webcam(frames, face_finder=lambda _frame: [face])
    assert guess.no_webcam is False
    assert abs(guess.x - 40) <= 12
    assert abs(guess.w - 280) <= 16
    noisy = [np.random.default_rng(2).integers(0, 255, (540, 960, 3), dtype=np.uint8) for _ in range(8)]
    loose = (400, 180, 80, 90)
    fallback = detect_webcam(noisy, face_finder=lambda _frame: [loose])
    assert fallback.no_webcam is False
    assert fallback.x <= loose[0]
    assert fallback.y <= loose[1]
    assert fallback.x + fallback.w >= loose[0] + loose[2]
    assert fallback.y + fallback.h >= loose[1] + loose[3]
    assert abs(fallback.w / fallback.h - 1.5) < 0.08
    assert find_overlay_rect(noisy, loose) is None
    direct = fallback_aspect_box(loose, 960, 540)
    assert abs(direct[2] / direct[3] - 1.5) < 0.08


def test_no_stable_face_means_no_webcam():
    frames, _face = _frames()
    guess = detect_webcam(frames, face_finder=lambda _frame: [])
    assert guess.no_webcam is True
    assert guess.label() == "вебки не видно"
    blank = np.zeros((180, 320, 3), dtype=np.uint8)
    assert detect_faces(blank, None) == []


def test_annotation_draws_the_rectangle():
    frames, face = _frames()
    guess = detect_webcam(frames, face_finder=lambda _frame: [face])
    image = annotate(frames[0], guess)
    x = guess.x + guess.w // 2
    pixel = image[guess.y + 2, x]
    assert int(pixel[1]) > 200 and int(pixel[2]) > 200
