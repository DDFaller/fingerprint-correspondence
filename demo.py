"""Generate two ridge patterns and compare a rotated crop against both."""
import cv2
import numpy as np
from match import compare


def pattern(seed):
    rng = np.random.default_rng(seed)
    y, x = np.indices((280, 280))
    phase = x * 0.65 + 0.0009 * (y - 140) ** 2
    for _ in range(25):
        cx, cy = rng.uniform(20, 260, 2)
        phase += rng.choice([-1, 1]) * np.arctan2(y - cy, x - cx)
    return np.uint8(128 + 105 * np.sin(phase))


def probe(image):
    matrix = cv2.getRotationMatrix2D((140, 140), 13, 1)
    return cv2.warpAffine(image, matrix, (280, 280))[24:-24, 24:-24]


if __name__ == "__main__":
    left = pattern(17)
    right = probe(left)
    matches = compare(left, right)
    print(f"Same pattern: {len(matches)}; unrelated pattern: {len(compare(pattern(18), right))}")
    canvas = cv2.cvtColor(np.pad(left, ((0, 0), (0, right.shape[1])), constant_values=255),
                          cv2.COLOR_GRAY2BGR)
    canvas[:right.shape[0], left.shape[1]:] = cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)
    for p, q in matches[::max(1, len(matches) // 15)]:
        cv2.line(canvas, tuple(p.astype(int)), tuple(q.astype(int) + [left.shape[1], 0]),
                 (10, 150, 255), 1, cv2.LINE_AA)
    if not cv2.imwrite("correspondences.png", canvas):
        raise OSError("Could not write preview")
