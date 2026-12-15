"""Count geometrically consistent local correspondences between two prints."""
import argparse
import cv2
import numpy as np


def compare(left, right):
    detector = cv2.SIFT_create(nfeatures=1200)
    a, da = detector.detectAndCompute(left, None)
    b, db = detector.detectAndCompute(right, None)
    if da is None or db is None or len(db) < 2:
        return []
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    candidates = sorted((m for m, n in pairs if m.distance < 0.72 * n.distance),
                        key=lambda m: m.distance)
    used = set()
    matches = []
    for m in candidates:
        if m.trainIdx not in used:
            used.add(m.trainIdx)
            matches.append(m)
    if len(matches) < 3:
        return []
    src = np.float32([a[m.queryIdx].pt for m in matches])
    dst = np.float32([b[m.trainIdx].pt for m in matches])
    transform, mask = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=3)
    if transform is None:
        return []
    return [(p, q) for p, q, keep in zip(src, dst, mask.ravel()) if keep]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs=2)
    args = parser.parse_args()
    images = [cv2.imread(path, cv2.IMREAD_GRAYSCALE) for path in args.images]
    if any(im is None for im in images):
        parser.error("Both paths must be readable images")
    print(f"Consistent correspondences: {len(compare(*images))}")
