# Fingerprint image matching

Which parts of two ridge images still line up after rotation and cropping? This OpenCV baseline finds distinctive local patches with SIFT, filters ambiguous nearest neighbors, then counts matches consistent with a shared rotation, translation and scale using RANSAC.

![Orange lines connect corresponding patches across a generated ridge image and a rotated crop](correspondences.png)

## Run the experiment

Run in a Python 3.12 virtual environment.

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest
python match.py first-print.png second-print.png
```

The demo generates its own ridge patterns, rotates one by 13 degrees, and crops its borders. The reference run found 17 consistent matches with the source and 4 with an unrelated pattern. It writes the illustrated correspondences to correspondences.png. The last command accepts two user-supplied images.

## Interpreting a score

The count measures geometric agreement. Repeated ridges can agree by chance, as the unrelated example shows. The included check uses synthetic patterns only. Real sensor noise, pressure distortion, and identification error rates require evaluation on labeled impressions from multiple fingers and sessions.
