"""Photos of one scene (repeated exposures) are found from their gray pictures, so that they never fall on both sides of a split."""
import cv2
import numpy as np


def describe(rgb):
    g = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    s = cv2.resize(g, (256, 256), interpolation=cv2.INTER_AREA)
    t = cv2.resize(g, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t = (t - t.mean()) / (t.std() + 1e-6)
    k, d = cv2.ORB_create(600, fastThreshold=10).detectAndCompute(s, None)
    return t / 16, np.float32([q.pt for q in k]).reshape(-1, 2), d


def same(a, b, need=25):
    if a[2] is None or b[2] is None or min(len(a[1]), len(b[1])) < 30:
        return False
    m = [u for u, v in (z for z in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a[2], b[2], k=2) if len(z) == 2) if u.distance < 0.78 * v.distance]
    if len(m) < need:
        return False
    H, inl = cv2.findHomography(a[1][[u.queryIdx for u in m]], b[1][[u.trainIdx for u in m]], cv2.RANSAC, 4.0)
    return H is not None and int(inl.sum()) >= need


def pairs(nums, desc, reach=12, alike=0.90):
    """Candidate pairs: neighbours in the numbering, or alike as thumbnails; each is checked by matching points."""
    nums = np.asarray(nums)
    S = np.stack([d[0] for d in desc]); C = S @ S.T
    near = (np.abs(nums[:, None] - nums[None]) <= reach) | (C > alike)
    I, J = np.nonzero(np.triu(near, 1))
    return [(int(i), int(j)) for i, j in zip(I, J) if same(desc[i], desc[j])]


def union(keys, links):
    """keys: starting group of every photo. -> merged group labels"""
    par = {k: k for k in keys}

    def root(k):
        while par[k] != k:
            par[k] = par[par[k]]; k = par[k]
        return k
    for i, j in links:
        a, b = root(keys[i]), root(keys[j])
        if a != b:
            par[max(a, b)] = min(a, b)
    return [root(k) for k in keys]
