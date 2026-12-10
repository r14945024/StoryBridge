"""What video coders know about repeated pictures, used to avoid asking the vision model about a picture already seen.

  dct_hash(img)            perceptual hash: 2-D DCT of a 32x32 grey thumbnail, the 8x8 lowest frequencies (DC left
                           out), one bit each: above or below their median. Composition survives, detail and noise do
                           not. Two pictures of the same camera set-up differ in a few of the 63 bits.
  intra_cost(g)            what coding the picture on its own would cost: mean |AC| of its 8x8 block DCTs (the
                           encoder's intra estimate, as SATD is)
  motion_residual(p, c)    what coding it from the previous picture would cost: each 8x8 block of c is matched in p
                           within +-SEARCH pixels (sum of absolute differences); the residual left after the best
                           match, and the motion vectors (block matching motion estimation, as in H.264/HEVC)
  cut_ratio(p, c)          inter / intra cost: near 0 for the same shot (even panning), near or above 1 at a cut
                           (x264 places a scene cut where predicting from the last frame stops paying)
  AngleMemory              long-term reference pictures: the hashes of recent shots, so a camera angle that comes back
                           (shot / reverse shot) is recognised and its analysis reused instead of asked again
"""
import cv2
import numpy as np

W, H = 160, 90             # analysis size (16:9); 20 x 11 blocks of 8x8
BLOCK, SEARCH = 8, 4
RETURN_BITS = 10           # <= 10 of 63 bits apart: the same camera set-up
RETURN_WINDOW = 180.0      # look back this far for an angle that returns


def grey(img):
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)


def dct_hash(img):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img, (32, 32),
                   interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(g)[:8, :8].flatten()[1:]            # 63 low-frequency coefficients, DC left out
    bits = low > np.median(low)
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a, b):
    return bin(a ^ b).count("1")


_C = np.array([[np.sqrt((1 if k == 0 else 2) / BLOCK) * np.cos(np.pi * (2 * n + 1) * k / (2 * BLOCK))
                for n in range(BLOCK)] for k in range(BLOCK)], np.float32)     # 8-point DCT-II matrix


def blocks(g):
    h, w = (g.shape[0] // BLOCK) * BLOCK, (g.shape[1] // BLOCK) * BLOCK
    return g[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).transpose(0, 2, 1, 3)


def intra_cost(g):
    """Mean |AC coefficient| of the 8x8 block DCTs, X = C B C^T."""
    B = blocks(g - 128)
    X = np.einsum("ij,abjk,lk->abil", _C, B, _C)
    X[:, :, 0, 0] = 0
    return float(np.abs(X).mean()) + 1e-6


def motion_residual(prev, cur, lam=0.5):
    """Full-search block matching: per 8x8 block of cur, the shift (dy, dx) in +-SEARCH with the least cost in prev.
    Cost = mean-removed SAD (a brightness change or fade is not a difference: what weighted prediction does in
    H.264) + lam * |mv| per pixel (as encoders do: ties in flat areas go to the shortest vector).
    Returns (mean residual per pixel, motion vectors (rows, cols, 2))."""
    h, w = (cur.shape[0] // BLOCK) * BLOCK, (cur.shape[1] // BLOCK) * BLOCK
    cb = blocks(cur[:h, :w]); cb = cb - cb.mean(axis=(2, 3), keepdims=True)
    pp = np.pad(prev, SEARCH, mode="edge")
    best = np.full((h // BLOCK, w // BLOCK), np.inf, np.float32)
    res = np.zeros_like(best)
    mv = np.zeros((h // BLOCK, w // BLOCK, 2), np.int8)
    for dy in range(-SEARCH, SEARCH + 1):
        for dx in range(-SEARCH, SEARCH + 1):
            sb = blocks(pp[SEARCH + dy:SEARCH + dy + h, SEARCH + dx:SEARCH + dx + w])
            sad = np.abs(cb - (sb - sb.mean(axis=(2, 3), keepdims=True))).sum(axis=(2, 3))
            cost = sad + lam * BLOCK ** 2 * (abs(dy) + abs(dx))
            better = cost < best
            best[better], res[better] = cost[better], sad[better]
            mv[better] = (dy, dx)
    return float(res.mean() / BLOCK ** 2), mv


def cut_ratio(prev, cur):
    res, _ = motion_residual(prev, cur)
    return res / intra_cost(cur)


class AngleMemory:
    """Long-term references: (hash, time, shot, note) of recent shots' first frames."""

    def __init__(self):
        self.refs = []

    def match(self, h, t, shot):
        best = None
        for r in self.refs:
            if r["shot"] != shot and t - r["t"] <= RETURN_WINDOW:
                d = hamming(h, r["hash"])
                if d <= RETURN_BITS and (best is None or d < best[0]):
                    best = (d, r)
        return best

    def add(self, h, t, shot, note=""):
        self.refs.append({"hash": h, "t": t, "shot": shot, "note": note})
        self.refs = [r for r in self.refs if t - r["t"] <= RETURN_WINDOW]
