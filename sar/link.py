import numpy as np
from scipy.signal import correlate


def valid(a):
    return (a != -32768) & np.isfinite(a)


R = 15
y, x = np.mgrid[-40:41, -40:41]
M = np.maximum(abs(y), abs(x)) > 26


def corr(b, a):
    return correlate(b, a, method="fft", mode="full")[80 - R : 81 + R, 80 - R : 81 + R]


def surface(a, b):
    ma = (M & valid(a).all(0)) * 1.0
    mb = (M & valid(b).all(0)) * 1.0
    n = np.rint(corr(mb, ma))
    f = []
    for u, v in zip(a, b):
        A = np.where(ma, u, 0.0)
        B = np.where(mb, v, 0.0)
        if n.min() < 196:
            return None, n
        s = corr(mb, A)
        t = corr(B, ma)
        den = (corr(mb, A * A) - s * s / n) * (corr(B * B, ma) - t * t / n)
        if den.min() <= 1e-8:
            return None, n
        f.append((corr(B, A) - s * t / n) / np.sqrt(den))
    return np.array(f), n


def peak(f, k=R):
    v = f[R - k : R + k + 1, R - k : R + k + 1]
    return np.array(np.unravel_index(v.argmax(), v.shape)) - k
