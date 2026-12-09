"""Numerical fixtures reconstructed from Judan rounds 1–6. No stored training labels."""
import numpy as np

SEEDS = {87: 144, 88: 202, 89: 303, 90: 404, 91: 505, 92: 606}
SIZES = {87: 600, 91: 900, 92: 2400}
CLUSTERS = {88: (6, 16, 150, 1.4, .55), 89: (13, 16, 100, 1.6, .50),
            90: (5, 15, 160, 1.5, .55)}
TRI_NAMES = ("FAIL", "OPEN", "PASS")


def tri(evidence, uncertainty):
    e, u = np.broadcast_arrays(evidence, uncertainty)
    open_case = (u > .35) | ((e >= .35) & (e <= .65))
    labels = np.where(open_case, 1, np.where(e > .65, 2, 0))
    feats = [e, u, e-.5, u-.35, e*u, (e-.5)**2, u**2,
             np.maximum(0, e-.65), np.maximum(0, .35-e), np.maximum(0, u-.35),
             1-e, 1-u, np.sin(np.pi*e), np.cos(np.pi*e), np.sin(np.pi*u), e*(1-u)]
    return np.stack(feats, axis=-1).astype(np.float32), labels


def relations(rng, count):
    u = rng.standard_normal((count, 6))
    v = np.empty_like(u)
    for i, vec in enumerate(u):
        r = rng.standard_normal(6)
        mode = i % 4
        if mode == 0:
            v[i] = -vec + .35*r
        elif mode == 1:
            r -= (np.dot(r, vec) / (np.dot(vec, vec) + 1e-8))*vec
            v[i] = r + .1*rng.standard_normal(6)
        elif mode == 2:
            v[i] = .65*vec + .75*r
        else:
            v[i] = vec + .25*r
    lengths = lambda a: np.sqrt((a*a).sum(axis=1, keepdims=True))
    cos = ((u*v).sum(axis=1) / (np.sqrt((u*u).sum(axis=1)+1e-6)
                                  * np.sqrt((v*v).sum(axis=1)+1e-6)))
    labels = (cos >= -.25).astype(int) + (cos > .25) + (cos > .75)
    x = np.column_stack([u/(lengths(u)+1e-8), v/(lengths(v)+1e-8)])
    return x.astype(np.float32), labels


def fixtures(head, fresh=False):
    original_rng = np.random.default_rng(SEEDS[head])
    rng = np.random.default_rng(20261209 + head) if fresh else original_rng
    if head in CLUSTERS:
        classes, width, count, scale, noise = CLUSTERS[head]
        centers = original_rng.standard_normal((classes, width))*scale
        x = np.concatenate([center + noise*rng.standard_normal((count, width))
                            for center in centers]).astype(np.float32)
        y = np.repeat(np.arange(classes), count)
        order = rng.permutation(len(y))
        x, y = x[order], y[order]
    elif head == 87:
        x, y = relations(rng, SIZES[head])
    elif head == 91:
        x, y = tri(rng.uniform(0, 1, SIZES[head]), rng.uniform(0, .6, SIZES[head]))
    else:
        x = rng.normal(0, .85, (SIZES[head], 16)).astype(np.float32)
        drift = abs(x[:, 0]-x[:, 1]) + .35*abs(x[:, 2])
        emergency = (.7*x[:, 3]+.5*x[:, 4] > .65) & (drift > .45)
        mature = (.6*x[:, 5]+.5*x[:, 6] > .25) & (x[:, 7]-.3*x[:, 8] > -.1)
        y = np.where(emergency, 1, np.where(mature, 2, 0))
    start = 0 if fresh else int(.8*len(y))
    return x[start:], y[start:]


def hard_grid():
    offsets = np.array([-.02, -.005, .005, .02])
    evidence = np.concatenate([.35+offsets, .65+offsets])
    uncertainty = np.concatenate([[.10], .35+offsets])
    e, u = np.meshgrid(evidence, uncertainty)
    return tri(e.ravel(), u.ravel())
