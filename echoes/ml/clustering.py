"""Unknown-pattern clustering: HDBSCAN, DBSCAN, agglomerative and k-means compared; stability by subsampling;
per-cluster statistics; stable identifiers across versions. Clustering runs on the original (L2-normalised)
embeddings; UMAP is used only for the 2-D display."""
from __future__ import annotations

import numpy as np


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def run(method: str, X: np.ndarray, params: dict) -> np.ndarray:
    from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans

    Z = l2(X)
    if method == "hdbscan":
        return HDBSCAN(min_cluster_size=params.get("min_cluster_size", 4), min_samples=params.get("min_samples", 2),
                       metric="euclidean", cluster_selection_method=params.get("selection", "eom")).fit_predict(Z)
    if method == "dbscan":
        return DBSCAN(eps=params.get("eps", 0.5), min_samples=params.get("min_samples", 3), metric="cosine").fit_predict(Z)
    if method == "agglomerative":
        return AgglomerativeClustering(n_clusters=None, distance_threshold=params.get("threshold", 0.5), metric="cosine",
                                       linkage="average").fit_predict(Z)
    if method == "kmeans":
        k = max(2, min(params.get("k", 8), len(Z) - 1))
        return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Z)
    raise ValueError(method)


GRID = {"hdbscan": [dict(min_cluster_size=m, min_samples=s) for m in (3, 4, 6) for s in (1, 2, 3)],
        "dbscan": [dict(eps=e, min_samples=s) for e in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4) for s in (3, 4)],
        "agglomerative": [dict(threshold=t) for t in (0.2, 0.25, 0.3, 0.35, 0.4, 0.5)],
        "kmeans": [dict(k=k) for k in (5, 8, 10, 15, 20)]}


def external(y: np.ndarray, lab: np.ndarray) -> dict:
    """Reference-label metrics (only where real species labels exist, e.g. held-out unknown species)."""
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    clustered = lab >= 0
    pur = 0.0
    if clustered.any():
        for c in np.unique(lab[clustered]):
            m = lab == c
            pur += np.bincount(np.unique(y, return_inverse=True)[1][m]).max()
        pur /= clustered.sum()
    return dict(ari=float(adjusted_rand_score(y, lab)), nmi=float(normalized_mutual_info_score(y, lab)),
                purity=float(pur), coverage=float(clustered.mean()), n_clusters=int(len(set(lab[clustered]))))


def internal(X: np.ndarray, lab: np.ndarray) -> dict:
    from sklearn.metrics import davies_bouldin_score, silhouette_score

    m = lab >= 0
    if len(set(lab[m])) < 2 or m.sum() < 5:
        return dict(silhouette=None, davies_bouldin=None)
    Z = l2(X[m])
    return dict(silhouette=float(silhouette_score(Z, lab[m], metric="cosine")), davies_bouldin=float(davies_bouldin_score(Z, lab[m])))


def select(X: np.ndarray, y: np.ndarray, noise_X: np.ndarray | None = None) -> dict:
    """Pick method and parameters on validation unknowns by NMI x coverage (rewarding grouping the same species while
    leaving uncertain points unclustered), and record noise rejection: environmental clips kept out of clusters."""
    res = []
    for method, grid in GRID.items():
        for p in grid:
            try:
                lab = run(method, X, p)
            except Exception:
                continue
            e = external(y, lab)
            r = dict(method=method, params=p, **e, score=e["nmi"] * (0.5 + 0.5 * e["coverage"]))
            if noise_X is not None and len(noise_X):
                lab2 = run(method, np.r_[X, noise_X], p)
                nl = lab2[len(X):]
                bio = set(lab2[:len(X)][lab2[:len(X)] >= 0])
                r["noise_rejection"] = float(np.mean([(l < 0) or (l not in bio) for l in nl]))
            res.append(r)
    best = max(res, key=lambda r: r["score"])
    return dict(selected=dict(method=best["method"], params=best["params"]), best=best,
                per_method_best={m: max([r for r in res if r["method"] == m], key=lambda r: r["score"]) for m in GRID
                                 if any(r["method"] == m for r in res)}, all=res)


def stability(X: np.ndarray, lab: np.ndarray, method: str, params: dict, reps: int = 10, frac: float = 0.8,
              seed: int = 0) -> dict:
    """Per-cluster stability: mean best-match Jaccard over subsampled re-clusterings."""
    rng = np.random.default_rng(seed)
    clusters = [c for c in np.unique(lab) if c >= 0]
    scores = {int(c): [] for c in clusters}
    n = len(X)
    for _ in range(reps):
        idx = np.sort(rng.choice(n, max(2, int(frac * n)), replace=False))
        try:
            l2_ = run(method, X[idx], params)
        except Exception:
            continue
        for c in clusters:
            a = set(idx[lab[idx] == c])
            if not a:
                continue
            best = 0.0
            for d in set(l2_[l2_ >= 0]):
                b = set(idx[l2_ == d])
                best = max(best, len(a & b) / len(a | b))
            scores[int(c)].append(best)
    return {c: float(np.mean(v)) if v else 0.0 for c, v in scores.items()}


def project_2d(X: np.ndarray, seed: int = 0) -> np.ndarray:
    """2-D layout for display only (UMAP with cosine metric; PCA fallback for tiny sets)."""
    Z = l2(X)
    if len(Z) < 15:
        from sklearn.decomposition import PCA

        return PCA(2).fit_transform(Z) if len(Z) >= 3 else np.zeros((len(Z), 2))
    import umap

    return umap.UMAP(n_neighbors=min(15, len(Z) - 1), min_dist=0.1, metric="cosine", random_state=seed).fit_transform(Z)


def match_ids(old: dict[str, set], new: dict[int, set], threshold: float = 0.4) -> dict[int, str | None]:
    """Keep a previous cluster's identifier when the new cluster shares most of its members (Jaccard)."""
    out, used = {}, set()
    pairs = sorted(((len(a & b) / len(a | b), cid, k) for k, b in new.items() for cid, a in old.items() if a | b), reverse=True)
    for j, cid, k in pairs:
        if j < threshold or cid in used or k in out:
            continue
        out[k] = cid
        used.add(cid)
    for k in new:
        out.setdefault(k, None)
    return out
