from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class ClusterParams:
    """Clustering parameters matching AutoScene's `Params::anime()`."""

    link: float = 0.52
    core_quality: float = 0.35
    core_dets: int = 1
    min_tracks: int = 2
    min_cohesion: float = 0.50
    assign: float = 0.45
    margin: float = 0.08
    unsure: float = 0.30
    prototypes: int = 12
    table_dedup_cos: float = 0.88
    copy_link: float = 0.70
    copy_share: float = 0.15
    merge_top: int = 4
    min_link_guard: float = 0.30
    min_assign_quality: float = 0.15
    post_merge_cos: float = 0.62


@dataclass
class TrackInput:
    """Input track for identity clustering."""

    track_id: int
    episode_id: str
    scene_key: str
    start_frame: int
    end_frame: int
    seen_frames: list[int]
    embedding: np.ndarray  # unit-length float32
    quality: float
    dets: int
    pin: Optional[str] = None
    forbid: set[str] = field(default_factory=set)
    has_face: bool = False
    is_implied: bool = False


@dataclass
class ClusterGroup:
    pin_key: Optional[str]
    member_indices: list[int]
    centroid: np.ndarray
    prototypes: np.ndarray


@dataclass
class TrackAssignment:
    cluster_idx: Optional[int]
    kind: str  # "pinned" | "auto" | "unsure" | "none"
    similarity: float


@dataclass
class ClusterResult:
    clusters: list[ClusterGroup]
    assignments: list[TrackAssignment]


def _weight(t: TrackInput) -> float:
    return max(float(t.quality), 0.05)


def _share_frame(a: Sequence[int], b: Sequence[int]) -> bool:
    i = j = 0
    na, nb = len(a), len(b)
    while i < na and j < nb:
        if a[i] < b[j]:
            i += 1
        elif a[i] > b[j]:
            j += 1
        else:
            return True
    return False


def tracks_together(a: TrackInput, b: TrackInput) -> bool:
    """Return True if two tracks from the same episode were seen in the same frame."""
    if a.episode_id != b.episode_id:
        return False
    if a.start_frame >= b.end_frame or b.start_frame >= a.end_frame:
        return False
    if a.seen_frames and b.seen_frames:
        return _share_frame(a.seen_frames, b.seen_frames)
    return True


def _spans_overlap(a: TrackInput, b_spans: Sequence[tuple[int, int]]) -> bool:
    for s, e in b_spans:
        if a.start_frame < e and s < a.end_frame:
            return True
    return False


def compute_centroid(embeddings: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    if not embeddings:
        return np.zeros((0,), dtype=np.float32)
    dim = int(embeddings[0].shape[0])
    acc = np.zeros((dim,), dtype=np.float32)
    for e, w in zip(embeddings, weights):
        acc = acc + float(w) * e
    n = max(float(np.linalg.norm(acc)), 1e-6)
    return (acc / n).astype(np.float32)


def compute_cohesion(embeddings: Sequence[np.ndarray], weights: Sequence[float]) -> float:
    """Quality-weighted mean pairwise cosine: (|S|^2 - sum(w^2)) / (W^2 - sum(w^2))."""
    if len(embeddings) < 2:
        return 1.0
    dim = int(embeddings[0].shape[0])
    acc = np.zeros((dim,), dtype=np.float32)
    w_sum = 0.0
    w2_sum = 0.0
    for e, w in zip(embeddings, weights):
        wf = float(w)
        acc = acc + wf * e
        w_sum += wf
        w2_sum += wf * wf
    s2 = float(np.dot(acc, acc))
    denom = max(w_sum * w_sum - w2_sum, 1e-9)
    return float((s2 - w2_sum) / denom)


def build_prototypes(
    embeddings: Sequence[np.ndarray],
    weights: Sequence[float],
    k: int = 12,
    dedup: float = 0.88,
) -> np.ndarray:
    """Up to `k` unit prototypes via deterministic weighted spherical k-means.

    Exact port of AutoScene's `proto::prototypes`:
    - Starts from the heaviest member
    - Farthest-point initialization weighted by `(1 - closest) * weight`, stopping
      when the farthest point is already `> dedup` similar to an existing center
    - 8 spherical k-means refinement iterations
    """
    n_members = len(embeddings)
    if n_members == 0:
        return np.zeros((0, 0), dtype=np.float32)
    embs = np.stack(embeddings, axis=0).astype(np.float32)
    ws = np.asarray(weights, dtype=np.float32)
    max_k = max(1, min(k, (n_members + 2) // 3))

    first = int(np.argmax(ws))
    centers: list[np.ndarray] = [embs[first].copy()]
    closest = embs @ centers[0]

    while len(centers) < max_k:
        scores = (1.0 - closest) * ws
        far = int(np.argmax(scores))
        if float(closest[far]) > dedup:
            break
        c = embs[far].copy()
        centers.append(c)
        closest = np.maximum(closest, embs @ c)

    C = np.stack(centers, axis=0)  # (m, D)
    for _ in range(8):
        sims = embs @ C.T  # (N, m)
        assign = np.argmax(sims, axis=1)
        for j in range(C.shape[0]):
            mask = assign == j
            if np.any(mask):
                s = np.sum(embs[mask] * ws[mask, None], axis=0)
                norm = max(float(np.linalg.norm(s)), 1e-6)
                C[j] = (s / norm).astype(np.float32)
    return C


class _TogetherMode(Enum):
    APART = 1
    COPIES = 2


@dataclass
class _Group:
    members: list[int]
    emb_sum: np.ndarray
    weight: float
    pin: Optional[str]


def _initial_groups(
    tracks: Sequence[TrackInput],
    core: Sequence[int],
    params: ClusterParams,
) -> list[_Group]:
    """Create initial groups: singletons for unpinned, alike-grouped for pinned."""
    by_pin: dict[str, list[int]] = {}
    groups: list[_Group] = []

    for i in core:
        t = tracks[i]
        w = _weight(t)
        target_slot: Optional[int] = None
        if t.pin is not None and t.pin in by_pin:
            best_sim = -math.inf
            for slot in by_pin[t.pin]:
                g = groups[slot]
                mean_sim = float(np.dot(g.emb_sum, t.embedding)) / max(g.weight, 1e-9)
                if mean_sim >= params.link and mean_sim > best_sim:
                    best_sim = mean_sim
                    target_slot = slot

        if target_slot is not None:
            g = groups[target_slot]
            g.members.append(i)
            g.emb_sum = g.emb_sum + w * t.embedding
            g.weight += w
        else:
            groups.append(
                _Group(
                    members=[i],
                    emb_sum=(w * t.embedding).astype(np.float32),
                    weight=w,
                    pin=t.pin,
                )
            )
            if t.pin is not None:
                by_pin.setdefault(t.pin, []).append(len(groups) - 1)

    return groups


def _seen_together_map(tracks: Sequence[TrackInput], groups: Sequence[_Group]) -> dict[int, list[int]]:
    all_idx = [i for g in groups for i in g.members]
    all_idx.sort(key=lambda i: (tracks[i].episode_id, tracks[i].start_frame))
    adj: dict[int, list[int]] = {}
    n = len(all_idx)
    for a_pos in range(n):
        ta = all_idx[a_pos]
        tr_a = tracks[ta]
        for b_pos in range(a_pos + 1, n):
            tb = all_idx[b_pos]
            tr_b = tracks[tb]
            if tr_b.episode_id != tr_a.episode_id or tr_b.start_frame >= tr_a.end_frame:
                break
            if tracks_together(tr_a, tr_b):
                adj.setdefault(ta, []).append(tb)
                adj.setdefault(tb, []).append(ta)
    return adj


def k_reciprocal_rerank(
    sim_matrix: np.ndarray,
    k1: int = 12,
    k2: int = 4,
    lambda_val: float = 0.30,
) -> np.ndarray:
    """k-Reciprocal re-ranking (Zhong et al., CVPR 2017) in pure NumPy.

    Blends original cosine distance with Jaccard distance over expanded
    k-reciprocal neighbor sets: `d_final = (1 - lambda_val) * d_orig + lambda_val * d_jaccard`.
    Returns a symmetric similarity matrix `1.0 - d_final`. Skips if `N < 6`.
    """
    sim = np.asarray(sim_matrix, dtype=np.float32)
    n = sim.shape[0]
    if n < 6 or sim.ndim != 2 or sim.shape[1] != n:
        return sim.copy()

    k1_eff = max(1, min(int(k1), n - 1))
    k2_eff = max(1, min(int(k2), n - 1))
    lam = float(max(0.0, min(1.0, lambda_val)))

    d_orig = np.clip(1.0 - sim, 0.0, 2.0).astype(np.float32)
    np.fill_diagonal(d_orig, 0.0)
    initial_rank = np.argsort(d_orig, axis=1)

    V = np.zeros((n, n), dtype=np.float32)
    k1_half = max(1, int(round(k1_eff / 2.0)))

    for i in range(n):
        forward_k1 = initial_rank[i, : k1_eff + 1]
        backward_k1 = initial_rank[forward_k1, : k1_eff + 1]
        fi = np.where(backward_k1 == i)[0]
        k_recip = forward_k1[fi]
        if k_recip.size == 0:
            k_recip = np.array([i], dtype=initial_rank.dtype)

        exp_parts = [k_recip]
        k_recip_set = set(k_recip.tolist())
        for cand in k_recip:
            cand_fwd = initial_rank[cand, : k1_half + 1]
            cand_bwd = initial_rank[cand_fwd, : k1_half + 1]
            cand_recip = cand_fwd[np.where(cand_bwd == cand)[0]]
            if cand_recip.size > 0:
                overlap = sum(1 for c in cand_recip.tolist() if c in k_recip_set)
                if overlap > (2.0 / 3.0) * float(cand_recip.size):
                    exp_parts.append(cand_recip)

        k_recip_exp = np.unique(np.concatenate(exp_parts))
        weights = np.exp(-d_orig[i, k_recip_exp])
        w_sum = float(np.sum(weights))
        if w_sum > 1e-12:
            V[i, k_recip_exp] = weights / w_sum

    if k2_eff > 1:
        V_qe = np.zeros_like(V)
        for i in range(n):
            V_qe[i] = np.mean(V[initial_rank[i, :k2_eff]], axis=0)
        V = V_qe

    row_sums = np.sum(V, axis=1)
    d_jaccard = np.ones((n, n), dtype=np.float32)
    for i in range(n):
        min_sum = np.sum(np.minimum(V[i], V), axis=1)
        denom = np.maximum(row_sums[i] + row_sums - min_sum, 1e-9)
        d_jaccard[i] = 1.0 - (min_sum / denom)

    d_final = (1.0 - lam) * d_orig + lam * d_jaccard
    d_final = 0.5 * (d_final + d_final.T)
    np.fill_diagonal(d_final, 0.0)
    return (1.0 - d_final).astype(np.float32)


def _run_ahc_pass(
    tracks: Sequence[TrackInput],
    groups: list[_Group],
    params: ClusterParams,
    mode: _TogetherMode,
    aside: list[int],
) -> list[_Group]:
    k = len(groups)
    if k < 2:
        return groups

    # Pairwise average-linkage similarity matrix via Lance-Williams dot products.
    sums = np.stack([g.emb_sum for g in groups], axis=0).astype(np.float32)  # (k, D)
    weights = np.array([g.weight for g in groups], dtype=np.float32)
    sim = (sums @ sums.T) / np.maximum(np.outer(weights, weights), 1e-9)
    np.fill_diagonal(sim, -np.inf)

    norms = np.linalg.norm(sums, axis=1)
    alive = [True] * k

    # Apart matrix for different pins or forbidden characters.
    apart = np.zeros((k, k), dtype=bool)
    pins = [(i, g.pin) for i, g in enumerate(groups) if g.pin is not None]
    for idx_a, (ga, ka) in enumerate(pins):
        for gb, kb in pins[idx_a + 1 :]:
            if ka != kb:
                apart[ga, gb] = True
                apart[gb, ga] = True
    for gi, g in enumerate(groups):
        for t_idx in g.members:
            if tracks[t_idx].forbid:
                for gp, kp in pins:
                    if gp != gi and kp in tracks[t_idx].forbid:
                        apart[gi, gp] = True
                        apart[gp, gi] = True

    owner: dict[int, int] = {t: gi for gi, g in enumerate(groups) for t in g.members}
    with_map = _seen_together_map(tracks, groups)
    clash: list[dict[int, int]] = [{} for _ in range(k)]
    for t_idx, others in with_map.items():
        ga = owner[t_idx]
        for o in others:
            gb = owner[o]
            if ga != gb:
                clash[ga][gb] = clash[ga].get(gb, 0) + 1

    def mean_cos(a: int, b: int) -> float:
        denom = max(float(norms[a] * norms[b]), 1e-9)
        return float(sim[a, b] * groups[a].weight * groups[b].weight / denom)

    def cover(pairs: list[tuple[int, int]], merged_sum: np.ndarray, limit: int) -> Optional[list[int]]:
        rem = list(pairs)
        counts: dict[int, list[float]] = {}
        for i, j in rem:
            for t_idx in (i, j):
                if t_idx not in counts:
                    tr = tracks[t_idx]
                    counts[t_idx] = [0.0, -float(np.dot(tr.embedding, merged_sum)), -_weight(tr)]
                counts[t_idx][0] += 1.0

        stepped: list[int] = []
        while rem:
            candidates = [
                (t_idx, c)
                for t_idx, c in counts.items()
                if c[0] > 0.0 and tracks[t_idx].pin is None
            ]
            if not candidates:
                return None
            pick, _ = max(candidates, key=lambda item: (item[1][0], item[1][1], item[1][2], item[0]))
            stepped.append(pick)
            if len(stepped) > limit:
                return None
            new_rem: list[tuple[int, int]] = []
            for i, j in rem:
                if i != pick and j != pick:
                    new_rem.append((i, j))
                else:
                    other = j if i == pick else i
                    if other in counts:
                        counts[other][0] -= 1.0
            rem = new_rem
            counts.pop(pick, None)
        return stepped

    def _top_quality_members(g_idx: int, limit: int = 3) -> list[int]:
        members = groups[g_idx].members
        if len(members) <= limit:
            return members
        return sorted(members, key=lambda i: tracks[i].quality, reverse=True)[:limit]

    def allowed(a: int, b: int) -> Optional[list[int]]:
        if apart[a, b]:
            return None
        if params.min_link_guard > -1.0:
            top_a = _top_quality_members(a)
            top_b = _top_quality_members(b)
            for ia in top_a:
                ea = tracks[ia].embedding
                for ib in top_b:
                    if float(np.dot(ea, tracks[ib].embedding)) < params.min_link_guard:
                        return None
        n_clashes = clash[a].get(b, 0)
        if n_clashes == 0:
            return []
        if mode == _TogetherMode.APART or mean_cos(a, b) < params.copy_link:
            return None
        small, big = (a, b) if len(groups[a].members) <= len(groups[b].members) else (b, a)
        pairs: list[tuple[int, int]] = []
        for i in groups[small].members:
            for j in with_map.get(i, ()):
                if owner.get(j) == big:
                    pairs.append((i, j))
        merged_sum = groups[a].emb_sum + groups[b].emb_sum
        limit = min(max(1, int(params.copy_share * len(groups[small].members))), params.merge_top)
        return cover(pairs, merged_sum, limit)

    def best_of(a: int) -> tuple[float, int]:
        best_s = -math.inf
        best_b = -1
        for b in range(k):
            if b != a and alive[b] and sim[a, b] > best_s and allowed(a, b) is not None:
                best_s = float(sim[a, b])
                best_b = b
        return (best_s, best_b)

    best: list[tuple[float, int]] = [best_of(a) for a in range(k)]

    while True:
        best_a = -1
        best_s = -math.inf
        best_b = -1
        for i in range(k):
            if not alive[i]:
                continue
            s_i, b_i = best[i]
            if b_i >= 0 and (s_i > best_s or (s_i == best_s and (best_a < 0 or i < best_a))):
                best_s = s_i
                best_a = i
                best_b = b_i

        if best_a < 0 or best_s < params.link or best_b < 0:
            break

        out_tracks = allowed(best_a, best_b)
        if out_tracks is None:
            best[best_a] = best_of(best_a)
            continue

        a, b = best_a, best_b
        wa, wb = groups[a].weight, groups[b].weight
        w_ab = wa + wb
        for x in range(k):
            if x != a and x != b and alive[x]:
                v = (wa * sim[a, x] + wb * sim[b, x]) / max(w_ab, 1e-9)
                sim[a, x] = v
                sim[x, a] = v
                if apart[b, x]:
                    apart[a, x] = True
                    apart[x, a] = True

        alive[b] = False
        gb = groups[b]
        for t_idx in gb.members:
            owner[t_idx] = a
        ga = groups[a]
        ga.members.extend(gb.members)
        ga.emb_sum = ga.emb_sum + gb.emb_sum
        ga.weight += gb.weight
        if ga.pin is None:
            ga.pin = gb.pin

        for g_other, cnt in list(clash[b].items()):
            if g_other == a:
                continue
            clash[a][g_other] = clash[a].get(g_other, 0) + cnt
            back = clash[g_other].pop(b, 0)
            clash[g_other][a] = clash[g_other].get(a, 0) + back
        clash[b].clear()
        clash[a].pop(b, None)

        if out_tracks:
            for t_idx in out_tracks:
                owner.pop(t_idx, None)
                wt = _weight(tracks[t_idx])
                ga.members = [m for m in ga.members if m != t_idx]
                ga.emb_sum = ga.emb_sum - wt * tracks[t_idx].embedding
                ga.weight = max(ga.weight - wt, 1e-9)
                for j in with_map.get(t_idx, ()):
                    gj = owner.get(j)
                    if gj is None or gj == a:
                        continue
                    for src_g, dst_g in ((a, gj), (gj, a)):
                        if dst_g in clash[src_g]:
                            clash[src_g][dst_g] -= 1
                            if clash[src_g][dst_g] <= 0:
                                del clash[src_g][dst_g]
            for x in range(k):
                if x != a and alive[x]:
                    v = float(np.dot(ga.emb_sum, groups[x].emb_sum)) / max(ga.weight * groups[x].weight, 1e-9)
                    sim[a, x] = v
                    sim[x, a] = v
            aside.extend(out_tracks)

        norms[a] = float(np.linalg.norm(ga.emb_sum))
        best[a] = best_of(a)
        for x in range(k):
            if not alive[x] or x == a:
                continue
            if best[x][1] == a or best[x][1] == b:
                best[x] = best_of(x)
            elif sim[x, a] > best[x][0] and allowed(x, a) is not None:
                best[x] = (float(sim[x, a]), a)

    return [groups[i] for i in range(k) if alive[i]]


def ahc_cluster(
    tracks: Sequence[TrackInput],
    core: Sequence[int],
    params: ClusterParams = ClusterParams(),
) -> tuple[list[list[int]], list[int]]:
    """Run two-pass constrained average-linkage AHC on `core` track indices.

    Returns `(groups, aside)` where `groups` is sorted largest-first and
    `aside` lists tracks that stepped aside during Pass 2 copy-merges.
    """
    if not core:
        return [], []
    groups = _initial_groups(tracks, core, params)
    aside: list[int] = []

    # Pass 1: strict cannot-link on tracks seen in the same frame.
    groups = _run_ahc_pass(tracks, groups, params, _TogetherMode.APART, aside)

    # Pass 2: allow copy-merges on multi-track or pinned groups when mean_cos >= copy_link.
    whole = [g for g in groups if g.pin is not None or len(g.members) >= 2]
    singles = [g for g in groups if g.pin is None and len(g.members) < 2]
    whole = _run_ahc_pass(tracks, whole, params, _TogetherMode.COPIES, aside)
    groups = whole + singles

    # Combine groups pinned to the same character key.
    pinned_buckets: dict[str, list[int]] = {}
    unpinned: list[list[int]] = []
    for g in groups:
        if g.pin is not None:
            pinned_buckets.setdefault(g.pin, []).extend(g.members)
        else:
            unpinned.append(sorted(g.members))

    out: list[list[int]] = [sorted(v) for v in pinned_buckets.values()] + unpinned
    out.sort(key=lambda g: (-len(g), g[0]))
    aside.sort()
    return out, aside


def cluster_tracks(
    tracks: Sequence[TrackInput],
    params: ClusterParams = ClusterParams(),
) -> ClusterResult:
    """Cluster tracks into characters and assign remaining tracks via multi-prototypes."""
    n = len(tracks)
    if n == 0:
        return ClusterResult(clusters=[], assignments=[])

    any_has_face = any(t.has_face for t in tracks)
    masked_core_quality = max(params.core_quality, 0.45)
    masked_core_dets = max(params.core_dets, 2)
    is_core = [
        (t.pin is not None)
        or (
            not t.forbid
            and not t.is_implied
            and (
                not any_has_face
                or t.has_face
                or (t.quality >= masked_core_quality and t.dets >= masked_core_dets)
            )
            and t.quality >= params.core_quality
            and t.dets >= params.core_dets
        )
        for t in tracks
    ]
    core_indices = [i for i in range(n) if is_core[i]]
    loose_indices = [i for i in range(n) if not is_core[i]]

    raw_groups, aside = ahc_cluster(tracks, core_indices, params)
    loose_indices.extend(aside)

    def group_pin(g: Sequence[int]) -> Optional[str]:
        for i in g:
            if tracks[i].pin is not None:
                return tracks[i].pin
        return None

    qualifying: list[tuple[list[int], Optional[str]]] = []
    for g in raw_groups:
        pk = group_pin(g)
        embs = [tracks[i].embedding for i in g]
        ws = [_weight(tracks[i]) for i in g]
        if pk is not None or (
            len(g) >= params.min_tracks and compute_cohesion(embs, ws) >= params.min_cohesion
        ):
            qualifying.append((list(g), pk))
        else:
            loose_indices.extend(g)

    # Lightweight post-AHC merge pass for unpinned clusters with zero cannot-link clashes
    # whose top-2 prototypes have cosine >= post_merge_cos (bridges pose/lighting splits).
    if len(qualifying) >= 2 and params.post_merge_cos < 1.0:
        def _top2_protos(members: Sequence[int]) -> np.ndarray:
            embs = [tracks[i].embedding for i in members]
            ws = [_weight(tracks[i]) for i in members]
            return build_prototypes(embs, ws, k=2, dedup=params.table_dedup_cos)

        def _has_clash(ma: Sequence[int], mb: Sequence[int]) -> bool:
            for ia in ma:
                ta = tracks[ia]
                for ib in mb:
                    if tracks_together(ta, tracks[ib]):
                        return True
            return False

        protos_cache = [_top2_protos(m) for m, _ in qualifying]
        while True:
            best_pair: Optional[tuple[int, int]] = None
            best_sim = params.post_merge_cos
            nq = len(qualifying)
            for a in range(nq):
                ma, pka = qualifying[a]
                if pka is not None or protos_cache[a].size == 0:
                    continue
                for b in range(a + 1, nq):
                    mb, pkb = qualifying[b]
                    if pkb is not None or protos_cache[b].size == 0:
                        continue
                    sim_ab = float(np.max(protos_cache[a] @ protos_cache[b].T))
                    if sim_ab >= best_sim and not _has_clash(ma, mb):
                        best_sim = sim_ab
                        best_pair = (a, b)
            if best_pair is None:
                break
            a, b = best_pair
            merged = sorted(qualifying[a][0] + qualifying[b][0])
            qualifying[a] = (merged, None)
            protos_cache[a] = _top2_protos(merged)
            qualifying.pop(b)
            protos_cache.pop(b)

    assignments: list[TrackAssignment] = [TrackAssignment(None, "none", 0.0) for _ in range(n)]
    clusters: list[ClusterGroup] = []
    spans_by_char: list[dict[str, list[tuple[int, int]]]] = []

    for ci, (members, pk) in enumerate(qualifying):
        embs = [tracks[i].embedding for i in members]
        ws = [_weight(tracks[i]) for i in members]
        centroid = compute_centroid(embs, ws)
        protos = build_prototypes(embs, ws, k=params.prototypes, dedup=params.table_dedup_cos)
        sp: dict[str, list[tuple[int, int]]] = {}
        for i in members:
            t = tracks[i]
            assignments[i] = TrackAssignment(ci, "pinned" if t.pin is not None else "auto", 1.0)
            sp.setdefault(t.episode_id, []).append((t.start_frame, t.end_frame))
        clusters.append(ClusterGroup(pin_key=pk, member_indices=list(members), centroid=centroid, prototypes=protos))
        spans_by_char.append(sp)

    # Multi-prototype assignment of loose tracks (highest top similarity first).
    scored_loose: list[tuple[int, list[tuple[float, int]]]] = []
    for i in loose_indices:
        t = tracks[i]
        scores: list[tuple[float, int]] = []
        for ci, cl in enumerate(clusters):
            if cl.pin_key is not None and cl.pin_key in t.forbid:
                continue
            sim = float(np.max(cl.prototypes @ t.embedding)) if cl.prototypes.size > 0 else -1.0
            scores.append((sim, ci))
        scores.sort(key=lambda item: (-item[0], item[1]))
        scored_loose.append((i, scores))

    scored_loose.sort(key=lambda item: (-(item[1][0][0] if item[1] else -math.inf), item[0]))

    for i, scores in scored_loose:
        if not scores:
            continue
        t = tracks[i]

        def taken(ci: int) -> bool:
            ep_spans = spans_by_char[ci].get(t.episode_id)
            return bool(ep_spans and _spans_overlap(t, ep_spans))

        beside = taken(scores[0][1])
        free = [(s, ci) for s, ci in scores if not taken(ci)]
        if not free:
            continue
        s1, c1 = free[0]
        s2 = free[1][0] if len(free) > 1 else -1.0
        if t.quality >= params.min_assign_quality and s1 >= params.assign and (s1 - s2) >= params.margin:
            assignments[i] = TrackAssignment(c1, "auto", s1)
            clusters[c1].member_indices.append(i)
            spans_by_char[c1].setdefault(t.episode_id, []).append((t.start_frame, t.end_frame))
        elif s1 >= params.unsure and not beside:
            assignments[i] = TrackAssignment(c1, "unsure", s1)
        else:
            assignments[i] = TrackAssignment(None, "none", s1)

    return ClusterResult(clusters=clusters, assignments=assignments)
