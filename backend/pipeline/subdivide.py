"""Exact C2-smooth Loop subdivision with UV-seam preservation and cached sparse operators."""
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix


def _edge_keys(a, b, stride):
    lo = np.minimum(a, b).astype(np.int64)
    hi = np.maximum(a, b).astype(np.int64)
    return lo * stride + hi, lo, hi


@lru_cache(maxsize=2)
def build_loop_operator(source_bytes, triangles_bytes, uv_bytes, vertex_count):
    """Precompute exact Loop subdivision sparse matrix S (V_sub x V) and UV-split child topology."""
    source = np.frombuffer(source_bytes, dtype=np.uint32).astype(np.int64)
    triangles = np.frombuffer(triangles_bytes, dtype=np.uint32).reshape(-1, 3).astype(np.int64)
    uv = np.frombuffer(uv_bytes, dtype=np.float32).reshape(-1, 2)

    welded_faces = source[triangles]
    v_count = int(vertex_count)
    stride = v_count + 1

    # 1. Collect all 3D half-edges with opposite vertex for each triangle
    f0, f1, f2 = welded_faces[:, 0], welded_faces[:, 1], welded_faces[:, 2]
    he_a = np.concatenate((f0, f1, f2))
    he_b = np.concatenate((f1, f2, f0))
    he_opp = np.concatenate((f2, f0, f1))
    he_keys, he_lo, he_hi = _edge_keys(he_a, he_b, stride)

    order = np.argsort(he_keys, kind="mergesort")
    sorted_keys = he_keys[order]
    sorted_lo = he_lo[order]
    sorted_hi = he_hi[order]
    sorted_opp = he_opp[order]

    unique_keys, first_idx, counts = np.unique(sorted_keys, return_index=True, return_counts=True)
    e_count = len(unique_keys)
    e_lo = sorted_lo[first_idx]
    e_hi = sorted_hi[first_idx]

    # Build sparse Loop matrix S: rows 0..v_count-1 are even vertices, rows v_count..v_count+e_count-1 are edge vertices
    rows = []
    cols = []
    vals = []

    # 2. Odd (edge) vertex weights
    interior_e = np.flatnonzero(counts == 2)
    boundary_e = np.flatnonzero(counts != 2)

    if len(interior_e):
        r = v_count + interior_e
        a = e_lo[interior_e]
        b = e_hi[interior_e]
        c = sorted_opp[first_idx[interior_e]]
        d = sorted_opp[first_idx[interior_e] + 1]
        rows.extend((r, r, r, r))
        cols.extend((a, b, c, d))
        vals.extend((
            np.full(len(r), 0.375, dtype=np.float32),
            np.full(len(r), 0.375, dtype=np.float32),
            np.full(len(r), 0.125, dtype=np.float32),
            np.full(len(r), 0.125, dtype=np.float32),
        ))
    if len(boundary_e):
        r = v_count + boundary_e
        a = e_lo[boundary_e]
        b = e_hi[boundary_e]
        rows.extend((r, r))
        cols.extend((a, b))
        vals.extend((
            np.full(len(r), 0.5, dtype=np.float32),
            np.full(len(r), 0.5, dtype=np.float32),
        ))

    # 3. Even (original) vertex weights (Warren's smooth Loop rule; boundary crease rule on open borders)
    neighbors = [[] for _ in range(v_count)]
    for a, b in zip(e_lo.tolist(), e_hi.tolist()):
        neighbors[a].append(b)
        neighbors[b].append(a)

    b_neighbors = [[] for _ in range(v_count)]
    for idx in boundary_e.tolist():
        if counts[idx] == 1:
            a, b = int(e_lo[idx]), int(e_hi[idx])
            b_neighbors[a].append(b)
            b_neighbors[b].append(a)

    ev_r, ev_c, ev_v = [], [], []
    for v in range(v_count):
        bn = b_neighbors[v]
        if len(bn) == 2:
            ev_r.extend((v, v, v))
            ev_c.extend((v, bn[0], bn[1]))
            ev_v.extend((0.75, 0.125, 0.125))
        elif len(bn) > 0:
            ev_r.append(v)
            ev_c.append(v)
            ev_v.append(1.0)
        else:
            nb = neighbors[v]
            k = len(nb)
            if k == 0:
                ev_r.append(v)
                ev_c.append(v)
                ev_v.append(1.0)
            else:
                beta = 0.1875 if k == 3 else (0.375 / k)
                ev_r.append(v)
                ev_c.append(v)
                ev_v.append(1.0 - k * beta)
                ev_r.extend([v] * k)
                ev_c.extend(nb)
                ev_v.extend([beta] * k)

    rows.append(np.asarray(ev_r, dtype=np.int64))
    cols.append(np.asarray(ev_c, dtype=np.int64))
    vals.append(np.asarray(ev_v, dtype=np.float32))

    loop_matrix = csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(v_count + e_count, v_count),
        dtype=np.float32,
    )

    # Linear midpoint operator for scalar fields / region weights / canonical UV (preserves exact 0 and 1!)
    lin_rows = np.concatenate((np.arange(v_count, dtype=np.int64), v_count + np.arange(e_count, dtype=np.int64),
                               v_count + np.arange(e_count, dtype=np.int64)))
    lin_cols = np.concatenate((np.arange(v_count, dtype=np.int64), e_lo, e_hi))
    lin_vals = np.concatenate((np.ones(v_count, dtype=np.float32), np.full(e_count, 0.5, dtype=np.float32),
                               np.full(e_count, 0.5, dtype=np.float32)))
    midpoint_matrix = csr_matrix((lin_vals, (lin_rows, lin_cols)), shape=(v_count + e_count, v_count), dtype=np.float32)

    # 4. UV-split 1->4 triangle subdivision (guarantees 0 UV overlap and exact welded 3D seam alignment!)
    u_count = len(uv)
    u_stride = u_count + 1
    u0, u1, u2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    uk01, ul01, uh01 = _edge_keys(u0, u1, u_stride)
    uk12, ul12, uh12 = _edge_keys(u1, u2, u_stride)
    uk20, ul20, uh20 = _edge_keys(u2, u0, u_stride)
    all_uk = np.concatenate((uk01, uk12, uk20))
    uniq_uk, uniq_u_first = np.unique(all_uk, return_index=True)

    all_ul = np.concatenate((ul01, ul12, ul20))
    all_uh = np.concatenate((uh01, uh12, uh20))
    ue_lo = all_ul[uniq_u_first]
    ue_hi = all_uh[uniq_u_first]

    # Map each UV edge to its corresponding welded 3D edge vertex ID (v_count + e_idx)
    ue_3d_keys, _, _ = _edge_keys(source[ue_lo], source[ue_hi], stride)
    e_idx = np.searchsorted(unique_keys, ue_3d_keys)
    sub_source = np.concatenate((source, v_count + e_idx)).astype(np.uint32)
    sub_uv = np.vstack((uv, 0.5 * (uv[ue_lo] + uv[ue_hi]))).astype(np.float32)

    m01 = u_count + np.searchsorted(uniq_uk, uk01)
    m12 = u_count + np.searchsorted(uniq_uk, uk12)
    m20 = u_count + np.searchsorted(uniq_uk, uk20)
    sub_triangles = np.vstack((
        np.column_stack((u0, m01, m20)),
        np.column_stack((m01, u1, m12)),
        np.column_stack((m20, m12, u2)),
        np.column_stack((m01, m12, m20)),
    )).astype(np.uint32)

    sub_welded_faces = sub_source[sub_triangles].astype(np.int64)
    return loop_matrix, midpoint_matrix, e_lo, e_hi, sub_source, sub_triangles, sub_uv, sub_welded_faces


def subdivide_labels(labels, e_lo, e_hi):
    """Propagate semantic region labels onto Loop-subdivided welded vertices cleanly."""
    labels = np.asarray(labels, dtype=np.uint8)
    la, lb = labels[e_lo], labels[e_hi]
    same = la == lb
    # Priority on boundary edges: eyeball(4) > ear(3) > face(0) > neck(2) > scalp(1)
    rank = np.array([2, 0, 1, 3, 4], dtype=np.uint8)
    edge_labels = np.where(same, la, np.where(rank[la] >= rank[lb], la, lb)).astype(np.uint8)
    return np.concatenate((labels, edge_labels))


def subdivide_mask(mask_bool, e_lo, e_hi):
    """Boolean vertex mask on subdivided mesh (edge is True only if both endpoints are True)."""
    mask_bool = np.asarray(mask_bool, dtype=bool)
    return np.concatenate((mask_bool, mask_bool[e_lo] & mask_bool[e_hi]))
