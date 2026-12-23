"""Fast Numba-accelerated CSR community detection algorithms for Klede et al. (2023).

Implements the five algorithm families compared in Section 6.2 & Appendix D Table 4
on the undirected `email-Eu-core` social network:
  1. Louvain modularity optimization (Blondel et al., 2008)
  2. Leiden modularity optimization with connected refinement (Traag et al., 2019)
  3. Map Equation (Infomap-style flat & hierarchical 2-level, Rosvall & Bergstrom, 2008)
  4. Asynchronous Label Propagation (Raghavan et al., 2007)
  5. Degree-Ordered Asynchronous Label Propagation (ascending degree)
  6. Constant Potts Model (CPM) Leiden (optional helper)

Run directly (`python community_algos.py`) to verify Louvain modularity against NetworkX,
Leiden connectedness guarantees, and Map Equation codelength reduction on `email-Eu-core`.
"""

from __future__ import annotations

import gzip
import math
from pathlib import Path

import networkx as nx
from numba import njit
import numpy as np


def load_email_eu_core(
    data_dir: str | Path | None = None,
) -> tuple[nx.Graph, dict[int, int]]:
    """Load email-Eu-core undirected simple GCC and ground-truth department labels."""
    base = Path(data_dir) if data_dir is not None else Path(__file__).resolve().parent
    edges_path = base / "email-Eu-core.txt.gz"
    labels_path = base / "email-Eu-core-department-labels.txt.gz"

    G = nx.Graph()
    labels: dict[int, int] = {}
    with gzip.open(labels_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            u_str, d_str = line.split()
            u, d = int(u_str), int(d_str)
            labels[u] = d
            G.add_node(u)

    with gzip.open(edges_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            u_str, v_str = line.split()
            u, v = int(u_str), int(v_str)
            if u != v:
                G.add_edge(u, v)

    gcc = max(nx.connected_components(G), key=len)
    G_gcc = G.subgraph(gcc).copy()
    labels_gcc = {u: labels[u] for u in G_gcc.nodes()}
    return G_gcc, labels_gcc


def graph_to_csr(
    G: nx.Graph,
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert an undirected NetworkX Graph to contiguous CSR arrays."""
    nodes = list(G.nodes())
    n = len(nodes)
    node_to_idx = {u: i for i, u in enumerate(nodes)}

    indptr = np.zeros(n + 1, dtype=np.int64)
    idx_list: list[int] = []
    w_list: list[float] = []
    degrees = np.zeros(n, dtype=np.float64)

    for i, u in enumerate(nodes):
        deg_i = 0.0
        for v, data in G[u].items():
            if v == u:
                continue
            w = float(data.get("weight", 1.0))
            idx_list.append(node_to_idx[v])
            w_list.append(w)
            deg_i += w
        indptr[i + 1] = len(idx_list)
        degrees[i] = deg_i

    indices = np.asarray(idx_list, dtype=np.int64)
    weights = np.asarray(w_list, dtype=np.float64)
    return nodes, indptr, indices, weights, degrees


@njit(cache=True)
def _relabel_contiguous_numba(labels: np.ndarray) -> tuple[np.ndarray, int]:
    n = len(labels)
    max_l = 0
    for i in range(n):
        if labels[i] > max_l:
            max_l = labels[i]
    mapping = np.full(max_l + 1, -1, dtype=np.int64)
    out = np.empty(n, dtype=np.int64)
    next_id = 0
    for i in range(n):
        li = labels[i]
        m = mapping[li]
        if m == -1:
            m = next_id
            mapping[li] = m
            next_id += 1
        out[i] = m
    return out, next_id


@njit(cache=True)
def _aggregate_graph_csr(
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    self_w: np.ndarray,
    comm: np.ndarray,
    n_comm: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate undirected weighted graph (with self-loops stored separately)."""
    n = len(indptr) - 1
    new_self_w = np.zeros(n_comm, dtype=np.float64)
    new_deg = np.zeros(n_comm, dtype=np.float64)

    # Bucket edges by source super-node using CSR counting
    # First collect all super-node members
    counts = np.zeros(n_comm, dtype=np.int64)
    for u in range(n):
        counts[comm[u]] += 1
    mem_ptr = np.zeros(n_comm + 1, dtype=np.int64)
    for c in range(n_comm):
        mem_ptr[c + 1] = mem_ptr[c] + counts[c]
    mem_nodes = np.empty(n, dtype=np.int64)
    fill = mem_ptr[:-1].copy()
    for u in range(n):
        c = comm[u]
        mem_nodes[fill[c]] = u
        fill[c] += 1

    # Estimate upper bound on cross-edges
    max_edges = len(indices)
    tmp_idx = np.empty(max_edges, dtype=np.int64)
    tmp_w = np.empty(max_edges, dtype=np.float64)
    new_indptr = np.zeros(n_comm + 1, dtype=np.int64)

    acc_w = np.zeros(n_comm, dtype=np.float64)
    touched = np.empty(n_comm, dtype=np.int64)
    edge_pos = 0

    for c in range(n_comm):
        nt = 0
        sw = 0.0
        for p in range(mem_ptr[c], mem_ptr[c + 1]):
            u = mem_nodes[p]
            sw += self_w[u]
            for e in range(indptr[u], indptr[u + 1]):
                v = indices[e]
                w = weights[e]
                cv = comm[v]
                if cv == c:
                    # Each undirected internal edge (u, v) is visited twice -> add w
                    sw += w
                else:
                    if acc_w[cv] == 0.0:
                        touched[nt] = cv
                        nt += 1
                    acc_w[cv] += w
        new_self_w[c] = sw
        deg_c = sw
        for t in range(nt):
            cv = touched[t]
            w_cv = acc_w[cv]
            tmp_idx[edge_pos] = cv
            tmp_w[edge_pos] = w_cv
            edge_pos += 1
            deg_c += w_cv
            acc_w[cv] = 0.0
        new_deg[c] = deg_c
        new_indptr[c + 1] = edge_pos

    return new_indptr, tmp_idx[:edge_pos].copy(), tmp_w[:edge_pos].copy(), new_self_w, new_deg


@njit(cache=True)
def _fisher_yates(arr: np.ndarray) -> None:
    n = len(arr)
    for i in range(n - 1, 0, -1):
        j = np.random.randint(0, i + 1)
        tmp = arr[i]
        arr[i] = arr[j]
        arr[j] = tmp


@njit(cache=True)
def _louvain_local_move(
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    degrees: np.ndarray,
    two_m: float,
    gamma: float,
    comm: np.ndarray,
    randomize: bool,
    max_sweeps: int,
) -> bool:
    n = len(indptr) - 1
    comm_tot = np.zeros(n, dtype=np.float64)
    for u in range(n):
        comm_tot[comm[u]] += degrees[u]

    order = np.arange(n, dtype=np.int64)
    nb_w = np.zeros(n, dtype=np.float64)
    touched = np.empty(n, dtype=np.int64)

    improved_any = False
    inv_2m = 1.0 / two_m

    for _ in range(max_sweeps):
        if randomize:
            _fisher_yates(order)
        moved = False
        for idx_o in range(n):
            u = order[idx_o]
            cu = comm[u]
            du = degrees[u]
            nt = 0
            for e in range(indptr[u], indptr[u + 1]):
                cv = comm[indices[e]]
                if nb_w[cv] == 0.0:
                    touched[nt] = cv
                    nt += 1
                nb_w[cv] += weights[e]

            k_in_old = nb_w[cu]
            comm_tot[cu] -= du
            best_c = cu
            best_gain = k_in_old - gamma * du * comm_tot[cu] * inv_2m

            for t in range(nt):
                c = touched[t]
                kw = nb_w[c]
                nb_w[c] = 0.0
                if c == cu:
                    continue
                gain = kw - gamma * du * comm_tot[c] * inv_2m
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_c = c

            comm_tot[best_c] += du
            if best_c != cu:
                comm[u] = best_c
                moved = True
                improved_any = True
        if not moved:
            break
    return improved_any


@njit(cache=True)
def louvain_modularity_csr(
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    gamma: float,
    seed: int,
) -> np.ndarray:
    """Blondel et al. (2008) Louvain modularity optimization with resolution gamma."""
    np.random.seed(seed)
    n0 = len(indptr) - 1
    if n0 <= 1:
        return np.zeros(n0, dtype=np.int64)

    cur_indptr = indptr
    cur_indices = indices
    cur_weights = weights
    cur_self = np.zeros(n0, dtype=np.float64)
    cur_deg = np.zeros(n0, dtype=np.float64)
    two_m = 0.0
    for u in range(n0):
        d = 0.0
        for e in range(cur_indptr[u], cur_indptr[u + 1]):
            d += cur_weights[e]
        cur_deg[u] = d
        two_m += d

    if two_m <= 0.0:
        return np.arange(n0, dtype=np.int64)

    orig_to_cur = np.arange(n0, dtype=np.int64)
    for _ in range(30):
        m = len(cur_indptr) - 1
        comm = np.arange(m, dtype=np.int64)
        improved = _louvain_local_move(
            cur_indptr, cur_indices, cur_weights, cur_deg, two_m, gamma, comm, True, 40
        )
        if not improved:
            break
        comm_rel, n_comm = _relabel_contiguous_numba(comm)
        if n_comm == m:
            break
        for i in range(n0):
            orig_to_cur[i] = comm_rel[orig_to_cur[i]]
        cur_indptr, cur_indices, cur_weights, cur_self, cur_deg = _aggregate_graph_csr(
            cur_indptr, cur_indices, cur_weights, cur_self, comm_rel, n_comm
        )

    final_lab, _ = _relabel_contiguous_numba(orig_to_cur)
    return final_lab


@njit(cache=True)
def _leiden_refine_within_coarse(
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    degrees: np.ndarray,
    two_m: float,
    gamma: float,
    coarse: np.ndarray,
    n_coarse: int,
    randomize: bool,
) -> tuple[np.ndarray, int]:
    """Traag et al. (2019) connected refinement phase within each coarse community.

    Guarantees every refined community is internally connected: starts with singleton
    sub-communities inside each coarse community S and only merges sub-community u into
    another sub-community c inside S that u has an edge to and that yields strictly
    non-negative modularity gain while keeping every sub-community well-connected.
    """
    n = len(indptr) - 1
    inv_2m = 1.0 / two_m

    # Group nodes by coarse community
    counts = np.zeros(n_coarse, dtype=np.int64)
    for u in range(n):
        counts[coarse[u]] += 1
    ptr = np.zeros(n_coarse + 1, dtype=np.int64)
    for c in range(n_coarse):
        ptr[c + 1] = ptr[c] + counts[c]
    members = np.empty(n, dtype=np.int64)
    fill = ptr[:-1].copy()
    for u in range(n):
        c = coarse[u]
        members[fill[c]] = u
        fill[c] += 1

    # Initially every node is its own refined sub-community
    ref = np.arange(n, dtype=np.int64)
    ref_tot = degrees.copy()
    ref_size = np.ones(n, dtype=np.int64)

    # Precompute coarse community total degrees
    coarse_tot = np.zeros(n_coarse, dtype=np.float64)
    for u in range(n):
        coarse_tot[coarse[u]] += degrees[u]

    # Cut weight between node u and coarse[u] \ {u}
    k_in_coarse = np.zeros(n, dtype=np.float64)
    for u in range(n):
        cu = coarse[u]
        s = 0.0
        for e in range(indptr[u], indptr[u + 1]):
            if coarse[indices[e]] == cu:
                s += weights[e]
        k_in_coarse[u] = s

    # Well-connectedness threshold criterion (Traag et al. 2019 Eq. 5-6 adapted to modularity)
    nb_w = np.zeros(n, dtype=np.float64)
    touched = np.empty(n, dtype=np.int64)
    # Track cut weight from sub-community r to rest of its coarse community S \ r
    ref_cut_coarse = k_in_coarse.copy()

    for sc in range(n_coarse):
        start = ptr[sc]
        end = ptr[sc + 1]
        sub_len = end - start
        if sub_len <= 1:
            continue
        sub_nodes = members[start:end].copy()
        if randomize:
            _fisher_yates(sub_nodes)
        tot_sc = coarse_tot[sc]

        for idx_s in range(sub_len):
            u = sub_nodes[idx_s]
            # Only consider merging singleton sub-communities (Traag et al. 2019)
            if ref[u] != u or ref_size[u] != 1:
                continue
            du = degrees[u]
            # Check u is well-connected to coarse community sc
            if k_in_coarse[u] < gamma * du * (tot_sc - du) * inv_2m - 1e-12:
                continue

            nt = 0
            for e in range(indptr[u], indptr[u + 1]):
                v = indices[e]
                if coarse[v] != sc:
                    continue
                rv = ref[v]
                if rv == u:
                    continue
                if nb_w[rv] == 0.0:
                    touched[nt] = rv
                    nt += 1
                nb_w[rv] += weights[e]

            best_r = u
            best_gain = 0.0
            for t in range(nt):
                r = touched[t]
                kw = nb_w[r]
                nb_w[r] = 0.0
                vol_r = ref_tot[r]
                # Require target sub-community r is well-connected to sc \ r
                if ref_cut_coarse[r] < gamma * vol_r * (tot_sc - vol_r) * inv_2m - 1e-12:
                    continue
                gain = kw - gamma * du * vol_r * inv_2m
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_r = r

            if best_r != u:
                # Re-accumulate exact edge weight between u and best_r
                kw_best = 0.0
                for e in range(indptr[u], indptr[u + 1]):
                    v = indices[e]
                    if coarse[v] == sc and ref[v] == best_r:
                        kw_best += weights[e]
                ref[u] = best_r
                ref_tot[best_r] += du
                ref_size[best_r] += 1
                ref_cut_coarse[best_r] = ref_cut_coarse[best_r] + k_in_coarse[u] - 2.0 * kw_best
                ref_tot[u] = 0.0
                ref_size[u] = 0

    return _relabel_contiguous_numba(ref)


@njit(cache=True)
def leiden_modularity_csr(
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    gamma: float,
    randomize: bool,
    seed: int,
) -> np.ndarray:
    """Traag et al. (2019) Leiden modularity optimization with connected refinement.

    Every returned community is guaranteed to be internally connected in the original graph.
    """
    np.random.seed(seed)
    n0 = len(indptr) - 1
    if n0 <= 1:
        return np.zeros(n0, dtype=np.int64)

    cur_indptr = indptr
    cur_indices = indices
    cur_weights = weights
    cur_self = np.zeros(n0, dtype=np.float64)
    cur_deg = np.zeros(n0, dtype=np.float64)
    two_m = 0.0
    for u in range(n0):
        d = 0.0
        for e in range(cur_indptr[u], cur_indptr[u + 1]):
            d += cur_weights[e]
        cur_deg[u] = d
        two_m += d

    if two_m <= 0.0:
        return np.arange(n0, dtype=np.int64)

    orig_to_cur = np.arange(n0, dtype=np.int64)
    m = len(cur_indptr) - 1
    comm = np.arange(m, dtype=np.int64)

    for _ in range(30):
        m = len(cur_indptr) - 1
        improved = _louvain_local_move(
            cur_indptr, cur_indices, cur_weights, cur_deg, two_m, gamma, comm, randomize, 40
        )
        comm_rel, n_coarse = _relabel_contiguous_numba(comm)
        if n_coarse == m and not improved:
            break
        # Refine coarse communities into guaranteed connected sub-communities
        ref_rel, n_ref = _leiden_refine_within_coarse(
            cur_indptr,
            cur_indices,
            cur_weights,
            cur_deg,
            two_m,
            gamma,
            comm_rel,
            n_coarse,
            randomize,
        )
        if n_ref == m:
            # No refinement merges occurred: commit final coarse partition only if connected
            # (since n_ref == m means every singleton stayed separate inside each coarse comm,
            # keeping ref_rel guarantees exact connectedness if we stop)
            if not improved:
                break
            # Check if coarse differs from singletons; if moving alone happened without merging
            # stop with refined partition so connectedness always holds.
            break

        for i in range(n0):
            orig_to_cur[i] = ref_rel[orig_to_cur[i]]

        # Carry forward coarse membership for each new super-node (Traag et al. 2019)
        next_comm = np.empty(n_ref, dtype=np.int64)
        for u in range(m):
            next_comm[ref_rel[u]] = comm_rel[u]

        cur_indptr, cur_indices, cur_weights, cur_self, cur_deg = _aggregate_graph_csr(
            cur_indptr, cur_indices, cur_weights, cur_self, ref_rel, n_ref
        )
        comm, _ = _relabel_contiguous_numba(next_comm)

    final_lab, _ = _relabel_contiguous_numba(orig_to_cur)
    return final_lab


@njit(cache=True)
def _h_log2(x: float) -> float:
    if x <= 1e-15:
        return 0.0
    return x * math.log2(x)


@njit(cache=True)
def _map_equation_local_move(
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    self_w: np.ndarray,
    degrees: np.ndarray,
    comm: np.ndarray,
    max_sweeps: int,
) -> bool:
    """Greedy minimization of the 2-level Map Equation objective F(M).

    L(M) = [F(M) - sum_u d_u log2(d_u)] / (2m) + log2(2m), where
      F(M) = h(Q) - 2 * sum_c h(q_c) + sum_c h(q_c + p_c)
      q_c = cut weight leaving module c, p_c = sum_{u in c} d_u, Q = sum_c q_c.
    Works accurately on both original graphs (self_w = 0) and aggregated graphs
    (where self_w[u] stores twice the internal edge weight inside super-node u).
    """
    n = len(indptr) - 1
    p_vol = np.zeros(n, dtype=np.float64)
    cut = np.zeros(n, dtype=np.float64)
    for u in range(n):
        c = comm[u]
        p_vol[c] += degrees[u]
        cut[c] += degrees[u] - self_w[u]
        for e in range(indptr[u], indptr[u + 1]):
            if comm[indices[e]] == c:
                cut[c] -= weights[e]

    Q = 0.0
    for c in range(n):
        if cut[c] < 0.0:
            cut[c] = 0.0
        Q += cut[c]

    order = np.arange(n, dtype=np.int64)
    nb_w = np.zeros(n, dtype=np.float64)
    touched = np.empty(n, dtype=np.int64)
    improved_any = False

    for _ in range(max_sweeps):
        _fisher_yates(order)
        moved = False
        for idx_o in range(n):
            u = order[idx_o]
            cu = comm[u]
            du = degrees[u]
            ext_u = du - self_w[u]

            nt = 0
            for e in range(indptr[u], indptr[u + 1]):
                cv = comm[indices[e]]
                if nb_w[cv] == 0.0:
                    touched[nt] = cv
                    nt += 1
                nb_w[cv] += weights[e]

            k_in_old = nb_w[cu]
            old_cut_u = cut[cu]
            old_vol_u = p_vol[cu]
            new_cut_old = old_cut_u - ext_u + 2.0 * k_in_old
            if new_cut_old < 0.0:
                new_cut_old = 0.0
            new_vol_old = old_vol_u - du
            if new_vol_old < 0.0:
                new_vol_old = 0.0
            dQ_leave = new_cut_old - old_cut_u
            d_old_term = (
                -2.0 * _h_log2(new_cut_old) + _h_log2(new_cut_old + new_vol_old)
            ) - (
                -2.0 * _h_log2(old_cut_u) + _h_log2(old_cut_u + old_vol_u)
            )

            best_c = cu
            best_dF = 0.0
            best_kw = 0.0

            for t in range(nt):
                c = touched[t]
                kw = nb_w[c]
                nb_w[c] = 0.0
                if c == cu:
                    continue
                old_cut_c = cut[c]
                old_vol_c = p_vol[c]
                new_cut_c = old_cut_c + ext_u - 2.0 * kw
                if new_cut_c < 0.0:
                    new_cut_c = 0.0
                new_vol_c = old_vol_c + du
                dQ = dQ_leave + (new_cut_c - old_cut_c)
                new_Q = Q + dQ
                if new_Q < 0.0:
                    new_Q = 0.0
                d_new_term = (
                    -2.0 * _h_log2(new_cut_c) + _h_log2(new_cut_c + new_vol_c)
                ) - (
                    -2.0 * _h_log2(old_cut_c) + _h_log2(old_cut_c + old_vol_c)
                )
                dF = (_h_log2(new_Q) - _h_log2(Q)) + d_old_term + d_new_term
                if dF < best_dF - 1e-12:
                    best_dF = dF
                    best_c = c
                    best_kw = kw

            if best_c != cu:
                new_cut_c = cut[best_c] + ext_u - 2.0 * best_kw
                if new_cut_c < 0.0:
                    new_cut_c = 0.0
                Q = Q + dQ_leave + (new_cut_c - cut[best_c])
                if Q < 0.0:
                    Q = 0.0
                cut[cu] = new_cut_old
                p_vol[cu] = new_vol_old
                cut[best_c] = new_cut_c
                p_vol[best_c] += du
                comm[u] = best_c
                moved = True
                improved_any = True
        if not moved:
            break
    return improved_any


@njit(cache=True)
def map_equation_csr(
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    hierarchical: bool,
    seed: int,
) -> np.ndarray:
    """2-level Map Equation optimizer (`hierarchical=False`: flat; `True`: multi-level)."""
    np.random.seed(seed)
    n0 = len(indptr) - 1
    if n0 <= 1:
        return np.zeros(n0, dtype=np.int64)

    cur_indptr = indptr
    cur_indices = indices
    cur_weights = weights
    cur_self = np.zeros(n0, dtype=np.float64)
    cur_deg = np.zeros(n0, dtype=np.float64)
    two_m = 0.0
    for u in range(n0):
        d = 0.0
        for e in range(cur_indptr[u], cur_indptr[u + 1]):
            d += cur_weights[e]
        cur_deg[u] = d
        two_m += d

    if two_m <= 0.0:
        return np.arange(n0, dtype=np.int64)

    if not hierarchical:
        comm = np.arange(n0, dtype=np.int64)
        _map_equation_local_move(
            cur_indptr, cur_indices, cur_weights, cur_self, cur_deg, comm, 40
        )
        final_lab, _ = _relabel_contiguous_numba(comm)
        return final_lab

    orig_to_cur = np.arange(n0, dtype=np.int64)
    for _ in range(30):
        m = len(cur_indptr) - 1
        comm = np.arange(m, dtype=np.int64)
        improved = _map_equation_local_move(
            cur_indptr, cur_indices, cur_weights, cur_self, cur_deg, comm, 40
        )
        if not improved:
            break
        comm_rel, n_comm = _relabel_contiguous_numba(comm)
        if n_comm == m:
            break
        for i in range(n0):
            orig_to_cur[i] = comm_rel[orig_to_cur[i]]
        cur_indptr, cur_indices, cur_weights, cur_self, cur_deg = _aggregate_graph_csr(
            cur_indptr, cur_indices, cur_weights, cur_self, comm_rel, n_comm
        )

    final_lab, _ = _relabel_contiguous_numba(orig_to_cur)
    return final_lab


@njit(cache=True)
def lpa_csr(
    indptr: np.ndarray,
    indices: np.ndarray,
    seed: int,
    max_iter: int = 50,
) -> np.ndarray:
    """Asynchronous Label Propagation (Raghavan et al., 2007) with random tie-breaking."""
    np.random.seed(seed)
    n = len(indptr) - 1
    lab = np.arange(n, dtype=np.int64)
    order = np.arange(n, dtype=np.int64)
    counts = np.zeros(n, dtype=np.int64)
    touched = np.empty(n, dtype=np.int64)

    for _ in range(max_iter):
        _fisher_yates(order)
        changed = False
        for idx_o in range(n):
            u = order[idx_o]
            start = indptr[u]
            end = indptr[u + 1]
            if start == end:
                continue
            nt = 0
            best_cnt = 0
            for e in range(start, end):
                lv = lab[indices[e]]
                if counts[lv] == 0:
                    touched[nt] = lv
                    nt += 1
                counts[lv] += 1
                if counts[lv] > best_cnt:
                    best_cnt = counts[lv]

            # Keep current label if tied for maximum (reduces collapse), else pick random tie
            cur_l = lab[u]
            if counts[cur_l] == best_cnt:
                best_l = cur_l
            else:
                n_ties = 0
                best_l = cur_l
                for t in range(nt):
                    lv = touched[t]
                    if counts[lv] == best_cnt:
                        n_ties += 1
                        if np.random.randint(0, n_ties) == 0:
                            best_l = lv
                lab[u] = best_l
                changed = True

            for t in range(nt):
                counts[touched[t]] = 0
        if not changed:
            break
    final_lab, _ = _relabel_contiguous_numba(lab)
    return final_lab


@njit(cache=True)
def degree_ordered_lpa_csr(
    indptr: np.ndarray,
    indices: np.ndarray,
    seed: int,
    max_iter: int = 50,
) -> np.ndarray:
    """Degree-Ordered Asynchronous Label Propagation (ascending degree order)."""
    np.random.seed(seed)
    n = len(indptr) - 1
    degs = np.empty(n, dtype=np.int64)
    for u in range(n):
        degs[u] = indptr[u + 1] - indptr[u]
    # Sort ascending by degree with random initial permutation to break degree ties
    order = np.arange(n, dtype=np.int64)
    _fisher_yates(order)
    order_degs = degs[order]
    sort_idx = np.argsort(order_degs, kind="mergesort")
    order = order[sort_idx]

    lab = np.arange(n, dtype=np.int64)
    counts = np.zeros(n, dtype=np.int64)
    touched = np.empty(n, dtype=np.int64)

    for _ in range(max_iter):
        changed = False
        for idx_o in range(n):
            u = order[idx_o]
            start = indptr[u]
            end = indptr[u + 1]
            if start == end:
                continue
            nt = 0
            best_cnt = 0
            for e in range(start, end):
                lv = lab[indices[e]]
                if counts[lv] == 0:
                    touched[nt] = lv
                    nt += 1
                counts[lv] += 1
                if counts[lv] > best_cnt:
                    best_cnt = counts[lv]

            cur_l = lab[u]
            if counts[cur_l] == best_cnt:
                best_l = cur_l
            else:
                n_ties = 0
                best_l = cur_l
                for t in range(nt):
                    lv = touched[t]
                    if counts[lv] == best_cnt:
                        n_ties += 1
                        if np.random.randint(0, n_ties) == 0:
                            best_l = lv
                lab[u] = best_l
                changed = True

            for t in range(nt):
                counts[touched[t]] = 0
        if not changed:
            break
    final_lab, _ = _relabel_contiguous_numba(lab)
    return final_lab


def modularity_from_labels(G: nx.Graph, nodes: list[int], labels: np.ndarray, gamma: float = 1.0) -> float:
    comms: dict[int, set[int]] = {}
    for u, c in zip(nodes, labels):
        comms.setdefault(int(c), set()).add(u)
    return float(nx.community.modularity(G, list(comms.values()), resolution=gamma))


def map_equation_codelength(
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Exact undirected 2-level Map Equation codelength L(M) in bits per step."""
    n = len(indptr) - 1
    deg = np.zeros(n, dtype=np.float64)
    for u in range(n):
        deg[u] = float(np.sum(weights[indptr[u] : indptr[u + 1]]))
    two_m = float(np.sum(deg))
    if two_m <= 0.0:
        return 0.0
    _, inv = np.unique(labels, return_inverse=True)
    K = int(inv.max()) + 1
    p_vol = np.zeros(K, dtype=np.float64)
    cut = np.zeros(K, dtype=np.float64)
    for u in range(n):
        cu = int(inv[u])
        p_vol[cu] += deg[u]
        for e in range(indptr[u], indptr[u + 1]):
            if int(inv[indices[e]]) != cu:
                cut[cu] += weights[e]

    def h(x: float) -> float:
        return x * math.log2(x) if x > 1e-15 else 0.0

    q = float(np.sum(cut)) / two_m
    term_q = h(q)
    term_exit = -2.0 * sum(h(float(cut[c]) / two_m) for c in range(K))
    term_mod = sum(h(float(cut[c] + p_vol[c]) / two_m) for c in range(K))
    term_node = -sum(h(float(deg[u]) / two_m) for u in range(n))
    return float(term_q + term_exit + term_mod + term_node)


def verify_algos(data_dir: str | Path | None = None) -> None:
    """Verify Louvain modularity vs NetworkX, Leiden connectedness, and Map Eq. codelength."""
    G_gcc, _ = load_email_eu_core(data_dir)
    nodes, indptr, indices, weights, _ = graph_to_csr(G_gcc)
    n = len(nodes)
    print(f"Loaded email-Eu-core GCC: N={n}, E={G_gcc.number_of_edges()}")

    # 1. Louvain modularity vs NetworkX
    for gamma in (1.0, 2.0):
        lab_louv = louvain_modularity_csr(indptr, indices, weights, gamma, seed=42)
        q_ours = modularity_from_labels(G_gcc, nodes, lab_louv, gamma=gamma)
        nx_comms = list(nx.community.louvain_communities(G_gcc, resolution=gamma, seed=42))
        q_nx = float(nx.community.modularity(G_gcc, nx_comms, resolution=gamma))
        diff = abs(q_ours - q_nx)
        assert diff < 0.03, f"Louvain modularity mismatch at gamma={gamma}: {q_ours} vs {q_nx}"
        print(
            f"  [OK] Louvain gamma={gamma:.1f}: k={len(np.unique(lab_louv))}, "
            f"Q={q_ours:.4f} (nx={q_nx:.4f}, |diff|={diff:.4f})"
        )

    # 2. Leiden connectedness guarantee across resolutions
    for gamma in (0.5, 1.0, 2.0, 4.0):
        for randomize in (False, True):
            lab_leid = leiden_modularity_csr(indptr, indices, weights, gamma, randomize, seed=42)
            comms: dict[int, list[int]] = {}
            for u, c in zip(nodes, lab_leid):
                comms.setdefault(int(c), []).append(u)
            disconnected = sum(
                1 for members in comms.values() if not nx.is_connected(G_gcc.subgraph(members))
            )
            assert disconnected == 0, (
                f"Leiden produced {disconnected} disconnected comms at gamma={gamma}, rand={randomize}"
            )
            q_leid = modularity_from_labels(G_gcc, nodes, lab_leid, gamma=gamma)
            print(
                f"  [OK] Leiden gamma={gamma:.1f} rand={str(randomize):5s}: "
                f"k={len(comms):3d}, Q={q_leid:.4f}, disconnected=0"
            )

    # 3. Map Equation codelength strictly improves over 1-cluster and singleton partitions
    L_one = map_equation_codelength(indptr, indices, weights, np.zeros(n, dtype=np.int64))
    L_single = map_equation_codelength(indptr, indices, weights, np.arange(n, dtype=np.int64))
    for hier in (False, True):
        lab_me = map_equation_csr(indptr, indices, weights, hier, seed=42)
        L_me = map_equation_codelength(indptr, indices, weights, lab_me)
        k_me = len(np.unique(lab_me))
        assert L_me < L_one and L_me < L_single, (
            f"MapEq (hier={hier}) failed to improve codelength: {L_me} vs {L_one}, {L_single}"
        )
        print(
            f"  [OK] MapEq hier={str(hier):5s}: k={k_me:3d}, "
            f"L={L_me:.4f} bits (1-comm={L_one:.4f}, single={L_single:.4f})"
        )

    # 4. Smoke test LPA & Degree-Ordered LPA
    lab_lpa = lpa_csr(indptr, indices, seed=42)
    lab_dlpa = degree_ordered_lpa_csr(indptr, indices, seed=42)
    print(f"  [OK] LPA k={len(np.unique(lab_lpa))}, DegOrdLPA k={len(np.unique(lab_dlpa))}")


if __name__ == "__main__":
    verify_algos()
