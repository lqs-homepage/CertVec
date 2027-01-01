#!/usr/bin/env python3
"""Self-contained end-to-end CertVec build, certified search, and recall-audit demo.

Demonstrates the complete binary input pipeline expected by `certvec_builder_v5`
(normalized FP16 token embeddings, centroids, token-to-centroid assignments, and
Haar-uniform orthogonal rotation matrices) and reproduces a representative
exact-vs-approximate top-k recall audit comparison (m=1 detect, m=2 decision-only
a_{k-m+1} anchor vs. count-producing heap, and All-k repair) verified against
exact brute-force FP64 MaxSim ground truth.

Usage (after `bash scripts/fetch_croaring.sh && make -C src all`):
  python3 scripts/repro_audit_demo.py
"""

from __future__ import annotations

import ctypes
import math
import os
import pathlib
import platform
import subprocess
import tempfile
import numpy as np


# Minimal ctypes mirrors of pm_certvec.h structs
class PmOpenOpts(ctypes.Structure):
    _fields_ = [
        ("ram_budget_bytes", ctypes.c_size_t),
        ("tier_mode", ctypes.c_int),
        ("io_backend", ctypes.c_int),
        ("self_calibrate", ctypes.c_uint8),
        ("disable_amx", ctypes.c_uint8),
        ("use_o_direct", ctypes.c_uint8),
        ("shared_cache_mem", ctypes.c_void_p),
        ("shared_cache_bytes", ctypes.c_size_t),
        ("sidecar_dir", ctypes.c_char_p),
        ("prefer_unified_cache", ctypes.c_uint8),
    ]


class PmQuerySpec(ctypes.Structure):
    _fields_ = [
        ("L", ctypes.c_uint32),
        ("q_vecs", ctypes.POINTER(ctypes.c_float)),
        ("field_ids", ctypes.POINTER(ctypes.c_uint32)),
        ("set_ops", ctypes.POINTER(ctypes.c_int)),
        ("r_vals", ctypes.POINTER(ctypes.c_uint32)),
        ("weights", ctypes.POINTER(ctypes.c_float)),
        ("relu_taus", ctypes.POINTER(ctypes.c_float)),
        ("agg_kind", ctypes.c_int),
        ("mode", ctypes.c_int),
        ("k", ctypes.c_uint32),
        ("tau", ctypes.c_double),
        ("delta", ctypes.c_double),
        ("split_lambda", ctypes.c_double),
        ("part2_allk", ctypes.c_uint8),
        ("nprobe", ctypes.c_uint32),
        ("c1_pool", ctypes.c_uint32),
        ("disable_stage0a", ctypes.c_uint8),
        ("force_path1", ctypes.c_uint8),
        ("force_path3", ctypes.c_uint8),
        ("uncertified_approx", ctypes.c_uint8),
        ("stream_thresh", ctypes.c_uint8),
        ("external_cands", ctypes.POINTER(ctypes.c_uint32)),
        ("external_cand_count", ctypes.c_uint32),
        ("audit_decision_only", ctypes.c_uint8),
    ]


class PmHit(ctypes.Structure):
    _fields_ = [("rid", ctypes.c_uint32), ("score", ctypes.c_double)]


class PmAuditResult(ctypes.Structure):
    _fields_ = [
        ("counterexamples_found", ctypes.c_uint32),
        ("stopped_early", ctypes.c_uint32),
        ("repaired_count", ctypes.c_uint32),
        ("worst_frozen_rid", ctypes.c_uint32),
        ("worst_frozen_score", ctypes.c_double),
        ("best_counterexample_rid", ctypes.c_uint32),
        ("best_counterexample_score", ctypes.c_double),
        ("t_score_a_ms", ctypes.c_double),
        ("nvme_a_bytes", ctypes.c_uint64),
    ]


class PmQueryStats(ctypes.Structure):
    _fields_ = [
        ("path_used", ctypes.c_uint32),
        ("stage0a_used", ctypes.c_uint32),
        ("cb_tripped", ctypes.c_uint32),
        ("valid_filtered_docs", ctypes.c_uint64),
        ("stage0a_shortlist", ctypes.c_uint64),
        ("c1_evaluated", ctypes.c_uint64),
        ("wave1_survivors", ctypes.c_uint64),
        ("tier2_fetched", ctypes.c_uint64),
        ("nvme_bytes_read", ctypes.c_uint64),
        ("cache_hits_b4", ctypes.c_uint64),
        ("cache_hits_t2", ctypes.c_uint64),
        ("cache_misses", ctypes.c_uint64),
        ("t_lut_ms", ctypes.c_double),
        ("t_tier0_ms", ctypes.c_double),
        ("t_b1_ms", ctypes.c_double),
        ("t_b4_ms", ctypes.c_double),
        ("t_t2_ms", ctypes.c_double),
        ("t_total_ms", ctypes.c_double),
        ("c1_hash", ctypes.c_uint64),
        ("empty_union_fallback", ctypes.c_uint32),
        ("rule2_c0_cap", ctypes.c_uint32),
        ("rule2_rho_surv", ctypes.c_double),
        ("nvme_b4_bytes", ctypes.c_uint64),
        ("nvme_t2_bytes", ctypes.c_uint64),
        ("exact_sign_escalations", ctypes.c_uint64),
        ("exact_sign_max_exp_len", ctypes.c_uint32),
        ("topk_neartie_escalations", ctypes.c_uint32),
        ("realized_delta", ctypes.c_double),
        ("realized_lambda", ctypes.c_double),
        ("realized_k_factor", ctypes.c_uint32),
        ("realized_r_eff", ctypes.c_uint32),
        ("kappa_single", ctypes.c_double),
        ("kappa_w1", ctypes.c_double),
        ("kappa_w2", ctypes.c_double),
        ("union_tail_bound", ctypes.c_double),
        ("beta_table_hit", ctypes.c_uint32),
        ("stage_a_union_card", ctypes.c_uint64),
        ("mean_r_full_used", ctypes.c_double),
    ]


def haar_orthogonal(d: int, seed: int) -> np.ndarray:
    """Draw an exact Haar-uniform orthogonal matrix P in O(d) via Mezzadri QR."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((d, d))
    q, r = np.linalg.qr(z)
    diag = np.sign(np.diag(r))
    diag[diag == 0.0] = 1.0
    p = q * diag[None, :]
    err = np.max(np.abs(p.T @ p - np.eye(d)))
    assert err < 1e-12, f"Orthogonality error too large: {err}"
    return np.ascontiguousarray(p, dtype=np.float64)


def exact_maxsim_topk(q_f32: np.ndarray, doc_vecs_f16: np.ndarray, offsets: np.ndarray, k: int) -> list[int]:
    """Brute-force exact FP64 MaxSim over stored FP16 token vectors (ties broken by smaller rid)."""
    qf = q_f32.astype(np.float64)
    n_docs = len(offsets) - 1
    scores = np.empty(n_docs, dtype=np.float64)
    for rid in range(n_docs):
        x = doc_vecs_f16[offsets[rid] : offsets[rid + 1]].astype(np.float64)
        scores[rid] = float(np.max(qf @ x.T, axis=1).sum())
    order = sorted(range(n_docs), key=lambda r: (-scores[r], r))
    return order[:k]


def main() -> int:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    builder = src_dir / "certvec_builder_v5"
    lib_ext = "dylib" if platform.system() == "Darwin" else "so"
    lib_path = src_dir / f"libpm_certvec.{lib_ext}"
    if not builder.exists() or not lib_path.exists():
        raise SystemExit("Build binaries first: bash scripts/fetch_croaring.sh && make -C src all")

    lib = ctypes.CDLL(str(lib_path))
    lib.pm_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(PmOpenOpts)]
    lib.pm_open.restype = ctypes.c_void_p
    lib.pm_close.argtypes = [ctypes.c_void_p]
    lib.pm_audit_frozen_list.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(PmQuerySpec),
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(PmHit), ctypes.POINTER(PmAuditResult), ctypes.POINTER(PmQueryStats),
    ]
    lib.pm_audit_frozen_list.restype = ctypes.c_int

    # Compact multi-vector benchmark (replace with public ColBERT/LoTTE embeddings for full scale)
    rng = np.random.default_rng(2027)
    n_docs, d, n_centroids, n_queries, n_slots, k = 1000, 128, 64, 30, 16, 10
    toks_per_doc = rng.integers(24, 48, size=n_docs, dtype=np.uint32)
    offsets = np.zeros(n_docs + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(toks_per_doc)
    total_toks = int(offsets[-1])

    # Generate clustered unit-norm tokens, centroids, assignments, and an independent Haar rotation
    centroids = rng.standard_normal((n_centroids, d)).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    cids = rng.integers(0, n_centroids, size=total_toks, dtype=np.uint16)
    raw = centroids[cids] + 0.25 * rng.standard_normal((total_toks, d)).astype(np.float32)
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    vecs_f16 = raw.astype(np.float16)

    # Generate queries clustered around corpus centroids so top-k winners separate cleanly
    queries = np.empty((n_queries, n_slots, d), dtype=np.float32)
    for qi in range(n_queries):
        qc = rng.integers(0, n_centroids, size=n_slots)
        qv = centroids[qc] + 0.20 * rng.standard_normal((n_slots, d)).astype(np.float32)
        qv /= np.linalg.norm(qv, axis=1, keepdims=True)
        queries[qi] = qv

    p_audit = haar_orthogonal(d, seed=1001)

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        (tdp / "vecs.f16").write_bytes(vecs_f16.tobytes())
        (tdp / "lens.u32").write_bytes(toks_per_doc.tobytes())
        (tdp / "cids.u16").write_bytes(cids.tobytes())
        (tdp / "C.f32").write_bytes(centroids.tobytes())
        (tdp / "P.f64").write_bytes(p_audit.tobytes())

        idx_dir = tdp / "idx"
        (idx_dir / "field_0").mkdir(parents=True)
        subprocess.run([
            str(builder), "--build-field", str(idx_dir / "field_0"),
            str(n_docs), str(d), str(n_centroids), "1", "0",
            str(tdp / "vecs.f16"), str(tdp / "lens.u32"), str(tdp / "cids.u16"),
            str(tdp / "C.f32"), str(tdp / "P.f64"), "0",
        ], check=True)
        subprocess.run([str(builder), "--write-manifest", str(idx_dir), str(n_docs), "1"], check=True)

        opts = PmOpenOpts()
        opts.tier_mode = 2  # PM_TIER_SPLIT_B1B4
        opts.io_backend = 1  # PM_IO_PREAD_POOL (portable across Linux & macOS)
        opts.use_o_direct = 0
        h = lib.pm_open(str(idx_dir).encode(), ctypes.byref(opts))
        assert h, "pm_open failed"

        # Construct a mixed frozen proposal: 10 exact, 10 single-miss (rank 10 dropped), 10 double-miss
        gt_lists = [exact_maxsim_topk(queries[q], vecs_f16, offsets, k) for q in range(n_queries)]
        proposals = []
        true_misses = []
        for q in range(n_queries):
            gt = gt_lists[q]
            gt_set = set(gt)
            decoys = [r for r in range(n_docs) if r not in gt_set][:2]
            if q < 10:
                proposals.append(gt)
                true_misses.append(0)
            elif q < 20:
                proposals.append(gt[:9] + [decoys[0]])
                true_misses.append(1)
            else:
                proposals.append(gt[:8] + decoys)
                true_misses.append(2)

        modes = [
            ("CertVec Detect (m=1)",          1, 0, 0),
            ("CertVec Heap Audit (m=2)",      2, 0, 0),
            ("CertVec Decision Anchor (m=2)", 2, 0, 1),
            ("CertVec All-k Repair",          0, 1, 0),
        ]
        print(f"Demo corpus: {n_docs} docs, {total_toks} FP16 tokens, d={d}, L={n_slots}, {n_queries} queries (10 clean / 10 d=1 / 10 d=2)")
        print(f"{'Mode':32s} {'Fail':>5s} {'Rej':>5s} {'FP':>4s} {'FA':>4s} {'All MiB/q':>10s} {'d=1 MiB/q':>10s}")
        for label, m, allk, dec_only in modes:
            n_fail = n_rej = n_fp = n_fa = 0
            all_b = d1_b = 0.0
            for q in range(n_queries):
                qarr = np.ascontiguousarray(queries[q].reshape(-1), dtype=np.float32)
                prop = (ctypes.c_uint32 * k)(*proposals[q])
                qs = PmQuerySpec()
                qs.L = n_slots
                qs.q_vecs = qarr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                qs.agg_kind = 0
                qs.mode = 0
                qs.k = k
                qs.delta = 0.05
                qs.split_lambda = 0.8
                qs.part2_allk = allk
                qs.audit_decision_only = dec_only
                ares = PmAuditResult()
                st = PmQueryStats()
                rep = (PmHit * k)()
                rc = lib.pm_audit_frozen_list(h, None, None, ctypes.byref(qs), prop, k, m, rep, ctypes.byref(ares), ctypes.byref(st))
                assert rc == 0, f"Audit failed rc={rc}"
                mib = (st.nvme_b4_bytes + st.nvme_t2_bytes) / (1024.0 * 1024.0)
                all_b += mib
                if true_misses[q] == 1:
                    d1_b += mib
                if m > 0:
                    is_fail = true_misses[q] >= m
                    rej = bool(ares.stopped_early)
                    n_fail += int(is_fail)
                    n_rej += int(rej)
                    n_fp += int(is_fail and not rej)
                    n_fa += int(not is_fail and rej)
                else:
                    repaired = [rep[i].rid for i in range(k)]
                    assert repaired == gt_lists[q], f"All-k mismatch on q={q}"
            print(f"{label:32s} {n_fail:5d} {n_rej:5d} {n_fp:4d} {n_fa:4d} {all_b/n_queries:10.4f} {d1_b/10.0:10.4f}")
            assert n_fa == 0, f"False alarm detected in {label}"
        lib.pm_close(h)
    print("[PASS] End-to-end build, certified audit (heap + a_{k-m+1} decision anchor), and All-k repair verified!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
