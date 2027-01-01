#!/usr/bin/env python3
"""Exact rational (fractions.Fraction) audit of C++ production EntityExcessTable.

Verifies EVERY ONE of the 31,744 finite non-negative binary16 keys dumped directly from
production `pm_certvec::EntityExcessTable` (built by `test_certvec --dump-excess-table`)
for d=128 (a=63) and d=64 (a=31) across p in {0.001, 0.004, 0.01, 0.04} using exact
integer binomial rational arithmetic (zero floating-point approximation in the proof!):

  1. t_j = j / G > t_min(d) strictly (exact rational comparison)
  2. eta * E_d_exact(t_j) <= b_star * p  (exact rational inequality)
  3. Fraction.from_float(pen_f16[b]) >= eta * (t_j + 256 * 2^-24)  (exact upward rounding)
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import math
import os
import struct
import subprocess
import tempfile


def exact_stop_loss_beta_sym(a: int, j: int, G: int) -> Fraction:
    """Exact rational E_d(j / G) = E[(Z_d - j/G)_+] for integer a = (d-2)/2.

    Let X = (1 + Z_d)/2 ~ Beta(a, a) and x = (1 + t)/2 = (G + j) / (2G).
    For integer a >= 1:
      Pr[Beta(a, a) > x] = sum_{i=0}^{a-1} C(2a-1, i) * x^i * (1-x)^{2a-1-i},
      Pr[Beta(a+1, a) > x] = sum_{i=0}^{a} C(2a, i) * x^i * (1-x)^{2a-i},
      E[(Z_d - t)_+] = Pr[Beta(a+1, a) > x] - 2*x * Pr[Beta(a, a) > x].
    """
    if j >= G:
        return Fraction(0)
    M = 2 * G
    u = G + j
    v = M - u  # G - j

    def tail_mass(n: int, k_terms: int) -> int:
        # Returns numerator over M^n
        s = 0
        u_pow = 1
        v_pows = [1] * (n + 1)
        for p in range(1, n + 1):
            v_pows[p] = v_pows[p - 1] * v
        for i in range(k_terms):
            s += math.comb(n, i) * u_pow * v_pows[n - i]
            u_pow *= u
        return s

    num1 = tail_mass(2 * a, a + 1)             # over M^(2a)
    num2 = tail_mass(2 * a - 1, a)             # over M^(2a-1)
    # E = num1 / M^(2a) - (2*u / M) * (num2 / M^(2a-1)) = (num1 - 2*u*num2) / M^(2a)
    # Wait: 2*x = 2*(u/M) = u / G, so 2*x * (num2 / M^(2a-1)) = (2*u*num2) / M^(2a)!
    # Check at a=1, j=0 (u=G, v=G, M=2G):
    #   num1 = C(2,0)G^2 + C(2,1)G^2 = 3 G^2; num2 = C(1,0)G = G;
    #   num1 - 2*G*G = G^2; over (2G)^2 = 4G^2 => 1/4. EXACT!
    # Check at a=1, t=j/G (u=G+j, v=G-j):
    #   num1 = (G-j)^2 + 2(G+j)(G-j) = (G-j)(3G+j); num2 = G-j;
    #   num1 - 2(G+j)(G-j) = (G-j)^2; over 4G^2 = (1-t)^2 / 4. EXACT!
    diff = num1 - 2 * u * num2
    assert diff >= 0, f"Negative exact stop-loss at a={a}, j={j}, G={G}"
    return Fraction(diff, M ** (2 * a))


def audit_one_dump(bin_path: str) -> dict:
    with open(bin_path, "rb") as f:
        hdr_u = struct.unpack("<4Q", f.read(32))
        hdr_d = struct.unpack("<4d", f.read(32))
        dim, G, n_fp16, _n_fp32 = hdr_u
        p_val, eta_ref, b_star, t_min = hdr_d
        j_arr = struct.unpack(f"<{n_fp16}H", f.read(2 * n_fp16))
        pen_arr = struct.unpack(f"<{n_fp16}d", f.read(8 * n_fp16))

    assert dim % 2 == 0 and dim >= 4, f"Expected even dim >= 4, got {dim}"
    a = (dim - 2) // 2
    p_frac = Fraction.from_float(p_val)
    b_frac = Fraction.from_float(b_star)
    rhs = b_frac * p_frac
    t_min_frac = Fraction.from_float(t_min)
    u32_256 = Fraction(256, 1 << 24)  # exact 256 * 2^-24

    # Cache exact rational E_d(j/G) for only the distinct j values emitted by C++ (~100-400 unique j per table!)
    unique_js = sorted(set(j_arr))
    e_cache: dict[int, Fraction] = {}
    for j in unique_js:
        e_cache[j] = exact_stop_loss_beta_sym(a, j, G)

    viol_tmin = 0
    viol_stoploss = 0
    viol_pen = 0
    max_ratio = 0.0

    for b in range(n_fp16):
        eta_f = struct.unpack("<e", struct.pack("<H", b))[0]
        eta = Fraction.from_float(eta_f)
        j = j_arr[b]
        t_frac = Fraction(j, G)
        if not (t_frac > t_min_frac):
            viol_tmin += 1
        lhs = eta * e_cache[j]
        if lhs > rhs:
            viol_stoploss += 1
        elif rhs > 0:
            r = float(lhs / rhs)
            if r > max_ratio:
                max_ratio = r
        pen_exact_req = eta * (t_frac + u32_256)
        if Fraction.from_float(pen_arr[b]) < pen_exact_req:
            viol_pen += 1

    assert viol_tmin == 0, f"t_min violations: {viol_tmin}"
    assert viol_stoploss == 0, f"Exact rational stop-loss violations: {viol_stoploss}"
    assert viol_pen == 0, f"Upward penalty rounding violations: {viol_pen}"

    return {
        "d": dim,
        "p": p_val,
        "eta_ref": eta_ref,
        "b_star": b_star,
        "n_keys": n_fp16,
        "unique_j": len(unique_js),
        "max_lhs_over_rhs": max_ratio,
        "viol_tmin": viol_tmin,
        "viol_stoploss": viol_stoploss,
        "viol_pen": viol_pen,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-bin", required=True, help="Path to compiled test_certvec binary")
    args = ap.parse_args()

    # Audit LoTTE (rho_med=0.9855), MS MARCO 228GB (rho_med=1.0114), and d=64 across all standard p budgets
    cases = [
        (128, 0.001, 0.5 * 0.9855),   # LoTTE All-10, lam=0.2
        (128, 0.004, 0.5 * 0.9855),   # LoTTE All-10, lam=0.8
        (128, 0.01,  0.5 * 0.9855),   # LoTTE ExpRec, lam=0.2
        (128, 0.04,  0.5 * 0.9855),   # LoTTE ExpRec, lam=0.8
        (128, 0.001, 0.5 * 1.0114),   # MS MARCO 228GB All-10, lam=0.2
        (128, 0.004, 0.5 * 1.0114),   # MS MARCO 228GB All-10, lam=0.8
        (64,  0.001, 0.5),            # d=64 All-10, lam=0.2
        (64,  0.004, 0.5),            # d=64 All-10, lam=0.8
    ]
    total_keys = 0
    with tempfile.TemporaryDirectory() as td:
        for idx, (dim, p_val, eta_ref) in enumerate(cases):
            out_bin = os.path.join(td, f"tbl_{idx}.bin")
            subprocess.run(
                [args.test_bin, "--dump-excess-table", str(dim), repr(p_val), repr(eta_ref), out_bin],
                check=True,
            )
            res = audit_one_dump(out_bin)
            total_keys += res["n_keys"]
            print(
                f"[PASS-RATIONAL] d={res['d']} p={res['p']:.4f} eta_ref={res['eta_ref']:.4f} "
                f"b*={res['b_star']:.6f} keys={res['n_keys']} unique_j={res['unique_j']} "
                f"max(lhs/rhs)={res['max_lhs_over_rhs']:.8f} viol=(0,0,0)"
            )
    print(f"\nALL {total_keys:,} PRODUCTION C++ FP16 KEYS ACROSS {len(cases)} TABLES VERIFIED BY EXACT RATIONAL ARITHMETIC (0 VIOLATIONS)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
