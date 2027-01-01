# CertVec

Reference C++20 implementation, PostgreSQL 17 native connector, 26-suite adversarial verification harness, exact rational table verifier, self-contained build-and-audit reproduction script, and supplementary mathematical proof appendix for *CertVec: Risk-Bounded Out-of-Core Search and Recall Auditing for Filtered Multi-Vector Data*.

## Contents

- `src/`: Core C++20 runtime (`pm_certvec_core.cpp`, `pm_certvec.h`, `pm_kernels.hpp`, `pm_s3fifo_cache.hpp`, `pm_io_backend.hpp`, `pm_exact_sign.hpp`, `pm_quantize.hpp`, `beta_quantiles_gen.hpp`), segment builder (`certvec_builder_v5.cpp`), PostgreSQL 17 connector (`pg_certvec_v2.c`, `pg_certvec--1.0.sql`, `pg_certvec_v2.control`, using `split_lambda = 0.2`), portable `Makefile`, and 26-suite adversarial verification suite (`test_certvec.cpp`).
- `scripts/fetch_croaring.sh`: Downloads the CRoaring v4.1.0 C amalgamation into `src/third_party/CRoaring`.
- `scripts/verify_excess_rational.py`: Arbitrary-precision rational verifier checking all 253,952 binary16 keys of `EntityExcessTable`.
- `scripts/repro_audit_demo.py`: Self-contained end-to-end pipeline demonstrating `certvec_builder_v5` binary inputs (FP16 token vectors, token counts, centroid IDs, FP32 centroids, and Mezzadri-QR Haar orthogonal rotations `P_f`), building a split index, and running certified `m=1` detection, `m=2` count-producing heap vs. decision-only `a_{k-m+1}` anchor auditing, and `All-k` repair against exact FP64 MaxSim ground truth.
- `proofs-appendix.pdf`: Complete line-by-line formal proofs (Appendices A–G, including the decision-only `(k-m+1)`-th anchor proof) and finite-precision soundness constants.

## Build & Verify

```bash
bash scripts/fetch_croaring.sh
make -C src all test verify-36m verify-rational
python3 scripts/repro_audit_demo.py
```

Optional PostgreSQL 17 connector:

```bash
make -C src pg-ext PG_CONFIG=/path/to/pg_config
```
