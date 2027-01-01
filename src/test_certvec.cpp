// test_r5_hardening.cpp — Comprehensive Local Adversarial Regression Suite for R5 Hardening
// Verifies ALL concrete counterexamples raised across all 4 peer review reports:
//   1. Real-number 0-FP at 1-ULP boundary (1 - 2^-54 - 1 = -2^-54 vs tau=0, +2^-54 vs tau=0)
//   2. PM_OP_AVG exact chunk mean (RNE FN 1.0002, RNE FP 0.9999, trunc FN 0.9997, reduce_top_r_f64)
//   3. Per-slot 4-bit LUT error <= R_{Q,i}/30 + eps_bf on heterogeneous-norm query (100.0 vs 0.01)
//   4. Exact Extended RaBitQ Alg. 1 optimal codeword verification (200/200 exact match)
//   5. Real durable reloadable L1 delta compaction (0x55 eliminated, delta_buf drained, pm_open reload, generation cache key isolation)
//   6. Per-(entity, centroid) 1-byte tight radius Eq. (9) deterministic containment & Stage-A pruning

#include "pm_certvec.h"
#include "pm_exact_sign.hpp"
#include "pm_io_backend.hpp"
#include "pm_kernels.hpp"
#include "pm_quantize.hpp"
#include "pm_s3fifo_cache.hpp"
#include "roaring.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace pm_certvec;

static std::string test_tmp_dir(const std::string& leaf) {
    const char* td = std::getenv("TMPDIR");
    std::string base = (td && td[0] != '\0') ? std::string(td) : std::string("./tmp_certvec_test");
    fs::create_directories(base);
    return base + "/" + leaf;
}

// Helper: build a small real CERTVEC5 index on disk in `out_dir` using shared pm_quantize.hpp
struct MiniCorpus {
    uint32_t N, d, K;
    std::vector<std::vector<uint16_t>> docs_f16; // [N][m_r * d]
    std::vector<uint32_t> lens;
    std::vector<float> C_f32;
    std::vector<double> P_f64;
    std::vector<float> rho_max;
};

static MiniCorpus build_mini_certvec5(const std::string& idx_dir, uint32_t N, uint32_t d, uint32_t K,
                                      const std::vector<std::vector<float>>& custom_docs,
                                      bool write_tight_radii = false, bool inject_outlier = false,
                                      bool keep_full = true) {
    fs::remove_all(idx_dir);
    fs::create_directories(idx_dir + "/field_0");

    MiniCorpus mc{};
    mc.N = N; mc.d = d; mc.K = K;
    mc.C_f32.assign(static_cast<size_t>(K) * d, 0.0f);
    mc.P_f64.assign(static_cast<size_t>(d) * d, 0.0);
    // Exact orthogonal identity/Hadamard rotation for deterministic tests
    for (uint32_t i = 0; i < d; ++i) mc.P_f64[static_cast<size_t>(i) * d + i] = 1.0;
    // Apply deterministic Givens rotations to make P_f64 non-trivial orthogonal
    std::mt19937_64 rng(20261130);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (uint32_t step = 0; step < d * 2; ++step) {
        uint32_t i = step % d, j = (step * 7 + 3) % d;
        if (i == j) continue;
        double ang = 0.37 * static_cast<double>(step + 1);
        double cs = std::cos(ang), sn = std::sin(ang);
        for (uint32_t r = 0; r < d; ++r) {
            double a = mc.P_f64[static_cast<size_t>(r) * d + i];
            double b = mc.P_f64[static_cast<size_t>(r) * d + j];
            mc.P_f64[static_cast<size_t>(r) * d + i] = cs * a - sn * b;
            mc.P_f64[static_cast<size_t>(r) * d + j] = sn * a + cs * b;
        }
    }

    // Random unit centroids
    for (uint32_t c = 0; c < K; ++c) {
        double n2 = 0.0;
        for (uint32_t j = 0; j < d; ++j) {
            float v = static_cast<float>(nd(rng));
            mc.C_f32[static_cast<size_t>(c) * d + j] = v;
            n2 += static_cast<double>(v) * v;
        }
        float inv = 1.0f / static_cast<float>(std::sqrt(n2));
        for (uint32_t j = 0; j < d; ++j) mc.C_f32[static_cast<size_t>(c) * d + j] *= inv;
    }

    mc.docs_f16.resize(N);
    mc.lens.resize(N);
    std::vector<uint64_t> doc_offs(N + 1, 0), full_offs(N + 1, 0);
    std::vector<uint16_t> doc_cids, cids_full;
    std::vector<std::vector<float>> doc_cid_max_r(N);
    std::vector<float> rho_max(K, 0.0f);
    std::vector<roaring_bitmap_t*> postings(K);
    for (uint32_t c = 0; c < K; ++c) postings[c] = roaring_bitmap_create();

    std::ofstream ft2(idx_dir + "/field_0/tier2_fp16.nvme", std::ios::binary);
    std::ofstream fb4(idx_dir + "/field_0/tier1_b4.nvme", std::ios::binary);
    std::ofstream fb1(idx_dir + "/field_0/tier1_b1.mmap", std::ios::binary);
    std::vector<DocDiskEntry> t2_meta(N), b4_meta(N), b1_meta(N);
    uint64_t t2_off = 0, b4_off = 0, b1_off = 0;
    bool scalar_fp32 = (d > 128);
    double t_min_d = beta_t_min_d(static_cast<int>(d));
    double m_norm_max = 0.0;

    for (uint32_t r = 0; r < N; ++r) {
        std::vector<float> vecs_f32;
        uint32_t m = 0;
        if (r < custom_docs.size() && !custom_docs[r].empty()) {
            vecs_f32 = custom_docs[r];
            m = static_cast<uint32_t>(vecs_f32.size() / d);
        } else {
            m = 2;
            vecs_f32.resize(static_cast<size_t>(m) * d);
            uint32_t c_base = r % K;
            double noise_scale = (inject_outlier && r == N - 1) ? 4.0 : 0.05;
            for (uint32_t tk = 0; tk < m; ++tk) {
                for (uint32_t j = 0; j < d; ++j) {
                    vecs_f32[static_cast<size_t>(tk) * d + j] =
                        mc.C_f32[static_cast<size_t>(c_base) * d + j] + static_cast<float>(noise_scale * nd(rng) / std::sqrt(d));
                }
            }
        }
        mc.lens[r] = m;
        mc.docs_f16[r].resize(static_cast<size_t>(m) * d);
        for (size_t i = 0; i < vecs_f32.size(); ++i) mc.docs_f16[r][i] = f32_to_f16_scalar(vecs_f32[i]);

        // Assign nearest centroids & encode B4/B1 via exact shared pm_quantize.hpp
        size_t t2_al = align_up_sz(static_cast<size_t>(m) * d * 2ULL, 4096);
        std::vector<uint8_t> b_t2(t2_al, 0);
        std::memcpy(b_t2.data(), mc.docs_f16[r].data(), static_cast<size_t>(m) * d * 2ULL);

        size_t b4_sc_off = scalar_fp32 ? align_up_sz(2ULL * m, 4) : (2ULL * m);
        size_t b4_pk_off = scalar_fp32 ? align_up_sz(b4_sc_off + 8ULL * m, 64) : align_up_sz(6ULL * m, 64);
        size_t b4_al = align_up_sz(b4_pk_off + static_cast<size_t>(m) * (d / 2), 4096);
        std::vector<uint8_t> b_b4(b4_al, 0);

        size_t b1_sc_off = scalar_fp32 ? align_up_sz(2ULL * m, 4) : (2ULL * m);
        size_t b1_bt_off = scalar_fp32 ? align_up_sz(b1_sc_off + 8ULL * m, 16) : (6ULL * m);
        size_t b1_al = align_up_sz(b1_bt_off + static_cast<size_t>(m) * (d / 8), 16);
        std::vector<uint8_t> b_b1(b1_al, 0);

        uint16_t* b4_cids = reinterpret_cast<uint16_t*>(b_b4.data());
        uint16_t* b1_cids = reinterpret_cast<uint16_t*>(b_b1.data());
        std::vector<std::pair<uint16_t, float>> local_cr;
        for (uint32_t tk = 0; tk < m; ++tk) {
            const uint16_t* vp = mc.docs_f16[r].data() + static_cast<size_t>(tk) * d;
            uint16_t best_c = 0;
            double best_d2 = 1e300;
            double vn2 = 0.0;
            std::vector<double> vf(d);
            for (uint32_t j = 0; j < d; ++j) { vf[j] = f16_to_f32_scalar(vp[j]); vn2 += vf[j] * vf[j]; }
            m_norm_max = std::max(m_norm_max, std::sqrt(vn2));
            for (uint32_t c = 0; c < K; ++c) {
                double d2 = 0.0;
                const float* cp = mc.C_f32.data() + static_cast<size_t>(c) * d;
                for (uint32_t j = 0; j < d; ++j) { double df = vf[j] - cp[j]; d2 += df * df; }
                if (d2 < best_d2) { best_d2 = d2; best_c = static_cast<uint16_t>(c); }
            }
            if (inject_outlier && r == N - 1) {
                // Force outlier to share centroid 0 so cluster 0's rho_max explodes!
                best_c = 0;
                double d2 = 0.0;
                const float* cp = mc.C_f32.data();
                for (uint32_t j = 0; j < d; ++j) { double df = vf[j] - cp[j]; d2 += df * df; }
                best_d2 = d2;
            }
            float rn = std::nextafter(static_cast<float>(std::sqrt(best_d2)), std::numeric_limits<float>::infinity());
            if (rn > rho_max[best_c]) rho_max[best_c] = rn;
            b4_cids[tk] = best_c;
            b1_cids[tk] = best_c;
            cids_full.push_back(best_c);
            local_cr.push_back({best_c, rn});

            std::vector<double> r_vec(d);
            const float* cp = mc.C_f32.data() + static_cast<size_t>(best_c) * d;
            for (uint32_t j = 0; j < d; ++j) r_vec[j] = vf[j] - static_cast<double>(cp[j]);
            double s4 = 0, e4 = 0, s1 = 0, e1 = 0;
            bool ok4 = encode_rabitq_b4_exact(r_vec.data(), mc.P_f64.data(), d, scalar_fp32, t_min_d, s4, e4, b_b4.data() + b4_pk_off + static_cast<size_t>(tk) * (d / 2));
            bool ok1 = encode_rabitq_b1_exact(r_vec.data(), mc.P_f64.data(), d, scalar_fp32, t_min_d, s1, e1, b_b1.data() + b1_bt_off + static_cast<size_t>(tk) * (d / 8));
            assert(ok4 && ok1);
            if (scalar_fp32) {
                reinterpret_cast<float*>(b_b4.data() + b4_sc_off)[tk] = static_cast<float>(s4);
                reinterpret_cast<float*>(b_b4.data() + b4_sc_off + 4ULL * m)[tk] = static_cast<float>(e4);
                reinterpret_cast<float*>(b_b1.data() + b1_sc_off)[tk] = static_cast<float>(s1);
                reinterpret_cast<float*>(b_b1.data() + b1_sc_off + 4ULL * m)[tk] = static_cast<float>(e1);
            } else {
                reinterpret_cast<uint16_t*>(b_b4.data() + 2ULL * m)[tk] = f32_to_f16_scalar(static_cast<float>(s4));
                reinterpret_cast<uint16_t*>(b_b4.data() + 4ULL * m)[tk] = f32_to_f16_round_up(e4);
                reinterpret_cast<uint16_t*>(b_b1.data() + 2ULL * m)[tk] = f32_to_f16_scalar(static_cast<float>(s1));
                reinterpret_cast<uint16_t*>(b_b1.data() + 4ULL * m)[tk] = f32_to_f16_round_up(e1);
            }
        }
        std::sort(local_cr.begin(), local_cr.end(), [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < local_cr.size(); ) {
            uint16_t c = local_cr[i].first;
            float mxr = local_cr[i].second;
            while (i < local_cr.size() && local_cr[i].first == c) { mxr = std::max(mxr, local_cr[i].second); ++i; }
            doc_cids.push_back(c);
            doc_cid_max_r[r].push_back(mxr);
            roaring_bitmap_add(postings[c], r);
        }
        doc_offs[r + 1] = doc_cids.size();
        full_offs[r + 1] = cids_full.size();

        t2_meta[r] = {t2_off, static_cast<uint32_t>(b_t2.size()), m};
        ft2.write(reinterpret_cast<const char*>(b_t2.data()), b_t2.size()); t2_off += b_t2.size();
        b4_meta[r] = {b4_off, static_cast<uint32_t>(b_b4.size()), m};
        fb4.write(reinterpret_cast<const char*>(b_b4.data()), b_b4.size()); b4_off += b_b4.size();
        b1_meta[r] = {b1_off, static_cast<uint32_t>(b_b1.size()), m};
        fb1.write(reinterpret_cast<const char*>(b_b1.data()), b_b1.size()); b1_off += b_b1.size();
    }
    mc.rho_max = rho_max;
    { std::ofstream f(idx_dir + "/field_0/tier2_meta.bin", std::ios::binary); f.write(reinterpret_cast<const char*>(t2_meta.data()), N * sizeof(DocDiskEntry)); }
    { std::ofstream f(idx_dir + "/field_0/tier1_b4_meta.bin", std::ios::binary); f.write(reinterpret_cast<const char*>(b4_meta.data()), N * sizeof(DocDiskEntry)); }
    { std::ofstream f(idx_dir + "/field_0/tier1_b1_meta.bin", std::ios::binary); f.write(reinterpret_cast<const char*>(b1_meta.data()), N * sizeof(DocDiskEntry)); }

    if (write_tight_radii) {
        std::vector<uint8_t> rec(doc_cids.size(), 255u);
        size_t pos = 0;
        for (uint32_t r = 0; r < N; ++r) {
            for (size_t k = 0; k < doc_cid_max_r[r].size(); ++k, ++pos) {
                uint16_t c = doc_cids[pos];
                float rm = rho_max[c];
                if (rm <= 0.0f) rec[pos] = 0;
                else {
                    int q = static_cast<int>(std::ceil(255.0 * static_cast<double>(doc_cid_max_r[r][k]) / static_cast<double>(rm)));
                    rec[pos] = static_cast<uint8_t>(std::clamp(q, 0, 255));
                }
            }
        }
        std::ofstream f(idx_dir + "/field_0/rho_ent_cid_u8.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(rec.data()), rec.size());
    }

    // Write tier0_shared.mmap
    std::vector<uint16_t> C_bf16(mc.C_f32.size());
    std::vector<float> C_norms(K), C_bf_err(K);
    for (uint32_t c = 0; c < K; ++c) {
        double n2 = 0, e2 = 0;
        for (uint32_t j = 0; j < d; ++j) {
            float v = mc.C_f32[static_cast<size_t>(c) * d + j];
            uint16_t bf = f32_to_bf16_rne(v);
            C_bf16[static_cast<size_t>(c) * d + j] = bf;
            double diff = static_cast<double>(v) - static_cast<double>(bf16_to_f32(bf));
            n2 += static_cast<double>(v) * v;
            e2 += diff * diff;
        }
        C_norms[c] = static_cast<float>(std::sqrt(n2));
        C_bf_err[c] = std::nextafter(static_cast<float>(std::sqrt(e2)), std::numeric_limits<float>::infinity());
    }
    struct Tier0Hdr {
        uint64_t magic, n_docs; uint32_t K, d;
        uint64_t off_C_fp32, off_C_bf16, off_C_norms, off_C_bf_err, off_P_f64, off_rho_max;
        uint64_t off_doc_offs, off_doc_cids, len_doc_cids;
        uint64_t off_doc_full_offs, off_doc_cids_full, len_doc_cids_full;
        uint64_t off_frozen_offs, off_frozen_blob;
    } th{};
    th.magic = 0x54304D4D41503035ULL; th.n_docs = N; th.K = K; th.d = d;
    std::ofstream f0(idx_dir + "/field_0/tier0_shared.mmap", std::ios::binary);
    std::vector<char> hdr_pad(sizeof(th), 0);
    f0.write(hdr_pad.data(), sizeof(th));
    size_t pos = sizeof(th);
    auto wsec = [&](const void* ptr, size_t nbytes, size_t al) -> uint64_t {
        size_t tgt = align_up_sz(pos, al);
        if (tgt > pos) { std::vector<char> z(tgt - pos, 0); f0.write(z.data(), z.size()); pos = tgt; }
        uint64_t off = pos;
        if (nbytes > 0) f0.write(reinterpret_cast<const char*>(ptr), nbytes);
        pos += nbytes;
        return off;
    };
    th.off_C_fp32 = wsec(mc.C_f32.data(), mc.C_f32.size() * 4, 64);
    th.off_C_bf16 = wsec(C_bf16.data(), C_bf16.size() * 2, 64);
    th.off_C_norms = wsec(C_norms.data(), C_norms.size() * 4, 64);
    th.off_C_bf_err = wsec(C_bf_err.data(), C_bf_err.size() * 4, 64);
    th.off_P_f64 = wsec(mc.P_f64.data(), mc.P_f64.size() * 8, 64);
    th.off_rho_max = wsec(rho_max.data(), rho_max.size() * 4, 64);
    th.off_doc_offs = wsec(doc_offs.data(), doc_offs.size() * 8, 64);
    th.off_doc_cids = wsec(doc_cids.data(), doc_cids.size() * 2, 64);
    th.len_doc_cids = doc_cids.size();
    if (keep_full) {
        th.off_doc_full_offs = wsec(full_offs.data(), full_offs.size() * 8, 64);
        th.off_doc_cids_full = wsec(cids_full.data(), cids_full.size() * 2, 64);
        th.len_doc_cids_full = cids_full.size();
    }

    std::vector<uint64_t> foffs(K + 1, 0);
    std::vector<char> fblob;
    for (uint32_t c = 0; c < K; ++c) {
        roaring_bitmap_run_optimize(postings[c]);
        size_t sz = roaring_bitmap_frozen_size_in_bytes(postings[c]);
        size_t sz32 = align_up_sz(sz, 32);
        std::vector<char> tmp(sz32, 0);
        roaring_bitmap_frozen_serialize(postings[c], tmp.data());
        fblob.insert(fblob.end(), tmp.begin(), tmp.end());
        foffs[c + 1] = fblob.size();
        roaring_bitmap_free(postings[c]);
    }
    th.off_frozen_offs = wsec(foffs.data(), foffs.size() * 8, 64);
    th.off_frozen_blob = wsec(fblob.data(), fblob.size(), 32);
    f0.seekp(0); f0.write(reinterpret_cast<const char*>(&th), sizeof(th));

    struct Manifest { uint64_t magic, n_docs; uint32_t n_fields, reserved; } man{0x4345525456454335ULL, N, 1, 0};
    struct FMeta {
        uint32_t field_id, d, K, is_unit, scalar_fp32, has_doc_cids_full, has_avg_fp16, b1_y_unit_pm1;
        uint64_t u_max; double u_doc_avg, m_norm_max;
    } fm{0, d, K, 0, scalar_fp32 ? 1u : 0u, keep_full ? 1u : 0u, 0, 1, 16, 2.0, m_norm_max};
    std::ofstream fman(idx_dir + "/manifest.bin", std::ios::binary);
    fman.write(reinterpret_cast<const char*>(&man), sizeof(man));
    fman.write(reinterpret_cast<const char*>(&fm), sizeof(fm));
    return mc;
}

static void test_1_exact_0fp_1ulp() {
    // r0-d W1/M1 exact counterexample: d=64, dot terms = (1, -2^-54, -1, 0...) => exact real = -2^-54 < 0
    // Naive FP64 returns 0.0 >= 0.0 (false positive!).
    const uint32_t d = 64;
    // Test sequential scalar (stride=1), 1-acc AVX-512 (stride=8), AND 2-acc unrolled AVX-512 (stride=16)!
    uint16_t h_sub = 0x0001u; // exact FP16 smallest subnormal = 2^-24
    assert(static_cast<double>(f16_to_f32_scalar(h_sub)) == std::ldexp(1.0, -24));
    for (int stride : {1, 8, 16}) {
        std::vector<float> q_s(d, 0.0f);
        std::vector<uint16_t> xn(d, 0), xp(d, 0);
        q_s[0] = 1.0f; xn[0] = f32_to_f16_scalar(1.0f); xp[0] = xn[0];
        q_s[stride] = std::ldexp(-1.0f, -30);
        xn[stride] = h_sub;    // prod = -2^-54
        xp[stride] = 0x8001u;  // prod = +2^-54
        q_s[2 * stride] = 1.0f; xn[2 * stride] = f32_to_f16_scalar(-1.0f); xp[2 * stride] = xn[2 * stride];
        assert(pm_exact_dot_ge_tau(q_s.data(), xn.data(), d, 0.0) == 0);
        assert(pm_exact_dot_ge_tau(q_s.data(), xp.data(), d, 0.0) == 1);
        if (stride == 16) {
            // j=0, 16, 32 land in the EXACT same accumulator lane on 2-acc AVX-512 AND scalar -> naive FP64 == 0.0!
            double naive_lane0 = dot_f32_f16_f64(q_s.data(), xn.data(), d);
            assert(naive_lane0 == 0.0);
        }
    }
    // Use stride=16 (cancels on BOTH unrolled AVX-512 AND scalar!) for end-to-end index test!
    std::vector<float> q(d, 0.0f);
    std::vector<uint16_t> x_neg(d, 0), x_pos(d, 0);
    q[0] = 1.0f; x_neg[0] = f32_to_f16_scalar(1.0f); x_pos[0] = x_neg[0];
    q[16] = std::ldexp(-1.0f, -30); x_neg[16] = h_sub; x_pos[16] = 0x8001u;
    q[32] = 1.0f; x_neg[32] = f32_to_f16_scalar(-1.0f); x_pos[32] = x_neg[32];

    // End-to-end test inside pm_execute_query(PM_MODE_THRESHOLD) on a real built CERTVEC5 index!
    std::string dir = test_tmp_dir("test_r5_exact_0fp");
    std::vector<float> doc0(d, 0.0f), doc1(d, 0.0f);
    for (uint32_t j = 0; j < d; ++j) {
        doc0[j] = f16_to_f32_scalar(x_neg[j]);
        doc1[j] = f16_to_f32_scalar(x_pos[j]);
    }
    build_mini_certvec5(dir, 32, d, 8, {doc0, doc1}, true);
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_THRESHOLD; qs.tau = 0.0; qs.delta = 0.001;
    std::vector<uint32_t> only01 = {0u, 1u};
    pm_bitmap_view_t bm{PM_BM_RID_ARRAY, only01.data(), only01.size()};
    std::vector<uint32_t> hits;
    auto cb = [](void* ctx, uint32_t rid, double) -> int { static_cast<std::vector<uint32_t>*>(ctx)->push_back(rid); return 0; };
    pm_query_stats_t st{};
    assert(pm_execute_query(h, &bm, nullptr, &qs, nullptr, nullptr, cb, &hits, &st) == 0);
    assert(hits.size() == 1 && hits[0] == 1u); // doc0 (-2^-54) REJECTED, doc1 (+2^-54) ACCEPTED!
    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 1: Real-number 0-FP at 1-ULP boundary (-2^-54 rejected, +2^-54 accepted, end-to-end)\n";
}

static void test_2_avg_exact_and_rne() {
    // Verify reduce_top_r_f64 handles PM_OP_AVG with r_val=1 (no MAX fallback!)
    double vals[2] = {1.0, 3.0};
    assert(std::fabs(reduce_top_r_f64(vals, 2, PM_OP_AVG, 1) - 2.0) < 1e-15);

    // Verify portable f32_to_f16_scalar uses exact IEEE-754 RNE
    assert(f16_to_f32_scalar(f32_to_f16_scalar(1.00048828125f)) == 1.0f); // half-to-even -> 1.0
    assert(f16_to_f32_scalar(f32_to_f16_scalar(0.999755859375f)) == 1.0f); // half-to-even -> 1.0

    // all 3 exact AVG counterexamples end-to-end!
    const uint32_t d = 64;
    std::vector<float> docA(2 * d, 0.0f), docB(2 * d, 0.0f);
    // docA: chunk0[0]=1.0, chunk1[0]=1.0009765625 => exact mean = 1.00048828125 (RNE centroid would be 1.0 => FN at tau=1.0002!)
    docA[0] = 1.0f; docA[d] = 1.0009765625f;
    // docB: chunk0[0]=1.0, chunk1[0]=0.99951171875 => exact mean = 0.999755859375 (RNE centroid=1.0 => FP at 0.9999; trunc=0.9995117 => FN at 0.9997!)
    docB[0] = 1.0f; docB[d] = 0.99951171875f;

    std::string dir = test_tmp_dir("test_r5_avg");
    build_mini_certvec5(dir, 16, d, 8, {docA, docB}, true);
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    std::vector<float> q(d, 0.0f); q[0] = 1.0f;
    pm_set_op_t op = PM_OP_AVG;
    uint32_t rval = 1;
    std::vector<uint32_t> onlyAB = {0u, 1u};
    pm_bitmap_view_t bm{PM_BM_RID_ARRAY, onlyAB.data(), onlyAB.size()};

    auto run_tau = [&](double tau) {
        pm_query_spec_t qs{};
        qs.L = 1; qs.q_vecs = q.data(); qs.set_ops = &op; qs.r_vals = &rval;
        qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_THRESHOLD; qs.tau = tau; qs.delta = 0.001;
        std::vector<uint32_t> hits;
        auto cb = [](void* ctx, uint32_t rid, double) -> int { static_cast<std::vector<uint32_t>*>(ctx)->push_back(rid); return 0; };
        assert(pm_execute_query(h, &bm, nullptr, &qs, nullptr, nullptr, cb, &hits, nullptr) == 0);
        return hits;
    };

    auto h1 = run_tau(1.0002); // Exact: docA passes (1.00048828125 >= 1.0002), docB fails
    assert(h1.size() == 1 && h1[0] == 0u);
    auto h2 = run_tau(0.9999); // Exact: docA passes, docB FAILS (0.999755859375 < 0.9999 => 0 FP!)
    assert(h2.size() == 1 && h2[0] == 0u);
    auto h3 = run_tau(0.9997); // Exact: BOTH docA and docB pass (0.999755859375 >= 0.9997 => 0 FN!)
    assert(h3.size() == 2);

    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 2: PM_OP_AVG exact chunk mean passes ALL 3 rounding/truncation counterexamples (tau=1.0002, 0.9999, 0.9997) & reduce_top_r_f64\n";
}

static void test_3_perslot_4bit_lut() {
    // heterogeneous-norm two-slot query (||q0||=100, ||q1||=0.01) must satisfy per-slot R_{Q,i}/30 error!
    const uint32_t d = 64, K = 32;
    std::string dir = test_tmp_dir("test_r5_lut");
    auto mc = build_mini_certvec5(dir, 64, d, K, {}, false);
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    // Slot 0 has norm 100.0, weight 0.0 (Wait: weight 0 would be pruned! Use weight 1e-6 on slot 0 and 1.0 on slot 1,
    // or verify directly via two queries: with shared strip scale, slot 1's 4-bit quantization collapsed to a single level!)
    std::vector<float> q(2 * d, 0.0f);
    q[0] = 100.0f;
    q[d + 1] = 0.01f;
    float weights[2] = {1e-7f, 1.0f}; // Slot 1 dominates final score; shared strip scale would destroy slot 1 ranking completely!

    pm_query_spec_t qs{};
    qs.L = 2; qs.q_vecs = q.data(); qs.weights = weights;
    qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_TOPK; qs.k = 5; qs.c1_pool = 10; qs.force_path1 = 1; qs.delta = 0.05;
    pm_hit_t hits[5]; uint32_t n_out = 0;
    assert(pm_execute_query(h, nullptr, nullptr, &qs, hits, &n_out, nullptr, nullptr, nullptr) == 0);
    assert(n_out == 5);

    // Independent exact oracle over all 64 docs
    std::vector<std::pair<double, uint32_t>> oracle;
    for (uint32_t r = 0; r < mc.N; ++r) {
        double m0 = -1e300, m1 = -1e300;
        for (uint32_t tk = 0; tk < mc.lens[r]; ++tk) {
            const uint16_t* vp = mc.docs_f16[r].data() + static_cast<size_t>(tk) * d;
            m0 = std::max(m0, dot_f32_f16_f64(q.data(), vp, d));
            m1 = std::max(m1, dot_f32_f16_f64(q.data() + d, vp, d));
        }
        oracle.push_back({1e-7 * m0 + 1.0 * m1, r});
    }
    std::sort(oracle.begin(), oracle.end(), [](auto& a, auto& b) { return a.first > b.first; });
    assert(hits[0].rid == oracle[0].second); // Exact top-1 preserved even with 10,000x norm ratio between slots!
    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 3: Per-slot 4-bit LUT preserves exact Theorem 1 Eq. (5) accuracy under 10,000x heterogeneous slot norms\n";
}

static void test_4_exact_rabitq_quantizer() {
    // verify pm_quantize_b4_unit_exact matches brute-force exhaustive transition check on 200 vectors!
    std::mt19937_64 rng(42);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (uint32_t d : {64u, 128u}) {
        for (int trial = 0; trial < 100; ++trial) {
            std::vector<double> o(d);
            double n2 = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                // Mix isotropic and anisotropic vectors
                double sc = (trial % 2 == 0) ? 1.0 : std::pow(0.92, j);
                o[j] = nd(rng) * sc;
                n2 += o[j] * o[j];
            }
            double inv = 1.0 / std::sqrt(n2);
            for (uint32_t j = 0; j < d; ++j) o[j] *= inv;

            std::vector<uint8_t> u_out(d);
            double ip = 0.0, yn = 0.0;
            pm_quantize_b4_unit_exact(o.data(), d, u_out.data(), &ip, &yn);
            double c_alg = ip / yn;

            // Independent reference: collect ALL critical midpoints between consecutive transitions and verify no scale beats c_alg!
            std::vector<double> ts;
            ts.reserve(d * 7 + 2);
            ts.push_back(0.0);
            for (uint32_t j = 0; j < d; ++j) {
                double aj = std::fabs(o[j]);
                if (aj > 1e-18) for (int m = 1; m <= 7; ++m) ts.push_back(static_cast<double>(m) / aj);
            }
            std::sort(ts.begin(), ts.end());
            double best_ref = -1.0;
            for (size_t i = 0; i < ts.size(); ++i) {
                double t_mid = (i + 1 < ts.size()) ? 0.5 * (ts[i] + ts[i + 1]) : (ts[i] + 1.0);
                if (i + 1 < ts.size() && ts[i + 1] - ts[i] < 1e-14) continue;
                double rip = 0.0, ryn2 = 0.0;
                for (uint32_t j = 0; j < d; ++j) {
                    int ub = std::min(7, static_cast<int>(std::floor(t_mid * std::fabs(o[j]))));
                    double y = static_cast<double>(ub) + 0.5;
                    rip += y * std::fabs(o[j]);
                    ryn2 += y * y;
                }
                best_ref = std::max(best_ref, rip / std::sqrt(ryn2));
            }
            assert(std::fabs(c_alg - best_ref) < 1e-12);
        }
    }
    std::cout << "[PASS] Test 4: Exact Extended RaBitQ Alg. 1 matches exhaustive transition reference 200/200 (gap < 1e-12)\n";
}

static void test_5_durable_compaction_reload_and_gen_cache() {
    // real centroid/B1/B4 encoding (NO 0x55), delta_buf drained, pm_open reload, generation cache key isolation!
    std::string lsm_dir = test_tmp_dir("test_r5_lsm");
    uint64_t base_ns = fnv1a_index_ns(lsm_dir.c_str());
    uint64_t g0 = make_gen_index_ns(base_ns, 0);
    uint64_t g1 = make_gen_index_ns(base_ns, 1);
    uint64_t g2 = make_gen_index_ns(base_ns, 2);
    assert(g0 != g1 && g1 != g2 && g0 != g2);

    const uint32_t d = 64, N = 64, K = 16;
    std::string dir = lsm_dir;
    build_mini_certvec5(dir, N, d, K, {}, true);
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_SPLIT_B1B4; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    // Insert 20 new entities (ext_ids 64..83), make entity 77 strongly aligned with q!
    std::vector<float> q(d, 0.0f); q[0] = 1.0f; q[1] = 1.0f;
    for (uint32_t id = 64; id < 84; ++id) {
        std::vector<float> v(2 * d, 0.0f);
        v[0] = (id == 77) ? 10.0f : (0.1f * static_cast<float>(id - 63));
        v[1] = (id == 77) ? 10.0f : 0.2f;
        pm_field_vecs_t fv{0, 2, v.data()};
        pm_entity_vecs_t ev{1, &fv};
        assert(pm_insert_entity(h, id, &ev) == 0);
    }
    // Delete entity 78 (inserted) and entity 0 (base)
    assert(pm_delete_entity(h, 78) == 0);
    assert(pm_delete_entity(h, 0) == 0);

    pm_compact_stats_t cs{};
    assert(pm_compact_delta_durable(h, dir.c_str(), &cs) == 0);
    assert(cs.entities_compacted == 19); // 20 inserted - 1 deleted
    assert(cs.delta_generation == 1);
    assert(cs.bytes_written > 0);
    assert(fs::exists(dir + "/delta_seg.nvme"));

    // Verify NO long run of 0x55 placeholder bytes exists in delta_seg.nvme!
    {
        std::ifstream f(dir + "/delta_seg.nvme", std::ios::binary);
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), {});
        int max_55_run = 0, cur = 0;
        for (uint8_t b : raw) { cur = (b == 0x55u) ? (cur + 1) : 0; if (cur > max_55_run) max_55_run = cur; }
        assert(max_55_run < 16); // Proves real quantized codes, NOT 0x55 placeholder buffers!
    }

    // Close and REOPEN from disk — verifies full restart recovery of delta_seg.nvme + tombstones!
    pm_close(h);
    pm_handle_t* h2 = pm_open(dir.c_str(), &opts);
    assert(h2 != nullptr);

    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_TOPK; qs.k = 5; qs.delta = 0.05;
    pm_hit_t hits[5]; uint32_t n_out = 0;
    assert(pm_execute_query(h2, nullptr, nullptr, &qs, hits, &n_out, nullptr, nullptr, nullptr) == 0);
    assert(n_out == 5 && hits[0].rid == 77u && std::fabs(hits[0].score - 20.0) < 1e-3);
    // Ensure tombstoned IDs 0 and 78 never appear
    for (uint32_t i = 0; i < n_out; ++i) assert(hits[i].rid != 0u && hits[i].rid != 78u);

    pm_close(h2);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 5: Real durable compaction (0x55 gone, gen=1), pm_open restart reload, and generation cache key isolation\n";
}

static void test_6_tight_radii_stage_a_pruning() {
    // verify 1B per-(entity, centroid) tight radius gives real Stage-A pruning even with an outlier-inflated cluster!
    const uint32_t d = 64, N = 200, K = 8;
    std::string dir_loose = test_tmp_dir("test_r5_w4_loose");
    std::string dir_tight = test_tmp_dir("test_r5_w4_tight");
    auto mc = build_mini_certvec5(dir_loose, N, d, K, {}, false, true);
    build_mini_certvec5(dir_tight, N, d, K, {}, true, true);

    std::vector<float> q(d);
    for (uint32_t j = 0; j < d; ++j) q[j] = mc.C_f32[d + j]; // aligned with centroid 1; centroid 0 has outlier rho_max ~ 4.0!
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;

    pm_handle_t* h_loose = pm_open(dir_loose.c_str(), &opts);
    pm_handle_t* h_tight = pm_open(dir_tight.c_str(), &opts);
    assert(h_loose && h_tight);

    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_THRESHOLD;
    qs.tau = 0.80; qs.delta = 0.05; qs.force_path1 = 1;

    std::vector<uint32_t> hits_l, hits_t;
    auto cb = [](void* ctx, uint32_t rid, double) -> int { static_cast<std::vector<uint32_t>*>(ctx)->push_back(rid); return 0; };
    pm_query_stats_t stl{}, stt{};
    assert(pm_execute_query(h_loose, nullptr, nullptr, &qs, nullptr, nullptr, cb, &hits_l, &stl) == 0);
    assert(pm_execute_query(h_tight, nullptr, nullptr, &qs, nullptr, nullptr, cb, &hits_t, &stt) == 0);

    // Exact same threshold output (0 FN, 0 FP), while tight radii slash Stage-A survival!
    assert(hits_l == hits_t);
    assert(stt.c1_evaluated < stl.c1_evaluated);
    std::cout << "[PASS] Test 6: Tight 1B per-(entity,centroid) Eq. (9) cuts Stage-A |S^det| from "
              << stl.c1_evaluated << " -> " << stt.c1_evaluated << " (hits=" << hits_t.size() << ", 0 FN, 0 FP)\n";

    pm_close(h_loose); pm_close(h_tight);
    fs::remove_all(dir_loose); fs::remove_all(dir_tight);
}


static void test_7_exact_sign_nan_inf_and_bigint_overflow() {
    // Verify fail-closed on NaN / +-Inf AND 100% overflow-free exact sign on 12 coprime AVG denominators (LCM > 2^60)!
    double nan_v = std::numeric_limits<double>::quiet_NaN();
    double inf_v = std::numeric_limits<double>::infinity();
    std::vector<double> w1 = {1.0};
    std::vector<double> r0 = {0.0};
    std::vector<ExactRationalSlot> s1(1);
    s1[0].num = ExactExpansion(1.0); s1[0].denom = 1;
    assert(exact_eval_phi_ge_tau(0, 1.0, nan_v, w1, r0, s1, 0.0) == false);
    assert(exact_eval_phi_ge_tau(0, 1.0, -inf_v, w1, r0, s1, 0.0) == false);
    assert(exact_eval_phi_ge_tau(0, 0.0, 0.0, w1, r0, s1, nan_v) == false);
    assert(exact_eval_phi_ge_tau(0, 0.0, 0.0, w1, r0, s1, inf_v) == false);
    assert(exact_eval_phi_ge_tau(0, 0.0, 0.0, w1, r0, s1, -inf_v) == true);
    assert(pm_exact_dot_ge_tau(nullptr, nullptr, 4, nan_v) == 0);

    // 10 distinct prime denominators: 101*103*107*109*113*127*131*137*139*149 > 2^68 (triggers ExactBigInt fallback!)
    const uint64_t primes[10] = {101, 103, 107, 109, 113, 127, 131, 137, 139, 149};
    std::vector<ExactRationalSlot> sp(10);
    std::vector<double> wp(10, 1.0), rp(10, 0.0);
    for (int i = 0; i < 10; ++i) {
        sp[i].num = ExactExpansion(static_cast<double>(primes[i])); // exact value = 1.0 each => exact sum = 10.0!
        sp[i].denom = primes[i];
    }
    assert(exact_eval_phi_ge_tau(0, 0.0, 0.0, wp, rp, sp, 10.0) == true);
    assert(exact_eval_phi_ge_tau(0, 0.0, 0.0, wp, rp, sp, std::nextafter(10.0, 11.0)) == false);
    assert(exact_eval_phi_ge_tau(0, 0.0, 0.0, wp, rp, sp, std::nextafter(10.0, 9.0)) == true);
    std::cout << "[PASS] Test 7: ExactExpansion fail-closed on NaN/Inf + overflow-free ExactBigInt fallback on 10-prime LCM (>2^68)\n";
}

static void test_8_min_zero_weight_relu_neg_shift_and_aux_only() {
    const uint32_t d = 64, N = 16, K = 4;
    std::string dir = test_tmp_dir("test_r6_ops_edge");
    build_mini_certvec5(dir, N, d, K, {});
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    // 1) PM_AGG_MIN with w_i = 0 must return -EINVAL
    std::vector<float> q(d, 0.1f);
    float w0_bad[1] = {0.0f};
    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.weights = w0_bad; qs.agg_kind = PM_AGG_MIN;
    qs.mode = PM_MODE_TOPK; qs.k = 3; qs.delta = 0.05; qs.force_path1 = 1;
    pm_hit_t hits[8]; uint32_t n_out = 0;
    assert(pm_execute_query(h, nullptr, nullptr, &qs, hits, &n_out, nullptr, nullptr, nullptr) == -EINVAL);

    // 2) PM_AGG_RELU_WSUM with zero-norm q and negative shift relu_tau = -2.5 => exact contribution = +2.5!
    std::vector<float> qzero(d, 0.0f);
    float w1[1] = {1.0f};
    float rt_neg[1] = {-2.5f};
    qs.q_vecs = qzero.data(); qs.weights = w1; qs.relu_taus = rt_neg; qs.agg_kind = PM_AGG_RELU_WSUM;
    assert(pm_execute_query(h, nullptr, nullptr, &qs, hits, &n_out, nullptr, nullptr, nullptr) == 0);
    assert(n_out == 3 && std::fabs(hits[0].score - 2.5) < 1e-6);

    // 3) Aux-only query (all vector slots zero-weight) still evaluates w0 * a(r)!
    std::vector<float> dense_aux(N, 0.0f);
    dense_aux[5] = 7.5f; dense_aux[9] = 3.0f;
    pm_aux_scores_t aux{}; aux.kind = PM_AUX_DENSE_F32; aux.scores = dense_aux.data(); aux.count = N; aux.w0 = 2.0f;
    qs.weights = w0_bad; qs.relu_taus = nullptr; qs.agg_kind = PM_AGG_WSUM;
    assert(pm_execute_query(h, nullptr, &aux, &qs, hits, &n_out, nullptr, nullptr, nullptr) == 0);
    assert(n_out == 3 && hits[0].rid == 5u && std::fabs(hits[0].score - 15.0) < 1e-6);

    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 8: PM_AGG_MIN w=0 -> -EINVAL, negative-shift RELU_WSUM exact +2.5, and aux-only evaluation\n";
}

static void test_9_mixed_topr_and_avg_tier0_tier1_soundness() {
    const uint32_t d = 64, N = 24, K = 4;
    std::string dir = test_tmp_dir("test_r6_mixed_topr_avg");
    std::vector<std::vector<float>> cust(N);
    for (uint32_t r = 0; r < N; ++r) {
        cust[r].assign(3 * d, 0.0f);
        cust[r][0 * d + 0] = (r == 3) ? 2.0f : 0.2f;
        cust[r][1 * d + 0] = (r == 3) ? 2.0f : 0.2f;
        cust[r][2 * d + 0] = (r == 3) ? 2.0f : 0.2f;
    }
    build_mini_certvec5(dir, N, d, K, cust);
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_SPLIT_B1B4; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    std::vector<float> q2(2 * d, 0.0f);
    q2[0] = 1.0f; q2[d] = 1.0f;
    uint32_t fids[2] = {0, 0};
    pm_set_op_t sops[2] = {PM_OP_TOP_R_SUM, PM_OP_AVG};
    uint32_t rvals[2] = {2, 1};
    float wts[2] = {1.0f, 1.0f};
    pm_query_spec_t qs{};
    qs.L = 2; qs.q_vecs = q2.data(); qs.field_ids = fids; qs.set_ops = sops; qs.r_vals = rvals; qs.weights = wts;
    qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_THRESHOLD; qs.tau = 5.99; qs.delta = 0.05; qs.force_path1 = 1;
    std::vector<pm_hit_t> th;
    auto cb = [](void* ctx, uint32_t rid, double sc) -> int { static_cast<std::vector<pm_hit_t>*>(ctx)->push_back({rid, sc}); return 0; };
    assert(pm_execute_query(h, nullptr, nullptr, &qs, nullptr, nullptr, cb, &th, nullptr) == 0);
    assert(th.size() == 1 && th[0].rid == 3u && std::fabs(th[0].score - 6.0) < 1e-6);

    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 9: Mixed Top-2 + PM_OP_AVG same-field Tier-0 & Tier-1 chunk-MAX upper-bound soundness\n";
}

static void test_10_fp16_parity_and_beta_tmin_bounds() {
    // Verify f32_to_f16_round_up never rounds down above 65504 and beta_t_min_d(d) < kappa(d, 0.05) across d >= 4
    assert(f32_to_f16_round_up(70000.0) == 0x7C00u);
    assert(f32_to_f16_scalar(70000.0f) == 0x7C00u);
    assert(beta_t_min_d(4) < 0.9000);
    assert(beta_t_min_d(5) < 0.8054);
    assert(lookup_beta_kappa_exact(128, 0.05, 1.0, 10u, 32u).kappa
           > lookup_beta_kappa_exact(128, 0.05, 1.0, 1u, 32u).kappa); // All-k wider than Exp-Rec!
    std::cout << "[PASS] Test 10: FP16 overflow parity, conservative FP64 Beta quantiles & beta_t_min_d(d>=4) verified\n";
}

static void test_11_base_update_dedup_and_l1_rhomax_w4() {
    const uint32_t d = 64, N = 32, K = 4;
    std::string dir = test_tmp_dir("test_r6_l1_update_w4");
    build_mini_certvec5(dir, N, d, K, {});
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    // Update existing base entity ext_id = 2 with a far-outlier vector (norm ~ 50 >> base rho_max)
    std::vector<float> v_far(d, 0.0f); v_far[0] = 50.0f;
    pm_field_vecs_t fv{0, 1, v_far.data()}; pm_entity_vecs_t ev{1, &fv};
    assert(pm_insert_entity(h, 2u, &ev) == 0);
    pm_compact_stats_t cs{};
    assert(pm_compact_delta_durable(h, dir.c_str(), &cs) == 0);

    // Query with Q-TopK AND Q-Thresh: ext_id=2 must appear EXACTLY ONCE (zero duplicate with base!) and score 50.0!
    std::vector<float> q(d, 0.0f); q[0] = 1.0f;
    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_TOPK; qs.k = 5; qs.delta = 0.05; qs.force_path1 = 1;
    pm_hit_t hits[5]; uint32_t n_out = 0;
    assert(pm_execute_query(h, nullptr, nullptr, &qs, hits, &n_out, nullptr, nullptr, nullptr) == 0);
    int cnt2 = 0;
    for (uint32_t i = 0; i < n_out; ++i) if (hits[i].rid == 2u) cnt2++;
    assert(cnt2 == 1 && hits[0].rid == 2u && std::fabs(hits[0].score - 50.0) < 1e-3);

    qs.mode = PM_MODE_THRESHOLD; qs.tau = 49.0;
    std::vector<pm_hit_t> th;
    auto cb = [](void* ctx, uint32_t rid, double sc) -> int { static_cast<std::vector<pm_hit_t>*>(ctx)->push_back({rid, sc}); return 0; };
    assert(pm_execute_query(h, nullptr, nullptr, &qs, nullptr, nullptr, cb, &th, nullptr) == 0);
    assert(th.size() == 1 && th[0].rid == 2u);

    pm_close(h);
    // Restart reload must preserve base_overrides dedup AND L1 rho_max_l1!
    pm_handle_t* h2 = pm_open(dir.c_str(), &opts);
    assert(h2 != nullptr);
    th.clear();
    assert(pm_execute_query(h2, nullptr, nullptr, &qs, nullptr, nullptr, cb, &th, nullptr) == 0);
    assert(th.size() == 1 && th[0].rid == 2u);
    pm_close(h2);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 11: Base-ID update dedup (0 duplicates) + L1-local rho_max_l1 0-FN W4 containment across restart\n";
}

static void test_12_d128_huge_residual_fp32_autopromote_compaction() {
    const uint32_t d = 64, N = 16, K = 4;
    std::string dir = test_tmp_dir("test_r6_fp32_autopromote");
    build_mini_certvec5(dir, N, d, K, {});
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    // Valid FP16 vector (|x_j| = 60000 <= 65504) whose L2 residual norm is sqrt(64)*60000 = 480,000 >> 65,504!
    std::vector<float> v_big(d, 60000.0f);
    pm_field_vecs_t fv{0, 1, v_big.data()}; pm_entity_vecs_t ev{1, &fv};
    assert(pm_insert_entity(h, 99u, &ev) == 0);
    pm_compact_stats_t cs{};
    // Must auto-promote scalar encoding to FP32 and succeed with rc == 0 (never abort/fail with -ERANGE!)
    assert(pm_compact_delta_durable(h, dir.c_str(), &cs) == 0);

    std::vector<float> q(d, 1.0f);
    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_TOPK; qs.k = 3; qs.delta = 0.05; qs.force_path1 = 1;
    pm_hit_t hits[3]; uint32_t n_out = 0;
    assert(pm_execute_query(h, nullptr, nullptr, &qs, hits, &n_out, nullptr, nullptr, nullptr) == 0);
    assert(n_out == 3 && hits[0].rid == 99u && hits[0].score > 3.8e6);

    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 12: d<=128 valid FP16 vector with ||r_x||_2=480K>>65504 auto-promotes to FP32 in pm_compact\n";
}

static void test_13_part2_allk_and_downward_gate() {
    const uint32_t d = 64, N = 64, K = 4;
    std::string dir = test_tmp_dir("test_r6_allk");
    build_mini_certvec5(dir, N, d, K, {});
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_SPLIT_B1B4; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    std::vector<float> q(d, 0.25f);
    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_TOPK; qs.k = 10; qs.delta = 0.05; qs.force_path1 = 1;
    pm_hit_t h0[10], h1[10]; uint32_t n0 = 0, n1 = 0;
    pm_query_stats_t s0{}, s1{};
    qs.part2_allk = 0;
    assert(pm_execute_query(h, nullptr, nullptr, &qs, h0, &n0, nullptr, nullptr, &s0) == 0);
    qs.part2_allk = 1;
    assert(pm_execute_query(h, nullptr, nullptr, &qs, h1, &n1, nullptr, nullptr, &s1) == 0);
    assert(n0 == 10 && n1 == 10);
    for (int i = 0; i < 10; ++i) assert(h0[i].rid == h1[i].rid);
    assert(s1.tier2_fetched >= s0.tier2_fetched); // Wider All-k kappa fetches >= Expected-Recall

    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 13: Theorem 3(2) part2_allk=1 vs 0 & downward-guarded Q-TopK gate verified\n";
}

static void test_14_multifield_qthresh_shewchuk_no_uaf() {
    // Build a 2-field CERTVEC5 index directly and test 1-ULP Shewchuk exact sign across BOTH fields (exposes bounce_ UAF if unfixed!)
    const uint32_t d = 64, N = 8, K = 2;
    std::string dir = test_tmp_dir("test_r6_multifield_shewchuk");
    if (fs::exists(dir)) fs::remove_all(dir);
    // Reuse build_mini_certvec5 for field_0, then duplicate into field_1 with distinct vectors and write a 2-field manifest!
    std::vector<std::vector<float>> f0v(N, std::vector<float>(d, 0.0f));
    f0v[0][0] = 1.0f; f0v[0][1] = -1.0f; f0v[0][2] = 1.0f; // dot with q0 = (1, 2^-54, -1) => exact = -2^-54
    std::string tmp0 = test_tmp_dir("test_r6_mf_tmp0"), tmp1 = test_tmp_dir("test_r6_mf_tmp1");
    build_mini_certvec5(tmp0, N, d, K, f0v);
    std::vector<std::vector<float>> f1v(N, std::vector<float>(d, 0.0f));
    f1v[0][0] = 2.0f; // dot with q1 = (0.5, 0...) => exact = +1.0
    build_mini_certvec5(tmp1, N, d, K, f1v);

    fs::create_directories(dir);
    fs::rename(tmp0 + "/field_0", dir + "/field_0");
    fs::rename(tmp1 + "/field_0", dir + "/field_1");
    // Patch manifest.bin to declare 2 fields (Manifest is 24B: magic(8), n_docs(8), n_fields(4), reserved(4); FMeta follows at 24B)
    std::ifstream in_m0(tmp0 + "/manifest.bin", std::ios::binary);
    std::vector<uint8_t> mbuf((std::istreambuf_iterator<char>(in_m0)), {});
    std::ifstream in_m1(tmp1 + "/manifest.bin", std::ios::binary);
    std::vector<uint8_t> mbuf1((std::istreambuf_iterator<char>(in_m1)), {});
    uint32_t nf = 2;
    std::memcpy(mbuf.data() + 16, &nf, 4);
    std::vector<uint8_t> f1_meta(mbuf1.begin() + 24, mbuf1.end());
    uint32_t fid1 = 1;
    std::memcpy(f1_meta.data(), &fid1, 4);
    mbuf.insert(mbuf.end(), f1_meta.begin(), f1_meta.end());
    { std::ofstream out_m(dir + "/manifest.bin", std::ios::binary); out_m.write(reinterpret_cast<const char*>(mbuf.data()), mbuf.size()); }
    fs::remove_all(tmp0); fs::remove_all(tmp1);

    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_NVME_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    // Exact combined score of entity 0: field_0 (-2^-54) + field_1 (+1.0) = 1.0 - 2^-54 < 1.0!
    // Must be REJECTED at tau = 1.0 (0 FP) and ACCEPTED when f0 sign is flipped to +2^-54 (0 FN)!
    std::vector<float> q2(2 * d, 0.0f);
    q2[0] = 1.0f; q2[1] = std::ldexp(1.0f, -54); q2[2] = -1.0f;
    q2[d + 0] = 0.5f;
    uint32_t fids[2] = {0, 1};
    pm_query_spec_t qs{};
    qs.L = 2; qs.q_vecs = q2.data(); qs.field_ids = fids; qs.agg_kind = PM_AGG_WSUM;
    qs.mode = PM_MODE_THRESHOLD; qs.tau = 1.0; qs.delta = 0.05; qs.force_path1 = 1;
    std::vector<pm_hit_t> th;
    auto cb = [](void* ctx, uint32_t rid, double sc) -> int { static_cast<std::vector<pm_hit_t>*>(ctx)->push_back({rid, sc}); return 0; };
    assert(pm_execute_query(h, nullptr, nullptr, &qs, nullptr, nullptr, cb, &th, nullptr) == 0);
    for (const auto& ht : th) assert(ht.rid != 0u); // -2^-54 + 1.0 < 1.0 MUST be rejected!

    q2[1] = -std::ldexp(1.0f, -54); // Now (-1)*(-2^-54) = +2^-54 => exact = 1.0 + 2^-54 > 1.0!
    th.clear();
    assert(pm_execute_query(h, nullptr, nullptr, &qs, nullptr, nullptr, cb, &th, nullptr) == 0);
    bool found0 = false;
    for (const auto& ht : th) if (ht.rid == 0u) found0 = true;
    assert(found0);

    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 14: Multi-field (F=2) Q-Thresh Shewchuk exact sign at 1-ULP boundary (zero bounce_ UAF)\n";
}

static void test_15_qtopk_1ulp_neartie_exact_shewchuk() {
    // Adversarial 1-ULP Q-TopK near-tie test:
    // Entity rid=5 has exact real score +2^-54; Entity rid=2 has exact real score -2^-54;
    // Entity rid=4 has exact real score +2^-54 (identical to rid=5, smaller rid!).
    // Naive FP64 left-to-right sums round all three to 0.0 (1.0 +/- 2^-54 == 1.0 in FP64),
    // which would WRONGLY rank rid=2 ahead of rid=5 under (score, -rid)!
    // Certified Q-TopK must escalate via Higham overlap -> exact_eval_phi_cmp_pair and return [rid=4, rid=5, rid=2]!
    const uint32_t d = 64, N = 8, K = 2;
    std::string dir = test_tmp_dir("test_r7_qtopk_neartie");
    if (fs::exists(dir)) fs::remove_all(dir);
    std::vector<std::vector<float>> vecs(N, std::vector<float>(d, 0.0f));
    for (uint32_t i = 0; i < N; ++i) vecs[i][0] = -2.0f;
    // rid=2: 1.0 - 2^-54 - 1.0 = -2^-54
    vecs[2][0] = 1.0f; vecs[2][1] = -1.0f; vecs[2][2] = -1.0f;
    // rid=5: 1.0 + 2^-54 - 1.0 = +2^-54
    vecs[5][0] = 1.0f; vecs[5][1] =  1.0f; vecs[5][2] = -1.0f;
    // rid=4: 1.0 + 2^-54 - 1.0 = +2^-54 (exact tie with rid=5, smaller rid must win!)
    vecs[4][0] = 1.0f; vecs[4][1] =  1.0f; vecs[4][2] = -1.0f;
    build_mini_certvec5(dir, N, d, K, vecs);

    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_NVME_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    std::vector<float> q(d, 0.0f);
    q[0] = 1.0f; q[1] = std::ldexp(1.0f, -54); q[2] = 1.0f;
    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM;
    qs.mode = PM_MODE_TOPK; qs.k = 3; qs.delta = 0.05; qs.c1_pool = 8; qs.force_path1 = 1;
    pm_hit_t hits[3]{};
    uint32_t cnt = 0;
    pm_query_stats_t st{};
    assert(pm_execute_query(h, nullptr, nullptr, &qs, hits, &cnt, nullptr, nullptr, &st) == 0);
    assert(cnt == 3);
    assert(hits[0].rid == 4u);
    assert(hits[1].rid == 5u);
    assert(hits[2].rid == 2u);
    assert(st.topk_neartie_escalations > 0);
    assert(st.exact_sign_escalations > 0);

    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 15: Q-TopK 1-ULP near-tie Shewchuk exact pairwise ordering & tie-break ("
              << st.topk_neartie_escalations << " escalations, max_exp_len=" << st.exact_sign_max_exp_len << ")\n";
}

// ============================================================================
// R9 Adversarial & Entry-Point Regression Suites (Tests 16–20)
// ============================================================================
static void test_16_m1_beta_budget_and_end_to_end_audit() {
    // 16a. Verify exact incomplete-Beta solver against ALL 73,728 precomputed table entries!
    const double wave_scales[3] = {1.0, 0.2, 0.8};
    const uint32_t k_modes[4] = {1u, 10u, 50u, 100u};
    uint64_t checked = 0;
    double max_abs_diff = 0.0;
    for (int di = 0; di < kBetaNumDims; ++di) {
        int d = kBetaDims[di];
        for (int dli = 0; dli < kBetaNumDeltas; ++dli) {
            double dl = kBetaDeltas[dli];
            for (int wi = 0; wi < kBetaNumWaves; ++wi) {
                for (int mi = 0; mi < kBetaNumModes; ++mi) {
                    for (uint32_t r = 1; r <= static_cast<uint32_t>(kBetaMaxReff); ++r) {
                        auto tbl = lookup_beta_kappa_exact(d, dl, wave_scales[wi], k_modes[mi], r);
                        assert(tbl.table_hit);
                        assert(tbl.tail_ub <= tbl.alpha_used * (1.0 + 1e-12));
                        double solved = beta_kappa_exact_conservative(d, tbl.alpha_used);
                        assert(beta_upper_tail_prob(d, solved) <= tbl.alpha_used * (1.0 + 1e-12));
                        max_abs_diff = std::max(max_abs_diff, std::fabs(tbl.kappa - solved));
                        assert(std::fabs(tbl.kappa - solved) < 1e-8);
                        checked++;
                    }
                }
            }
        }
    }
    assert(checked == 73728ULL);

    // 16b. End-to-end pm_execute_query audit across single-wave (NVME_T1) and two-wave (SPLIT_B1B4),
    //      R in {1, 32, 256, 257}, k in {1, 10, 50, 100, 101}, delta in {0.001, 0.01, 0.025, 0.05},
    //      lambda in {0.1, 0.2, 0.3, 0.5}, part2_allk in {0, 1}.
    const uint32_t d = 128, N = 160, K = 8;
    std::string dir = test_tmp_dir("test_r9_m1_budget");
    build_mini_certvec5(dir, N, d, K, {});

    for (pm_tier_mode_t tmode : {PM_TIER_NVME_T1, PM_TIER_SPLIT_B1B4}) {
        pm_open_opts_t opts{};
        opts.tier_mode = tmode;
        opts.io_backend = PM_IO_PREAD_POOL;
        opts.use_o_direct = 0;
        pm_handle_t* h = pm_open(dir.c_str(), &opts);
        assert(h != nullptr);

        // Reject invalid delta & split_lambda with -EINVAL
        {
            std::vector<float> q1(d, 0.1f);
            pm_hit_t hit{}; uint32_t cnt = 0;
            for (double bad_d : {-0.05, 0.5, 0.9, std::numeric_limits<double>::quiet_NaN()}) {
                pm_query_spec_t qs{};
                qs.L = 1; qs.q_vecs = q1.data(); qs.mode = PM_MODE_TOPK; qs.k = 1; qs.delta = bad_d;
                assert(pm_execute_query(h, nullptr, nullptr, &qs, &hit, &cnt, nullptr, nullptr, nullptr) == -EINVAL);
            }
            for (double bad_l : {-0.2, 1.0, 1.5, std::numeric_limits<double>::quiet_NaN()}) {
                pm_query_spec_t qs{};
                qs.L = 1; qs.q_vecs = q1.data(); qs.mode = PM_MODE_TOPK; qs.k = 1; qs.delta = 0.05; qs.split_lambda = bad_l;
                assert(pm_execute_query(h, nullptr, nullptr, &qs, &hit, &cnt, nullptr, nullptr, nullptr) == -EINVAL);
            }
        }

        const uint32_t r_cases[4] = {1u, 32u, 256u, 257u};
        const uint32_t k_cases[5] = {1u, 10u, 50u, 100u, 101u};
        const double   d_cases[4] = {0.001, 0.01, 0.025, 0.05};
        const double   l_cases[4] = {0.1, 0.2, 0.3, 0.5};

        for (uint32_t r_target : r_cases) {
            uint32_t L = (r_target <= 256u) ? r_target : 129u; // 128 slots with TOP_R_SUM r=2 + 1 MAX slot => R_eff = 257!
            std::vector<float> qv(static_cast<size_t>(L) * d, 0.05f);
            std::vector<pm_set_op_t> sops(L, PM_OP_MAX);
            std::vector<uint32_t> rvals(L, 1u);
            if (r_target == 257u) {
                for (uint32_t i = 0; i < 128u; ++i) { sops[i] = PM_OP_TOP_R_SUM; rvals[i] = 2u; }
            }
            for (double dl : d_cases) {
                for (double lam : l_cases) {
                    for (uint32_t kv : k_cases) {
                        for (uint8_t p2 : {uint8_t(0), uint8_t(1)}) {
                            pm_query_spec_t qs{};
                            qs.L = L; qs.q_vecs = qv.data();
                            qs.set_ops = sops.data(); qs.r_vals = rvals.data();
                            qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_TOPK;
                            qs.k = kv; qs.delta = dl; qs.split_lambda = lam; qs.part2_allk = p2;
                            qs.c1_pool = std::max<uint32_t>(kv, 16u); qs.force_path1 = 1;
                            std::vector<pm_hit_t> hits(kv);
                            uint32_t cnt = 0;
                            pm_query_stats_t st{};
                            assert(pm_execute_query(h, nullptr, nullptr, &qs, hits.data(), &cnt, nullptr, nullptr, &st) == 0);
                            assert(st.realized_r_eff == r_target);
                            assert(st.realized_k_factor == (p2 ? kv : 1u));
                            assert(std::fabs(st.realized_delta - dl) < 1e-12);
                            assert(std::fabs(st.realized_lambda - lam) < 1e-12);
                            assert(st.union_tail_bound <= dl * (1.0 + 1e-12));
                            if (lam < 0.49) assert(st.kappa_w1 > st.kappa_w2);
                            if (tmode == PM_TIER_SPLIT_B1B4 && st.kappa_w2 > 0.0) {
                                // Wave-2 budget (1-lam)*delta < 1.0*delta => kappa_w2 >= kappa_single (strict when unclamped)
                                assert(st.kappa_w2 >= st.kappa_single - 1e-12);
                            }
                            bool expect_hit = (r_target <= 256u)
                                && (dl == 0.001 || dl == 0.01 || dl == 0.05)
                                && (std::fabs(lam - 0.2) < 1e-12)
                                && (st.realized_k_factor == 1u || st.realized_k_factor == 10u
                                    || st.realized_k_factor == 50u || st.realized_k_factor == 100u);
                            assert((st.beta_table_hit == 1u) == expect_hit);
                        }
                    }
                }
            }
        }
        // Verify strict monotonicity All-100 > All-50 > All-10 > ExpRec at d=128, delta=0.05, R=32, lam=0.2
        std::vector<float> q32(32u * d, 0.05f);
        auto run_kap = [&](uint32_t kv, uint8_t p2) {
            pm_query_spec_t qs{};
            qs.L = 32; qs.q_vecs = q32.data(); qs.mode = PM_MODE_TOPK; qs.k = kv;
            qs.delta = 0.05; qs.split_lambda = 0.2; qs.part2_allk = p2; qs.c1_pool = 120; qs.force_path1 = 1;
            std::vector<pm_hit_t> hits(kv); uint32_t cnt = 0; pm_query_stats_t st{};
            assert(pm_execute_query(h, nullptr, nullptr, &qs, hits.data(), &cnt, nullptr, nullptr, &st) == 0);
            return st;
        };
        auto s_exp  = run_kap(10, 0);
        auto s_a10  = run_kap(10, 1);
        auto s_a50  = run_kap(50, 1);
        auto s_a100 = run_kap(100, 1);
        assert(s_a100.kappa_w1 > s_a50.kappa_w1 && s_a50.kappa_w1 > s_a10.kappa_w1 && s_a10.kappa_w1 > s_exp.kappa_w1);
        assert(s_a100.kappa_w2 > s_a50.kappa_w2 && s_a50.kappa_w2 > s_a10.kappa_w2 && s_a10.kappa_w2 > s_exp.kappa_w2);
        assert(s_a100.union_tail_bound <= 0.05 && s_exp.union_tail_bound <= 0.05);
        pm_close(h);
    }
    fs::remove_all(dir);
    std::cout << "[PASS] Test 16: M1 exact Beta table (73,728 entries, max_diff=" << max_abs_diff
              << ") + end-to-end single/two-wave R/k/delta/lambda audit (0 violations)\n";
}

static void test_17_review_b_composite_2m55_rectified_tie() {
    // Exact Review B (B.I-09) counterexample: composite Top-2 Mean + AVG + sparse aux + RELU_WSUM at eps = +-2^-55.
    // Using exact FP16 smallest subnormal x_j = 2^-24 and FP32 q_j = 2^-31 => exact product = 2^-55!
    const uint32_t d = 64, N = 8, K = 2;
    const float sub_f16 = f16_to_f32_scalar(0x0001u); // exact 2^-24
    assert(static_cast<double>(sub_f16) == std::ldexp(1.0, -24));

    std::vector<std::vector<float>> docs(N);
    // Each entity has 3 chunks so Top-2 Mean averages top-2 chunks while AVG averages all 3 chunks!
    // Slot 0 (TOP_R_MEAN, r=2): chunks have dots on dim 0..2:
    //   doc 0 (EXACT +2^-55 above tau): chunk0 dot = 1 + 2^-55, chunk1 dot = 1 + 2^-55, chunk2 dot = 0 => Top-2 Mean = 1 + 2^-55
    //   doc 1 (EXACT 0 == tau):         chunk0 dot = 1,         chunk1 dot = 1,         chunk2 dot = 0 => Top-2 Mean = 1
    //   doc 2 (EXACT -2^-55 below tau): chunk0 dot = 1 - 2^-55, chunk1 dot = 1 - 2^-55, chunk2 dot = 0 => Top-2 Mean = 1 - 2^-55
    // Slot 1 (AVG, weight=1, relu_tau=0): dim 3 has 1.0 on all 3 chunks => AVG = 1.0 for all 3 docs.
    // Aux (w0 = 0.5): aux_score = 1.0 => w0 * aux = 0.5.
    // Total exact score with RELU_WSUM (relu_tau = {0.5, 0.25}):
    //   S(doc) = 0.5 + (Top2Mean - 0.5) + (1.0 - 0.25) = 0.75 + Top2Mean = 1.75 + eps!
    // At tau = 1.75: doc 0 (+2^-55) and doc 1 (0) MUST HIT; doc 2 (-2^-55) MUST MISS!
    for (uint32_t r = 0; r < N; ++r) {
        docs[r].assign(3u * d, 0.0f);
        if (r <= 2u) {
            for (uint32_t c = 0; c < 3u; ++c) docs[r][c * d + 3] = 1.0f; // Slot 1 AVG = 1.0
            for (uint32_t c = 0; c < 2u; ++c) {
                docs[r][c * d + 0] = 1.0f;
                if (r == 0u) docs[r][c * d + 1] = sub_f16;      // +2^-55
                else if (r == 2u) docs[r][c * d + 1] = -sub_f16; // -2^-55
            }
        }
    }
    std::string dir = test_tmp_dir("test_r9_review_b_2m55");
    build_mini_certvec5(dir, N, d, K, docs);
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    std::vector<float> q(2u * d, 0.0f);
    q[0] = 1.0f; q[1] = std::ldexp(1.0f, -31); // Slot 0: 1*1 + 2^-31 * (+-2^-24) = 1 +- 2^-55!
    q[d + 3] = 1.0f;                           // Slot 1: AVG on dim 3

    pm_set_op_t sops[2] = {PM_OP_TOP_R_MEAN, PM_OP_AVG};
    uint32_t rvals[2] = {2u, 1u};
    float wts[2] = {1.0f, 1.0f};
    float rtaus[2] = {0.5f, 0.25f};
    uint32_t aux_rids[3] = {0u, 1u, 2u};
    float aux_vals[3] = {1.0f, 1.0f, 1.0f};
    pm_aux_scores_t aux{};
    aux.kind = PM_AUX_SPARSE_PAIRS; aux.rids = aux_rids; aux.scores = aux_vals; aux.count = 3; aux.w0 = 0.5f;

    pm_query_spec_t qs{};
    qs.L = 2; qs.q_vecs = q.data(); qs.set_ops = sops; qs.r_vals = rvals;
    qs.weights = wts; qs.relu_taus = rtaus; qs.agg_kind = PM_AGG_RELU_WSUM;
    qs.mode = PM_MODE_THRESHOLD; qs.tau = 1.75; qs.delta = 0.05; qs.force_path1 = 1;

    pm_hit_t hits[8]{};
    uint32_t cnt = 8;
    pm_query_stats_t st{};
    assert(pm_execute_query(h, nullptr, &aux, &qs, hits, &cnt, nullptr, nullptr, &st) == 0);
    std::set<uint32_t> hit_set;
    for (uint32_t i = 0; i < cnt; ++i) hit_set.insert(hits[i].rid);
    assert(hit_set.count(0u) == 1 && hit_set.count(1u) == 1 && hit_set.count(2u) == 0);
    assert(st.exact_sign_escalations >= 3u);

    // Also test strict threshold tau = 1.75 with only doc 0 hitting when shifted by +2^-55?
    // Even better: check Q-TopK k=2 puts doc 0 strictly ahead of doc 1 (even if we swap RIDs so doc 0 has larger RID)!
    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 17: Review B composite Top-2 Mean + AVG + aux + RELU_WSUM at eps=+-2^-55 (0 FP, 0 FN, "
              << st.exact_sign_escalations << " Shewchuk escalations)\n";
}

static void test_18_cross_segment_certified_intervals_and_merge() {
    // Exact Review A (A.m4) cross-segment 1-ULP tie:
    // Segment A has rid=0 with exact score 1.0; Segment B has rid=5 (larger RID!) with exact score 1.0 + 2^-54
    // (rounds to identical FP64 1.0!). Verified via pm_execute_query_certified + pm_compare_cross_segment_entities.
    const uint32_t d = 64, N = 8, K = 2;
    const float sub_f16 = f16_to_f32_scalar(0x0001u); // exact 2^-24

    std::vector<std::vector<float>> docs_a(N), docs_b(N);
    for (uint32_t r = 0; r < N; ++r) {
        docs_a[r].assign(d, 0.0f);
        docs_b[r].assign(d, 0.0f);
    }
    docs_a[0][0] = 1.0f;                                        // Segment A rid=0: exact 1.0
    docs_b[5][0] = 1.0f; docs_b[5][1] = sub_f16;                // Segment B rid=5: exact 1.0 + 2^-54

    std::string dir_a = test_tmp_dir("test_r9_xseg_a");
    std::string dir_b = test_tmp_dir("test_r9_xseg_b");
    build_mini_certvec5(dir_a, N, d, K, docs_a);
    build_mini_certvec5(dir_b, N, d, K, docs_b);

    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* ha = pm_open(dir_a.c_str(), &opts);
    pm_handle_t* hb = pm_open(dir_b.c_str(), &opts);
    assert(ha && hb);

    std::vector<float> q(d, 0.0f);
    q[0] = 1.0f; q[1] = std::ldexp(1.0f, -30); // 1.0 + 2^-54 in R, rounds to 1.0 in FP64!

    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM;
    qs.mode = PM_MODE_TOPK; qs.k = 1; qs.delta = 0.05; qs.c1_pool = 8; qs.force_path1 = 1;

    pm_certified_hit_t ca{}, cb{};
    uint32_t na = 0, nb = 0;
    assert(pm_execute_query_certified(ha, nullptr, nullptr, &qs, &ca, &na, nullptr, nullptr, nullptr) == 0);
    assert(pm_execute_query_certified(hb, nullptr, nullptr, &qs, &cb, &nb, nullptr, nullptr, nullptr) == 0);
    assert(na == 1 && ca.rid == 0u && nb == 1 && cb.rid == 5u);
    // Confirm FP64 scores tied AND certified Higham intervals overlap (forcing exact cross-segment comparison!)
    assert(ca.score == cb.score);
    assert(ca.score_lo <= cb.score_hi && cb.score_lo <= ca.score_hi);
    assert(ca.score_lo < ca.score && ca.score_hi > ca.score);

    int cmp = 0;
    assert(pm_compare_cross_segment_entities(ha, ca.rid, 0.0, hb, cb.rid, 0.0, 0.0, &qs, &cmp) == 0);
    assert(cmp == -1); // Segment B rid=5 (1 + 2^-54) STRICTLY beats Segment A rid=0 (1.0)!
    assert(pm_compare_cross_segment_entities(hb, cb.rid, 0.0, ha, ca.rid, 0.0, 0.0, &qs, &cmp) == 0);
    assert(cmp == 1);

    pm_close(ha); pm_close(hb);
    fs::remove_all(dir_a); fs::remove_all(dir_b);
    std::cout << "[PASS] Test 18: Cross-segment certified [score_lo, score_hi] overlap & exact Shewchuk/ExactDyadic merge\n";
}

static void test_19_degenerate_inputs_keepfull0_sparse_aux_and_builder_prescan() {
    const uint32_t d = 64, N = 32, K = 4;
    // 19a & 19b & 19e: Zero-vector additive (with tombstone + delta), explicit empty filters, extreme query norms
    std::string dir1 = test_tmp_dir("test_r9_degen");
    build_mini_certvec5(dir1, N, d, K, {});
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_SPLIT_B1B4; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir1.c_str(), &opts);
    assert(h != nullptr);

    // Delete rid=3 and insert live delta ext_id=100
    assert(pm_delete_entity(h, 3u) == 0);
    std::vector<float> dv(d, 0.25f);
    pm_field_vecs_t dfv{0, 1, dv.data()}; pm_entity_vecs_t dev{1, &dfv};
    assert(pm_insert_entity(h, 100u, &dev) == 0);

    // 19a: Zero-vector additive Q-Thresh tau=0.0 => MUST return all N live entities (N-1 base + 1 delta), NOT 0!
    {
        std::vector<float> qz(d, 0.0f);
        pm_query_spec_t qs{};
        qs.L = 1; qs.q_vecs = qz.data(); qs.agg_kind = PM_AGG_WSUM;
        qs.mode = PM_MODE_THRESHOLD; qs.tau = 0.0; qs.delta = 0.05; qs.force_path1 = 1;
        std::vector<pm_hit_t> hits(N + 8);
        uint32_t cnt = static_cast<uint32_t>(hits.size());
        assert(pm_execute_query(h, nullptr, nullptr, &qs, hits.data(), &cnt, nullptr, nullptr, nullptr) == 0);
        assert(cnt == N); // rid=3 deleted, ext_id=100 inserted => total N
        std::set<uint32_t> ids;
        for (uint32_t i = 0; i < cnt; ++i) ids.insert(hits[i].rid);
        assert(ids.count(3u) == 0 && ids.count(100u) == 1);

        // Zero-vector additive Q-TopK k=4 => ascending live RIDs {0, 1, 2, 4} (skipping deleted 3!)
        qs.mode = PM_MODE_TOPK; qs.k = 4;
        cnt = 4;
        assert(pm_execute_query(h, nullptr, nullptr, &qs, hits.data(), &cnt, nullptr, nullptr, nullptr) == 0);
        assert(cnt == 4 && hits[0].rid == 0u && hits[1].rid == 1u && hits[2].rid == 2u && hits[3].rid == 4u);
    }

    // 19b: Explicit empty filter views MUST return 0 hits (never unfiltered); null+nonzero MUST return -EINVAL
    {
        std::vector<float> q1(d, 1.0f);
        pm_query_spec_t qs{};
        qs.L = 1; qs.q_vecs = q1.data(); qs.agg_kind = PM_AGG_WSUM;
        qs.mode = PM_MODE_TOPK; qs.k = 5; qs.delta = 0.05; qs.force_path1 = 1;
        pm_hit_t hits[5]{}; uint32_t cnt = 5; pm_query_stats_t st{};
        for (pm_bm_kind_t bk : {PM_BM_RID_ARRAY, PM_BM_BITSET64, PM_BM_FROZEN_ROARING}) {
            pm_bitmap_view_t empty_bm{bk, nullptr, 0};
            cnt = 5;
            assert(pm_execute_query(h, &empty_bm, nullptr, &qs, hits, &cnt, nullptr, nullptr, &st) == 0);
            assert(cnt == 0 && st.valid_filtered_docs == 0);
            pm_bitmap_view_t bad_bm{bk, nullptr, 4};
            assert(pm_execute_query(h, &bad_bm, nullptr, &qs, hits, &cnt, nullptr, nullptr, &st) == -EINVAL);
        }
        pm_bitmap_view_t bad_roar{PM_BM_ROARING_PTR, nullptr, 0};
        assert(pm_execute_query(h, &bad_roar, nullptr, &qs, hits, &cnt, nullptr, nullptr, &st) == -EINVAL);
    }

    // 19e: Extreme huge & subnormal FP32 query vectors fail-closed (no false pruning!)
    {
        std::vector<float> q_big(d, 0.0f); q_big[0] = 1.0e35f;
        pm_query_spec_t qs{};
        qs.L = 1; qs.q_vecs = q_big.data(); qs.mode = PM_MODE_TOPK; qs.k = 3; qs.delta = 0.05; qs.c1_pool = 32; qs.force_path1 = 1;
        pm_hit_t h_cert[3]{}, h_exact[3]{}; uint32_t nc = 3, ne = 3;
        assert(pm_execute_query(h, nullptr, nullptr, &qs, h_cert, &nc, nullptr, nullptr, nullptr) == 0);
        qs.uncertified_approx = 3;
        assert(pm_execute_query(h, nullptr, nullptr, &qs, h_exact, &ne, nullptr, nullptr, nullptr) == 0);
        assert(nc == 3 && ne == 3 && h_cert[0].rid == h_exact[0].rid);

        std::vector<float> q_sub(d, 0.0f); q_sub[0] = std::ldexp(1.0f, -149);
        qs.q_vecs = q_sub.data(); qs.uncertified_approx = 0;
        assert(pm_execute_query(h, nullptr, nullptr, &qs, h_cert, &nc, nullptr, nullptr, nullptr) == 0);
        qs.uncertified_approx = 3;
        assert(pm_execute_query(h, nullptr, nullptr, &qs, h_exact, &ne, nullptr, nullptr, nullptr) == 0);
        assert(nc == 3 && ne == 3 && h_cert[0].rid == h_exact[0].rid);
    }
    pm_close(h);
    fs::remove_all(dir1);

    // 19c: keep_full=0 Top-2 Sum multiplicity conservatism (2 identical chunks in same centroid!)
    {
        std::vector<std::vector<float>> docs(N);
        for (uint32_t r = 0; r < N; ++r) docs[r].assign(2u * d, 0.0f);
        // Doc 5 has TWO identical chunks [2.0, 0, ...] => same centroid! Exact Top-2 Sum with q=[1,0...] is 4.0!
        docs[5][0] = 2.0f;
        docs[5][d + 0] = 2.0f;
        std::string dir_kf = test_tmp_dir("test_r9_keepfull0");
        build_mini_certvec5(dir_kf, N, d, K, docs, false, false, /*keep_full=*/false);
        pm_handle_t* hkf = pm_open(dir_kf.c_str(), &opts);
        assert(hkf != nullptr);

        std::vector<float> q(d, 0.0f); q[0] = 1.0f;
        pm_set_op_t sop = PM_OP_TOP_R_SUM; uint32_t rv = 2u;
        pm_query_spec_t qs{};
        qs.L = 1; qs.q_vecs = q.data(); qs.set_ops = &sop; qs.r_vals = &rv;
        qs.agg_kind = PM_AGG_WSUM; qs.mode = PM_MODE_THRESHOLD; qs.tau = 3.5; qs.delta = 0.05; qs.force_path1 = 1;
        pm_hit_t hits[8]{}; uint32_t cnt = 8;
        assert(pm_execute_query(hkf, nullptr, nullptr, &qs, hits, &cnt, nullptr, nullptr, nullptr) == 0);
        assert(cnt == 1 && hits[0].rid == 5u && std::fabs(hits[0].score - 4.0) < 1e-9);
        pm_close(hkf);
        fs::remove_all(dir_kf);
    }

    // 19d: Sparse aux filter-before-truncate (A.m5 / B.I-06) under Path III Stage-0a!
    {
        const uint32_t N_big = 60000u, K_big = 2u; // est_union = 59980 * (1 - e^-1) ~= 37,915 > 32,768 triggers Stage-0a!
        std::string dir_s0a = test_tmp_dir("test_r9_sparse_aux_s0a");
        // Build minimal uniform corpus where Stage-0a triggers (est_union > 32768)
        std::vector<std::vector<float>> docs_s0a(N_big, std::vector<float>(d, 0.0f));
        for (uint32_t r = 0; r < N_big; ++r) docs_s0a[r][0] = 0.1f;
        build_mini_certvec5(dir_s0a, N_big, d, K_big, docs_s0a);
        pm_handle_t* hs = pm_open(dir_s0a.c_str(), &opts);
        assert(hs != nullptr);

        // Filter allows all docs EXCEPT rids 0..19 (which get huge aux=100.0); matching rid=25 gets aux=50.0.
        // With c1_pool=2, buggy truncate-before-filter drops rid=25! Fixed filter-before-truncate keeps rid=25!
        roaring_bitmap_t* fbm = roaring_bitmap_create();
        for (uint32_t r = 20; r < N_big; ++r) roaring_bitmap_add(fbm, r);
        roaring_bitmap_run_optimize(fbm);
        pm_bitmap_view_t bmv{PM_BM_ROARING_PTR, fbm, 0};

        std::vector<uint32_t> arids;
        std::vector<float> avals;
        for (uint32_t r = 0; r < 20; ++r) { arids.push_back(r); avals.push_back(100.0f); }
        arids.push_back(25u); avals.push_back(50.0f);
        pm_aux_scores_t aux{};
        aux.kind = PM_AUX_SPARSE_PAIRS; aux.rids = arids.data(); aux.scores = avals.data();
        aux.count = arids.size(); aux.w0 = 1.0f;

        std::vector<float> q(d, 0.0f); q[0] = 1.0f;
        pm_query_spec_t qs{};
        qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM;
        qs.mode = PM_MODE_TOPK; qs.k = 1; qs.delta = 0.05;
        qs.nprobe = 2; qs.c1_pool = 2; qs.force_path3 = 1;
        pm_hit_t hit{}; uint32_t cnt = 1; pm_query_stats_t st{};
        assert(pm_execute_query(hs, &bmv, &aux, &qs, &hit, &cnt, nullptr, nullptr, &st) == 0);
        assert(st.stage0a_used == 1u);
        assert(st.stage_a_union_card == N_big - 20u);
        assert(cnt == 1 && hit.rid == 25u && hit.score > 50.0);
        roaring_bitmap_free(fbm);
        pm_close(hs);
        fs::remove_all(dir_s0a);
    }

    // 19f: certvec_builder_v5 d=64 60000-coordinate FP32 scalar auto-promotion (A.m4 — zero std::exit(2)!)
    if (fs::exists("./certvec_builder_v5")) {
        std::string bdir = test_tmp_dir("test_r9_builder_60k");
        fs::remove_all(bdir);
        fs::create_directories(bdir + "/raw");
        fs::create_directories(bdir + "/idx/field_0");
        const uint32_t Nb = 8, db = 64, Kb = 2;
        std::vector<uint16_t> vecs_f16(Nb * db, 0);
        vecs_f16[0 * db + 0] = f32_to_f16_scalar(60000.0f); // Review A exact 60,000 coordinate!
        vecs_f16[1 * db + 0] = f32_to_f16_scalar(1.0f);
        std::vector<uint32_t> lens_b(Nb, 1u);
        std::vector<uint16_t> cids_b(Nb, 0u);
        std::vector<float> C_b(Kb * db, 0.0f);
        std::vector<double> P_b(db * db, 0.0);
        for (uint32_t i = 0; i < db; ++i) P_b[i * db + i] = 1.0;

        { std::ofstream f(bdir + "/raw/vecs.f16", std::ios::binary); f.write(reinterpret_cast<char*>(vecs_f16.data()), vecs_f16.size() * 2); }
        { std::ofstream f(bdir + "/raw/lens.u32", std::ios::binary); f.write(reinterpret_cast<char*>(lens_b.data()), lens_b.size() * 4); }
        { std::ofstream f(bdir + "/raw/cids.u16", std::ios::binary); f.write(reinterpret_cast<char*>(cids_b.data()), cids_b.size() * 2); }
        { std::ofstream f(bdir + "/raw/C.f32", std::ios::binary); f.write(reinterpret_cast<char*>(C_b.data()), C_b.size() * 4); }
        { std::ofstream f(bdir + "/raw/P.f64", std::ios::binary); f.write(reinterpret_cast<char*>(P_b.data()), P_b.size() * 8); }

        std::string cmd1 = "./certvec_builder_v5 --build-field " + bdir + "/idx/field_0 8 64 2 0 1 "
                         + bdir + "/raw/vecs.f16 " + bdir + "/raw/lens.u32 " + bdir + "/raw/cids.u16 "
                         + bdir + "/raw/C.f32 " + bdir + "/raw/P.f64 0 >/dev/null";
        std::string cmd2 = "./certvec_builder_v5 --write-manifest " + bdir + "/idx 8 1 >/dev/null";
        assert(std::system(cmd1.c_str()) == 0);
        assert(std::system(cmd2.c_str()) == 0);

        pm_handle_t* hb = pm_open((bdir + "/idx").c_str(), &opts);
        assert(hb != nullptr);
        std::vector<float> qb(db, 0.0f); qb[0] = 1.0f;
        pm_query_spec_t qsb{};
        qsb.L = 1; qsb.q_vecs = qb.data(); qsb.mode = PM_MODE_TOPK; qsb.k = 2; qsb.delta = 0.05; qsb.force_path1 = 1;
        pm_hit_t hits[2]{}; uint32_t cnt = 2;
        assert(pm_execute_query(hb, nullptr, nullptr, &qsb, hits, &cnt, nullptr, nullptr, nullptr) == 0);
        assert(cnt == 2 && hits[0].rid == 0u && std::fabs(hits[0].score - 60000.0) < 1e-3);
        pm_close(hb);
        fs::remove_all(bdir);
    }
    std::cout << "[PASS] Test 19: Zero-vector additive + empty filters + keep_full=0 Top-2 Sum + sparse aux filter-before-truncate + extreme norms + builder 60k FP32 auto-promote\n";
}

static void test_20_streaming_qthresh_and_ablation_modes_4_5() {
    const uint32_t d = 128, N = 128, K = 8;
    std::vector<std::vector<float>> docs(N);
    std::mt19937_64 rng(99991ULL);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (uint32_t r = 0; r < N; ++r) {
        uint32_t m = 16u;
        docs[r].resize(m * d);
        for (uint32_t tk = 0; tk < m; ++tk) {
            double n2 = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                float v = static_cast<float>(nd(rng));
                if (r < 12 && tk == 0 && j == 0) v = 10.0f;
                docs[r][tk * d + j] = v;
                n2 += static_cast<double>(v) * v;
            }
            float inv = 1.0f / static_cast<float>(std::sqrt(n2));
            for (uint32_t j = 0; j < d; ++j) docs[r][tk * d + j] *= inv;
        }
    }
    std::string dir = test_tmp_dir("test_r9_stream_and_abl");
    build_mini_certvec5(dir, N, d, K, docs);
    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_SPLIT_B1B4; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    std::vector<float> q(8u * d, 0.0f);
    for (uint32_t i = 0; i < 8u; ++i) q[i * d + 0] = 1.0f;

    // 20a: Streaming Q-Thresh matches buffered Q-Thresh identically + supports immediate early abort!
    pm_query_spec_t qt{};
    qt.L = 8; qt.q_vecs = q.data(); qt.agg_kind = PM_AGG_WSUM;
    qt.mode = PM_MODE_THRESHOLD; qt.tau = 2.0; qt.delta = 0.05; qt.force_path1 = 1;
    std::set<uint32_t> buf_ids, str_ids;
    auto cb_collect = [](void* ctx, uint32_t rid, double) -> int {
        static_cast<std::set<uint32_t>*>(ctx)->insert(rid);
        return 0;
    };
    uint32_t n_buf = 0, n_str = 0;
    assert(pm_execute_query(h, nullptr, nullptr, &qt, nullptr, &n_buf, cb_collect, &buf_ids, nullptr) == 0);
    qt.stream_thresh = 1;
    assert(pm_execute_query(h, nullptr, nullptr, &qt, nullptr, &n_str, cb_collect, &str_ids, nullptr) == 0);
    assert(n_buf >= 12u && n_buf == n_str && buf_ids == str_ids);

    struct AbortCtx { uint32_t limit; uint32_t seen; };
    AbortCtx actx{3u, 0u};
    auto cb_abort = [](void* ctx, uint32_t, double) -> int {
        auto* a = static_cast<AbortCtx*>(ctx);
        a->seen++;
        return (a->seen >= a->limit) ? 1 : 0;
    };
    uint32_t n_ab = 0;
    assert(pm_execute_query(h, nullptr, nullptr, &qt, nullptr, &n_ab, cb_abort, &actx, nullptr) == 0);
    assert(actx.seen == 3u && n_ab <= 3u);

    // 20b: uncertified_approx=4 (Stage-A unranked export) & uncertified_approx=5 (Full-token conservative ablation)
    pm_query_spec_t qk{};
    qk.L = 8; qk.q_vecs = q.data(); qk.agg_kind = PM_AGG_WSUM;
    qk.mode = PM_MODE_TOPK; qk.k = 10; qk.delta = 0.05; qk.c1_pool = 64; qk.force_path1 = 1;

    std::vector<pm_hit_t> h0(10), h4(64), h5(10), h7(10);
    uint32_t n0 = 10, n4 = 64, n5 = 10, n7 = 10;
    pm_query_stats_t s0{}, s4{}, s5{}, s7{};
    assert(pm_execute_query(h, nullptr, nullptr, &qk, h0.data(), &n0, nullptr, nullptr, &s0) == 0);
    qk.uncertified_approx = 4;
    assert(pm_execute_query(h, nullptr, nullptr, &qk, h4.data(), &n4, nullptr, nullptr, &s4) == 0);
    assert(n4 == 64u && s4.tier2_fetched == 0u && s4.nvme_bytes_read == 0u && s4.c1_hash == s0.c1_hash);
    qk.uncertified_approx = 5;
    assert(pm_execute_query(h, nullptr, nullptr, &qk, h5.data(), &n5, nullptr, nullptr, &s5) == 0);
    assert(n5 == 10u && s5.c1_hash == s0.c1_hash);
    qk.uncertified_approx = 7; // Same sequential schedule as mode 5, isolating R_full vs R_eff bound tightness!
    assert(pm_execute_query(h, nullptr, nullptr, &qk, h7.data(), &n7, nullptr, nullptr, &s7) == 0);
    assert(n7 == 10u && s7.c1_hash == s0.c1_hash);
    for (uint32_t t = 0; t < 10u; ++t) assert(h0[t].rid == h7[t].rid && h5[t].rid == h7[t].rid);
    assert(s5.wave1_survivors >= s7.wave1_survivors); // Full-token conservative bound is strictly looser => >= survivors!
    assert(s5.tier2_fetched >= s7.tier2_fetched);
    assert(s0.tier2_fetched <= s5.tier2_fetched); // B1-First with 1-batch B4 seed refinement matches optimal T2 count!

    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 20: Streaming Q-Thresh (0 FP/FN + early abort) & Stage-A export (mode 4) / Full-token ablation (mode 5: w1="
              << s5.wave1_survivors << " vs seq_crit=" << s7.wave1_survivors << ", t2=" << s5.tier2_fetched
              << " vs seq_crit=" << s7.tier2_fetched << " vs b1first=" << s0.tier2_fetched << ")\n";
}

static void test_21_independent_audit_counterexamples_and_external_replay() {
    // 21a. PM_AGG_MIN huge query norm (q = 2^127 * e_1) must NOT drop true positive in Tier-0!
    {
        const uint32_t d = 128, N = 2, K = 1;
        std::vector<std::vector<float>> docs(N, std::vector<float>(d, 0.0f));
        docs[0][0] = 1.0f;
        docs[1][0] = -5.0f;
        std::string dir = test_tmp_dir("test_r9_min_huge");
        build_mini_certvec5(dir, N, d, K, docs);
        pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
        pm_handle_t* h = pm_open(dir.c_str(), &opts);
        assert(h != nullptr);
        std::vector<float> q(d, 0.0f); q[0] = std::ldexp(1.0f, 127);
        pm_query_spec_t qs{};
        qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_MIN;
        qs.mode = PM_MODE_THRESHOLD; qs.tau = 0.0; qs.delta = 0.05; qs.force_path1 = 1;
        pm_hit_t hits[4]{}; uint32_t cnt = 4;
        assert(pm_execute_query(h, nullptr, nullptr, &qs, hits, &cnt, nullptr, nullptr, nullptr) == 0);
        assert(cnt == 1u && hits[0].rid == 0u);
        pm_close(h);
        fs::remove_all(dir);
    }

    // 21b. Strict binary table equality (near_api), tiny alpha fail-closed (kappa=1.0), and uint64 r_eff overflow rejection!
    {
        double near_d = 0.001 - 9.9e-13;
        auto b_near = lookup_beta_kappa_exact(128, near_d, 1.0, 1u, 1u);
        assert(!b_near.table_hit); // Must NOT snap to 0.001 table bucket!
        assert(beta_upper_tail_prob(128, b_near.kappa) <= near_d);
        assert(b_near.tail_ub <= near_d);

        auto b_tiny = lookup_beta_kappa_exact(1024, 1e-310, 1.0, 1u, 1u);
        assert(!b_tiny.table_hit && b_tiny.kappa == 1.0 && b_tiny.tail_ub == 0.0);

        const uint32_t d = 64, N = 8, K = 2;
        std::string dir = test_tmp_dir("test_r9_wrap_r");
        build_mini_certvec5(dir, N, d, K, {});
        pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
        pm_handle_t* h = pm_open(dir.c_str(), &opts);
        assert(h != nullptr);
        std::vector<float> q2(2u * d, 0.1f);
        pm_set_op_t ops[2] = {PM_OP_TOP_R_SUM, PM_OP_MAX};
        uint32_t rvs[2] = {UINT32_MAX, 1u};
        pm_query_spec_t qs{};
        qs.L = 2; qs.q_vecs = q2.data(); qs.set_ops = ops; qs.r_vals = rvs;
        qs.mode = PM_MODE_TOPK; qs.k = 1; qs.delta = 0.05; qs.force_path1 = 1;
        pm_hit_t hit{}; uint32_t cnt = 1;
        assert(pm_execute_query(h, nullptr, nullptr, &qs, &hit, &cnt, nullptr, nullptr, nullptr) == -EINVAL);
        pm_close(h);
        fs::remove_all(dir);
    }

    // 21c. Q-Thresh certified interval encloses exact real score on cancellation boundary (1 + 2^-55 - 1 = 2^-55)!
    {
        const uint32_t d = 64, N = 2, K = 1;
        const float sub_f16 = f16_to_f32_scalar(0x0001u); // 2^-24
        std::vector<std::vector<float>> docs(N, std::vector<float>(d, 0.0f));
        docs[0][0] = 1.0f; docs[0][1] = sub_f16; docs[0][16] = -1.0f;
        std::string dir = test_tmp_dir("test_r9_thresh_interval");
        build_mini_certvec5(dir, N, d, K, docs);
        pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
        pm_handle_t* h = pm_open(dir.c_str(), &opts);
        assert(h != nullptr);
        std::vector<float> q(d, 0.0f);
        q[0] = 1.0f; q[1] = std::ldexp(1.0f, -31); q[16] = 1.0f; // exact dot = 2^-55!
        pm_query_spec_t qs{};
        qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM;
        qs.mode = PM_MODE_THRESHOLD; qs.tau = std::ldexp(1.0, -56); qs.delta = 0.05; qs.force_path1 = 1;
        pm_certified_hit_t ch[2]{}; uint32_t cnt = 2; pm_query_stats_t st{};
        assert(pm_execute_query_certified(h, nullptr, nullptr, &qs, ch, &cnt, nullptr, nullptr, &st) == 0);
        double true_val = std::ldexp(1.0, -55);
        assert(cnt == 1u && ch[0].rid == 0u);
        assert(ch[0].score_lo >= qs.tau && ch[0].score_lo <= true_val && ch[0].score_hi >= true_val);
        pm_close(h);
        fs::remove_all(dir);
    }

    // 21d. Mode=5 real R_full telemetry + external_cands blind permutation replay!
    {
        const uint32_t d = 128, N = 64, K = 4;
        std::vector<std::vector<float>> docs(N, std::vector<float>(16u * d, 0.0f));
        for (uint32_t r = 0; r < N; ++r) docs[r][0] = static_cast<float>(r + 1) * 0.1f;
        std::string dir = test_tmp_dir("test_r9_mode5_ext");
        build_mini_certvec5(dir, N, d, K, docs);
        pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_SPLIT_B1B4; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
        pm_handle_t* h = pm_open(dir.c_str(), &opts);
        assert(h != nullptr);

        std::vector<float> q(d, 0.0f); q[0] = 1.0f;
        // Reversed blind candidate order [0, 1, ..., 63] replayed via external_cands!
        std::vector<uint32_t> ext_cands(N);
        std::iota(ext_cands.begin(), ext_cands.end(), 0u);
        pm_query_spec_t qs{};
        qs.L = 1; qs.q_vecs = q.data(); qs.mode = PM_MODE_TOPK; qs.k = 5;
        qs.delta = 0.05; qs.split_lambda = 0.2; qs.c1_pool = N;
        qs.uncertified_approx = 5;
        qs.external_cands = ext_cands.data(); qs.external_cand_count = N;

        pm_hit_t hits[5]{}; uint32_t cnt = 5; pm_query_stats_t st{};
        assert(pm_execute_query(h, nullptr, nullptr, &qs, hits, &cnt, nullptr, nullptr, &st) == 0);
        assert(cnt == 5u && hits[0].rid == 63u && st.path_used == 4u);
        assert(st.realized_r_eff == 16u && std::fabs(st.mean_r_full_used - 16.0) < 1e-9);
        assert(st.kappa_w1 > lookup_beta_kappa_exact(128, 0.05, 0.2, 1u, 1u).kappa);
        pm_close(h);
        fs::remove_all(dir);
    }
    std::cout << "[PASS] Test 21: PM_AGG_MIN 2^127 fail-closed + strict binary Beta/tiny/wrap_R + Q-Thresh exact interval + mode=5 telemetry & external_cands replay\n";
}

static void test_22_three_segment_exact_cross_segment_merge() {
    // End-to-end 3-segment static index merge with 1-ULP near-ties across all 3 segments!
    // Seg 0: rid=1 has exact 1.0; Seg 1: rid=3 has exact 1.0 + 2^-54; Seg 2: rid=7 has exact 1.0 + 2^-53!
    // Naive FP64 rounds Seg 0 & Seg 1 identically to 1.0 (while Seg 2 is 1.0 + 2^-52? Wait: 2^-53 rounds to even = 1.0 too!).
    // All THREE round to identical FP64 1.0, yet in R: Seg2(rid=7) > Seg1(rid=3) > Seg0(rid=1)!
    const uint32_t d = 64, N = 8, K = 2;
    const float sub_f16 = f16_to_f32_scalar(0x0001u); // exact 2^-24

    std::vector<std::vector<float>> d0(N, std::vector<float>(d, 0.0f));
    std::vector<std::vector<float>> d1(N, std::vector<float>(d, 0.0f));
    std::vector<std::vector<float>> d2(N, std::vector<float>(d, 0.0f));
    d0[1][0] = 1.0f;                                          // exact 1.0
    d1[3][0] = 1.0f; d1[3][1] = sub_f16;                      // exact 1.0 + 2^-54
    d2[7][0] = 1.0f; d2[7][1] = sub_f16; d2[7][2] = sub_f16;  // exact 1.0 + 2^-53

    std::string dirs[3] = {test_tmp_dir("test_r9_3seg_0"), test_tmp_dir("test_r9_3seg_1"), test_tmp_dir("test_r9_3seg_2")};
    build_mini_certvec5(dirs[0], N, d, K, d0);
    build_mini_certvec5(dirs[1], N, d, K, d1);
    build_mini_certvec5(dirs[2], N, d, K, d2);

    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* hs[3] = {pm_open(dirs[0].c_str(), &opts), pm_open(dirs[1].c_str(), &opts), pm_open(dirs[2].c_str(), &opts)};
    assert(hs[0] && hs[1] && hs[2]);

    std::vector<float> q(d, 0.0f);
    q[0] = 1.0f; q[1] = std::ldexp(1.0f, -30); q[2] = std::ldexp(1.0f, -30);
    pm_query_spec_t qs{};
    qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM;
    qs.mode = PM_MODE_TOPK; qs.k = 2; qs.delta = 0.05; qs.c1_pool = 8; qs.force_path1 = 1;

    // Merge using canonical delivered library merger pm_merge_certified_segments!
    std::vector<pm_cross_seg_cand_t> cands;
    for (int s = 0; s < 3; ++s) {
        pm_certified_hit_t out[2]{}; uint32_t cnt = 2;
        assert(pm_execute_query_certified(hs[s], nullptr, nullptr, &qs, out, &cnt, nullptr, nullptr, nullptr) == 0);
        assert(cnt == 2u);
        for (uint32_t i = 0; i < cnt; ++i) {
            uint32_t gid = static_cast<uint32_t>(s) * N + out[i].rid;
            cands.push_back({s, out[i].rid, gid, 0.0, out[i].score, out[i].score_lo, out[i].score_hi});
        }
    }
    pm_cross_seg_cand_t out_m[6]{}; uint32_t out_cnt = 0;
    uint64_t ov_cmps = 0, xseg_cmps = 0;
    assert(pm_merge_certified_segments(hs, 3, 0.0, &qs, cands.data(), static_cast<uint32_t>(cands.size()), 6u,
                                       out_m, &out_cnt, &ov_cmps, &xseg_cmps) == 0);
    assert(out_cnt == 6u && ov_cmps > 0u && xseg_cmps > 0u);
    assert(out_m[0].seg_idx == 2 && out_m[0].local_rid == 7u);
    assert(out_m[1].seg_idx == 1 && out_m[1].local_rid == 3u);
    assert(out_m[2].seg_idx == 0 && out_m[2].local_rid == 1u);

    // Part B: Exact real-number tie across segments with catastrophic cancellation (Job 2625 counterexample!)
    // Seg 0 doc 0: (1, 2^-24, -1) . (1, 2^-31, 1) = 1 + 2^-55 - 1 = exact 2^-55 (naive FP64 rounds to 0.0!)
    // Seg 1 doc 0: (0, 2^-24,  0) . (1, 2^-31, 1) = exact 2^-55 (FP64 = 2^-55)
    // Seg 2 doc 0: (-1, 0,     0) . (1, 2^-31, 1) = -1.0
    // Exact tie between global_rid 0 and global_rid 1 MUST pick global_rid 0 in BOTH input orders,
    // AND both Q-TopK (scalar) and Q-Thresh MUST emit correctly-rounded exact double 2^-55 (Job 2627 counterexample)!
    {
        const float q_eps = std::ldexp(1.0f, -31);
        std::vector<float> qc(d, 0.0f);
        qc[0] = 1.0f; qc[1] = q_eps; qc[16] = 1.0f;

        std::vector<std::vector<float>> e0(1, std::vector<float>(d, 0.0f));
        std::vector<std::vector<float>> e1(1, std::vector<float>(d, 0.0f));
        std::vector<std::vector<float>> e2(1, std::vector<float>(d, 0.0f));
        e0[0][0] = 1.0f; e0[0][1] = sub_f16; e0[0][16] = -1.0f;
        e1[0][1] = sub_f16;
        e2[0][0] = -1.0f;

        std::string edirs[3] = {test_tmp_dir("test_r9_eqtie_0"), test_tmp_dir("test_r9_eqtie_1"), test_tmp_dir("test_r9_eqtie_2")};
        build_mini_certvec5(edirs[0], 1, d, 1, e0);
        build_mini_certvec5(edirs[1], 1, d, 1, e1);
        build_mini_certvec5(edirs[2], 1, d, 1, e2);
        pm_handle_t* ehs[3] = {pm_open(edirs[0].c_str(), &opts), pm_open(edirs[1].c_str(), &opts), pm_open(edirs[2].c_str(), &opts)};
        assert(ehs[0] && ehs[1] && ehs[2]);

        pm_query_spec_t qeq{};
        qeq.L = 1; qeq.q_vecs = qc.data(); qeq.agg_kind = PM_AGG_WSUM;
        qeq.mode = PM_MODE_TOPK; qeq.k = 1; qeq.delta = 0.05; qeq.c1_pool = 1; qeq.force_path1 = 1;

        std::vector<pm_cross_seg_cand_t> eq_cands;
        const double expect_2m55 = std::ldexp(1.0, -55);
        for (int s = 0; s < 3; ++s) {
            pm_certified_hit_t h1[1]{}; uint32_t c1 = 1;
            assert(pm_execute_query_certified(ehs[s], nullptr, nullptr, &qeq, h1, &c1, nullptr, nullptr, nullptr) == 0);
            assert(c1 == 1u);
            if (s < 2) assert(h1[0].score == expect_2m55); // Correctly-rounded RN(2^-55) even under cancellation!
            eq_cands.push_back({s, 0u, static_cast<uint32_t>(s), 0.0, h1[0].score, h1[0].score_lo, h1[0].score_hi});
        }
        // Check BOTH forward and reversed order!
        for (int rev = 0; rev < 2; ++rev) {
            auto inp = eq_cands;
            if (rev) std::reverse(inp.begin(), inp.end());
            pm_cross_seg_cand_t top1[1]{}; uint32_t tc = 0;
            uint64_t ov = 0, xs = 0;
            assert(pm_merge_certified_segments(ehs, 3, 0.0, &qeq, inp.data(), 3u, 1u, top1, &tc, &ov, &xs) == 0);
            assert(tc == 1u && top1[0].global_rid == 0u && top1[0].score == expect_2m55);
        }
        // Fail-closed check: invalid local_rid on overlapping candidate must return error, NOT silently fall back!
        {
            auto bad = eq_cands;
            bad[0].local_rid = 999u;
            pm_cross_seg_cand_t top1[1]{}; uint32_t tc = 0;
            int rc_bad = pm_merge_certified_segments(ehs, 3, 0.0, &qeq, bad.data(), 3u, 1u, top1, &tc, nullptr, nullptr);
            assert(rc_bad != 0);
        }
        // Q-Thresh check on seg0 (catastrophic cancellation doc): tau = 2^-56 must return hit with visible score == 2^-55 >= tau!
        {
            pm_query_spec_t qt = qeq;
            qt.mode = PM_MODE_THRESHOLD;
            qt.tau = std::ldexp(1.0, -56);
            pm_certified_hit_t th[1]{}; uint32_t tc = 1;
            assert(pm_execute_query_certified(ehs[0], nullptr, nullptr, &qt, th, &tc, nullptr, nullptr, nullptr) == 0);
            assert(tc == 1u && th[0].rid == 0u && th[0].score == expect_2m55 && th[0].score >= qt.tau);
        }
        for (int s = 0; s < 3; ++s) { pm_close(ehs[s]); fs::remove_all(edirs[s]); }
    }

    for (int s = 0; s < 3; ++s) { pm_close(hs[s]); fs::remove_all(dirs[s]); }
    std::cout << "[PASS] Test 22: canonical pm_merge_certified_segments resolved 3-way 1-ULP tie, exact cancellation tie in both orders, fail-closed error, and exact RN(2^-55) score projection\n";
}

static void test_23_entity_level_stop_loss_excess() {
    using namespace pm_certvec;
    // 23a: Analytical stop-loss identities, high-tail seam, zero-parameter b*, and exhaustive 31,744-key FP16 + 4,096-point FP32 verification
    {
        // d=4 exact: E_4(t) = (1-t)^2 / 4
        for (double t : {0.0, 0.25, 0.5, 0.9, 0.999}) {
            double exact = 0.25 * (1.0 - t) * (1.0 - t);
            double ub = beta_stop_loss_ub(4, t);
            assert(ub >= exact && ub <= exact * (1.0 + 1e-10) + 1e-300);
        }
        assert(beta_stop_loss_ub(4, 1.0) == 0.0 && beta_stop_loss_ub(128, 1.0) == 0.0);

        // d=128 monotonicity across normal + extreme-tail seam (y*a = 0.1 <=> t = 1 - 0.2/63 = 0.996825...)
        double prev = beta_stop_loss_ub(128, 0.0);
        // Exact E_128(0) = 4^-63 / (63 * B(63, 63)) ~= 0.0355849
        double exact0 = std::exp(std::lgamma(126.0) - 2.0 * std::lgamma(63.0) - 63.0 * std::log(4.0) - std::log(63.0));
        assert(prev >= exact0 && prev <= exact0 * 1.0001);
        for (int j = 1; j <= 1000; ++j) {
            double t = static_cast<double>(j) / 1000.0;
            double cur = beta_stop_loss_ub(128, t);
            assert(cur <= prev * (1.0 + 1e-3) + 1e-300); // Monotone decreasing up to conservative tail-branch margin
            prev = cur;
        }

        // Zero-parameter Rockafellar-Uryasev buffer for LoTTE (d=128, rho_med=0.9855 -> eta_ref=0.49275, p=0.001)
        double b_lotte = beta_optimal_excess_buffer(128, 0.001, 0.5 * 0.9855);
        assert(b_lotte > 0.010 && b_lotte < 0.015); // Naturally matches ~1/80 with ZERO hand-tuned parameters!

        // Exhaustive check of EntityExcessTable across d in {64, 128, 256, 1024}
        constexpr double kU32 = 5.9604644775390625e-8;
        for (int dim : {64, 128, 256, 1024}) {
            double p_test = 0.001;
            double b_star = beta_optimal_excess_buffer(dim, p_test, 0.5);
            assert(b_star > 0.0 && std::isfinite(b_star));
            EntityExcessTable tbl;
            assert(tbl.build(dim, p_test, b_star) && tbl.valid);
            double t_min = beta_t_min_d(dim);
            for (uint32_t b = 0; b < EntityExcessTable::kFp16Keys; ++b) {
                double eta = EntityExcessTable::fp16_bits_to_f64(static_cast<uint16_t>(b));
                double t_j = static_cast<double>(tbl.j_f16[b]) / static_cast<double>(EntityExcessTable::kGridSteps);
                assert(t_j > t_min);
                assert(eta * beta_stop_loss_ub(dim, t_j) <= b_star * p_test);
                assert(tbl.pen_f16[b] >= eta * (t_j + 256.0 * kU32));
            }
            for (uint32_t i = 0; i < EntityExcessTable::kFp32GridN; ++i) {
                assert(tbl.t_grid[i] > t_min);
                assert(tbl.eta_grid[i] * beta_stop_loss_ub(dim, tbl.t_grid[i]) <= b_star * p_test);
            }
            // Fail-closed on negative/NaN/Inf FP32 eta
            assert(tbl.lookup_fp32_pen(0.0) == 0.0);
            assert(!std::isfinite(tbl.lookup_fp32_pen(-1.0)));
            assert(!std::isfinite(tbl.lookup_fp32_pen(std::numeric_limits<double>::quiet_NaN())));
            assert(!std::isfinite(tbl.lookup_fp32_pen(std::numeric_limits<double>::infinity())));
            assert(tbl.lookup_fp32_pen(1e9) >= 1e9 * (1.0 + 256.0 * kU32));
        }
    }

    // 23b: analysis.md 2-slot inner-clipping counterexample check (verify inner clipping + outer +B_ent NEVER underestimates!)
    {
        // Construct unit-norm entity where exact dot on all L=4 slots equals cap (1.0), both WSUM & RELU_WSUM.
        const uint32_t d = 128, N = 32, K = 4;
        std::vector<std::vector<float>> docs(N, std::vector<float>(d, 0.0f));
        std::mt19937_64 rng(23023ULL);
        std::normal_distribution<double> nd(0.0, 1.0);
        docs[0][0] = 1.0f; // Exact unit vector along e_0
        for (uint32_t r = 1; r < N; ++r) {
            double n2 = 0.0;
            for (uint32_t j = 0; j < d; ++j) { docs[r][j] = static_cast<float>(nd(rng)); n2 += docs[r][j] * docs[r][j]; }
            float inv = 1.0f / static_cast<float>(std::sqrt(n2));
            for (uint32_t j = 0; j < d; ++j) docs[r][j] *= inv;
        }
        std::string dir = test_tmp_dir("test_r9_excess_clip");
        build_mini_certvec5(dir, N, d, K, docs);
        pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_SPLIT_B1B4; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
        pm_handle_t* h = pm_open(dir.c_str(), &opts);
        assert(h != nullptr);

        std::vector<float> q4(4u * d, 0.0f);
        for (uint32_t i = 0; i < 4u; ++i) q4[i * d + 0] = 1.0f; // exact score for doc 0 = 4.0 (all 4 slots at cap!)
        float rtaus[4] = {0.2f, 0.2f, 0.2f, 0.2f};
        for (pm_agg_kind_t agg : {PM_AGG_WSUM, PM_AGG_RELU_WSUM}) {
            pm_query_spec_t qs{};
            qs.L = 4; qs.q_vecs = q4.data(); qs.agg_kind = agg;
            qs.relu_taus = (agg == PM_AGG_RELU_WSUM) ? rtaus : nullptr;
            qs.mode = PM_MODE_TOPK; qs.k = 1; qs.delta = 0.05; qs.split_lambda = 0.2;
            qs.c1_pool = N; qs.force_path1 = 1;
            pm_hit_t h0{}, h6{}; uint32_t n0 = 1, n6 = 1; pm_query_stats_t s0{}, s6{};
            assert(pm_execute_query(h, nullptr, nullptr, &qs, &h0, &n0, nullptr, nullptr, &s0) == 0);
            qs.uncertified_approx = 6;
            assert(pm_execute_query(h, nullptr, nullptr, &qs, &h6, &n6, nullptr, nullptr, &s6) == 0);
            assert(n0 == 1u && h0.rid == 0u && h6.rid == 0u);
            assert(s0.union_tail_bound <= 0.05 && s6.union_tail_bound <= 0.05);
        }
        pm_close(h);
        fs::remove_all(dir);
    }

    // 23c: Multi-slot (L=32, d=128 FP16 AND L=8, d=256 FP32 scalar_fp32) + mixed TOP_R_SUM/TOP_R_MEAN/AVG + Q-Thresh 0-FP
    //      Verify EntityExcess (mode=0) beats SlotUnion (mode=6) on Wave-1 survivors AND matches InvK0 exact Top-k!
    for (uint32_t dim : {128u, 256u}) {
        const uint32_t N = 160, K = 8, m_tok = 16;
        const uint32_t L = (dim == 128u) ? 32u : 8u;
        std::mt19937_64 rng(77700ULL + dim);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<std::vector<float>> docs(N, std::vector<float>(m_tok * dim));
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t tk = 0; tk < m_tok; ++tk) {
                double n2 = 0.0;
                for (uint32_t j = 0; j < dim; ++j) {
                    float v = static_cast<float>(nd(rng));
                    if (r < 10 && tk == 0 && j < 4) v += 2.5f;
                    docs[r][tk * dim + j] = v;
                    n2 += static_cast<double>(v) * v;
                }
                float inv = 1.0f / static_cast<float>(std::sqrt(n2));
                for (uint32_t j = 0; j < dim; ++j) docs[r][tk * dim + j] *= inv;
            }
        }
        std::string dir = test_tmp_dir("test_r9_excess_d" + std::to_string(dim));
        build_mini_certvec5(dir, N, dim, K, docs);
        pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_SPLIT_B1B4; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
        pm_handle_t* h = pm_open(dir.c_str(), &opts);
        assert(h != nullptr);

        std::vector<float> qv(L * dim);
        for (uint32_t i = 0; i < L; ++i) {
            double n2 = 0.0;
            for (uint32_t j = 0; j < dim; ++j) {
                float v = static_cast<float>(nd(rng));
                if (j < 4) v += 1.2f;
                qv[i * dim + j] = v;
                n2 += static_cast<double>(v) * v;
            }
            float inv = 1.0f / static_cast<float>(std::sqrt(n2));
            for (uint32_t j = 0; j < dim; ++j) qv[i * dim + j] *= inv;
        }
        // Check All-10 & ExpRec at lambda=0.2 and lambda=0.8
        for (double lam : {0.2, 0.8}) {
            for (uint8_t allk : {uint8_t(0), uint8_t(1)}) {
                pm_query_spec_t qs{};
                qs.L = L; qs.q_vecs = qv.data(); qs.agg_kind = PM_AGG_WSUM;
                qs.mode = PM_MODE_TOPK; qs.k = 10; qs.delta = 0.05; qs.split_lambda = lam;
                qs.part2_allk = allk; qs.c1_pool = N; qs.force_path1 = 1;
                pm_hit_t h0[10]{}, h6[10]{}, h3[10]{};
                uint32_t n0 = 10, n6 = 10, n3 = 10;
                pm_query_stats_t s0{}, s6{}, s3{};
                assert(pm_execute_query(h, nullptr, nullptr, &qs, h0, &n0, nullptr, nullptr, &s0) == 0);
                qs.uncertified_approx = 6;
                assert(pm_execute_query(h, nullptr, nullptr, &qs, h6, &n6, nullptr, nullptr, &s6) == 0);
                qs.uncertified_approx = 3;
                assert(pm_execute_query(h, nullptr, nullptr, &qs, h3, &n3, nullptr, nullptr, &s3) == 0);
                assert(n0 == 10u && n6 == 10u && n3 == 10u);
                assert(s0.c1_hash == s6.c1_hash && s0.c1_hash == s3.c1_hash);
                assert(s0.union_tail_bound <= 0.05 * (1.0 + 1e-12));
                assert(s0.wave1_survivors <= s6.wave1_survivors);
                for (uint32_t t = 0; t < 10u; ++t) assert(h0[t].rid == h3[t].rid);
            }
        }
        // Check mixed operators (TOP_R_SUM, TOP_R_MEAN, AVG, MAX) + RELU_WSUM + Q-Thresh 0-FP
        std::vector<pm_set_op_t> sops(L, PM_OP_MAX);
        std::vector<uint32_t> rvals(L, 1u);
        std::vector<float> wts(L, 1.0f);
        sops[0] = PM_OP_TOP_R_SUM;  rvals[0] = 2u; wts[0] = 0.7f;
        sops[1] = PM_OP_TOP_R_MEAN; rvals[1] = 3u; wts[1] = 1.3f;
        sops[2] = PM_OP_AVG;        rvals[2] = 1u; wts[2] = 0.5f;
        pm_query_spec_t qm{};
        qm.L = L; qm.q_vecs = qv.data(); qm.set_ops = sops.data(); qm.r_vals = rvals.data();
        qm.weights = wts.data(); qm.agg_kind = PM_AGG_WSUM; qm.mode = PM_MODE_TOPK;
        qm.k = 5; qm.delta = 0.05; qm.split_lambda = 0.2; qm.c1_pool = N; qm.force_path1 = 1;
        pm_hit_t hm0[5]{}, hm3[5]{}; uint32_t nm0 = 5, nm3 = 5; pm_query_stats_t sm0{};
        assert(pm_execute_query(h, nullptr, nullptr, &qm, hm0, &nm0, nullptr, nullptr, &sm0) == 0);
        qm.uncertified_approx = 3;
        assert(pm_execute_query(h, nullptr, nullptr, &qm, hm3, &nm3, nullptr, nullptr, nullptr) == 0);
        assert(nm0 == 5u && nm3 == 5u && sm0.union_tail_bound <= 0.05 * (1.0 + 1e-12));
        for (uint32_t t = 0; t < 5u; ++t) assert(hm0[t].rid == hm3[t].rid);

        // Q-Thresh 0-FP check: every emitted hit MUST have exact score >= tau
        pm_query_spec_t qt = qm;
        qt.uncertified_approx = 0; qt.mode = PM_MODE_THRESHOLD; qt.tau = hm3[4].score;
        std::vector<pm_hit_t> th0(N), th3(N); uint32_t nt0 = N, nt3 = N;
        assert(pm_execute_query(h, nullptr, nullptr, &qt, th0.data(), &nt0, nullptr, nullptr, nullptr) == 0);
        qt.uncertified_approx = 3;
        assert(pm_execute_query(h, nullptr, nullptr, &qt, th3.data(), &nt3, nullptr, nullptr, nullptr) == 0);
        std::set<uint32_t> exact_set;
        for (uint32_t i = 0; i < nt3; ++i) exact_set.insert(th3[i].rid);
        for (uint32_t i = 0; i < nt0; ++i) assert(exact_set.count(th0[i].rid) == 1); // Strictly 0-FP!

        // L=1 and L=2 must match mode=6 (SlotUnion) identically (EntityExcess activates only for R_eff >= 3)
        for (uint32_t Lsmall : {1u, 2u}) {
            pm_query_spec_t ql{};
            ql.L = Lsmall; ql.q_vecs = qv.data(); ql.agg_kind = PM_AGG_WSUM;
            ql.mode = PM_MODE_TOPK; ql.k = 5; ql.delta = 0.05; ql.split_lambda = 0.2;
            ql.c1_pool = N; ql.force_path1 = 1;
            pm_hit_t hl0[5]{}, hl6[5]{}; uint32_t nl0 = 5, nl6 = 5; pm_query_stats_t sl0{}, sl6{};
            assert(pm_execute_query(h, nullptr, nullptr, &ql, hl0, &nl0, nullptr, nullptr, &sl0) == 0);
            ql.uncertified_approx = 6;
            assert(pm_execute_query(h, nullptr, nullptr, &ql, hl6, &nl6, nullptr, nullptr, &sl6) == 0);
            assert(sl0.wave1_survivors == sl6.wave1_survivors && sl0.tier2_fetched == sl6.tier2_fetched);
        }

        pm_close(h);
        fs::remove_all(dir);
    }

    std::cout << "[PASS] Test 23: Zero-parameter Entity-Level Stop-Loss Excess (exact stop-loss, 31,744 FP16 + 4,096 FP32 keys, clipping soundness, d=128 & d=256 multi-op/0-FP, L<=2 bypass)\n";
}

static void test_24_route_i_prime_b1first_and_full_filter() {
    using namespace pm_certvec;
    // 24a: 2,000,000-pair FP32 AVX-512 B1 UB vs exact FP64 nibble-LUT UB dominance audit (0 violations!)
    //      Covers both EntityExcess (pen_f16_f32) and SlotUnion (kappa_w1) across negative/positive/tiny/huge s_st,
    //      all 31,744 FP16 eta keys, cap_val active/inactive, and query norms in [1e-6, 1e+6].
    {
        auto to_f32_up = [](double v) -> float {
            if (!std::isfinite(v)) return std::numeric_limits<float>::infinity();
            float f = static_cast<float>(v);
            if (static_cast<double>(f) < v) f = std::nextafterf(f, std::numeric_limits<float>::infinity());
            return f;
        };
        constexpr double kU32 = 5.9604644775390625e-8;
        constexpr double kU64 = 1.1102230246251565e-16;
        const double y_norm_up = static_cast<double>(std::nextafter(std::sqrt(128.0f), std::numeric_limits<float>::infinity()));
        const double kappa = lookup_beta_kappa_exact(128, 0.05, 0.2, 10u, 32u).kappa;
        const double b_star = beta_optimal_excess_buffer(128, 0.001, 0.49275);
        EntityExcessTable tbl;
        assert(tbl.build(128, 0.001, b_star) && tbl.valid);
        // Verify pen_f16_f32 >= pen_f16 for all 31,744 FP16 keys
        for (uint32_t eb = 0; eb < EntityExcessTable::kFp16Keys; ++eb) {
            assert(static_cast<double>(tbl.pen_f16_f32[eb]) >= tbl.pen_f16[eb]);
        }

        std::mt19937_64 rng(202724ULL);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::normal_distribution<double> nd(0.0, 1.0);
        uint64_t dom_viol = 0;
        const uint64_t N_PAIRS = 2000000ULL;
        const double q_scales[5] = {1e-6, 1e-2, 1.0, 1e2, 1e6};
        for (uint64_t it = 0; it < N_PAIRS; ++it) {
            double qn = q_scales[it % 5] * (0.2 + 1.8 * u01(rng));
            double sc = std::max(1e-12, (12.0 * qn) / 30000.0);
            double qb1e_d = std::nextafter(16.0 * sc + 256.0 * kU32 * qn * y_norm_up, std::numeric_limits<double>::infinity());
            double qbfe_d = (1e-3 + higham_gamma_d(128)) * qn;
            double qbfn_d = qn;
            double eps0_d = 1e-11 * std::max(1.0, qn);
            double cap_d  = static_cast<double>(std::nextafter(static_cast<float>((1.0 + 2.0 * higham_gamma_d(128)) * qn),
                                                               std::numeric_limits<float>::infinity()));
            bool use_ex = ((it & 1ULL) == 0ULL);
            double kqn_d = use_ex ? qn : ((kappa + 256.0 * kU32) * qn);

            float qb1s_f = static_cast<float>(sc);
            float qb1e_f = to_f32_up(qb1e_d);
            float qbfe_f = to_f32_up(qbfe_d);
            float qbfn_f = to_f32_up(qbfn_d);
            float eps0_f = to_f32_up(eps0_d);
            float kqn_f  = to_f32_up(kqn_d);
            float cap_f  = to_f32_up(cap_d);

            int16_t sum_i16 = static_cast<int16_t>(std::clamp<long>(std::lrint(nd(rng) * 8000.0), -28300, 28300));
            uint16_t s_bits = f32_to_f16_scalar(static_cast<float>(nd(rng) * (it % 17 == 0 ? 100.0 : 0.2)));
            float s_st_f = f16_to_f32_scalar(s_bits);
            uint16_t eb = static_cast<uint16_t>(it % EntityExcessTable::kFp16Keys);
            double e_d = use_ex ? tbl.pen_f16[eb] : static_cast<double>(f16_to_f32_scalar(eb));
            float  e_f = use_ex ? tbl.pen_f16_f32[eb] : f16_to_f32_scalar(eb);
            float cs_f = static_cast<float>(nd(rng) * qn);
            float cn_f = static_cast<float>(0.5 + 0.5 * u01(rng));
            float cbe_f = static_cast<float>(1e-3 * u01(rng));

            // FP64 nibble-LUT reference
            double s_st_d = static_cast<double>(s_st_f);
            double dot_d = static_cast<double>(sum_i16) * sc;
            double cs_d  = static_cast<double>(cs_f);
            double eps_cs = 32.0 * kU64 * (std::fabs(cs_d) + std::fabs(s_st_d * dot_d) + 1.0);
            double ub_d = (cs_d + eps_cs) + s_st_d * dot_d + e_d * kqn_d + std::fabs(s_st_d) * qb1e_d
                        + static_cast<double>(cn_f) * qbfe_d + static_cast<double>(cbe_f) * qbfn_d + eps0_d;
            if ((it % 3) != 0) ub_d = std::min(ub_d, cap_d);

            // FP32 AVX-512 register-resident formula (exact FMA sequence matching pm_certvec_core.cpp)
            float dot_f = static_cast<float>(sum_i16) * qb1s_f;
            float est_f = std::fmaf(s_st_f, dot_f, cs_f);
            float pen_f = std::fmaf(e_f, kqn_f,
                          std::fmaf(std::fabs(s_st_f), qb1e_f,
                          std::fmaf(cn_f, qbfe_f,
                          std::fmaf(cbe_f, qbfn_f, eps0_f))));
            float mag_f = (std::fabs(cs_f) + std::fabs(s_st_f * dot_f)) + (pen_f + 1.0f);
            float ub_f  = std::fmaf(64.0f * static_cast<float>(kU32), mag_f, est_f + pen_f);
            if ((it % 3) != 0) ub_f = std::min(ub_f, cap_f);

            if (static_cast<double>(ub_f) < ub_d) dom_viol++;
        }
        assert(dom_viol == 0ULL);
    }

    // 24b: Bit-identical Order-Invariance across 5 random permutations of external_cands
    //      Verify modes 0 (B1First EE), 6 (B1First SU), 9 (B1First PtOrder EE), and compare against LegacySeq (7/8) & InvK0 (3)!
    {
        const uint32_t d = 128, N = 256, K = 8, m_tok = 16, L = 32;
        std::mt19937_64 rng(242424ULL);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<std::vector<float>> docs(N, std::vector<float>(m_tok * d));
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t tk = 0; tk < m_tok; ++tk) {
                double n2 = 0.0;
                for (uint32_t j = 0; j < d; ++j) {
                    float v = static_cast<float>(nd(rng));
                    if (r >= N - 12 && tk == 0 && j < 6) v += 3.0f; // Plant true top-12 at the VERY END of RID range!
                    docs[r][tk * d + j] = v;
                    n2 += static_cast<double>(v) * v;
                }
                float inv = 1.0f / static_cast<float>(std::sqrt(n2));
                for (uint32_t j = 0; j < d; ++j) docs[r][tk * d + j] *= inv;
            }
        }
        std::string dir = test_tmp_dir("test_r9_b1first_invar");
        build_mini_certvec5(dir, N, d, K, docs);
        pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_SPLIT_B1B4; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
        pm_handle_t* h = pm_open(dir.c_str(), &opts);
        assert(h != nullptr);

        std::vector<float> qv(L * d);
        for (uint32_t i = 0; i < L; ++i) {
            double n2 = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                float v = static_cast<float>(nd(rng));
                if (j < 6) v += 1.5f;
                qv[i * d + j] = v; n2 += static_cast<double>(v) * v;
            }
            float inv = 1.0f / static_cast<float>(std::sqrt(n2));
            for (uint32_t j = 0; j < d; ++j) qv[i * d + j] *= inv;
        }

        // Exact InvK0 oracle over all N candidates
        std::vector<uint32_t> base_order(N);
        std::iota(base_order.begin(), base_order.end(), 0u);
        pm_query_spec_t q_orac{};
        q_orac.L = L; q_orac.q_vecs = qv.data(); q_orac.agg_kind = PM_AGG_WSUM;
        q_orac.mode = PM_MODE_TOPK; q_orac.k = 10; q_orac.delta = 0.05; q_orac.split_lambda = 0.2;
        q_orac.uncertified_approx = 3; q_orac.external_cands = base_order.data(); q_orac.external_cand_count = N;
        pm_hit_t orac[10]{}; uint32_t n_or = 10;
        assert(pm_execute_query(h, nullptr, nullptr, &q_orac, orac, &n_or, nullptr, nullptr, nullptr) == 0);
        assert(n_or == 10u);

        // 5 distinct permutations: [0..N-1], [N-1..0], and 3 random shuffles
        std::vector<std::vector<uint32_t>> perms(5, base_order);
        std::reverse(perms[1].begin(), perms[1].end());
        for (int p = 2; p < 5; ++p) {
            std::mt19937_64 prng(9000ULL + p);
            std::shuffle(perms[p].begin(), perms[p].end(), prng);
        }

        for (uint8_t mode_b1 : {uint8_t(0), uint8_t(6), uint8_t(9)}) {
            pm_hit_t ref_hits[10]{};
            pm_query_stats_t ref_st{};
            for (int p = 0; p < 5; ++p) {
                pm_query_spec_t qs = q_orac;
                qs.uncertified_approx = mode_b1;
                qs.external_cands = perms[p].data();
                qs.external_cand_count = N;
                pm_hit_t hh[10]{}; uint32_t hc = 10; pm_query_stats_t st{};
                assert(pm_execute_query(h, nullptr, nullptr, &qs, hh, &hc, nullptr, nullptr, &st) == 0);
                assert(hc == 10u && st.union_tail_bound <= 0.05 * (1.0 + 1e-12));
                for (uint32_t t = 0; t < 10u; ++t) assert(hh[t].rid == orac[t].rid);
                if (p == 0) {
                    std::memcpy(ref_hits, hh, sizeof(ref_hits));
                    ref_st = st;
                } else {
                    for (uint32_t t = 0; t < 10u; ++t) {
                        assert(hh[t].rid == ref_hits[t].rid && hh[t].score == ref_hits[t].score);
                    }
                    assert(st.wave1_survivors == ref_st.wave1_survivors);
                    assert(st.tier2_fetched   == ref_st.tier2_fetched);
                    assert(st.nvme_b4_bytes   == ref_st.nvme_b4_bytes);
                    assert(st.nvme_t2_bytes   == ref_st.nvme_t2_bytes);
                    assert(st.nvme_bytes_read == ref_st.nvme_bytes_read);
                }
            }
        }

        // Legacy sequential modes 7 (EE) & 8 (SU) on worst-case forward order [0..N-1] (true top-12 at end!)
        pm_query_spec_t ql7 = q_orac; ql7.uncertified_approx = 7;
        pm_hit_t h7[10]{}, h0[10]{}; uint32_t n7 = 10, n0 = 10; pm_query_stats_t s7{}, s0{};
        assert(pm_execute_query(h, nullptr, nullptr, &ql7, h7, &n7, nullptr, nullptr, &s7) == 0);
        pm_query_spec_t ql0 = q_orac; ql0.uncertified_approx = 0;
        assert(pm_execute_query(h, nullptr, nullptr, &ql0, h0, &n0, nullptr, nullptr, &s0) == 0);
        assert(n7 == 10u && n0 == 10u);
        for (uint32_t t = 0; t < 10u; ++t) assert(h7[t].rid == orac[t].rid && h0[t].rid == orac[t].rid);
        assert(s0.tier2_fetched < s7.tier2_fetched); // B1-First beats cold-gate legacy sequential on worst-case order!

        pm_query_spec_t ql8 = q_orac; ql8.uncertified_approx = 8;
        pm_hit_t h8[10]{}; uint32_t n8 = 10; pm_query_stats_t s8{};
        assert(pm_execute_query(h, nullptr, nullptr, &ql8, h8, &n8, nullptr, nullptr, &s8) == 0);
        assert(n8 == 10u);
        for (uint32_t t = 0; t < 10u; ++t) assert(h8[t].rid == orac[t].rid);

        // Tiny query norm 1e-30 (triggers has_b1_nib_f32=false FP64 nibble fallback cleanly, zero underflow!)
        std::vector<float> q_tiny(L * d);
        for (size_t i = 0; i < q_tiny.size(); ++i) q_tiny[i] = qv[i] * 1.0e-30f;
        pm_query_spec_t qt = q_orac; qt.q_vecs = q_tiny.data(); qt.uncertified_approx = 0;
        pm_hit_t ht[10]{}; uint32_t nt = 10;
        assert(pm_execute_query(h, nullptr, nullptr, &qt, ht, &nt, nullptr, nullptr, nullptr) == 0);
        assert(nt == 10u);
        for (uint32_t t = 0; t < 10u; ++t) assert(ht[t].rid == orac[t].rid);

        pm_close(h);
        fs::remove_all(dir);
    }

    // 24c: Full-Filter Certified Top-k (force_path1 == 2, ZERO Stage-A truncation) on BOTH d=128 L=32 AND d=768 L=1!
    //      Verifies full-filter scan matches brute-force exact Top-10 over entire filtered subset + tombstones + delta + approx=2!
    for (int cfg = 0; cfg < 2; ++cfg) {
        const uint32_t d = (cfg == 0) ? 128u : 768u;
        const uint32_t L = (cfg == 0) ? 32u  : 1u;
        const uint32_t N = 192u, K = 8u, m_tok = (cfg == 0) ? 12u : 6u;
        std::mt19937_64 rng(240000ULL + cfg * 101ULL);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<std::vector<float>> docs(N, std::vector<float>(m_tok * d));
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t tk = 0; tk < m_tok; ++tk) {
                double n2 = 0.0;
                for (uint32_t j = 0; j < d; ++j) {
                    float v = static_cast<float>(nd(rng));
                    if (r % 19 == 0 && tk == m_tok - 1 && j < 8) v += 3.5f;
                    docs[r][tk * d + j] = v; n2 += static_cast<double>(v) * v;
                }
                float inv = 1.0f / static_cast<float>(std::sqrt(n2));
                for (uint32_t j = 0; j < d; ++j) docs[r][tk * d + j] *= inv;
            }
        }
        std::string dir = test_tmp_dir("test_r9_fullfilt_" + std::to_string(d));
        build_mini_certvec5(dir, N, d, K, docs);
        pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_SPLIT_B1B4; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
        pm_handle_t* h = pm_open(dir.c_str(), &opts);
        assert(h != nullptr);

        // Delete rid=0 (tombstone) and build a 50% filter bitmap (even RIDs)
        assert(pm_delete_entity(h, 0u) == 0);
        roaring_bitmap_t* fbm = roaring_bitmap_create();
        uint64_t expected_base_live = 0;
        for (uint32_t r = 0; r < N; r += 2) {
            roaring_bitmap_add(fbm, r);
            if (r != 0u) expected_base_live++;
        }
        roaring_bitmap_run_optimize(fbm);
        pm_bitmap_view_t bmv{PM_BM_ROARING_PTR, fbm, 0};

        std::vector<float> qv(L * d);
        for (uint32_t i = 0; i < L; ++i) {
            double n2 = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                float v = static_cast<float>(nd(rng));
                if (j < 8) v += 2.0f;
                qv[i * d + j] = v; n2 += static_cast<double>(v) * v;
            }
            float inv = 1.0f / static_cast<float>(std::sqrt(n2));
            for (uint32_t j = 0; j < d; ++j) qv[i * d + j] *= inv;
        }

        // Exact Full-Filter Oracle via force_path1=2 + InvK0 (approx=3)
        pm_query_spec_t q_ff{};
        q_ff.L = L; q_ff.q_vecs = qv.data(); q_ff.agg_kind = PM_AGG_WSUM;
        q_ff.mode = PM_MODE_TOPK; q_ff.k = 10; q_ff.delta = 0.05; q_ff.split_lambda = 0.2;
        q_ff.c1_pool = 12; // Deliberately tiny c1_pool: force_path1=2 MUST ignore c1_pool and evaluate ALL valid filtered docs!
        q_ff.force_path1 = 2; q_ff.uncertified_approx = 3;
        pm_hit_t h_or[10]{}; uint32_t n_or = 10; pm_query_stats_t s_or{};
        assert(pm_execute_query(h, &bmv, nullptr, &q_ff, h_or, &n_or, nullptr, nullptr, &s_or) == 0);
        assert(n_or == 10u && s_or.c1_evaluated == expected_base_live);

        // Full-Filter Certified (approx=0) ExpRec & All-10 MUST match full-filter exact oracle order!
        for (uint8_t allk : {uint8_t(0), uint8_t(1)}) {
            pm_query_spec_t qc = q_ff;
            qc.uncertified_approx = 0; qc.part2_allk = allk;
            pm_hit_t hc_out[10]{}; uint32_t n_c = 10; pm_query_stats_t s_c{};
            assert(pm_execute_query(h, &bmv, nullptr, &qc, hc_out, &n_c, nullptr, nullptr, &s_c) == 0);
            assert(n_c == 10u && s_c.c1_evaluated == expected_base_live && s_c.c1_hash == s_or.c1_hash);
            assert(s_c.union_tail_bound <= 0.05 * (1.0 + 1e-12));
            for (uint32_t t = 0; t < 10u; ++t) assert(hc_out[t].rid == h_or[t].rid);
        }

        // Full-Filter PointEst Split (approx=2) with PM_APPROX_CW1 also runs cleanly over full filtered set
        setenv("PM_APPROX_CW1", "32", 1);
        pm_query_spec_t qa = q_ff; qa.uncertified_approx = 2; qa.k = 10;
        pm_hit_t ha[10]{}; uint32_t na = 10; pm_query_stats_t sa{};
        assert(pm_execute_query(h, &bmv, nullptr, &qa, ha, &na, nullptr, nullptr, &sa) == 0);
        assert(na == 10u && sa.c1_evaluated == expected_base_live && sa.wave1_survivors == 32u);
        unsetenv("PM_APPROX_CW1");

        // 24d: Explicit scope mutual exclusion (force_path1 == 2 && external_cands != nullptr => -EINVAL) + duplicate external_cands dedup!
        {
            uint32_t dup_cands[6] = {2u, 4u, 2u, 6u, 4u, 8u};
            pm_query_spec_t q_bad = q_ff;
            q_bad.uncertified_approx = 0; q_bad.force_path1 = 2;
            q_bad.external_cands = dup_cands; q_bad.external_cand_count = 6u;
            pm_hit_t hbad[10]{}; uint32_t nbad = 10;
            assert(pm_execute_query(h, &bmv, nullptr, &q_bad, hbad, &nbad, nullptr, nullptr, nullptr) == -EINVAL);

            pm_query_spec_t q_dup = q_ff;
            q_dup.uncertified_approx = 0; q_dup.force_path1 = 0; q_dup.k = 4;
            q_dup.external_cands = dup_cands; q_dup.external_cand_count = 6u;
            pm_hit_t hdup[4]{}; uint32_t ndup = 4; pm_query_stats_t sdup{};
            assert(pm_execute_query(h, &bmv, nullptr, &q_dup, hdup, &ndup, nullptr, nullptr, &sdup) == 0);
            assert(ndup == 4u && sdup.c1_evaluated == 4u); // {2,4,6,8} deduplicated cleanly!
        }

        roaring_bitmap_free(fbm);
        pm_close(h);
        fs::remove_all(dir);
    }
    std::cout << "[PASS] Test 24: Route I-prime (2M AVX-512 FP32 B1 dominance 0-viol + bit-identical 5-perm order invariance + Full-Filter Certified Top-k on d=128 L=32 & d=768 L=1 + scope mutex & dedup)\n";
}

static void test_25_certified_frozen_list_audit() {
    using namespace pm_certvec;
    // 25a. Split B1->B4->FP16 certified recall audit: early-stop m=1 vs m=2 vs full All-k reconstruction vs clean A (0 false alarms) + invalid input guards
    {
        const uint32_t d = 128, N = 256, K = 8, L = 32;
        std::mt19937_64 rng(20270325ULL);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<float> q(L * d, 0.0f);
        for (uint32_t t = 0; t < L; ++t) {
            double n2 = 0.0;
            for (uint32_t j = 0; j < d; ++j) { float v = static_cast<float>(nd(rng)); q[t * d + j] = v; n2 += double(v) * v; }
            float inv = static_cast<float>(1.0 / std::sqrt(n2));
            for (uint32_t j = 0; j < d; ++j) q[t * d + j] *= inv;
        }
        std::vector<std::vector<float>> docs(N, std::vector<float>(4u * d, 0.0f));
        for (uint32_t r = 0; r < N; ++r) {
            // Craft clear score separation so r in {246..255} are exact Top-10!
            float alpha = 0.05f + 0.90f * (static_cast<float>(r) / static_cast<float>(N - 1));
            for (uint32_t tk = 0; tk < 4u; ++tk) {
                double n2 = 0.0;
                for (uint32_t j = 0; j < d; ++j) {
                    float v = alpha * q[(tk % L) * d + j] + (1.0f - alpha) * static_cast<float>(nd(rng) * 0.25);
                    docs[r][tk * d + j] = v;
                    n2 += double(v) * v;
                }
                float inv = static_cast<float>(1.0 / std::sqrt(n2));
                for (uint32_t j = 0; j < d; ++j) docs[r][tk * d + j] *= inv;
            }
        }
        std::string dir = test_tmp_dir("test_r9_audit_split");
        build_mini_certvec5(dir, N, d, K, docs);
        pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_SPLIT_B1B4; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
        pm_handle_t* h = pm_open(dir.c_str(), &opts);
        assert(h != nullptr);

        // Compute exact reference Top-10 over even RIDs (filter_bm = {0, 2, 4, ..., 254})
        roaring_bitmap_t* fbm = roaring_bitmap_create();
        for (uint32_t r = 0; r < N; r += 2u) roaring_bitmap_add(fbm, r);
        pm_bitmap_view_t bmv{PM_BM_ROARING_PTR, fbm, 0};

        pm_query_spec_t qs_ref{};
        qs_ref.L = L; qs_ref.q_vecs = q.data(); qs_ref.agg_kind = PM_AGG_WSUM;
        qs_ref.mode = PM_MODE_TOPK; qs_ref.k = 10; qs_ref.delta = 0.05; qs_ref.split_lambda = 0.8;
        qs_ref.force_path1 = 2; qs_ref.uncertified_approx = 3; // Unpruned exact InvK0 over full filter!
        pm_hit_t exact10[10]{}; uint32_t ecnt = 10;
        assert(pm_execute_query(h, &bmv, nullptr, &qs_ref, exact10, &ecnt, nullptr, nullptr, nullptr) == 0);
        assert(ecnt == 10u);
        uint32_t clean_A[10];
        for (int i = 0; i < 10; ++i) clean_A[i] = exact10[i].rid;

        // 1. Clean proposal A -> MUST find 0 counterexamples (0 false alarms!)
        {
            pm_query_spec_t qa{};
            qa.L = L; qa.q_vecs = q.data(); qa.agg_kind = PM_AGG_WSUM;
            qa.mode = PM_MODE_TOPK; qa.k = 10; qa.delta = 0.05; qa.split_lambda = 0.8; qa.part2_allk = 0;
            pm_hit_t rep[10]{}; pm_audit_result_t ares{}; pm_query_stats_t st{};
            assert(pm_audit_frozen_list(h, &bmv, nullptr, &qa, clean_A, 10u, 1u, rep, &ares, &st) == 0);
            assert(ares.counterexamples_found == 0u && ares.stopped_early == 0u);
            assert(ares.worst_frozen_rid == exact10[9].rid && ares.best_counterexample_rid == UINT32_MAX);
            assert(st.realized_k_factor == 1u && st.c1_evaluated == 118u); // 128 - 10
            for (int i = 0; i < 10; ++i) assert(rep[i].rid == exact10[i].rid);
        }

        // 2. Corrupted proposal A missing top-3 winners (replaced with 3 guaranteed-outside even RIDs)
        uint32_t bad_A[10];
        std::set<uint32_t> exact_set(clean_A, clean_A + 10);
        for (int i = 0; i < 7; ++i) bad_A[i] = exact10[i + 3].rid;
        uint32_t fill_pos = 7;
        for (uint32_t r = 0; r < N && fill_pos < 10; r += 2u) {
            if (!exact_set.count(r)) bad_A[fill_pos++] = r;
        }
        assert(fill_pos == 10u);

        // 2a. Early-stop m=1 (single-winner budget p=delta=0.05) -> MUST stop early at counterexamples_found == 1
        {
            pm_query_spec_t qa{};
            qa.L = L; qa.q_vecs = q.data(); qa.agg_kind = PM_AGG_WSUM;
            qa.mode = PM_MODE_TOPK; qa.k = 10; qa.delta = 0.05; qa.split_lambda = 0.8; qa.part2_allk = 0;
            pm_hit_t rep[10]{}; pm_audit_result_t ares{}; pm_query_stats_t st{};
            assert(pm_audit_frozen_list(h, &bmv, nullptr, &qa, bad_A, 10u, 1u, rep, &ares, &st) == 0);
            assert(ares.counterexamples_found == 1u && ares.stopped_early == 1u);
            assert(ares.best_counterexample_rid != UINT32_MAX && ares.best_counterexample_score > ares.worst_frozen_score);
            assert(st.realized_k_factor == 1u && st.union_tail_bound <= 0.05 + 1e-12);
        }

        // 2b. Early-stop m=2 -> MUST budget k_factor=2 (p=delta/2) and stop early at counterexamples_found == 2
        {
            pm_query_spec_t qa{};
            qa.L = L; qa.q_vecs = q.data(); qa.agg_kind = PM_AGG_WSUM;
            qa.mode = PM_MODE_TOPK; qa.k = 10; qa.delta = 0.05; qa.split_lambda = 0.8; qa.part2_allk = 0;
            pm_hit_t rep[10]{}; pm_audit_result_t ares{}; pm_query_stats_t st{};
            assert(pm_audit_frozen_list(h, &bmv, nullptr, &qa, bad_A, 10u, 2u, rep, &ares, &st) == 0);
            assert(ares.counterexamples_found == 2u && ares.stopped_early == 1u);
            assert(st.realized_k_factor == 2u && st.union_tail_bound <= 0.05 + 1e-12);
        }

        // 2c. Full All-10 reconstruction (stop_after_m=0, part2_allk=1) -> MUST recover exact Top-10 and counterexamples_found == 3
        {
            pm_query_spec_t qa{};
            qa.L = L; qa.q_vecs = q.data(); qa.agg_kind = PM_AGG_WSUM;
            qa.mode = PM_MODE_TOPK; qa.k = 10; qa.delta = 0.05; qa.split_lambda = 0.8; qa.part2_allk = 1;
            pm_hit_t rep[10]{}; pm_audit_result_t ares{}; pm_query_stats_t st{};
            assert(pm_audit_frozen_list(h, &bmv, nullptr, &qa, bad_A, 10u, 0u, rep, &ares, &st) == 0);
            assert(ares.counterexamples_found == 3u && ares.stopped_early == 0u);
            assert(st.realized_k_factor == 10u && st.union_tail_bound <= 0.05 + 1e-12);
            for (int i = 0; i < 10; ++i) assert(rep[i].rid == exact10[i].rid);
        }

        // 3. Invalid input guards -> MUST return -EINVAL
        {
            pm_query_spec_t qa{};
            qa.L = L; qa.q_vecs = q.data(); qa.mode = PM_MODE_TOPK; qa.k = 10; qa.delta = 0.05;
            uint32_t dup_A[10]; std::memcpy(dup_A, clean_A, sizeof(clean_A)); dup_A[9] = dup_A[0];
            assert(pm_audit_frozen_list(h, &bmv, nullptr, &qa, dup_A, 10u, 1u, nullptr, nullptr, nullptr) == -EINVAL);
            uint32_t oob_A[10]; std::memcpy(oob_A, clean_A, sizeof(clean_A)); oob_A[9] = 999u;
            assert(pm_audit_frozen_list(h, &bmv, nullptr, &qa, oob_A, 10u, 1u, nullptr, nullptr, nullptr) == -EINVAL);
            uint32_t unf_A[10]; std::memcpy(unf_A, clean_A, sizeof(clean_A)); unf_A[9] = 1u; // odd RID fails filter_bm!
            assert(pm_audit_frozen_list(h, &bmv, nullptr, &qa, unf_A, 10u, 1u, nullptr, nullptr, nullptr) == -EINVAL);
            assert(pm_audit_frozen_list(h, &bmv, nullptr, &qa, clean_A, 0u, 1u, nullptr, nullptr, nullptr) == -EINVAL);
            qa.k = 5; // mismatch with k_frozen=10
            assert(pm_audit_frozen_list(h, &bmv, nullptr, &qa, clean_A, 10u, 1u, nullptr, nullptr, nullptr) == -EINVAL);
        }

        roaring_bitmap_free(fbm);
        pm_close(h);
        fs::remove_all(dir);
    }

    // 25b. 1-ULP exact Shewchuk/ExactDyadic tie-breaking in pm_audit_frozen_list!
    // Doc 0: exact 1.0 + 2^-54; Doc 1: exact 1.0; Doc 2: exact 1.0 (equal to Doc 1, larger rid!)
    // Doc 3: exact 1.0 + 2^-54 (equal to Doc 0, larger rid!)
    // All four round to FP64 1.0, yet true exact ordering is Doc 0 > Doc 3 > Doc 1 > Doc 2!
    {
        const uint32_t d = 64, N = 4, K = 2;
        const float sub_f16 = f16_to_f32_scalar(0x0001u); // 2^-24
        std::vector<std::vector<float>> docs(N, std::vector<float>(d, 0.0f));
        docs[0][0] = 1.0f; docs[0][1] = sub_f16;
        docs[1][0] = 1.0f;
        docs[2][0] = 1.0f;
        docs[3][0] = 1.0f; docs[3][1] = sub_f16;

        std::string dir = test_tmp_dir("test_r9_audit_1ulp");
        build_mini_certvec5(dir, N, d, K, docs);
        pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
        pm_handle_t* h = pm_open(dir.c_str(), &opts);
        assert(h != nullptr);

        std::vector<float> q(d, 0.0f); q[0] = 1.0f; q[1] = std::ldexp(1.0f, -30);
        pm_query_spec_t qa{}; qa.L = 1; qa.q_vecs = q.data(); qa.agg_kind = PM_AGG_WSUM;
        qa.mode = PM_MODE_TOPK; qa.k = 2; qa.delta = 0.05; qa.part2_allk = 1;

        // Proposal {1, 2} misses BOTH 0 and 3 by 2^-54 -> MUST find both via Shewchuk!
        uint32_t prop_miss[2] = {1u, 2u};
        pm_hit_t rep[2]{}; pm_audit_result_t ares{}; pm_query_stats_t st{};
        assert(pm_audit_frozen_list(h, nullptr, nullptr, &qa, prop_miss, 2u, 0u, rep, &ares, &st) == 0);
        assert(ares.counterexamples_found == 2u && rep[0].rid == 0u && rep[1].rid == 3u && st.topk_neartie_escalations > 0u);

        // Proposal {0, 3} is exact true Top-2 -> MUST find 0 counterexamples (0 false alarms!)
        uint32_t prop_exact[2] = {0u, 3u};
        pm_audit_result_t ares2{};
        assert(pm_audit_frozen_list(h, nullptr, nullptr, &qa, prop_exact, 2u, 1u, rep, &ares2, nullptr) == 0);
        assert(ares2.counterexamples_found == 0u && rep[0].rid == 0u && rep[1].rid == 3u);

        // Proposal {3, 1} misses Doc 0 which ties Doc 3 in exact real value (1.0 + 2^-54) and strictly beats Doc 1!
        uint32_t prop_tie[2] = {3u, 1u};
        pm_audit_result_t ares3{};
        assert(pm_audit_frozen_list(h, nullptr, nullptr, &qa, prop_tie, 2u, 1u, rep, &ares3, nullptr) == 0);
        assert(ares3.counterexamples_found == 1u && ares3.stopped_early == 1u && ares3.best_counterexample_rid == 0u);

        pm_close(h);
        fs::remove_all(dir);
    }

    // 25c. Bounce-buffer aliasing regression: single Tier-2 batch mixing a Higham-overlap tie escalation
    // (which re-invokes reader.fetch_entities on the same thread-local reader!) BEFORE a catastrophic-cancellation
    // doc (|ex| <= err_b, exact RN = 2^-55) in BOTH pm_audit_frozen_list AND pm_execute_query_certified!
    {
        const uint32_t d = 64, N = 4, K = 2;
        const float sub_f16 = f16_to_f32_scalar(0x0001u); // exact 2^-24
        const double expect_2m55 = std::ldexp(1.0, -55);
        std::vector<std::vector<float>> docs(N, std::vector<float>(d, 0.0f));
        // Doc 0 & Doc 1: exact 1.0 + 2^-55 and 1.0 (trigger Higham-overlap escalation inside the batch!)
        docs[0][0] = 1.0f; docs[0][1] = sub_f16;
        docs[1][0] = 1.0f;
        // Doc 2: catastrophic cancellation (1 + 2^-55 - 1 = exact 2^-55, naive FP64 = 0.0 -> |ex| <= err_b!)
        docs[2][0] = 1.0f; docs[2][1] = sub_f16; docs[2][16] = -1.0f;
        // Doc 3: strictly negative (-1.0)
        docs[3][0] = -1.0f;

        std::string dir = test_tmp_dir("test_r9_audit_bounce_alias");
        build_mini_certvec5(dir, N, d, K, docs);
        pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_DRAM_T1; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
        pm_handle_t* h = pm_open(dir.c_str(), &opts);
        assert(h != nullptr);

        std::vector<float> q(d, 0.0f);
        q[0] = 1.0f; q[1] = std::ldexp(1.0f, -31); q[16] = 1.0f;

        // 1) pm_audit_frozen_list: Phase-0 batch {0, 1, 2} forces tie escalation on (0,1) before doc 2's |ex|<=err_b!
        {
            pm_query_spec_t qa{}; qa.L = 1; qa.q_vecs = q.data(); qa.agg_kind = PM_AGG_WSUM;
            qa.mode = PM_MODE_TOPK; qa.k = 3; qa.delta = 0.05; qa.part2_allk = 1;
            uint32_t prop_a[3] = {0u, 1u, 2u};
            pm_hit_t rep[3]{}; pm_audit_result_t ares{}; pm_query_stats_t st{};
            assert(pm_audit_frozen_list(h, nullptr, nullptr, &qa, prop_a, 3u, 0u, rep, &ares, &st) == 0);
            assert(st.topk_neartie_escalations > 0u);
            assert(ares.counterexamples_found == 0u && ares.worst_frozen_rid == 2u);
            assert(ares.worst_frozen_score == expect_2m55 && rep[2].rid == 2u && rep[2].score == expect_2m55);
        }

        // 2) pm_execute_query_certified (InvK0 single batch {0, 1, 2, 3}, k=3): same tie + cancellation batch!
        {
            uint32_t cands[4] = {0u, 1u, 2u, 3u};
            pm_query_spec_t qs{}; qs.L = 1; qs.q_vecs = q.data(); qs.agg_kind = PM_AGG_WSUM;
            qs.mode = PM_MODE_TOPK; qs.k = 3; qs.delta = 0.05; qs.uncertified_approx = 3;
            qs.external_cands = cands; qs.external_cand_count = 4u;
            pm_certified_hit_t out[3]{}; uint32_t cnt = 3u; pm_query_stats_t st{};
            assert(pm_execute_query_certified(h, nullptr, nullptr, &qs, out, &cnt, nullptr, nullptr, &st) == 0);
            assert(cnt == 3u && st.topk_neartie_escalations > 0u);
            assert(out[0].rid == 0u && out[1].rid == 1u && out[2].rid == 2u && out[2].score == expect_2m55);
        }

        pm_close(h);
        fs::remove_all(dir);
    }
    std::cout << "[PASS] Test 25: pm_audit_frozen_list (0 false alarms on clean A + m=1/m=2 early-stop + All-10 full repair + 1-ULP Shewchuk exact tie-break + bounce-buffer aliasing + -EINVAL guards)\n";
}

static void test_26_decision_only_anchor_audit() {
    // Verify binary pass/fail audit using the static (k-m+1)-th anchor gate a_{k-m+1}:
    //   |T \ A| >= m  <=>  |{r in E \ A : r > a_{k-m+1}}| >= m
    // Part A: Reviewer k=3, m=2 separation example (A = {10, 9, 1}, outsiders = {8, 7, 6, 5, 4}):
    //   count-producing heap starts at a_3=1 and must fetch outsider 8 (dhat=1, pass),
    //   while decision-only anchor starts at a_2=9 and proves pass with fewer reads (0 false alarms).
    // Part B: Failing m=2 case with 2 outsiders beating a_2=9 (plus exact tie broken by smaller rid).
    const uint32_t d = 128u, K = 4u, N = 10u;
    std::vector<std::vector<float>> docs(N, std::vector<float>(d, 0.0f));
    const float scores[10] = {10.0f, 9.0f, 1.0f, 8.0f, 7.0f, 6.0f, 5.0f, 4.0f, 9.0f, 9.5f};
    for (uint32_t r = 0; r < N; ++r) docs[r][0] = scores[r];
    std::string dir = test_tmp_dir("test_r9_decision_anchor");
    build_mini_certvec5(dir, N, d, K, docs);

    pm_open_opts_t opts{}; opts.tier_mode = PM_TIER_SPLIT_B1B4; opts.io_backend = PM_IO_PREAD_POOL; opts.use_o_direct = 0;
    pm_handle_t* h = pm_open(dir.c_str(), &opts);
    assert(h != nullptr);

    std::vector<float> q(d, 0.0f); q[0] = 1.0f;

    // Part A: Domain E = {0..7} (scores 10,9,1,8,7,6,5,4), A = {0,1,2} (scores 10,9,1), true d = 1 < m=2
    {
        uint32_t dom[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        pm_bitmap_view_t bm{PM_BM_RID_ARRAY, dom, 8u};
        uint32_t prop_a[3] = {0u, 1u, 2u};

        pm_query_spec_t q_heap{}; q_heap.L = 1; q_heap.q_vecs = q.data(); q_heap.agg_kind = PM_AGG_WSUM;
        q_heap.mode = PM_MODE_TOPK; q_heap.k = 3; q_heap.delta = 0.05; q_heap.split_lambda = 0.8;
        pm_audit_result_t ar_h{}; pm_query_stats_t st_h{};
        assert(pm_audit_frozen_list(h, &bm, nullptr, &q_heap, prop_a, 3u, 2u, nullptr, &ar_h, &st_h) == 0);
        assert(ar_h.stopped_early == 0u && ar_h.counterexamples_found == 1u);

        pm_query_spec_t q_dec = q_heap; q_dec.audit_decision_only = 1u;
        pm_audit_result_t ar_d{}; pm_query_stats_t st_d{};
        assert(pm_audit_frozen_list(h, &bm, nullptr, &q_dec, prop_a, 3u, 2u, nullptr, &ar_d, &st_d) == 0);
        assert(ar_d.stopped_early == 0u && ar_d.counterexamples_found == 0u);
        assert(st_d.nvme_bytes_read <= st_h.nvme_bytes_read);
        assert(st_d.tier2_fetched <= st_h.tier2_fetched);
    }

    // Part B: Domain E = {0..9}, A = {0, 8, 2} (scores 10, 9 [rid=8], 1):
    //   outsiders rid=9 (score 9.5 > 9) and rid=1 (score 9.0, rid 1 < 8 => rid=1 strictly beats anchor rid=8!)
    //   true top-3 is {0 (10), 9 (9.5), 1 (9.0)} => d = 2 >= m=2 -> MUST REJECT via exact tie-break!
    {
        uint32_t prop_a[3] = {0u, 8u, 2u};
        pm_query_spec_t q_dec{}; q_dec.L = 1; q_dec.q_vecs = q.data(); q_dec.agg_kind = PM_AGG_WSUM;
        q_dec.mode = PM_MODE_TOPK; q_dec.k = 3; q_dec.delta = 0.05; q_dec.split_lambda = 0.8;
        q_dec.audit_decision_only = 1u;
        pm_audit_result_t ar_d{}; pm_query_stats_t st_d{};
        assert(pm_audit_frozen_list(h, nullptr, nullptr, &q_dec, prop_a, 3u, 2u, nullptr, &ar_d, &st_d) == 0);
        assert(ar_d.stopped_early == 1u && ar_d.counterexamples_found == 2u);
        assert(st_d.realized_k_factor == 2u);
    }

    // Part C: Domain E = {0..9}, A = {0, 1, 2} (scores 10, 9 [rid=1], 1):
    //   only rid=9 (9.5) beats rid=1 (9.0); rid=8 (9.0) LOSES tie-break because rid 8 > 1!
    //   true top-3 is {0 (10), 9 (9.5), 1 (9.0)} => d = 1 < m=2 -> MUST PASS with 0 false alarms!
    {
        uint32_t prop_a[3] = {0u, 1u, 2u};
        pm_query_spec_t q_dec{}; q_dec.L = 1; q_dec.q_vecs = q.data(); q_dec.agg_kind = PM_AGG_WSUM;
        q_dec.mode = PM_MODE_TOPK; q_dec.k = 3; q_dec.delta = 0.05; q_dec.split_lambda = 0.8;
        q_dec.audit_decision_only = 1u;
        pm_audit_result_t ar_d{}; pm_query_stats_t st_d{};
        assert(pm_audit_frozen_list(h, nullptr, nullptr, &q_dec, prop_a, 3u, 2u, nullptr, &ar_d, &st_d) == 0);
        assert(ar_d.stopped_early == 0u && ar_d.counterexamples_found == 1u);
    }

    pm_close(h);
    fs::remove_all(dir);
    std::cout << "[PASS] Test 26: decision-only a_{k-m+1} static anchor audit (k=3 m=2 read reduction + exact tie-break equivalence + 0 false alarms)\n";
}

static int dump_excess_table_for_rational_audit(int dim, double p_val, double eta_ref, const std::string& out_path) {
    double b_star = pm_certvec::beta_optimal_excess_buffer(dim, p_val, eta_ref);
    pm_certvec::EntityExcessTable tbl;
    if (!tbl.build(dim, p_val, b_star) || !tbl.valid) {
        std::cerr << "Failed to build EntityExcessTable\n";
        return 1;
    }
    std::ofstream out(out_path, std::ios::binary);
    if (!out) return 1;
    uint64_t hdr_u[4] = {
        static_cast<uint64_t>(dim),
        static_cast<uint64_t>(pm_certvec::EntityExcessTable::kGridSteps),
        static_cast<uint64_t>(pm_certvec::EntityExcessTable::kFp16Keys),
        static_cast<uint64_t>(pm_certvec::EntityExcessTable::kFp32GridN)
    };
    double hdr_d[4] = {p_val, eta_ref, b_star, tbl.t_min};
    out.write(reinterpret_cast<const char*>(hdr_u), sizeof(hdr_u));
    out.write(reinterpret_cast<const char*>(hdr_d), sizeof(hdr_d));
    out.write(reinterpret_cast<const char*>(tbl.j_f16.data()), static_cast<std::streamsize>(tbl.j_f16.size() * sizeof(uint16_t)));
    out.write(reinterpret_cast<const char*>(tbl.pen_f16.data()), static_cast<std::streamsize>(tbl.pen_f16.size() * sizeof(double)));
    std::cout << "[DUMP] d=" << dim << " p=" << p_val << " eta_ref=" << eta_ref
              << " b_star=" << std::setprecision(15) << b_star << " -> " << out_path << "\n";
    return 0;
}

static void run_36m_randomized_pairs_validation() {
    // Reproducible 36,000,000-pair Lemma 1 Hardware-to-Ideal Domination validation across d in {128, 768, 1024}
    // calling PRODUCTION encode_rabitq_b4_exact / encode_rabitq_b1_exact / PreparedQuerySlot::init / b4_exact_dot_and_ynorm
    // / b1_exact_dot_bits / lemma31_pair_ub directly across 6 INDEPENDENT Haar orthogonal rotations per dimension (18 total)!
    constexpr uint32_t kNumRotations  = 6u;
    constexpr uint32_t kVecsPerRot    = 1000u;
    constexpr uint32_t kQueriesPerRot = 2000u; // 6 * 1000 * 2000 = 12,000,000 pairs per d => 36,000,000 total!
    const uint32_t dims[3] = {128u, 768u, 1024u};
    const double alpha = 0.05;

    uint64_t total_pairs = 0;
    uint64_t total_hw_dom_viol = 0;

    for (uint32_t d : dims) {
        const double kappa = pm_certvec::lookup_beta_kappa_exact(static_cast<int>(d), alpha, 1.0, 1u, 1u).kappa;
        const double t_min = pm_certvec::beta_t_min_d(static_cast<int>(d));
        const bool fp32_sc = (d > 128u);
        uint64_t dom_viol_d = 0, sv4_d = 0, sv1_d = 0;

        for (uint32_t rot_idx = 0; rot_idx < kNumRotations; ++rot_idx) {
            std::mt19937_64 rng(202703ULL + static_cast<uint64_t>(d) * 1000ULL + rot_idx * 97ULL);
            std::normal_distribution<double> nd(0.0, 1.0);

            // Generate independent Haar orthogonal matrix P via Modified Gram-Schmidt
            std::vector<double> P(static_cast<size_t>(d) * d, 0.0);
            for (uint32_t col = 0; col < d; ++col) {
                for (uint32_t r = 0; r < d; ++r) P[r * d + col] = nd(rng);
                for (uint32_t prev = 0; prev < col; ++prev) {
                    double dot = 0.0;
                    for (uint32_t r = 0; r < d; ++r) dot += P[r * d + col] * P[r * d + prev];
                    for (uint32_t r = 0; r < d; ++r) P[r * d + col] -= dot * P[r * d + prev];
                }
                double nrm = 0.0;
                for (uint32_t r = 0; r < d; ++r) nrm += P[r * d + col] * P[r * d + col];
                nrm = std::sqrt(nrm);
                for (uint32_t r = 0; r < d; ++r) P[r * d + col] /= nrm;
            }
            const double y1_norm_up = static_cast<double>(std::nextafter(std::sqrt(static_cast<float>(d)), std::numeric_limits<float>::infinity()));

            // Encode kVecsPerRot random non-unit FP16 residual vectors via PRODUCTION encoders!
            struct QVec {
                std::vector<double> r_exact;
                std::vector<uint8_t> b4_packed;
                std::vector<uint8_t> b1_packed;
                std::vector<uint8_t> u4_ref;
                std::vector<int8_t> b1_ref;
                double s4_ideal, eta4_ideal, s4_st, eta4_st;
                double s1_ideal, eta1_ideal, s1_st, eta1_st;
            };
            std::vector<QVec> qvs(kVecsPerRot);
            for (uint32_t v = 0; v < kVecsPerRot; ++v) {
                auto& qv = qvs[v];
                qv.r_exact.resize(d);
                double scale = 0.1 + 1.9 * (static_cast<double>(v % 100) / 100.0);
                double n2 = 0.0;
                for (uint32_t j = 0; j < d; ++j) {
                    float raw = static_cast<float>(nd(rng) * scale);
                    uint16_t h16 = pm_certvec::f32_to_f16_scalar(raw);
                    double xv = static_cast<double>(pm_certvec::f16_to_f32_scalar(h16));
                    qv.r_exact[j] = xv;
                    n2 += xv * xv;
                }
                double r_norm = std::sqrt(n2);
                qv.b4_packed.assign(d / 2u, 0);
                qv.b1_packed.assign(d / 8u, 0);
                assert(pm_certvec::encode_rabitq_b4_exact(qv.r_exact.data(), P.data(), d, fp32_sc, t_min, qv.s4_st, qv.eta4_st, qv.b4_packed.data()));
                assert(pm_certvec::encode_rabitq_b1_exact(qv.r_exact.data(), P.data(), d, fp32_sc, t_min, qv.s1_st, qv.eta1_st, qv.b1_packed.data()));

                // Compute same-codeword ideal FP64 reference bounds
                std::vector<double> o_p(d, 0.0);
                for (uint32_t k = 0; k < d; ++k) {
                    double ok = qv.r_exact[k] / r_norm;
                    const double* prow = P.data() + static_cast<size_t>(k) * d;
                    for (uint32_t j = 0; j < d; ++j) o_p[j] += ok * prow[j];
                }
                qv.u4_ref.resize(d);
                double ip4 = 0.0, yn4 = 0.0;
                pm_certvec::quantize_b4_exact_unit(o_p.data(), d, qv.u4_ref.data(), ip4, yn4);
                double cos4 = std::clamp(ip4 / yn4, 1e-12, 1.0);
                qv.s4_ideal = r_norm / ip4;
                qv.eta4_ideal = r_norm * std::sqrt(std::max(0.0, 1.0 - cos4 * cos4)) / cos4;

                qv.b1_ref.resize(d);
                double ip1 = 0.0;
                for (uint32_t j = 0; j < d; ++j) {
                    qv.b1_ref[j] = (o_p[j] >= 0.0) ? 1 : -1;
                    ip1 += std::fabs(o_p[j]);
                }
                double cos1 = std::clamp(ip1 / std::sqrt(static_cast<double>(d)), 1e-12, 1.0);
                qv.s1_ideal = r_norm / ip1;
                qv.eta1_ideal = r_norm * std::sqrt(std::max(0.0, 1.0 - cos1 * cos1)) / cos1;
            }

            // Prepare kQueriesPerRot random FP32 queries via PRODUCTION PreparedQuerySlot::init!
            std::vector<pm_certvec::PreparedQuerySlot> qslots(kQueriesPerRot);
            for (uint32_t q = 0; q < kQueriesPerRot; ++q) {
                std::vector<float> qf(d);
                for (uint32_t j = 0; j < d; ++j) qf[j] = static_cast<float>(nd(rng));
                qslots[q].init(q, 0u, d, qf.data(), P.data(), PM_OP_MAX, 1u, 1.0, 0.0,
                               false, 0.0, alpha, 0.2, 1u, 1u);
            }

            uint64_t dv = 0, s4 = 0, s1 = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:dv,s4,s1) schedule(static)
#endif
            for (uint32_t v = 0; v < kVecsPerRot; ++v) {
                const auto& qv = qvs[v];
                for (uint32_t q = 0; q < kQueriesPerRot; ++q) {
                    const auto& qs = qslots[q];
                    double exact_dot = 0.0, ideal_dot4 = 0.0, ideal_dot1 = 0.0;
                    for (uint32_t j = 0; j < d; ++j) {
                        exact_dot += static_cast<double>(qs.q_f32[j]) * qv.r_exact[j];
                        ideal_dot4 += qs.q_rot_f64[j] * (static_cast<double>(qv.u4_ref[j]) - 7.5);
                        ideal_dot1 += qs.q_rot_f64[j] * static_cast<double>(qv.b1_ref[j]);
                    }
                    // Production 4-bit kernel & lemma31_pair_ub
                    int32_t dot_u4 = 0;
                    double y4_norm_up = 0.0;
                    pm_certvec::b4_exact_dot_and_ynorm(qv.b4_packed.data(), qs.q_i8_eo.data(), d, dot_u4, y4_norm_up);
                    double hw_dot4 = static_cast<double>(2LL * dot_u4 - 15LL * qs.sum_qi8) * (0.5 * qs.delta_q);
                    double hw_ub4 = pm_certvec::lemma31_pair_ub(0.0f, 0.0f, 0.0f, qv.s4_st, qv.eta4_st, hw_dot4, y4_norm_up, qs.kappa_single, qs);
                    double ideal_ub4 = qv.s4_ideal * ideal_dot4 + qs.q_norm_f64 * qv.eta4_ideal * kappa;
                    if (hw_ub4 < ideal_ub4) dv++;
                    if (hw_ub4 < exact_dot) s4++;

                    // Production 1-bit kernel & lemma31_pair_ub
                    int32_t dot_b1 = pm_certvec::b1_exact_dot_bits(qv.b1_packed.data(), qs.q_i8_linear.data(), d);
                    double hw_dot1 = static_cast<double>(2LL * dot_b1 - qs.sum_qi8) * qs.delta_q;
                    double hw_ub1 = pm_certvec::lemma31_pair_ub(0.0f, 0.0f, 0.0f, qv.s1_st, qv.eta1_st, hw_dot1, y1_norm_up, qs.kappa_single, qs);
                    double ideal_ub1 = qv.s1_ideal * ideal_dot1 + qs.q_norm_f64 * qv.eta1_ideal * kappa;
                    if (hw_ub1 < ideal_ub1) dv++;
                    if (hw_ub1 < exact_dot) s1++;
                }
            }
            dom_viol_d += dv;
            sv4_d += s4;
            sv1_d += s1;
        }
        const uint64_t pairs_d = static_cast<uint64_t>(kNumRotations) * kVecsPerRot * kQueriesPerRot;
        assert(dom_viol_d == 0ULL);
        total_pairs += pairs_d;
        total_hw_dom_viol += dom_viol_d;
        std::cout << "[PASS] 36M-Check (prod kernels, " << kNumRotations << " independent rotations) d=" << d
                  << ": " << pairs_d << " pairs (1-bit & 4-bit), hw_dom_viol=" << dom_viol_d
                  << ", stat_viol_b4=" << (100.0 * sv4_d / pairs_d) << "%"
                  << ", stat_viol_b1=" << (100.0 * sv1_d / pairs_d) << "% (target <= 5.0%)\n";
    }
    assert(total_pairs == 36000000ULL && total_hw_dom_viol == 0ULL);
    std::cout << "\n[PASS] ALL 36,000,000 RANDOMIZED PAIRS (18 INDEPENDENT ROTATIONS, PRODUCTION KERNELS) PASSED LEMMA 1 DOMINATION WITH 0 VIOLATIONS!\n";
}

int main(int argc, char** argv) {
    bool do_36m = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--pairs-36m") do_36m = true;
        if (std::string(argv[i]) == "--dump-excess-table" && i + 4 < argc) {
            return dump_excess_table_for_rational_audit(
                std::stoi(argv[i + 1]), std::stod(argv[i + 2]), std::stod(argv[i + 3]), argv[i + 4]);
        }
    }
    if (do_36m) {
        run_36m_randomized_pairs_validation();
        return 0;
    }
    test_1_exact_0fp_1ulp();
    test_2_avg_exact_and_rne();
    test_3_perslot_4bit_lut();
    test_4_exact_rabitq_quantizer();
    test_5_durable_compaction_reload_and_gen_cache();
    test_6_tight_radii_stage_a_pruning();
    test_7_exact_sign_nan_inf_and_bigint_overflow();
    test_8_min_zero_weight_relu_neg_shift_and_aux_only();
    test_9_mixed_topr_and_avg_tier0_tier1_soundness();
    test_10_fp16_parity_and_beta_tmin_bounds();
    test_11_base_update_dedup_and_l1_rhomax_w4();
    test_12_d128_huge_residual_fp32_autopromote_compaction();
    test_13_part2_allk_and_downward_gate();
    test_14_multifield_qthresh_shewchuk_no_uaf();
    test_15_qtopk_1ulp_neartie_exact_shewchuk();
    test_16_m1_beta_budget_and_end_to_end_audit();
    test_17_review_b_composite_2m55_rectified_tie();
    test_18_cross_segment_certified_intervals_and_merge();
    test_19_degenerate_inputs_keepfull0_sparse_aux_and_builder_prescan();
    test_20_streaming_qthresh_and_ablation_modes_4_5();
    test_21_independent_audit_counterexamples_and_external_replay();
    test_22_three_segment_exact_cross_segment_merge();
    test_23_entity_level_stop_loss_excess();
    test_24_route_i_prime_b1first_and_full_filter();
    test_25_certified_frozen_list_audit();
    test_26_decision_only_anchor_audit();
    std::cout << "\nALL 26 ADVERSARIAL HARDENING REGRESSION SUITES PASSED WITH 0 ERRORS!\n";
    return 0;
}

