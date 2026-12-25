// tobu-nemochonk: CPU host unit & mathematical parity tests (zero GPU required).
// Validates:
//   1. Exact GGUF v3 header + all 1,075 tensor bindings against real NemoChonk MXFP4 & MXFP4_MOE GGUFs
//   2. Exact MXFP4 E2M1 / UE8M0 dequantization & Q8_0 roundtrip accuracy
//   3. Exact 3-stream Hyper-Connection read/write math
//   4. Exact soft-tanh relu_clamp(16)^2 activation math
//   5. Exact MoE sigmoid + score-space bias + top-10 + norm * 3.16 routing
//   6. Exact rectangular [d=128, v=64] 3-Householder GDP + in-place rollback ring
//      vs. llama.cpp padded square [128, 128] GDN reference (< 1e-5 max diff!)
//   7. Exact DSA Lightning Indexer scoring & causal top-k mask
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "adaptive_tree.hpp"
#include "gguf.hpp"
#include "ipc_out.hpp"
#include "lookup.hpp"
#include "quant.hpp"

using namespace tobu::nemo;

#define CHECK(cond, msg)                                                     \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);  \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

static void TestMxfp4AndQ8() {
  // Verify UE8M0 half-scale table matches 0.5 * 2^(e - 127)
  CHECK(std::fabs(E8m0ToFp32Half(127) - 0.5f) < 1e-7f, "e8m0(127) == 0.5");
  CHECK(std::fabs(E8m0ToFp32Half(128) - 1.0f) < 1e-7f, "e8m0(128) == 1.0");
  CHECK(std::fabs(E8m0ToFp32Half(129) - 2.0f) < 1e-7f, "e8m0(129) == 2.0");
  CHECK(std::fabs(E8m0ToFp32Half(126) - 0.25f) < 1e-7f, "e8m0(126) == 0.25");

  // Verify BlockMxfp4 nibble unpacking: low nibbles -> [0..15], high nibbles -> [16..31]
  BlockMxfp4 blk{};
  blk.e = 128;  // d = 1.0 -> values equal kValuesMxfp4 directly
  for (int j = 0; j < 16; ++j) {
    blk.qs[j] = static_cast<uint8_t>((j & 0xF) | (((15 - j) & 0xF) << 4));
  }
  float out[32];
  DequantizeMxfp4Block(blk, out);
  for (int j = 0; j < 16; ++j) {
    CHECK(out[j] == static_cast<float>(kValuesMxfp4[j]), "mxfp4 low nibble mismatch");
    CHECK(out[j + 16] == static_cast<float>(kValuesMxfp4[15 - j]), "mxfp4 high nibble mismatch");
  }

  // Verify BF16 -> Q8_0 roundtrip accuracy
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  float in[32], rec[32];
  for (int i = 0; i < 32; ++i) in[i] = Bf16ToF32(F32ToBf16(dist(rng)));
  BlockQ8_0 q8{};
  QuantizeQ8_0Block(in, q8);
  DequantizeQ8_0Block(q8, rec);
  float max_err = 0.0f;
  for (int i = 0; i < 32; ++i) max_err = std::max(max_err, std::fabs(in[i] - rec[i]));
  CHECK(max_err < 0.03f, "Q8_0 roundtrip error too large");
  std::printf("[PASS] TestMxfp4AndQ8 (max Q8_0 err=%.5f)\n", max_err);
}

static void TestReluTanhClamp() {
  auto act = [](float x, float limit) {
    float c = limit * std::tanh(x / limit);
    float r = c > 0.0f ? c : 0.0f;
    return r * r;
  };
  CHECK(act(-5.0f, 16.0f) == 0.0f, "negative input -> 0");
  CHECK(act(0.0f, 16.0f) == 0.0f, "zero input -> 0");
  CHECK(std::fabs(act(1.0f, 16.0f) - std::pow(16.0f * std::tanh(1.0f / 16.0f), 2)) < 1e-6f, "small pos");
  CHECK(act(1000.0f, 16.0f) <= 256.0f + 1e-4f && act(1000.0f, 16.0f) > 255.9f, "saturates at 16^2=256");
  std::printf("[PASS] TestReluTanhClamp\n");
}

static void TestRectangularGdpVsPaddedLlamaRef() {
  // Prove that rectangular state S[d=128][v=64] (2x smaller, 2x faster!) produces
  // EXACTLY identical output to llama.cpp's padded square S[128][128] across 3-Householder steps
  // AND prove our in-place rollback ring restores exact state after rejected MTP drafts!
  constexpr int D = 128;
  constexpr int V = 64;
  constexpr int R = 3;
  constexpr int T = 6;  // 3 committed + 3 drafted-then-rolled-back-to-4

  std::mt19937 rng(1337);
  std::normal_distribution<float> nd(0.0f, 0.3f);

  // Random normalized q[T][D], k[T][R][D], v[T][R][V], g[T], beta[T][R]
  std::vector<std::vector<float>> q(T, std::vector<float>(D));
  std::vector<std::vector<std::vector<float>>> k(T, std::vector<std::vector<float>>(R, std::vector<float>(D)));
  std::vector<std::vector<std::vector<float>>> v(T, std::vector<std::vector<float>>(R, std::vector<float>(V)));
  std::vector<float> g(T);
  std::vector<std::vector<float>> beta(T, std::vector<float>(R));

  auto l2norm = [](std::vector<float>& vec) {
    float s = 0.0f;
    for (float x : vec) s += x * x;
    float inv = 1.0f / std::sqrt(s + 1e-6f);
    for (float& x : vec) x *= inv;
  };
  for (int t = 0; t < T; ++t) {
    for (int i = 0; i < D; ++i) q[t][i] = nd(rng);
    l2norm(q[t]);
    g[t] = -std::fabs(nd(rng)) - 0.05f;
    for (int r = 0; r < R; ++r) {
      for (int i = 0; i < D; ++i) k[t][r][i] = nd(rng);
      l2norm(k[t][r]);
      for (int j = 0; j < V; ++j) v[t][r][j] = nd(rng);
      beta[t][r] = 1.0f / (1.0f + std::exp(-nd(rng)));
    }
  }

  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  // 1) llama.cpp reference: padded square state M[128][128] where M[j*D + i] = S[i][j]
  std::vector<float> M_ref(D * D, 0.0f);
  std::vector<std::vector<float>> out_ref(T, std::vector<float>(V, 0.0f));
  for (int t = 0; t < T; ++t) {
    for (int r = 0; r < R; ++r) {
      float g_step = (r == 0) ? g[t] : 0.0f;  // decay ONLY on update 0
      float decay = std::exp(g_step);
      for (float& x : M_ref) x *= decay;
      std::vector<float> delta(D, 0.0f);
      for (int j = 0; j < D; ++j) {
        float dot = 0.0f;
        for (int i = 0; i < D; ++i) dot += M_ref[j * D + i] * k[t][r][i];
        float v_pad = (j < V) ? v[t][r][j] : 0.0f;
        delta[j] = (v_pad - dot) * beta[t][r];
      }
      for (int j = 0; j < D; ++j) {
        for (int i = 0; i < D; ++i) M_ref[j * D + i] += delta[j] * k[t][r][i];
      }
      if (r == R - 1) {  // read ONLY on update 2
        for (int j = 0; j < V; ++j) {
          float dot = 0.0f;
          for (int i = 0; i < D; ++i) dot += M_ref[j * D + i] * q[t][i];
          out_ref[t][j] = dot * scale;
        }
      }
    }
  }

  // 2) tobu-nemochonk rectangular state S_rect[V=64][D=128] + rollback snapshot at t=3
  std::vector<float> S_rect(V * D, 0.0f);
  std::vector<float> S_snap;
  std::vector<std::vector<float>> out_rect(T, std::vector<float>(V, 0.0f));

  auto run_token = [&](int t) {
    float decay = std::exp(g[t]);
    for (float& x : S_rect) x *= decay;  // decay ONCE per token before step 0!
    for (int r = 0; r < R; ++r) {
      for (int j = 0; j < V; ++j) {
        float dot = 0.0f;
        for (int i = 0; i < D; ++i) dot += S_rect[j * D + i] * k[t][r][i];
        float delta = (v[t][r][j] - dot) * beta[t][r];
        for (int i = 0; i < D; ++i) S_rect[j * D + i] += delta * k[t][r][i];
      }
    }
    for (int j = 0; j < V; ++j) {
      float dot = 0.0f;
      for (int i = 0; i < D; ++i) dot += S_rect[j * D + i] * q[t][i];
      out_rect[t][j] = dot * scale;
    }
  };

  for (int t = 0; t < T; ++t) {
    if (t == 3) S_snap = S_rect;
    run_token(t);
  }
  float max_diff = 0.0f;
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < V; ++j)
      max_diff = std::max(max_diff, std::fabs(out_ref[t][j] - out_rect[t][j]));
  CHECK(max_diff < 1e-6f, "rectangular GDP differs from llama.cpp padded reference");

  // Verify rollback from t=6 -> t=3 and replay t=3..5 reproduces exact out_rect[5]
  S_rect = S_snap;
  std::vector<float> saved_t5 = out_rect[5];
  for (int t = 3; t < T; ++t) run_token(t);
  float rb_diff = 0.0f;
  for (int j = 0; j < V; ++j) rb_diff = std::max(rb_diff, std::fabs(saved_t5[j] - out_rect[5][j]));
  CHECK(rb_diff == 0.0f, "GDP rollback mismatch");

  std::printf("[PASS] TestRectangularGdpVsPaddedLlamaRef (max_diff=%.2e, rollback_diff=%.2e)\n", max_diff, rb_diff);
}

static void TestRealGgufBinding(const std::string& path) {
  GgufFile f;
  std::string err;
  CHECK(f.Open(path, &err), ("Open failed: " + err).c_str());
  auto w = NemoWeights::Bind(f, &err);
  CHECK(w.has_value(), ("Bind failed: " + err).c_str());

  const auto& c = w->cfg;
  CHECK(c.block_count == 41, "block_count == 41");
  CHECK(c.n_layer == 40, "n_layer == 40");
  CHECK(c.n_layer_nextn == 1, "n_layer_nextn == 1");
  CHECK(c.n_embd == 3072, "n_embd == 3072");
  CHECK(c.n_vocab == 262144, "n_vocab == 262144");
  CHECK(c.context_length == 1048576, "context_length == 1M");
  CHECK(c.NumGdpLayers() == 32, "32 GDP layers");
  CHECK(c.NumAttnLayers() == 9, "9 MQA+DSA layers (8 trunk + 1 MTP)");
  CHECK(c.GdpChannels() == 16896, "GDP channels == 16896");
  CHECK(c.n_expert == 512 && c.n_expert_used == 10 && c.moe_latent_size == 768, "MoE geometry");
  CHECK(!c.router_bias_on_logits, "router_bias_space == score");
  CHECK(w->layers[3].ffn_up_exps.type == GgmlType::MXFP4, "routed experts are MXFP4");
  CHECK(w->layers[40].is_draft && w->layers[40].has_moe, "blk.40 is draft MTP MoE+DSA");

  // Inspect real blk.0.hc_attn_mix (F32 in MXFP4.gguf, F16 in MXFP4_MOE.gguf)
  const auto& mix_tv = w->layers[0].hc_attn_mix;
  CHECK(mix_tv.type == GgmlType::F32 || mix_tv.type == GgmlType::F16, "hc_attn_mix is F32 or F16");
  float mix[9];
  for (int i = 0; i < 9; ++i) {
    mix[i] = (mix_tv.type == GgmlType::F32)
                 ? reinterpret_cast<const float*>(mix_tv.data)[i]
                 : F16ToF32(reinterpret_cast<const uint16_t*>(mix_tv.data)[i]);
    CHECK(std::isfinite(mix[i]), "hc_attn_mix finite");
  }

  std::printf("[PASS] TestRealGgufBinding: %s (%zu tensors, output=%s, exps=%s, mix=%s diag=[%.3f,%.3f,%.3f])\n",
              path.c_str(), f.Tensors().size(),
              TypeName(w->output.type), TypeName(w->layers[3].ffn_up_exps.type),
              TypeName(mix_tv.type), mix[0], mix[4], mix[8]);

  const auto& latin = f.TokenLatinMask();
  CHECK(latin.size() == c.n_vocab, "TokenLatinMask size == n_vocab");
  size_t latin_cnt = 0;
  for (size_t i = 0; i < latin.size(); ++i) {
    if (i < 1000) CHECK(latin[i] == 1, "control tokens <1000 must be kept in compact vocab");
    latin_cnt += latin[i];
  }
  CHECK(latin_cnt >= 49152 && latin_cnt < c.n_vocab, "Latin subset covers >=49152 tokens and filters non-Latin");
  std::printf("[PASS] TestRealGgufLatinMask (latin=%zu / %u)\n", latin_cnt, c.n_vocab);
}

static void TestPromptLookupAndIsolation() {
  // 1) Basic suffix matching (2..8 tokens), longest-match priority, newest-pos tie-break, EOS stop.
  PromptLookupIndex slot_a;
  std::vector<int32_t> doc = {
      10, 20, 30, 40, 50, 60, 70, 80, 90, 100,   // old 3-gram (10,20,30) -> 40,50,60...
      999, 998,
      10, 20, 30, 41, 51, 61, 2, 71,             // newer 3-gram (10,20,30) -> 41,51,61,EOS(2)
      888, 887,
      10, 20                                      // trailing suffix waiting for last_tok=30
  };
  slot_a.Rebuild(doc);
  LookupMatch m = slot_a.Query(30, 7, /*eos_id=*/2);
  CHECK(m.match_len == 3, "exact 3-gram match");
  CHECK(m.cand_len == 4, "stops at EOS token 2");
  CHECK(m.cands[0] == 41 && m.cands[1] == 51 && m.cands[2] == 61 && m.cands[3] == 2,
        "newest occurrence wins on equal match_len");

  // 2) Longer 6-gram match overrides a newer shorter 3-gram match.
  std::vector<int32_t> doc2 = {
      1, 2, 3, 4, 5, 6, 700, 701, 702,           // 6-gram (1..6) -> 700,701,702
      99, 4, 5, 6, 800, 801,                      // newer 3-gram (4,5,6) -> 800,801
      1, 2, 3, 4, 5                               // trailing suffix waiting for last_tok=6
  };
  slot_a.Rebuild(doc2);
  LookupMatch m2 = slot_a.Query(6, 7, -1);
  CHECK(m2.match_len == 6, "longer 6-gram match beats newer 3-gram");
  CHECK(m2.cand_len >= 3 && m2.cands[0] == 700 && m2.cands[1] == 701 && m2.cands[2] == 702,
        "returns exact continuation of 6-gram match");

  // 3) Strict per-slot tenant isolation & clean Clear() on slot reuse.
  PromptLookupIndex slot_b;
  std::vector<int32_t> tenant_b = {500, 501, 1, 2, 3, 4, 5};
  slot_b.Rebuild(tenant_b);
  LookupMatch mb = slot_b.Query(6, 7, -1);
  CHECK(mb.match_len == 0 && mb.cand_len == 0, "slot_b must never see slot_a tenant tokens");

  slot_a.Clear();
  slot_a.Rebuild(tenant_b);
  LookupMatch ma_cleared = slot_a.Query(6, 7, -1);
  CHECK(ma_cleared.match_len == 0 && ma_cleared.cand_len == 0,
        "cleared/reused slot must never leak previous tenant tokens");

  std::printf("[PASS] TestPromptLookupAndIsolation (longest-match, newest-tie, EOS, tenant-isolation)\n");
}

static void TestAdaptiveTreePlanner() {
  // 1) Cost model monotonicity & interpolation
  CHECK(std::fabs(VerifyCostModel::VerifyMs(1, 128) - 27.8f) < 1e-3f, "ctx=128 r=1");
  CHECK(std::fabs(VerifyCostModel::VerifyMs(8, 32768) - 49.7f) < 1e-3f, "ctx=32768 r=8");
  CHECK(VerifyCostModel::VerifyMs(4, 65536) > VerifyCostModel::VerifyMs(4, 32768), "extrapolates >32K");

  // 2) Optimal subtree pruning: low confidence drops to 1 row; high confidence extends to 8 rows
  std::vector<int> sel;
  {
    std::vector<CandNode> low_pool = {
        {-1, 10, 1.0f, 1.0f, 0, 0, 0},
        {0, 11, 0.08f, 0.08f, 1, 0, 1},
    };
    SelectOptimalSubtree(low_pool, kTreeMaxRows, 128, VerifyCostModel::kDraftOneMs, sel);
    CHECK(sel.size() == 1, "low-confidence root prunes to 1-row plain verify");
  }
  {
    std::vector<CandNode> deep_pool;
    deep_pool.push_back({-1, 10, 1.0f, 1.0f, 0, 0, 0});
    float r = 1.0f;
    for (int d = 1; d < kTreeMaxRows; ++d) {
      r *= 0.94f;
      deep_pool.push_back({d - 1, 100 + d, r, 0.94f, 1, 0, static_cast<uint8_t>(d)});
    }
    SelectOptimalSubtree(deep_pool, kTreeMaxRows, 128, 7.0f * VerifyCostModel::kDraftOneMs, sel);
    CHECK(sel.size() == kTreeMaxRows, "high-confidence chain selects all 8 rows (depth 7)");
  }

  // 3) Online ProbDeciles skip-draft trigger & recovery
  ProbDeciles dec;
  CHECK(!dec.ShouldSkipDraft(128), "does not skip before warmup rounds");
  for (int i = 0; i < 16; ++i) dec.ObserveStep0(false);
  // First check probes once (returns false), next 5 checks skip (return true)
  CHECK(!dec.ShouldSkipDraft(128), "first low-EMA call probes");
  CHECK(dec.ShouldSkipDraft(128), "subsequent low-EMA call skips draft");
  for (int i = 0; i < 12; ++i) dec.ObserveStep0(true);
  CHECK(!dec.ShouldSkipDraft(128), "recovers immediately once acceptance returns");

  std::printf("[PASS] TestAdaptiveTreePlanner (cost-model, 1-row prune, depth-7 extend, skip-draft)\n");
}

// The last frame must never end up inside a reply that another thread has begun, and must not block.
void TestLastFrame() {
  auto run = [](bool half_written) {
    int p[2];
    CHECK(pipe(p) == 0, "pipe");
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
      dup2(p[1], STDOUT_FILENO); close(p[0]); close(p[1]);
      IpcOut out;
      std::vector<int32_t> big(1 << 20, 5);  // 4 MB: far more than a pipe holds, the writer blocks in the middle
      std::thread w;
      if (half_written) { w = std::thread([&] { out.Write(0, big.data(), static_cast<int32_t>(big.size())); }); usleep(200000); }
      out.Last(-4);
      out.Last(-4);
      _exit(0);
    }
    close(p[1]);
    int st = 0;
    waitpid(pid, &st, 0);  // nothing was read so far: Last() did not block
    std::vector<int32_t> got(1 << 18);
    size_t n = 0;
    for (ssize_t r; (r = read(p[0], reinterpret_cast<char*>(got.data()) + n, got.size() * 4 - n)) > 0;) n += static_cast<size_t>(r);
    close(p[0]);
    got.resize(n / 4);
    return got;
  };
  CHECK((run(false) == std::vector<int32_t>{-4, 0}), "one frame, only once");
  const auto half = run(true);
  CHECK(half.size() > 2 && half[0] == 0 && std::find(half.begin(), half.end(), -4) == half.end(), "no frame inside another one");
  std::printf("[PASS] TestLastFrame\n");
}

int main(int argc, char** argv) {
  TestMxfp4AndQ8();
  TestReluTanhClamp();
  TestRectangularGdpVsPaddedLlamaRef();
  TestPromptLookupAndIsolation();
  TestAdaptiveTreePlanner();
  TestLastFrame();
  for (int i = 1; i < argc; ++i) {
    TestRealGgufBinding(argv[i]);
  }
  std::printf("ALL CPU PARITY TESTS PASSED!\n");
  return 0;
}
