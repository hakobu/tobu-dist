// tobu-nemochonk: Standalone CLI parity mode & tobu binary IPC server for Mistral 5 Nano.
//
// CLI parity mode:
//   tobu-nemochonk --model <gguf> --ids <ids_file> --n <max_tokens> [--context 65536] [--draft 0..3]
//
// Binary IPC mode (default when --ids is omitted, compatible with tobu server protocol):
//   stdin/stdout little-endian int32 frames:
//     Request:  cmd, n, data[n]
//     Response: status (0 ok, <0 err), n, data[n]
//   Commands: 0 INFO, 1 RESET, 2 SYNC, 3 STEP, 4 EVAL, 5 LOGITS, 6 SAVE, 7 LOAD, 8 DROP, 11 PEEK, 25 STATS
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "engine.hpp"
#include "ipc_out.hpp"

using namespace tobu::nemo;

namespace {

bool ReadExact(void* dst, size_t bytes) {
  return std::fread(dst, 1, bytes, stdin) == bytes;
}

IpcOut g_out;

void RunIpcLoop(NemoEngine& eng, uint32_t max_ctx) {
  // Every reply passes the fence: after a split timeout no result leaves the process.
  auto WriteReply = [&eng](int32_t status, const int32_t* data, int32_t n) {
    eng.Fence().Check("reply");
    g_out.Write(status, data, n);
  };
  int32_t hdr[2];
  while (ReadExact(hdr, sizeof(hdr))) {
    int32_t cmd = hdr[0];
    int32_t n   = hdr[1];
    std::vector<int32_t> data(n > 0 ? static_cast<size_t>(n) : 0);
    if (n > 0 && !ReadExact(data.data(), static_cast<size_t>(n) * sizeof(int32_t))) break;

    if (cmd == 0) {  // INFO
      int32_t out[9] = {
          static_cast<int32_t>(eng.Config().n_vocab),
          static_cast<int32_t>(max_ctx),
          eng.HasMtp() ? 1 : 0,
          eng.Config().eos_token_id,
          eng.Position(),
          0x4E454D4F, 0x354E414E, 0x00010000, 0x00000001  // state_id ("NEMO5NAN" v1)
      };
      WriteReply(0, out, 9);
    } else if (cmd == 1) {  // RESET
      eng.Reset();
      WriteReply(0, nullptr, 0);
    } else if (cmd == 2) {  // SYNC ids...
      double us = 0.0;
      if (!eng.SyncPrompt(data, &us)) {
        WriteReply(-1, nullptr, 0);
      } else {
        int32_t out[2] = {eng.Position(), static_cast<int32_t>(us)};
        WriteReply(0, out, 2);
      }
    } else if (cmd == 3) {  // STEP max_tokens [draft_depth_override]
      int max_tok = (n >= 1 && data[0] > 0) ? data[0] : 1;
      int draft_ov = (n >= 2) ? data[1] : -1;
      auto st = eng.DecodeGreedy(max_tok, draft_ov);
      std::vector<int32_t> out;
      out.push_back(st.stopped ? 1 : 0);
      out.push_back(static_cast<int32_t>(st.tokens.size()));
      for (int32_t t : st.tokens) out.push_back(t);
      out.push_back(static_cast<int32_t>(st.cycles));
      out.push_back(static_cast<int32_t>(st.drafted));
      out.push_back(static_cast<int32_t>(st.accepted));
      out.push_back(static_cast<int32_t>(st.elapsed_us));
      WriteReply(0, out.data(), static_cast<int32_t>(out.size()));
    } else if (cmd == 4) {  // EVAL token
      if (n < 1 || !eng.EvalToken(data[0])) {
        WriteReply(-1, nullptr, 0);
      } else {
        int32_t pos = eng.Position();
        WriteReply(0, &pos, 1);
      }
    } else if (cmd == 5) {  // LOGITS
      std::vector<float> logits;
      if (!eng.CopyLogits(logits)) {
        WriteReply(-1, nullptr, 0);
      } else {
        WriteReply(0, reinterpret_cast<const int32_t*>(logits.data()), static_cast<int32_t>(logits.size()));
      }
    } else if (cmd == 6 && n >= 1) {  // SAVE slot
      size_t bytes = eng.SaveSnapshot(data[0]);
      int32_t out[2] = {static_cast<int32_t>(bytes & 0xFFFFFFFFu), static_cast<int32_t>(bytes >> 32)};
      WriteReply(0, out, 2);
    } else if (cmd == 7 && n >= 1) {  // LOAD slot
      if (!eng.LoadSnapshot(data[0])) WriteReply(-1, nullptr, 0);
      else { int32_t pos = eng.Position(); WriteReply(0, &pos, 1); }
    } else if (cmd == 8 && n >= 1) {  // DROP slot
      eng.DropSnapshot(data[0]);
      WriteReply(0, nullptr, 0);
    } else if (cmd == 11) {  // PEEK
      int32_t tok = eng.ArgmaxCurrentLogits();
      WriteReply(0, &tok, 1);
    } else if (cmd == 12) {  // STEP_CYCLE: max_left, draft_ov, temp, top_p, min_p, top_k, seed, reseed [, pres, freq, rep, rep_last_n]
      int max_left = (n >= 1 && data[0] > 0) ? data[0] : 1;
      int draft_ov = (n >= 2) ? data[1] : -1;
      SampleParams sp;
      auto as_f = [](int32_t x) { float f; std::memcpy(&f, &x, sizeof(f)); return f; };
      if (n >= 3)  sp.temperature       = as_f(data[2]);
      if (n >= 4)  sp.top_p             = as_f(data[3]);
      if (n >= 5)  sp.min_p             = as_f(data[4]);
      if (n >= 6)  sp.top_k             = data[5];
      if (n >= 7)  sp.seed              = static_cast<uint64_t>(static_cast<uint32_t>(data[6]));
      if (n >= 8)  sp.reseed            = (data[7] != 0);
      if (n >= 9)  sp.presence_penalty  = as_f(data[8]);
      if (n >= 10) sp.frequency_penalty = as_f(data[9]);
      if (n >= 11) sp.repeat_penalty    = as_f(data[10]);
      if (n >= 12) sp.repeat_last_n     = data[11];
      auto st = eng.DecodeCycle(max_left, draft_ov, sp);
      if (st.pool_full) {
        WriteReply(-3, nullptr, 0);
      } else {
        std::vector<int32_t> out;
        out.push_back(st.stopped ? 1 : 0);
        out.push_back(static_cast<int32_t>(st.tokens.size()));
        for (int32_t t : st.tokens) out.push_back(t);
        out.push_back(static_cast<int32_t>(st.cycles));
        out.push_back(static_cast<int32_t>(st.drafted));
        out.push_back(static_cast<int32_t>(st.accepted));
        out.push_back(static_cast<int32_t>(st.elapsed_us));
        WriteReply(0, out.data(), static_cast<int32_t>(out.size()));
      }
    } else if (cmd == 20 && n >= 1) {  // SELECT_SLOT: slot_id
      if (!eng.SelectSlot(data[0])) {
        WriteReply(-1, nullptr, 0);
      } else {
        auto pi = eng.GetPoolInfo();
        int32_t out[4] = {eng.Position(), eng.SlotUsedPages(data[0]), pi.free_pages, pi.total_pages};
        WriteReply(0, out, 4);
      }
    } else if (cmd == 21) {  // POOL_INFO
      auto pi = eng.GetPoolInfo();
      uint64_t sh = eng.ModelStateHash();
      int32_t out[9] = {
          pi.num_slots, pi.max_context, pi.total_pages, pi.used_pages, pi.free_pages,
          pi.page_size, pi.kv_bytes_per_tok,
          static_cast<int32_t>(sh & 0xFFFFFFFFu), static_cast<int32_t>(sh >> 32)
      };
      WriteReply(0, out, 9);
    } else if (cmd == 22 && n >= 2) {  // APPEND_CHUNK: slot_id, compute_logits, ids...
      int sid = data[0];
      bool compute_logits = (data[1] != 0);
      int n_ids = n - 2;
      double us = 0.0;
      int rc = eng.AppendTokensChunk(sid, n_ids > 0 ? (data.data() + 2) : nullptr, n_ids, compute_logits, &us);
      if (rc != 0) {
        WriteReply(rc, nullptr, 0);
      } else {
        auto pi = eng.GetPoolInfo();
        int32_t out[4] = {eng.Position(), static_cast<int32_t>(us), eng.SlotUsedPages(sid), pi.free_pages};
        WriteReply(0, out, 4);
      }
    } else if (cmd == 23 && n >= 1) {  // STEP_BATCH: k, k * [slot_id, max_left, temp, top_p, min_p, top_k, seed, reseed, pres, freq, rep, rep_last_n]
      int k = data[0];
      constexpr int kStride = 12;
      if (k <= 0 || k > kTreeMaxRows || n < 1 + k * kStride) {
        WriteReply(-1, nullptr, 0);
      } else {
        auto as_f = [](int32_t x) { float f; std::memcpy(&f, &x, sizeof(f)); return f; };
        std::vector<int32_t> sids(static_cast<size_t>(k));
        std::vector<int32_t> max_lefts(static_cast<size_t>(k));
        std::vector<SampleParams> sps(static_cast<size_t>(k));
        for (int i = 0; i < k; ++i) {
          const int32_t* p = data.data() + 1 + i * kStride;
          sids[i]              = p[0];
          max_lefts[i]         = p[1];
          sps[i].temperature       = as_f(p[2]);
          sps[i].top_p             = as_f(p[3]);
          sps[i].min_p             = as_f(p[4]);
          sps[i].top_k             = p[5];
          sps[i].seed              = static_cast<uint64_t>(static_cast<uint32_t>(p[6]));
          sps[i].reseed            = (p[7] != 0);
          sps[i].presence_penalty  = as_f(p[8]);
          sps[i].frequency_penalty = as_f(p[9]);
          sps[i].repeat_penalty    = as_f(p[10]);
          sps[i].repeat_last_n     = p[11];
        }
        std::vector<BatchStepOut> outs;
        double us = 0.0;
        if (!eng.DecodeBatchStep(sids, max_lefts, sps, outs, &us)) {
          WriteReply(-1, nullptr, 0);
        } else {
          auto pi = eng.GetPoolInfo();
          std::vector<int32_t> out;
          out.reserve(static_cast<size_t>(3 + k * 3));
          out.push_back(k);
          out.push_back(static_cast<int32_t>(us));
          out.push_back(pi.free_pages);
          for (int i = 0; i < k; ++i) {
            out.push_back(outs[i].status);
            out.push_back(outs[i].stopped ? 1 : 0);
            out.push_back(outs[i].token);
          }
          WriteReply(0, out.data(), static_cast<int32_t>(out.size()));
        }
      }
    } else if (cmd == 30 && n >= 1) {  // STEP_BATCH_SPEC: k, k * [slot_id, max_left, temp, top_p, min_p, top_k, seed, reseed, pres, freq, rep, rep_last_n, budget_hint, prio_flag]
      int k = data[0];
      constexpr int kStride = 14;
      if (k <= 0 || k > kTreeMaxRows || n < 1 + k * kStride) {
        WriteReply(-1, nullptr, 0);
      } else {
        auto as_f = [](int32_t x) { float f; std::memcpy(&f, &x, sizeof(f)); return f; };
        std::vector<int32_t> sids(static_cast<size_t>(k));
        std::vector<int32_t> max_lefts(static_cast<size_t>(k));
        std::vector<SampleParams> sps(static_cast<size_t>(k));
        std::vector<int32_t> budget_hints(static_cast<size_t>(k));
        std::vector<uint8_t> prio_flags(static_cast<size_t>(k));
        for (int i = 0; i < k; ++i) {
          const int32_t* p = data.data() + 1 + i * kStride;
          sids[i]              = p[0];
          max_lefts[i]         = p[1];
          sps[i].temperature       = as_f(p[2]);
          sps[i].top_p             = as_f(p[3]);
          sps[i].min_p             = as_f(p[4]);
          sps[i].top_k             = p[5];
          sps[i].seed              = static_cast<uint64_t>(static_cast<uint32_t>(p[6]));
          sps[i].reseed            = (p[7] != 0);
          sps[i].presence_penalty  = as_f(p[8]);
          sps[i].frequency_penalty = as_f(p[9]);
          sps[i].repeat_penalty    = as_f(p[10]);
          sps[i].repeat_last_n     = p[11];
          budget_hints[i]      = p[12];
          prio_flags[i]        = (p[13] != 0) ? 1 : 0;
        }
        std::vector<BatchSpecOut> outs;
        double us = 0.0;
        if (!eng.DecodeBatchSpecStep(sids, max_lefts, sps, budget_hints, prio_flags, outs, &us)) {
          WriteReply(-1, nullptr, 0);
        } else {
          auto pi = eng.GetPoolInfo();
          std::vector<int32_t> out;
          out.reserve(static_cast<size_t>(3 + k * (5 + kTreeMaxRows)));
          out.push_back(k);
          out.push_back(static_cast<int32_t>(us));
          out.push_back(pi.free_pages);
          for (int i = 0; i < k; ++i) {
            out.push_back(outs[i].status);
            out.push_back(outs[i].stopped ? 1 : 0);
            out.push_back(outs[i].drafted);
            out.push_back(outs[i].accepted);
            out.push_back(outs[i].n_tokens);
            for (int t = 0; t < outs[i].n_tokens; ++t) {
              out.push_back(outs[i].tokens[t]);
            }
          }
          WriteReply(0, out.data(), static_cast<int32_t>(out.size()));
        }
      }
    } else if (cmd == 24 && n >= 2) {  // PERSIST_SNAP: snap_id, path_nbytes, packed_path_bytes...
      int snap_id = data[0];
      size_t path_len = static_cast<size_t>(static_cast<uint32_t>(data[1]));
      size_t avail = (static_cast<size_t>(n) - 2) * sizeof(int32_t);
      if (path_len == 0 || path_len > avail) {
        WriteReply(-1, nullptr, 0);
      } else {
        std::string path(reinterpret_cast<const char*>(data.data() + 2), path_len);
        WriteReply(eng.PersistSnapshotToFile(snap_id, path) ? 0 : -1, nullptr, 0);
      }
    } else if (cmd == 26 && n >= 2) {  // RESTORE_SNAP: snap_id, path_nbytes, packed_path_bytes...
      int snap_id = data[0];
      size_t path_len = static_cast<size_t>(static_cast<uint32_t>(data[1]));
      size_t avail = (static_cast<size_t>(n) - 2) * sizeof(int32_t);
      if (path_len == 0 || path_len > avail) {
        WriteReply(-1, nullptr, 0);
      } else {
        std::string path(reinterpret_cast<const char*>(data.data() + 2), path_len);
        std::vector<int32_t> toks;
        if (!eng.RestoreSnapshotFromFile(snap_id, path, &toks)) {
          WriteReply(-1, nullptr, 0);
        } else {
          int32_t n_tok = static_cast<int32_t>(toks.size());
          WriteReply(0, &n_tok, 1);
        }
      }
    } else if (cmd == 15) {  // VISION_INFO
      int32_t out[4] = {
          eng.HasVision() ? 1 : 0,
          eng.HasVision() ? eng.VisionCfg().projection_dim : 0,
          eng.HasVision() ? eng.VisionCfg().preproc_image_size : 0,
          eng.HasVision() ? eng.VisionCfg().patch_size : 0,
      };
      WriteReply(0, out, 4);
    } else if (cmd == 16 && n >= 5) {  // ENCODE_IMAGE: hash_lo(2), hash_hi(2), nbytes, packed_bytes...
      uint64_t hash_lo = static_cast<uint32_t>(data[0]) | (static_cast<uint64_t>(static_cast<uint32_t>(data[1])) << 32);
      uint64_t hash_hi = static_cast<uint32_t>(data[2]) | (static_cast<uint64_t>(static_cast<uint32_t>(data[3])) << 32);
      size_t nbytes = static_cast<size_t>(static_cast<uint32_t>(data[4]));
      size_t avail = (static_cast<size_t>(n) - 5) * sizeof(int32_t);
      if (nbytes > avail) {
        WriteReply(-1, nullptr, 0);
      } else {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(data.data() + 5);
        int32_t img_id = 0, n_vis = 0, w_t = 0, h_t = 0;
        std::string verr;
        if (!eng.EncodeOrGetImage(hash_lo, hash_hi, ptr, nbytes, &img_id, &n_vis, &w_t, &h_t, &verr)) {
          std::fprintf(stderr, "[tobu-nemochonk] ENCODE_IMAGE error: %s\n", verr.c_str());
          WriteReply(-1, nullptr, 0);
        } else {
          int32_t out[4] = {img_id, n_vis, w_t, h_t};
          WriteReply(0, out, 4);
        }
      }
    } else if (cmd == 25) {  // STATS
      int32_t out[6] = {
          static_cast<int32_t>(eng.TotalCycles() & 0xFFFFFFFFu), static_cast<int32_t>(eng.TotalCycles() >> 32),
          static_cast<int32_t>(eng.TotalDrafted() & 0xFFFFFFFFu), static_cast<int32_t>(eng.TotalDrafted() >> 32),
          static_cast<int32_t>(eng.TotalAccepted() & 0xFFFFFFFFu), static_cast<int32_t>(eng.TotalAccepted() >> 32),
      };
      WriteReply(0, out, 6);
    } else if (cmd == 32) {  // SPLIT_VRAM_INFO
      auto vi = eng.GetSplitVramInfo();
      int32_t out[6] = {
          static_cast<int32_t>(vi.hot_bytes / (1024ULL * 1024ULL)),
          vi.hot_experts_per_layer,
          static_cast<int32_t>(vi.vram_free / (1024ULL * 1024ULL)),
          static_cast<int32_t>(vi.vram_total / (1024ULL * 1024ULL)),
          static_cast<int32_t>(std::lround(vi.target_gb * 1024.0)),
          vi.split_enabled ? 1 : 0,
      };
      WriteReply(0, out, 6);
    } else {
      WriteReply(-2, nullptr, 0);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path;
  std::string ids_path;
  std::string dump_logits_path;
  int max_gen = 32;
  EngineOptions opts;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model_path = argv[++i];
    else if (a == "--mmproj" && i + 1 < argc) opts.mmproj_path = argv[++i];
    else if (a == "--ids" && i + 1 < argc) ids_path = argv[++i];
    else if (a == "--n" && i + 1 < argc) max_gen = std::atoi(argv[++i]);
    else if (a == "--context" && i + 1 < argc) opts.max_context = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--slots" && i + 1 < argc) opts.num_slots = std::atoi(argv[++i]);
    else if (a == "--kv-pool-tokens" && i + 1 < argc) opts.kv_pool_tokens = static_cast<uint32_t>(std::atoll(argv[++i]));
    else if (a == "--draft" && i + 1 < argc) opts.draft_depth = std::atoi(argv[++i]);
    else if (a == "--batch" && i + 1 < argc) opts.max_batch = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--bf16-nonexp") opts.q8_non_experts = false;
    else if (a == "--fast") opts.fast_mode = true;
    else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
    else if (a == "--help" || a == "-h") {
      std::fprintf(stderr,
                   "Usage: tobu-nemochonk --model <MXFP4.gguf> [--context 65536] [--draft 0..5] [--fast | --bf16-nonexp]\n"
                   "                      [--ids <token_ids.txt> --n 32 --dump-logits <f32.bin>]\n");
      return 0;
    }
  }

  if (model_path.empty()) {
    std::fprintf(stderr, "ERROR: --model is required\n");
    return 2;
  }

  NemoEngine eng;
  if (ids_path.empty()) eng.Fence().on_timeout = [] { g_out.Last(kErrSplitTimeout); };
  std::string err;
  if (!eng.Load(model_path, opts, &err)) {
    std::fprintf(stderr, "ERROR: %s\n", err.c_str());
    return 1;
  }

  if (ids_path.empty()) {
    RunIpcLoop(eng, opts.max_context);
    return 0;
  }

  // Standalone CLI parity mode
  std::vector<int32_t> prompt_ids;
  {
    std::ifstream ifs(ids_path);
    int32_t id;
    while (ifs >> id) prompt_ids.push_back(id);
  }
  if (prompt_ids.empty()) {
    std::fprintf(stderr, "ERROR: no token IDs read from %s\n", ids_path.c_str());
    return 1;
  }

  double pf_us = 0.0;
  if (!eng.SyncPrompt(prompt_ids, &pf_us)) {
    std::fprintf(stderr, "ERROR: SyncPrompt failed\n");
    return 1;
  }
  std::fprintf(stderr, "[cli] prefill %zu tok in %.2f ms (%.2f tok/s)\n",
               prompt_ids.size(), pf_us / 1e3, prompt_ids.size() / (pf_us / 1e6));

  if (!dump_logits_path.empty()) {
    std::vector<float> logits;
    if (eng.CopyLogits(logits)) {
      std::ofstream ofs(dump_logits_path, std::ios::binary);
      ofs.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
      std::fprintf(stderr, "[cli] dumped %zu logits to %s\n", logits.size(), dump_logits_path.c_str());
    }
  }

  auto st = eng.DecodeGreedy(max_gen);
  double tg_tps = st.tokens.size() / std::max(st.elapsed_us / 1e6, 1e-6);
  std::fprintf(stderr, "[cli] decode %zu tok in %.2f ms (%.2f tok/s, cycles=%llu, mtp=%llu/%llu)\n",
               st.tokens.size(), st.elapsed_us / 1e3, tg_tps,
               static_cast<unsigned long long>(st.cycles),
               static_cast<unsigned long long>(st.accepted),
               static_cast<unsigned long long>(st.drafted));
  for (size_t i = 0; i < st.tokens.size(); ++i) {
    if (i) std::putchar(' ');
    std::printf("%d", st.tokens[i]);
  }
  std::putchar('\n');
  return 0;
}
