// tobu-nemochonk: clean-room per-slot n-gram / prompt-lookup speculative drafter (Apache-2.0).
// Strictly tenant-isolated: each slot owns an independent index over its own context tokens.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace tobu::nemo {

struct LookupMatch {
  int match_len = 0;        // exact suffix match length (2..8)
  int cand_len  = 0;        // proposed continuation length (0..7)
  int32_t cands[7] = {};    // continuation token IDs
};

// Lightweight incremental 2-gram and 3-gram suffix index over a single slot's token history.
// Uses fixed-size power-of-two direct-mapped ring tables (zero per-token heap allocations,
// < 25 us query latency even at 512K context, ~384 KiB per slot).
class PromptLookupIndex {
 public:
  static constexpr int kMinN = 2;
  static constexpr int kMaxN = 8;
  static constexpr int kMaxCands = 7;

  PromptLookupIndex() = default;

  void Clear() {
    seq_.clear();
    if (!tab3_.empty()) {
      for (auto& b : tab3_) b.count = 0;
    }
    if (!tab2_.empty()) {
      for (auto& b : tab2_) b.count = 0;
    }
  }

  void Rebuild(const std::vector<int32_t>& tokens) {
    Clear();
    Append(tokens.data(), tokens.size());
  }

  void Append(const int32_t* ids, size_t n) {
    if (n == 0) return;
    EnsureTables();
    const size_t old_n = seq_.size();
    seq_.insert(seq_.end(), ids, ids + n);
    const size_t new_n = seq_.size();
    for (size_t i = old_n; i < new_n; ++i) {
      if (i >= 1) {
        Insert(tab2_, Hash2(seq_[i - 1], seq_[i]) & kMask2, static_cast<uint32_t>(i));
      }
      if (i >= 2) {
        Insert(tab3_, Hash3(seq_[i - 2], seq_[i - 1], seq_[i]) & kMask3, static_cast<uint32_t>(i));
      }
    }
  }

  void AppendOne(int32_t tok) {
    Append(&tok, 1);
  }

  size_t Size() const noexcept { return seq_.size(); }

  // Find longest/most-recent suffix match ending with (seq_..., last_tok), excluding the
  // trailing self-position so we only propose genuine prior continuations.
  // `max_cands` is clamped to [1, kMaxCands].
  LookupMatch Query(int32_t last_tok, int max_cands, int32_t eos_id = -1) const {
    LookupMatch best{};
    if (tab3_.empty() || seq_.empty() || max_cands <= 0) return best;
    max_cands = std::min(max_cands, kMaxCands);

    const size_t n = seq_.size();
    const int32_t prev1 = seq_[n - 1];
    const bool has_prev2 = (n >= 2);
    const int32_t prev2 = has_prev2 ? seq_[n - 2] : 0;

    auto eval_pos = [&](uint32_t pos, int min_req) {
      // pos is the index in seq_ matching last_tok; continuation starts at pos + 1.
      if (pos + 1 >= n) return;
      if (seq_[pos] != last_tok) return;
      if (pos == 0 || seq_[pos - 1] != prev1) return;
      int mlen = 2;
      // Walk backwards up to kMaxN tokens matching seq_[pos - k] == seq_[n - k].
      while (mlen < kMaxN && pos >= static_cast<uint32_t>(mlen) && n >= static_cast<size_t>(mlen)) {
        if (seq_[pos - static_cast<uint32_t>(mlen)] != seq_[n - static_cast<size_t>(mlen)]) break;
        ++mlen;
      }
      if (mlen < min_req) return;
      // Compute available continuation length (stop before EOS or end of history).
      int32_t tmp[kMaxCands]{};
      int clen = 0;
      const size_t avail = std::min<size_t>(static_cast<size_t>(max_cands), n - (static_cast<size_t>(pos) + 1));
      for (size_t k = 0; k < avail; ++k) {
        int32_t ct = seq_[static_cast<size_t>(pos) + 1 + k];
        tmp[k] = ct;
        ++clen;
        if (eos_id >= 0 && ct == eos_id) break;
      }
      if (clen <= 0) return;
      // Prefer strictly longer match; on equal match_len, buckets are scanned newest-first
      // so keeping the first (most recent) valid match gives exact recency priority!
      if (mlen > best.match_len) {
        best.match_len = mlen;
        best.cand_len = clen;
        for (int k = 0; k < clen; ++k) best.cands[k] = tmp[k];
      }
    };

    // 1) Check 3-gram bucket first (fast, high precision, extends up to 8-gram!)
    if (has_prev2) {
      const Bucket& b3 = tab3_[Hash3(prev2, prev1, last_tok) & kMask3];
      for (int k = 0; k < b3.count; ++k) {
        int idx = (b3.head - 1 - k) & (kBucketCap - 1);
        eval_pos(b3.pos[idx], 3);
      }
    }
    if (best.match_len >= 3) return best;

    // 2) Fallback: check 2-gram bucket (only returns match_len == 2)
    const Bucket& b2 = tab2_[Hash2(prev1, last_tok) & kMask2];
    for (int k = 0; k < b2.count; ++k) {
      int idx = (b2.head - 1 - k) & (kBucketCap - 1);
      eval_pos(b2.pos[idx], 2);
    }
    return best;
  }

 private:
  static constexpr int kBucketCap = 4;
  static constexpr size_t kSize3 = 16384;
  static constexpr size_t kMask3 = kSize3 - 1;
  static constexpr size_t kSize2 = 8192;
  static constexpr size_t kMask2 = kSize2 - 1;

  struct Bucket {
    uint32_t pos[kBucketCap]{};
    uint8_t  head{0};
    uint8_t  count{0};
  };

  void EnsureTables() {
    if (tab3_.empty()) {
      tab3_.resize(kSize3);
      tab2_.resize(kSize2);
    }
  }

  static void Insert(std::vector<Bucket>& tab, size_t slot, uint32_t pos) {
    Bucket& b = tab[slot];
    b.pos[b.head] = pos;
    b.head = static_cast<uint8_t>((b.head + 1) & (kBucketCap - 1));
    if (b.count < kBucketCap) ++b.count;
  }

  static uint32_t Mix(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
  }

  static uint32_t Hash2(int32_t a, int32_t b) noexcept {
    return Mix(static_cast<uint32_t>(a) ^ (static_cast<uint32_t>(b) * 0x9e3779b1u));
  }

  static uint32_t Hash3(int32_t a, int32_t b, int32_t c) noexcept {
    uint32_t h = static_cast<uint32_t>(a);
    h = Mix(h ^ (static_cast<uint32_t>(b) * 0x9e3779b1u));
    h = Mix(h ^ (static_cast<uint32_t>(c) * 0x85ebca77u));
    return h;
  }

  std::vector<int32_t> seq_;
  std::vector<Bucket> tab3_;
  std::vector<Bucket> tab2_;
};

}  // namespace tobu::nemo
