// Parts from gufo / flash-next-iq-gufo-extension (storm1er 9ce08ce, MIT); see THIRD_PARTY.md. Changes: tobu.
#include "kernels/rocm/device_model.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <initializer_list>
#include <thread>
#include <utility>
#include <vector>

#include "kernels/rocm/kernels.hpp"
#include "kernels/rocm/mmq/fniq_mmq.h"

namespace gufo::models::flash_next_iq::rocm {
namespace {

/// The quantized GEMM tier reads whole 256-element k-iterations, so a row
/// whose length is only a multiple of 32 over-reads into the next row and,
/// on the last row, past the tensor. Every upload carries this tail so the
/// over-read stays inside the allocation (the extra bytes meet zeroed
/// activation padding and contribute nothing).
constexpr std::size_t kTailMargin = 4096;

struct Conversion {
  void* source;
  void* destination;
  std::size_t count;
  /// Expands Q8_0 weights to F32 instead of narrowing F32 to F16.
  bool expand_q8{false};
  std::size_t source_bytes{0};
};

/// The trunk and the optional MTP block as one traversal's output.
struct Uploaded {
  DeviceTensor token_embd;
  DeviceTensor output;
  DeviceMixer hc_head;
  std::vector<DeviceLayer> layers;
  DeviceLayer mtp;
};

/// Walks the model's tensors in upload order. With `weights` null the walk
/// only measures: it sums the bytes every allocation would request and does
/// no device work, so the weight placement can be decided from the tensors.
struct Uploader {
  hip::WeightUpload& stager;
  const hip::WeightAllocator* weights;
  std::vector<Conversion>& conversions;
  std::vector<void*>& allocations;
  std::size_t& bytes;
  std::size_t& max_half_cols;
  std::size_t& max_q8_cols;
  std::string* error;
  bool ok{true};
  std::uint32_t shard_base{0};
  std::uint64_t requested{0};

  [[nodiscard]] bool Measuring() const noexcept { return weights == nullptr; }

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  [[nodiscard]] hipError_t Allocate(void** pointer, std::size_t size) {
    requested += size;
    if (Measuring()) {
      return hipSuccess;
    }
    return weights->Allocate(pointer, size);
  }

  DeviceTensor Copy(const TensorRef& t) {
    DeviceTensor d;
    if (t.empty() || !ok) {
      return d;
    }
    const std::size_t size = t.SizeBytes();
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for " + std::string(t.name) + " (" +
           std::to_string(size) + " bytes)");
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    if (!stager.Copy(shard_base + t.shard, t.file_offset, size, ptr, error)) {
      Fail("upload failed for " + std::string(t.name) +
           (error != nullptr ? ": " + *error : std::string()));
      return d;
    }
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin,
                         nullptr);
    d.data = ptr;
    d.type = t.type;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    if (t.type == core::GgmlType::kBF16 || t.type == core::GgmlType::kF16) {
      max_half_cols = std::max<std::size_t>(max_half_cols, t.cols);
    }
    if ((t.type == core::GgmlType::kQ8_0 || t.type == core::GgmlType::kQ6_K) &&
        t.experts == 1) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    }
    return d;
  }

  /// Uploads a narrow projection the quantized tier does not cover (the
  /// hyper-connection inject) as F32. A Q8_0 tensor is uploaded as is and
  /// expanded once the disk pipeline drains, so it runs the F32 kernels with
  /// its dequantized values instead of quantizing their activations. A BF16
  /// tensor is widened exactly on the host (see HcInjectUploadFor).
  DeviceTensor CopyF32(const TensorRef& t) {
    if (t.empty() || !ok) {
      return {};
    }
    switch (HcInjectUploadFor(t.type)) {
      case HcInjectUpload::kCopy:
        return Copy(t);
      case HcInjectUpload::kWidenBF16:
      case HcInjectUpload::kWidenF16:
        return UploadWidened(t);
      case HcInjectUpload::kExpandQ8_0:
        break;
    }
    DeviceTensor d = Copy(t);
    const std::size_t count = t.cols * t.rows * t.experts;
    void* f32 = nullptr;
    if (!ok ||
        Allocate(&f32, count * sizeof(float) + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for " + std::string(t.name));
      return {};
    }
    if (Measuring()) {
      return {};
    }
    allocations.push_back(f32);
    bytes += count * sizeof(float) + kTailMargin;
    conversions.push_back({d.data, f32, count, true, t.SizeBytes()});
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(f32) + count * 4, 0,
                         kTailMargin, nullptr);
    d.data = f32;
    d.type = core::GgmlType::kF32;
    return d;
  }

  DeviceTensor UploadWidened(const TensorRef& t) {
    DeviceTensor d;
    const std::size_t count = t.cols * t.rows * t.experts;
    void* f32 = nullptr;
    if (Allocate(&f32, count * sizeof(float) + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for " + std::string(t.name));
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(f32);
    bytes += count * sizeof(float) + kTailMargin;
    std::vector<float> host(count);
    if (t.type == core::GgmlType::kF16) {
      WidenF16(static_cast<const std::uint16_t*>(t.data), host.data(), count);
    } else {
      WidenBF16(static_cast<const std::uint16_t*>(t.data), host.data(), count);
    }
    if (hipMemcpy(f32, host.data(), count * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess ||
        hipMemset(static_cast<std::uint8_t*>(f32) + count * sizeof(float), 0,
                  kTailMargin) != hipSuccess) {
      Fail("upload failed for " + std::string(t.name));
      return d;
    }
    d.data = f32;
    d.type = core::GgmlType::kF32;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    return d;
  }

  // GGUF packs [fc_embedding | fc_hidden] across each row. Split on a
  // quantization-block boundary without dequantizing or changing any weight.
  void SplitMtpProjection(const TensorRef& t, DeviceTensor& embedding,
                          DeviceTensor& hidden) {
    if (t.empty() || !ok)
      return;
    const auto combined = Copy(t);
    if (!ok || (!Measuring() && !stager.Finish(error))) {
      Fail("MTP projection upload failed");
      return;
    }
    const std::size_t row_bytes = t.SizeBytes() / t.rows / 2;
    const std::size_t part_bytes = row_bytes * t.rows;
    for (std::uint32_t part = 0; part < 2; ++part) {
      auto& dst = part == 0 ? embedding : hidden;
      dst = combined;
      dst.cols /= 2;
      if (Allocate(&dst.data, part_bytes + kTailMargin) != hipSuccess) {
        Fail("MTP split projection allocation failed");
        return;
      }
      if (Measuring()) {
        continue;
      }
      allocations.push_back(dst.data);
      bytes += part_bytes + kTailMargin;
      const auto* src =
          static_cast<const std::uint8_t*>(combined.data) + part * row_bytes;
      if (hipMemcpy2D(dst.data, row_bytes, src, 2 * row_bytes, row_bytes,
                      t.rows, hipMemcpyDeviceToDevice) != hipSuccess ||
          hipMemset(static_cast<std::uint8_t*>(dst.data) + part_bytes, 0,
                    kTailMargin) != hipSuccess) {
        Fail("MTP split projection copy failed");
        return;
      }
    }
    if (Measuring()) {
      return;
    }
    std::erase(allocations, combined.data);
    (void)hipFree(combined.data);
    bytes -= t.SizeBytes() + kTailMargin;
  }

  /// Uploads matrices of one type stacked along rows; every input shares
  /// `cols`. An F32 stack (router logits, GDN alpha/beta: the only
  /// unquantized projections) is narrowed to F16, which the wide-batch GEMM
  /// tier runs at speed. A Q8_0 or Q6_K stack merges projections of one input
  /// into a single decode GEMV, unless `expand_q8` asks for the F32 stack's
  /// F16 route over a Q8_0 stack's dequantized values.
  DeviceTensor Stack(std::initializer_list<const TensorRef*> parts,
                     bool expand_q8 = false) {
    DeviceTensor d;
    if (!ok) {
      return d;
    }
    std::size_t rows = 0;
    std::size_t size = 0;
    const core::GgmlType type = (*parts.begin())->type;
    for (const TensorRef* t : parts) {
      if (t->empty() || t->type != type || t->cols != (*parts.begin())->cols ||
          (type != core::GgmlType::kF32 && type != core::GgmlType::kQ8_0 &&
           type != core::GgmlType::kQ6_K)) {
        Fail("stacked upload needs F32, Q8_0 or Q6_K tensors of one shape");
        return d;
      }
      rows += t->rows;
      size += t->SizeBytes();
    }
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("stacked tensor allocation failed");
      return d;
    }
    if (!Measuring()) {
      allocations.push_back(ptr);
      bytes += size + kTailMargin;
      std::size_t offset = 0;
      for (const TensorRef* t : parts) {
        if (!stager.Copy(shard_base + t->shard, t->file_offset, t->SizeBytes(),
                         static_cast<std::uint8_t*>(ptr) + offset, error)) {
          Fail("upload failed for " + std::string(t->name));
          return d;
        }
        offset += t->SizeBytes();
      }
    }
    if ((type == core::GgmlType::kQ8_0 && !expand_q8) ||
        type == core::GgmlType::kQ6_K) {
      // Quantized rows concatenate as stored: one GEMV (decode) or one F16
      // GEMM (prefill) covers every projection of the shared input.
      if (Measuring()) {
        return d;
      }
      (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0,
                           kTailMargin, nullptr);
      d.data = ptr;
      d.type = type;
      d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
      d.rows = static_cast<std::uint32_t>(rows);
      max_q8_cols = std::max<std::size_t>(max_q8_cols, d.cols);
      return d;
    }
    void* f32 = ptr;
    std::size_t f32_bytes = size;
    if (type == core::GgmlType::kQ8_0) {
      const std::size_t elements = rows * (*parts.begin())->cols;
      f32_bytes = elements * sizeof(float);
      if (Allocate(&f32, f32_bytes + kTailMargin) != hipSuccess) {
        Fail("stacked tensor allocation failed");
        return d;
      }
      if (!Measuring()) {
        allocations.push_back(f32);
        bytes += f32_bytes + kTailMargin;
        conversions.push_back({ptr, f32, elements, true, size});
      }
    }
    const std::size_t count = f32_bytes / sizeof(float);
    void* half = nullptr;
    if (Allocate(&half, count * sizeof(std::uint16_t) + kTailMargin) !=
        hipSuccess) {
      Fail("stacked tensor allocation failed");
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(half);
    bytes += count * sizeof(std::uint16_t) + kTailMargin;
    // Keep the small F32 stacks until the disk pipeline drains. Converting
    // each router immediately would serialize every layer's uploads.
    conversions.push_back({f32, half, count, false, f32_bytes});
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(half) + count * 2, 0,
                         kTailMargin, nullptr);
    d.data = half;
    d.type = core::GgmlType::kF16;
    d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
    d.rows = static_cast<std::uint32_t>(rows);
    max_half_cols = std::max<std::size_t>(max_half_cols, d.cols);
    return d;
  }

  /// Upstream gufo #1631 (e9e1da35, MIT): re-encode BF16 HC mixer matrices
  /// (whose cols are whole 32-element blocks) as Q8_0 on the host at load time.
  /// Halves memory traffic and unlocks one-launch HcMixQ8Fused decode and Q8_0
  /// WMMA prefill for Qwen4-35B-A3B. Non-BF16 tensors (e.g. Flash-Next Q8_0)
  /// pass through unchanged via Copy().
  DeviceTensor CopyBf16AsQ8_0(const TensorRef& t) {
    if (t.empty() || !ok) {
      return {};
    }
    if (t.type != core::GgmlType::kBF16 || t.cols % 32 != 0) {
      return Copy(t);
    }
    constexpr std::size_t kBlock = 32;
    constexpr std::size_t kBlockBytes = 34;
    const std::size_t rows = t.rows * t.experts;
    const std::size_t blocks_per_row = t.cols / kBlock;
    const std::size_t size = rows * blocks_per_row * kBlockBytes;
    DeviceTensor d;
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for " + std::string(t.name) + " (" +
           std::to_string(size) + " bytes)");
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    std::vector<std::uint8_t> host(size);
    const std::size_t src_row_bytes = t.cols * 2;
    const auto* src = static_cast<const std::uint8_t*>(t.data);
    const auto encode_rows = [&](std::size_t first, std::size_t last) {
      std::vector<float> values(t.cols);
      for (std::size_t r = first; r < last; ++r) {
        std::uint8_t* out = host.data() + r * blocks_per_row * kBlockBytes;
        const std::uint8_t* in = src + r * src_row_bytes;
        WidenBF16(reinterpret_cast<const std::uint16_t*>(in), values.data(),
                  t.cols);
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
          const float* x = values.data() + b * kBlock;
          float amax = 0.0F;
          for (std::size_t j = 0; j < kBlock; ++j) {
            amax = std::max(amax, std::fabs(x[j]));
          }
          const float scale = amax / 127.0F;
          std::uint8_t* o = out + b * kBlockBytes;
          const auto half = static_cast<_Float16>(scale);
          const float qscale = static_cast<float>(half);
          const float inverse =
              (qscale > 0.0F && std::isfinite(1.0F / qscale)) ? (1.0F / qscale)
                                                              : 0.0F;
          std::memcpy(o, &half, 2);
          auto* qs = reinterpret_cast<std::int8_t*>(o + 2);
          for (std::size_t j = 0; j < kBlock; ++j) {
            qs[j] = static_cast<std::int8_t>(
                std::clamp<long>(std::lround(x[j] * inverse), -127L, 127L));
          }
        }
      }
    };
    const std::size_t workers =
        std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 16);
    if (rows < 512 || workers == 1) {
      encode_rows(0, rows);
    } else {
      std::vector<std::thread> pool;
      const std::size_t chunk = (rows + workers - 1) / workers;
      for (std::size_t w = 0; w < workers; ++w) {
        const std::size_t lo = w * chunk;
        const std::size_t hi = std::min(rows, lo + chunk);
        if (lo < hi) pool.emplace_back(encode_rows, lo, hi);
      }
      for (auto& th : pool) th.join();
    }
    if (hipMemcpy(ptr, host.data(), size, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemset(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin) !=
            hipSuccess) {
      Fail("upload failed for " + std::string(t.name));
      return d;
    }
    d.data = ptr;
    d.type = core::GgmlType::kQ8_0;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    if (t.experts == 1) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    }
    return d;
  }

  DeviceMixer Mixer(const HcMixer& m) {
    static const bool requant_bf16 = [] {
      const char* e = std::getenv("TOBU_FNX_HC_Q8_REQUANT");
      return e != nullptr && e[0] == '1';
    }();
    if (requant_bf16) {
      return {Copy(m.norm), CopyBf16AsQ8_0(m.down), CopyBf16AsQ8_0(m.up),
              CopyF32(m.inject)};
    }
    return {Copy(m.norm), Copy(m.down), Copy(m.up), CopyF32(m.inject)};
  }

  DeviceLayer Layer(const LayerWeights& l) {
    DeviceLayer d;
    d.linear = l.linear;
    d.hc_attn = Mixer(l.hc_attn);
    d.hc_ffn = Mixer(l.hc_ffn);
    // Projections of one input are stacked into one GEMV where they share a
    // quantization (Q8_0, or Q6_K in the UD 3.1 trunk); otherwise they stay
    // separate.
    const auto stackable = [](std::initializer_list<const TensorRef*> parts) {
      const core::GgmlType type = (*parts.begin())->type;
      if (type != core::GgmlType::kQ8_0 && type != core::GgmlType::kQ6_K) {
        return false;
      }
      for (const TensorRef* t : parts) {
        if (t->empty() || t->type != type ||
            t->cols != (*parts.begin())->cols) {
          return false;
        }
      }
      return true;
    };
    if (l.linear && stackable({&l.ssm_qkv, &l.ssm_gate})) {
      d.ssm_in = Stack({&l.ssm_qkv, &l.ssm_gate});
    } else {
      d.ssm_qkv = Copy(l.ssm_qkv);
      d.ssm_gate = Copy(l.ssm_gate);
    }
    d.ssm_conv1d = Copy(l.ssm_conv1d);
    if (l.linear) {
      d.ssm_alpha_beta = Stack({&l.ssm_alpha, &l.ssm_beta}, true);
    }
    d.ssm_dt = Copy(l.ssm_dt);
    d.ssm_a = Copy(l.ssm_a);
    d.ssm_norm = Copy(l.ssm_norm);
    d.ssm_out = Copy(l.ssm_out);
    if (!l.linear && stackable({&l.attn_q, &l.attn_k, &l.attn_v})) {
      d.attn_qkv = Stack({&l.attn_q, &l.attn_k, &l.attn_v});
    } else {
      d.attn_q = Copy(l.attn_q);
      d.attn_k = Copy(l.attn_k);
      d.attn_v = Copy(l.attn_v);
    }
    d.attn_out = Copy(l.attn_out);
    d.attn_q_norm = Copy(l.attn_q_norm);
    d.attn_k_norm = Copy(l.attn_k_norm);
    d.indexer_q = Copy(l.indexer_q);
    d.indexer_k = Copy(l.indexer_k);
    d.indexer_q_norm = Copy(l.indexer_q_norm);
    d.indexer_k_norm = Copy(l.indexer_k_norm);
    d.ple_key = Copy(l.ple_key);
    d.ple_value = Copy(l.ple_value);
    d.ple_norm_key = Copy(l.ple_norm_key);
    d.ple_norm_query = Copy(l.ple_norm_query);
    d.ple_norm_conv = Copy(l.ple_norm_conv);
    d.ple_conv1d = CopyF32(l.ple_conv1d);
    d.router = Stack({&l.router, &l.shexp_gate_inp});
    d.ffn_gate_exps = Copy(l.ffn_gate_exps);
    d.ffn_up_exps = Copy(l.ffn_up_exps);
    d.ffn_down_exps = Copy(l.ffn_down_exps);
    d.shexp_gate = Copy(l.shexp_gate);
    d.shexp_up = Copy(l.shexp_up);
    d.shexp_down = Copy(l.shexp_down);
    d.nextn_enorm = Copy(l.nextn_enorm);
    d.nextn_hnorm = Copy(l.nextn_hnorm);
    SplitMtpProjection(l.nextn_eh_proj, d.nextn_fc_embedding,
                       d.nextn_fc_hidden);
    d.nextn_head = Mixer(l.nextn_head);
    return d;
  }

  Uploaded Model(const ModelWeights& w, const MtpWeights* mtp,
                 std::uint32_t trunk_shards) {
    Uploaded u;
    u.token_embd = Copy(w.token_embd);
    u.output =
        w.output.data == w.token_embd.data ? u.token_embd : Copy(w.output);
    u.hc_head = Mixer(w.hc_head);
    u.layers.reserve(w.layers.size());
    for (const auto& l : w.layers) {
      u.layers.push_back(Layer(l));
      if (!ok) {
        return u;
      }
    }
    if (mtp != nullptr) {
      shard_base = trunk_shards;
      u.mtp = Layer(mtp->block);
    }
    return u;
  }
};

}  // namespace

DeviceModel::~DeviceModel() {
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
}

bool DeviceModel::SetDraftVocab(std::uint32_t prefix_rows,
                                std::vector<std::int32_t> specials,
                                std::string* error_msg) {
  const auto fail = [&](const std::string& message) {
    if (error_msg != nullptr)
      *error_msg = message;
    return false;
  };
  if (output_.empty() || output_.rows == 0 || output_bytes_ % output_.rows != 0)
    return fail("draft vocabulary needs a row-addressable output head");
  if (prefix_rows == 0 || prefix_rows >= output_.rows)
    return fail("draft vocabulary prefix must leave rows out");
  for (const auto id : specials) {
    if (id < static_cast<std::int32_t>(prefix_rows) ||
        static_cast<std::uint32_t>(id) >= output_.rows)
      return fail("draft special tokens must lie above the prefix");
  }
  // The prefix is the head's own leading rows: no copy.
  draft_output_ = output_;
  draft_output_.rows = prefix_rows;
  draft_specials_ = std::move(specials);
  return true;
}

bool DeviceModel::SetDraftLatinVocab(std::vector<std::int32_t> latin_ids,
                                     std::string* error_msg) {
  const auto fail = [&](const std::string& message) {
    if (error_msg != nullptr)
      *error_msg = message;
    return false;
  };
  if (draft_output_.empty() || output_.empty() || output_row_bytes() == 0)
    return fail("draft latin vocabulary requires an active draft prefix");
  if (latin_ids.empty())
    return true;
  const std::uint32_t prefix = draft_output_.rows;
  if (prefix + latin_ids.size() >= output_.rows)
    return true;  // no savings over full output head
  for (const auto id : latin_ids) {
    if (id < static_cast<std::int32_t>(prefix) ||
        static_cast<std::uint32_t>(id) >= output_.rows)
      return fail("draft latin token ID out of range");
  }
  const std::size_t row_bytes = output_row_bytes();
  const std::uint32_t total_rows =
      prefix + static_cast<std::uint32_t>(latin_ids.size());
  const std::size_t weight_bytes =
      static_cast<std::size_t>(total_rows) * row_bytes + kTailMargin;
  const std::size_t ids_bytes = latin_ids.size() * sizeof(std::int32_t);
  void* weights_dev = nullptr;
  void* ids_dev = nullptr;
  if (const hipError_t e = hip::AllocateDevice(&weights_dev, weight_bytes);
      e != hipSuccess)
    return fail(std::string("draft latin head alloc: ") + hipGetErrorString(e));
  allocations_.push_back(weights_dev);
  bytes_ += weight_bytes;
  if (const hipError_t e = hip::AllocateDevice(&ids_dev, ids_bytes);
      e != hipSuccess)
    return fail(std::string("draft latin ids alloc: ") + hipGetErrorString(e));
  allocations_.push_back(ids_dev);
  bytes_ += ids_bytes;
  if (const hipError_t e = hipMemcpy(ids_dev, latin_ids.data(), ids_bytes,
                                     hipMemcpyHostToDevice);
      e != hipSuccess)
    return fail(std::string("draft latin ids copy: ") + hipGetErrorString(e));
  if (const hipError_t e = hipMemcpy(weights_dev, output_.data,
                                     static_cast<std::size_t>(prefix) * row_bytes,
                                     hipMemcpyDeviceToDevice);
      e != hipSuccess)
    return fail(std::string("draft latin prefix copy: ") + hipGetErrorString(e));
  GatherByteRows(output_.data,
                 static_cast<std::uint8_t*>(weights_dev) +
                     static_cast<std::size_t>(prefix) * row_bytes,
                 static_cast<const std::int32_t*>(ids_dev),
                 static_cast<std::uint32_t>(latin_ids.size()), row_bytes,
                 nullptr);
  if (const hipError_t e = hipStreamSynchronize(nullptr); e != hipSuccess)
    return fail(std::string("draft latin gather: ") + hipGetErrorString(e));
  draft_latin_output_ = output_;
  draft_latin_output_.data = weights_dev;
  draft_latin_output_.rows = total_rows;
  draft_latin_ids_dev_ = static_cast<std::int32_t*>(ids_dev);
  draft_latin_ids_ = std::move(latin_ids);
  return true;
}

void WidenBF16(const std::uint16_t* src, float* dst,
               std::size_t count) noexcept {
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
    std::memcpy(dst + i, &bits, sizeof(float));
  }
}

void WidenF16(const std::uint16_t* src, float* dst,
              std::size_t count) noexcept {
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t h = src[i];
    const std::uint32_t sign = (h & 0x8000u) << 16;
    std::uint32_t exp = (h >> 10) & 0x1Fu;
    std::uint32_t mant = h & 0x03FFu;
    std::uint32_t bits = 0;
    if (exp == 0) {
      if (mant != 0) {
        exp = 127 - 14;
        while ((mant & 0x0400u) == 0) {
          mant <<= 1;
          --exp;
        }
        mant &= 0x03FFu;
        bits = sign | (exp << 23) | (mant << 13);
      } else {
        bits = sign;
      }
    } else if (exp == 31) {
      bits = sign | 0x7F800000u | (mant << 13);
    } else {
      bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    std::memcpy(dst + i, &bits, sizeof(float));
  }
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(
    const ModelWeights& w, const core::GgufReader& reader,
    const MtpWeights* mtp, const core::GgufReader* mtp_reader,
    std::string* error_msg) {
  // Q6_K runs on the HIP side for the token_embd lookup (EmbedTokens,
  // TOB-87), the logits head, dense trunk projections, and routed down_exps
  // (fniq_mmq_q6_K_moe_raw / mmvq Q6_K MoE, used by Qwen4 UD-Q4_K_XL).
  // Routed gate/up_exps still have no Q6_K gated route: reject those early.
  const auto supported = [&](const TensorRef& t) {
    if (t.type != core::GgmlType::kQ6_K)
      return true;
    if (error_msg != nullptr)
      *error_msg = "unsupported HIP tensor format Q6_K: " + std::string(t.name);
    return false;
  };
  const auto layer_supported = [&](const LayerWeights& l) {
    return supported(l.ffn_gate_exps) && supported(l.ffn_up_exps);
  };
  if (!std::all_of(w.layers.begin(), w.layers.end(), layer_supported) ||
      (mtp != nullptr && !layer_supported(mtp->block))) {
    return nullptr;
  }
  std::unique_ptr<DeviceModel> m(new DeviceModel());
  m->config_ = w.config;
  const auto regions = reader.GetMappedRegions();
  std::vector<core::GgufMappedRegion> shards(regions.begin(), regions.end());
  const auto shard_count = static_cast<std::uint32_t>(shards.size());
  if (mtp != nullptr) {
    if (mtp_reader == nullptr) {
      if (error_msg)
        *error_msg = "MTP weights require their bound reader";
      return nullptr;
    }
    const auto extra = mtp_reader->GetMappedRegions();
    shards.insert(shards.end(), extra.begin(), extra.end());
  }
  auto stager = hip::WeightUpload::Create(shards, error_msg);
  if (!stager) {
    return nullptr;
  }
  // Measure first: the placement is decided once, from the bytes this walk
  // will request of the device heap.
  std::uint64_t measured = 0;
  {
    std::vector<Conversion> conversions;
    std::vector<void*> allocations;
    std::size_t bytes = 0;
    std::size_t max_half_cols = 1;
    std::size_t max_q8_cols = 32;
    Uploader measure{*stager, nullptr,       conversions, allocations,
                     bytes,   max_half_cols, max_q8_cols, error_msg};
    (void)measure.Model(w, mtp, shard_count);
    if (!measure.ok) {
      return nullptr;
    }
    measured = measure.requested;
  }
  const hip::WeightAllocator weights(measured);
  std::vector<Conversion> conversions;
  Uploader up{*stager,   &weights,          conversions,     m->allocations_,
              m->bytes_, m->max_half_cols_, m->max_q8_cols_, error_msg};
  Uploaded uploaded = up.Model(w, mtp, shard_count);
  if (!up.ok || !stager->Finish(error_msg)) {
    return nullptr;
  }
  assert(up.requested == measured);
  m->token_embd_ = uploaded.token_embd;
  m->output_ = uploaded.output;
  m->output_bytes_ = w.output.SizeBytes();
  m->hc_head_ = uploaded.hc_head;
  m->layers_ = std::move(uploaded.layers);
  m->mtp_ = uploaded.mtp;
  m->has_mtp_ = mtp != nullptr;
  for (const auto& c : conversions) {
    if (c.expand_q8) {
      ExpandQ8_0(c.source, static_cast<float*>(c.destination), c.count,
                 nullptr);
    } else {
      NarrowActivations(static_cast<const float*>(c.source), c.destination,
                        false, c.count, nullptr);
    }
  }
  // Provably lossless Cauchy-Schwarz Q3/Q2 target lm_head screen (exact Q6_K rescore).
  // Escape hatch: TOBU_FNX_LM_SCREEN=0 disables; =2 uses Q2-g32; =3 (default) uses Q3-g32.
  if (m->output_.type == core::GgmlType::kQ6_K && m->output_.cols % 256 == 0 &&
      m->output_.rows >= 4096) {
    const char* env_sc = std::getenv("TOBU_FNX_LM_SCREEN");
    int sc_mode = 3;
    if (env_sc != nullptr && env_sc[0] != '\0') {
      sc_mode = std::atoi(env_sc);
    }
    if (sc_mode == 2 || sc_mode == 3 || sc_mode == 1) {
      const bool is_q3 = (sc_mode != 2);
      const std::size_t M = m->output_.rows;
      const std::size_t K = m->output_.cols;
      const std::size_t nb32 = K / 32;
      const std::size_t q2_bytes = M * nb32 * sizeof(std::uint64_t);
      const std::size_t q3_bytes = is_q3 ? M * nb32 * sizeof(std::uint32_t) : 0;
      const std::size_t sc_bytes = M * nb32 * sizeof(std::uint16_t);
      const std::size_t rad_bytes = M * sizeof(float);
      void* p_q2 = nullptr;
      void* p_q3 = nullptr;
      void* p_sc = nullptr;
      void* p_rad = nullptr;
      bool alloc_ok = (hipMalloc(&p_q2, q2_bytes) == hipSuccess) &&
                      (!is_q3 || hipMalloc(&p_q3, q3_bytes) == hipSuccess) &&
                      (hipMalloc(&p_sc, sc_bytes) == hipSuccess) &&
                      (hipMalloc(&p_rad, rad_bytes) == hipSuccess);
      if (alloc_ok) {
        m->allocations_.push_back(p_q2);
        if (is_q3) m->allocations_.push_back(p_q3);
        m->allocations_.push_back(p_sc);
        m->allocations_.push_back(p_rad);
        m->bytes_ += q2_bytes + q3_bytes + sc_bytes + rad_bytes;
        m->head_screen_.q2_w = static_cast<std::uint64_t*>(p_q2);
        m->head_screen_.q3_hi = static_cast<std::uint32_t*>(p_q3);
        m->head_screen_.q_sc = static_cast<std::uint16_t*>(p_sc);
        m->head_screen_.radius = static_cast<float*>(p_rad);
        m->head_screen_.rows = static_cast<std::uint32_t>(M);
        m->head_screen_.cols = static_cast<std::uint32_t>(K);
        m->head_screen_.is_q3 = is_q3;
        fniq_mmq::fniq_head_screen_build_q6k(m->output_.data, m->head_screen_,
                                             nullptr);
      } else {
        if (p_q2) (void)hipFree(p_q2);
        if (p_q3) (void)hipFree(p_q3);
        if (p_sc) (void)hipFree(p_sc);
        if (p_rad) (void)hipFree(p_rad);
      }
    }
  }
  const auto status = hipDeviceSynchronize();
  if (status != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg =
          "weight conversion failed: " + std::string(hipGetErrorString(status));
    }
    return nullptr;
  }
  for (const auto& c : conversions) {
    std::erase(m->allocations_, c.source);
    (void)hipFree(c.source);
    m->bytes_ -= c.source_bytes + kTailMargin;
  }
  return m;
}

}  // namespace gufo::models::flash_next_iq::rocm
