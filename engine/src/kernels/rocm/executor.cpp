// Parts from gufo / flash-next-iq-gufo-extension (storm1er 9ce08ce, MIT); see THIRD_PARTY.md. Changes: tobu.
#include "kernels/rocm/executor.hpp"
#include "kernels/rocm/dflash_kernels.hpp"
#include "kernels/rocm/qsa_union.hpp"
#include "kernels/rocm/loop_kernels.hpp"
#include "kernels/rocm/loop_hc_kernels.hpp"
#include "loop_hc.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/snapshot_transfer.hpp>
#include <gufo/ext/platform/pages.hpp>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#include "fniq_mmq.h"
#include "ggml_q2_0.hpp"
#include "qwen/draft_vocab/draft_vocab.hpp"
#include "kernels/rocm/kernels.hpp"

namespace gufo::models::flash_next_iq::rocm {
namespace {

using core::GgmlType;

void AssignError(std::string* error_msg, const std::string& message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

bool Check(hipError_t err, const char* what, std::string* error_msg) {
  if (err == hipSuccess) {
    return true;
  }
  AssignError(error_msg, std::string(what) + ": " + hipGetErrorString(err));
  return false;
}

/// Allocates `count` elements of T and records the allocation.
template<typename T>
T* Alloc(std::vector<void*>& allocations, std::size_t count,
         std::string* error_msg, std::size_t* allocated_bytes = nullptr) {
  void* p = nullptr;
  const std::size_t bytes = std::max<std::size_t>(1, count) * sizeof(T);
  if (hip::AllocateDevice(&p, bytes) != hipSuccess) {
    AssignError(error_msg,
                "allocation of " + std::to_string(bytes) + " bytes failed");
    allocations.push_back(nullptr);
    return nullptr;
  }
  (void)hipMemset(p, 0, bytes);
  allocations.push_back(p);
  if (allocated_bytes)
    *allocated_bytes += bytes;
  return static_cast<T*>(p);
}

WeightType SmallType(GgmlType type) {
  switch (type) {
    case GgmlType::kBF16:
      return WeightType::kBF16;
    case GgmlType::kF16:
      return WeightType::kF16;
    case GgmlType::kQ8_0:
      return WeightType::kQ8_0;
    case GgmlType::kIQ4_NL:
      return WeightType::kIQ4_NL;
    case GgmlType::kIQ4_XS:
      return WeightType::kIQ4_XS;
    case GgmlType::kQ6_K:  // token_embd lookup only (TOB-87)
      return WeightType::kQ6_K;
    case GgmlType::kF32:
      return WeightType::kF32;
    default:
      throw std::logic_error("unsupported Flash-Next matrix format");
  }
}

// The tier's tiled kernels compute whole column tiles; below this width the
// matrix-vector kernels read each weight once per row and win outright.
constexpr std::uint32_t kVecBatch = 8;
// Keep prompt arithmetic independent of chunk width. A scoped, per-thread
// policy also lets the output head retain its existing logits-row arithmetic.
thread_local bool prefill_phase = false;
// tobu (kaizen 2): MTP-Polsterzeilen am Anfang (gleiche Experten wie die echte Zeile) nicht mitzählen.
thread_local std::uint32_t usage_skip_rows = 0;
// tobu (kaizen 1b): Lehrerdaten-Senke (nur im Befehl TEACH gesetzt).
thread_local Executor::TeachSink* teach_sink = nullptr;

// tobu (kaizen 1b): Zeilen j = 0..rows-1 (MTP-Position base + j) einer Gerätematrix [rows][width] für die Spannen
// der Senke als fp16 an `out` anhängen (gleiche Reihenfolge wie pos).
static bool TeachRowsTo(hipStream_t stream, std::uint32_t base, std::uint32_t rows, const float* dev,
                        std::size_t width, std::vector<std::uint16_t>* out, std::string* error_msg) {
  std::vector<float> buf;
  for (const auto& [b, e] : teach_sink->spans) {
    const std::uint32_t lo = std::max(b, base), hi = std::min(e, base + rows);
    if (lo >= hi)
      continue;
    buf.resize((hi - lo) * width);
    if (hipMemcpyAsync(buf.data(), dev + (lo - base) * width, buf.size() * sizeof(float),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
      if (error_msg)
        *error_msg = "teach rows download";
      return false;
    }
    for (float v : buf) {
      const _Float16 f = static_cast<_Float16>(v);
      std::uint16_t u;
      std::memcpy(&u, &f, sizeof(u));
      out->push_back(u);
    }
  }
  return true;
}

struct PrefillPhase {
  bool previous;
  explicit PrefillPhase(bool enabled) : previous(prefill_phase) {
    prefill_phase = enabled;
  }
  ~PrefillPhase() { prefill_phase = previous; }
};
bool MatrixRows(std::uint32_t rows) {
  return prefill_phase || rows > kVecBatch;
}
bool ExpertMatrixRows(std::uint32_t rows) {
  return prefill_phase || rows > 4 * kVecBatch;
}
/// Prefill passes wider than a vector batch take the fused projections and
/// the paired routed expert tiles: they win from 9 rows up to the full chunk.
/// Decode and verification batches keep their single-token arithmetic.
bool WidePrefill(std::uint32_t rows) {
  return prefill_phase && rows > kVecBatch;
}

bool FastMtpWidePrefill() noexcept {
  static const bool on = [] {
    const char* e = std::getenv("TOBU_FNX_MTP_WIDE");
    return e == nullptr || e[0] != '0';
  }();
  return on;
}

/// Whether mmq's Q8_1 rows of width k carry no padding, so a producer's
/// contiguous element order is the layout.
bool UnpaddedQ8(std::uint32_t k) {
  return k % 32 == 0 &&
         fniq_mmq_q8_1_bytes(1, static_cast<int>(k)) == k / 32 * 36;
}

/// Key-tile splits per row of a narrow attention batch (decode at depth).
constexpr std::uint32_t kAttnSplits = 8;
/// Wide dense Q8_0 projections take the F16 WMMA GEMM (F16 activation
/// rows, weights dequantized as they are staged, no per-block scaling) when
/// its 256-row tiles fill the device and the K sweep is short enough that
/// the F16 rows stay cache-resident: measured per shape at 2048 tokens
/// (W8A8 -> F16 ms): 16384x2560 5.7 -> 4.6, 13312x2560 4.3 -> 3.9,
/// 10240x320 1.02 -> 0.79, 2560x2560 0.81 -> 0.74, 2560x640 0.24 -> 0.21;
/// against 2560x6144 1.8 -> 2.1+, 640x2560 0.19 -> 0.23 and 320x10240
/// 0.40 -> 1.3, which keep the int8 route.
constexpr std::uint32_t kDenseF16MinRows = 2048;
constexpr std::uint32_t kDenseF16MaxCols = 2560;

/// Token rows per routed F16 expert GEMM tile: the narrow tile for batches
/// whose buckets pad to one or two 16-row tiles, the wide one when the
/// mean bucket fills most of it (the weight dequantization is per tile).
constexpr std::uint32_t kRoutedTileRowsNarrow = 16;
constexpr std::uint32_t kRoutedTileRowsWide = 48;

/// Wide prefill pairs the expert gate/up projections in one launch for
/// these formats (RoutedGatedF16Gemm). IQ3_S/IQ4_XS take the paired kernel
/// unless TOBU_FNX_IQ_PAIR=0, which restores the two-pass route (gate to
/// F32, then up with the SwiGLU epilogue) for A/B and rollback; both routes
/// give every row the same bits.
bool PairedGateUp(GgmlType format) {
  static const bool iq_pair_env = [] {
    const char* v = std::getenv("TOBU_FNX_IQ_PAIR");
    return !(v != nullptr && v[0] == '0');
  }();
  // A/B hook for interleaved measurements in one engine session: if
  // TOBU_FNX_IQ_PAIR_FILE is set, its first byte ('0' = two-pass) is re-read
  // on every call (once per layer and pass; the choice never changes within a
  // layer). Unset (production): the env value above, no file access.
  static const char* iq_pair_file = std::getenv("TOBU_FNX_IQ_PAIR_FILE");
  bool iq_pair = iq_pair_env;
  if (iq_pair_file != nullptr) {
    if (std::FILE* f = std::fopen(iq_pair_file, "r")) {
      const int ch = std::fgetc(f);
      std::fclose(f);
      if (ch != EOF) iq_pair = ch != '0';
    }
  }
  return format == GgmlType::kQ4_K || format == GgmlType::kQ5_K ||
         (iq_pair &&
          (format == GgmlType::kIQ3_S || format == GgmlType::kIQ4_XS));
}

/// Wide prefill runs the IQ4_NL expert down projection on the register-
/// resident RoutedDownF16Kernel (RoutedDownWideF16Gemm) unless
/// TOBU_FNX_IQ_DOWN=0, which restores the format-generic 128-token kernel
/// for A/B and rollback; both give every row the same bits. Q5_1/Q8_0 always
/// take the register-resident kernel (RoutedF16Gemm's 128-row route).
/// TOBU_FNX_IQ_DOWN_FILE: test-only runtime switch as TOBU_FNX_IQ_PAIR_FILE
/// (first byte '0' = generic), re-read once per layer and pass.
bool WideDownIq4Nl() {
  static const bool env = [] {
    const char* v = std::getenv("TOBU_FNX_IQ_DOWN");
    return !(v != nullptr && v[0] == '0');
  }();
  static const char* file = std::getenv("TOBU_FNX_IQ_DOWN_FILE");
  bool on = env;
  if (file != nullptr) {
    if (std::FILE* f = std::fopen(file, "r")) {
      const int ch = std::fgetc(f);
      std::fclose(f);
      if (ch != EOF) on = ch != '0';
    }
  }
  return on;
}

std::uint32_t RoutedTileRows(std::size_t slots, const Config& c) {
  return slots >= static_cast<std::size_t>(16) * c.num_experts
             ? kRoutedTileRowsWide
             : kRoutedTileRowsNarrow;
}

/// Upper bound on launched routed tiles: every 16-padded bucket contributes
/// at most one partial tile beyond its rows.
std::size_t RoutedTileCapacity(std::size_t slots, const Config& c) {
  return (slots + static_cast<std::size_t>(c.num_experts) * 15) /
             kRoutedTileRowsNarrow +
         c.num_experts + 1;
}

std::uint32_t IndexerCapacity(const Config& c, std::uint32_t batch,
                              std::uint32_t context) {
  return static_cast<std::uint32_t>(std::bit_ceil(std::min<std::uint64_t>(
      context, std::uint64_t{c.indexer_top_k} + batch)));
}

void PopulateSnapshotPrefix(std::uint8_t* data, std::uint64_t bytes,
                            std::uint64_t worker_limit = 4) {
  platform::PopulateWritablePages(data, static_cast<std::size_t>(bytes),
                                  static_cast<std::size_t>(worker_limit));
}

}  // namespace

namespace {
constexpr std::uint64_t kSnapshotReuseBytes = 8ULL << 20;
// Device memory kept free beyond the executor's own lazy scratch, for the
// runtime and driver. Snapshot storage never grows into it.
constexpr std::uint64_t kSnapshotDeviceSlackBytes = 512ULL << 20;

/// Snapshot storage would leave too little device memory. Callers keep the
/// checkpoint in its host payload instead; the request continues.
class SnapshotDeviceExhausted : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};
}  // namespace
// Legacy hipFree synchronizes unrelated inference streams. Pool allocations
// have stream-ordered release, so evicting a checkpoint cannot stall a peer.
// Every transfer finishes before dropping its last storage reference.
class SnapshotAllocator
    : public std::enable_shared_from_this<SnapshotAllocator> {
public:
  // Every capture freezes the same mutable state size. Keep this many released
  // blocks of it committed for the next captures: ROCm commits pool pages on
  // each allocation (about 25 GB/s here), and an allocation also stalls other
  // HIP calls, so a background refill would land in a peer's decode instead.
  static constexpr std::size_t kSpareBlocks = 2;

  /// `reserve` is the device memory every commit leaves free.
  explicit SnapshotAllocator(std::uint64_t reserve) : reserve_(reserve) {
    hipMemPoolProps properties{};
    properties.allocType = hipMemAllocationTypePinned;
    properties.handleTypes = hipMemHandleTypeNone;
    properties.location.type = hipMemLocationTypeDevice;
    CheckStatus(hipGetDevice(&properties.location.id), "snapshot pool device");
    CheckStatus(hipMemPoolCreate(&pool_, &properties), "snapshot pool");
    const auto created =
        hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking);
    if (created != hipSuccess) {
      (void)hipMemPoolDestroy(pool_);
      CheckStatus(created, "snapshot allocator stream");
    }
  }
  ~SnapshotAllocator() {
    for (void* spare : spares_)
      (void)hipFree(spare);
    (void)hipStreamSynchronize(stream_);
    (void)hipStreamDestroy(stream_);
    for (hipStream_t stream : free_streams_)
      (void)hipStreamDestroy(stream);
    (void)hipMemPoolDestroy(pool_);
  }
  std::shared_ptr<void> Allocate(std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    return Own(Commit(bytes), bytes);
  }
  /// Allocates storage the reserve already counts (the checkpoint arena): it
  /// needs the reserve free only beyond its own bytes.
  std::shared_ptr<void> AllocateReserved(std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    return Own(Commit(bytes, bytes), bytes);
  }
  /// Allocates the recurring mutable-state size, from a released block when
  /// one is kept.
  std::shared_ptr<void> AllocateSpare(std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    if (spare_bytes_ != bytes) {
      for (void* spare : spares_)
        (void)hipFree(spare);
      spares_.clear();
      spare_bytes_ = bytes;
    }
    if (spares_.empty())
      return Own(Commit(bytes), bytes);
    void* data = spares_.back();
    spares_.pop_back();
    return Own(data, bytes);
  }
  /// Bytes the spare blocks may hold, for scratch accounting.
  [[nodiscard]] static std::uint64_t SpareBytes(std::uint64_t block) {
    return kSpareBlocks * block;
  }
  /// Whether committing `bytes` keeps the reserve free. The snapshot budget
  /// counts host payloads, but on an APU the device limit can be lower than
  /// host RAM. ROCm 7.2's VM pool corrupts its heap when a page commit
  /// fails, so storage is never requested beyond the device headroom.
  [[nodiscard]] bool Fits(std::uint64_t bytes,
                          std::uint64_t reserved = 0) const {
    std::size_t free = 0;
    std::size_t total = 0;
    if (hipMemGetInfo(&free, &total) != hipSuccess)
      return false;
    return free >= bytes && free - bytes + reserved >= reserve_;
  }
  /// A transfer on a stream of its own, reused across transfers: creating a
  /// stream can stall for milliseconds, and a shared stream would make a
  /// capture wait for a peer's bulk materialization.
  [[nodiscard]] std::unique_ptr<gufo::hip::SnapshotTransfer> Transfer() {
    hipStream_t stream = nullptr;
    {
      std::lock_guard lock(streams_mutex_);
      if (!free_streams_.empty()) {
        stream = free_streams_.back();
        free_streams_.pop_back();
      }
    }
    if (stream == nullptr)
      CheckStatus(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
                  "snapshot transfer stream");
    return std::make_unique<gufo::hip::SnapshotTransfer>(
        stream, [owner = shared_from_this()](hipStream_t done) {
          std::lock_guard lock(owner->streams_mutex_);
          owner->free_streams_.push_back(done);
        });
  }

private:
  static void CheckStatus(hipError_t error, const char* operation) {
    if (error != hipSuccess)
      throw std::runtime_error(std::string(operation) + ": " +
                               hipGetErrorString(error));
  }
  void* Commit(std::uint64_t bytes, std::uint64_t reserved = 0) {
    if (!Fits(bytes, reserved))
      throw SnapshotDeviceExhausted("snapshot storage exceeds device headroom");
    void* data = nullptr;
    CheckStatus(hipMallocFromPoolAsync(&data, bytes, pool_, stream_),
                "snapshot allocate");
    const auto ready = hipStreamSynchronize(stream_);
    if (ready != hipSuccess) {
      (void)hipFree(data);
      (void)hipStreamSynchronize(stream_);
      CheckStatus(ready, "snapshot allocation ready");
    }
    return data;
  }
  std::shared_ptr<void> Own(void* data, std::uint64_t bytes) {
    return {data, [owner = shared_from_this(), bytes](void* pointer) {
              owner->Release(pointer, bytes);
            }};
  }
  void Release(void* pointer, std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    if (bytes == spare_bytes_ && spares_.size() < kSpareBlocks) {
      spares_.push_back(pointer);
      return;
    }
    // In ROCm, hipFree recognizes pool allocations and bypasses SyncAllStreams.
    // Unlike hipFreeAsync, it also permits a peer blocking-stream capture.
    (void)hipFree(pointer);
    // Keep physical memory bounded by retained checkpoints and the spares,
    // including when their source session has already been destroyed.
    (void)hipStreamSynchronize(stream_);
  }
  std::uint64_t reserve_;
  std::mutex mutex_;
  std::vector<void*> spares_;
  std::uint64_t spare_bytes_{0};
  hipStream_t stream_{nullptr};
  std::mutex streams_mutex_;
  std::vector<hipStream_t> free_streams_;
  hipMemPool_t pool_{nullptr};
};

std::shared_ptr<SnapshotAllocator> Executor::GetSnapshotAllocator() const {
  std::call_once(snapshot_allocator_once_, [&] {
    // Admission reserved the lazy scratch; snapshots must not consume it.
    snapshot_allocator_ = std::make_shared<SnapshotAllocator>(
        DeferredScratchBytes() + kSnapshotDeviceSlackBytes);
  });
  return snapshot_allocator_;
}

// Provenance describes rows actually copied by a restore, rather than token
// equality: different prefill shapes can produce different KV for the same
// tokens. A branch shares its parent's rows only below its restored frontier.
// These nodes retain metadata alone, never snapshot payloads or device storage.
struct SnapshotLineage {
  using Rows = std::array<std::uint32_t, 4>;
  std::shared_ptr<const SnapshotLineage> parent;
  Rows prefix{};
  std::size_t depth = 0;
  explicit SnapshotLineage(
      std::shared_ptr<const SnapshotLineage> source = nullptr, Rows rows = {})
      : parent(std::move(source)),
        prefix(rows),
        depth(parent ? parent->depth + 1 : 0) {}

  static Rows Common(std::shared_ptr<const SnapshotLineage> left,
                     std::shared_ptr<const SnapshotLineage> right,
                     Rows bounds) {
    const auto ascend = [&](auto& node) {
      for (std::size_t i = 0; i < bounds.size(); ++i)
        bounds[i] = std::min(bounds[i], node->prefix[i]);
      node = node->parent;
    };
    if (!left || !right)
      return {};
    while (left->depth > right->depth)
      ascend(left);
    while (right->depth > left->depth)
      ascend(right);
    while (left != right) {
      if (!left->parent || !right->parent)
        return {};
      ascend(left);
      ascend(right);
    }
    return bounds;
  }
};

struct SnapshotBlock {
  SnapshotBlock(const std::shared_ptr<SnapshotAllocator>& allocator,
                std::uint64_t bytes)
      : storage(allocator->Allocate(bytes)), capacity(bytes) {}
  std::shared_ptr<void> storage;
  std::uint64_t capacity;
  std::atomic<std::uint32_t> chunks{0};
  std::uint64_t used = 0;
};
struct SnapshotChunk {
  std::shared_ptr<SnapshotBlock> block;
  std::uint8_t* device;
  ~SnapshotChunk() { --block->chunks; }
};
struct SnapshotRegistry {
  explicit SnapshotRegistry(std::shared_ptr<SnapshotAllocator> allocator)
      : allocator(std::move(allocator)) {}
  std::shared_ptr<SnapshotAllocator> allocator;
  std::mutex mutex;
  std::vector<std::weak_ptr<SnapshotState>> pending;
  std::vector<std::weak_ptr<SnapshotBlock>> reserve;
  std::exception_ptr failure;
  void Preserve(std::uint32_t position, std::uint32_t mtp_position,
                std::uint32_t blocks, std::uint32_t mtp_blocks);
};

void SnapshotState::Preserve(std::uint32_t position, std::uint32_t mtp_position,
                             std::uint32_t blocks, std::uint32_t mtp_blocks,
                             bool detach) const {
  std::unique_ptr<gufo::hip::SnapshotTransfer> transfer;
  for (auto& region : regions_) {
    auto rows = region.draft ? mtp_position : position;
    if (region.pooled)
      rows = region.draft ? mtp_blocks : blocks;
    const auto keep = std::uint64_t{rows} * region.row_bytes;
    if (keep < region.pending_bytes) {
      if (!transfer)
        transfer = registry_->allocator->Transfer();
      transfer->Copy(region.host + keep,
                     static_cast<const std::uint8_t*>(region.device) + keep,
                     region.pending_bytes - keep);
      region.pending_bytes = keep;
    }
    if (detach)
      region.live_bytes = std::min(region.live_bytes, keep);
  }
}

void SnapshotState::Materialize() const {
  std::lock_guard lock(registry_->mutex);
  if (registry_->failure)
    std::rethrow_exception(registry_->failure);
  MaterializeLocked();
}

void SnapshotState::MaterializeLocked() const {
  const auto transfer = registry_->allocator->Transfer();
  for (const auto& region : regions_) {
    PopulateSnapshotPrefix(region.host, region.bytes);
    for (const auto& saved : region.saved)
      transfer->Enqueue(region.host + saved.offset, saved.chunk->device,
                        saved.bytes);
  }
  transfer->Finish();
  Preserve(0, 0, 0, 0, false);
  if (mutable_storage_) {
    PopulateSnapshotPrefix(payload_ + mutable_offset_, mutable_bytes_);
    transfer->Copy(payload_ + mutable_offset_, mutable_device_, mutable_bytes_);
    mutable_storage_.reset();
  }
  if (extra_storage_) {
    for (const auto& extra : extras_)
      transfer->Enqueue(payload_ + extra.offset, extra.device, extra.bytes);
    transfer->Finish();
    extras_.clear();
    extra_storage_.reset();
  }
  for (auto& region : regions_)
    region.saved.clear();
}

std::uint64_t SnapshotState::DeviceBytes() const {
  std::lock_guard lock(registry_->mutex);
  std::uint64_t bytes = (mutable_storage_ ? mutable_bytes_ : 0) +
                        (extra_storage_ ? extra_bytes_ : 0);
  std::vector<const SnapshotBlock*> blocks;
  for (const auto& region : regions_)
    for (const auto& saved : region.saved) {
      const auto* block = saved.chunk->block.get();
      if (std::find(blocks.begin(), blocks.end(), block) == blocks.end()) {
        blocks.push_back(block);
        bytes += block->capacity;
      }
    }
  return bytes;
}

void SnapshotRegistry::Preserve(std::uint32_t position,
                                std::uint32_t mtp_position,
                                std::uint32_t blocks,
                                std::uint32_t mtp_blocks) {
  struct Group {
    void* device;
    std::uint64_t keep;
    std::uint64_t end;
    std::vector<std::pair<SnapshotState::Region*, std::size_t>> regions;
  };
  std::vector<std::shared_ptr<SnapshotState>> snapshots;
  std::vector<Group> groups;
  std::vector<std::shared_ptr<SnapshotBlock>> available;
  // Only overwritten rows need backing storage. Appending borrows K/V in
  // place and does not allocate another context's worth of device pages.
  for (auto it = reserve.begin(); it != reserve.end();) {
    if (auto block = it->lock()) {
      if (block->chunks == 0)
        block->used = 0;
      if (block->used < block->capacity &&
          block->capacity - block->used <= kSnapshotReuseBytes)
        available.push_back(std::move(block));
      ++it;
    } else {
      it = reserve.erase(it);
    }
  }
  for (auto it = pending.begin(); it != pending.end();) {
    if (auto snapshot = it->lock()) {
      for (auto& region : snapshot->regions_) {
        auto rows = region.draft ? mtp_position : position;
        if (region.pooled)
          rows = region.draft ? mtp_blocks : blocks;
        const auto keep = std::uint64_t{rows} * region.row_bytes;
        if (keep < region.pending_bytes) {
          auto group = std::find_if(
              groups.begin(), groups.end(),
              [&](const auto& entry) { return entry.device == region.device; });
          if (group == groups.end()) {
            groups.push_back({region.device,
                              keep,
                              region.pending_bytes,
                              {{&region, snapshots.size()}}});
          } else {
            group->end = std::max(group->end, region.pending_bytes);
            group->regions.emplace_back(&region, snapshots.size());
          }
        }
      }
      snapshots.push_back(std::move(snapshot));
      ++it;
    } else {
      it = pending.erase(it);
    }
  }
  struct Copy {
    void* device;
    std::uint64_t begin;
    std::uint64_t end;
    std::vector<SnapshotState::Region*> regions;
    std::vector<std::size_t> owners;
  };
  std::vector<Copy> copies;
  for (const auto& group : groups) {
    std::vector<std::uint64_t> ends{group.keep};
    for (const auto& [region, owner] : group.regions) {
      (void)owner;
      ends.push_back(region->pending_bytes);
    }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    for (std::size_t index = 1; index < ends.size(); ++index) {
      Copy copy{group.device, ends[index - 1], ends[index], {}, {}};
      for (const auto& [region, owner] : group.regions)
        if (region->pending_bytes >= copy.end) {
          copy.regions.push_back(region);
          copy.owners.push_back(owner);
        }
      copies.push_back(std::move(copy));
    }
  }
  // Pack rows with the same consumers together across layers. Each consumer
  // set gets one allocation, so protecting a deep prefix avoids dozens of
  // small allocations. A short checkpoint retains only its own rows and at
  // most bounded slack from a reused block belonging to other consumers.
  std::stable_sort(copies.begin(), copies.end(),
                   [](const auto& left, const auto& right) {
                     return left.owners < right.owners;
                   });
  std::uint64_t capacity = 0;
  for (const auto& block : available)
    capacity += block->capacity - block->used;
  // Allocate before enqueuing any copy or changing a checkpoint. Allocation
  // failure then leaves the source and every retained checkpoint intact.
  std::vector<std::uint64_t> commits;
  std::uint64_t needed = 0;
  for (std::size_t first = 0; first < copies.size();) {
    auto last = first;
    std::uint64_t bytes = 0;
    while (last < copies.size() &&
           copies[last].owners == copies[first].owners) {
      bytes += copies[last].end - copies[last].begin;
      ++last;
    }
    const auto reused = std::min(capacity, bytes);
    capacity -= reused;
    bytes -= reused;
    if (bytes != 0) {
      commits.push_back(bytes);
      needed += bytes;
    }
    first = last;
  }
  bool device = needed == 0 || allocator->Fits(needed);
  if (device) {
    try {
      for (const auto bytes : commits) {
        auto block = std::make_shared<SnapshotBlock>(allocator, bytes);
        reserve.push_back(block);
        available.push_back(std::move(block));
      }
    } catch (const SnapshotDeviceExhausted&) {
      device = false;
    }
  }
  if (!device) {
    // No device room for the overwritten rows: move each affected checkpoint
    // into its host payload, which the snapshot budget already charges. This
    // also releases the device copies it held from earlier rewinds.
    std::vector<bool> affected(snapshots.size());
    for (const auto& copy : copies)
      for (const auto owner : copy.owners)
        affected[owner] = true;
    for (std::size_t index = 0; index < snapshots.size(); ++index)
      if (affected[index])
        snapshots[index]->MaterializeLocked();
    copies.clear();
    available.clear();
  }
  std::size_t block_index = 0;
  std::unique_ptr<gufo::hip::SnapshotTransfer> transfer;
  for (auto& copy : copies) {
    for (auto begin = copy.begin; begin < copy.end;) {
      if (block_index < available.size() &&
          available[block_index]->used == available[block_index]->capacity)
        ++block_index;
      if (block_index >= available.size())
        throw std::logic_error(
            "snapshot protection exceeded allocated storage");
      auto& used = available[block_index]->used;
      const auto bytes =
          std::min(available[block_index]->capacity - used, copy.end - begin);
      auto chunk = std::make_shared<SnapshotChunk>();
      chunk->block = available[block_index];
      ++chunk->block->chunks;
      chunk->device =
          static_cast<std::uint8_t*>(chunk->block->storage.get()) + used;
      if (!transfer)
        transfer = allocator->Transfer();
      transfer->Enqueue(chunk->device,
                        static_cast<const std::uint8_t*>(copy.device) + begin,
                        bytes, hipMemcpyDeviceToDevice);
      for (auto* region : copy.regions)
        region->saved.push_back({begin, bytes, chunk});
      used += bytes;
      begin += bytes;
    }
  }
  if (transfer)
    transfer->Finish();
  for (const auto& snapshot : snapshots) {
    for (auto& region : snapshot->regions_) {
      auto rows = region.draft ? mtp_position : position;
      if (region.pooled)
        rows = region.draft ? mtp_blocks : blocks;
      const auto keep = std::uint64_t{rows} * region.row_bytes;
      region.pending_bytes = std::min(region.pending_bytes, keep);
      region.live_bytes = std::min(region.live_bytes, keep);
    }
  }
}

void Session::PreserveSnapshots(std::uint32_t position,
                                std::uint32_t mtp_position) const {
  if (!snapshots_ || (position >= snapshot_position_ &&
                      mtp_position >= snapshot_mtp_position_))
    return;
  std::lock_guard lock(snapshots_->mutex);
  if (snapshots_->failure)
    std::rethrow_exception(snapshots_->failure);
  const auto ratio = owner_->config().compress_ratio;
  snapshots_->Preserve(position, mtp_position,
                       ratio ? std::min(blocks_, position / ratio) : 0,
                       ratio ? std::min(mtp_.blocks, mtp_position / ratio) : 0);
  snapshot_position_ = std::min(snapshot_position_, position);
  snapshot_mtp_position_ = std::min(snapshot_mtp_position_, mtp_position);
}

Session::~Session() {
  try {
    PreserveSnapshots(0, 0);
  } catch (...) {
    // The backing device may be lost. Leave retained checkpoints readable as
    // failures instead of allowing a later reader to touch freed allocations.
    std::lock_guard lock(snapshots_->mutex);
    snapshots_->failure = std::current_exception();
  }
  TrimRollback(0);
  if (ring_allocation_ != nullptr) {
    (void)hipFree(ring_allocation_);
    ring_allocation_ = nullptr;
  }
  if (rollback_table_ != nullptr) {
    (void)hipFree(rollback_table_);
    rollback_table_ = nullptr;
  }
  for (auto& [key, exec] : graphs_) {
    (void)hipGraphExecDestroy(exec);
  }
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
}

void Session::RestoreVisionLayout(const qwen_iq::vision::RopeLayout& layout,
                                  hipStream_t stream) {
  layout.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.RestoreLayout(layout, stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::PrepareVision(hipStream_t stream) {
  vision_input_.PrepareRope(stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen_iq::vision::Prompt> prompt,
    std::shared_ptr<qwen_iq::vision::Encoder> encoder, hipStream_t stream) {
  if (prompt)
    prompt->rope.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.Configure(std::move(prompt), std::move(encoder), stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  cancelled_ = false;
  is_cancelled_ = std::move(check);
  vision_input_.SetCancellationCheck(is_cancelled_);
}

bool Session::CheckCancellation(std::string* error) const {
  try {
    cancelled_ = cancelled_ || (is_cancelled_ && is_cancelled_());
  } catch (...) {
    cancelled_ = true;
  }
  if (cancelled_) {
    AssignError(error, "generation cancelled");
    return false;
  }
  return true;
}

std::size_t Session::AllocatedBytes() const noexcept {
  return allocated_bytes_ + rollback_bytes_ + vision_input_.Bytes();
}

PrefillCheckpoint::~PrefillCheckpoint() {
  if (!state)
    return;
  source->snapshot_position_ =
      std::max(source->snapshot_position_, state->snapshot_position_);
  source->snapshot_mtp_position_ =
      std::max(source->snapshot_mtp_position_, state->snapshot_mtp_position_);
  // The view owns no cache allocations. Its borrowed rows belong to source.
  state->snapshots_.reset();
}

std::size_t Executor::CheckpointSlotBytes(const Session& session) const {
  const auto& c = config();
  std::size_t floats =
      has_mtp() ? std::size_t{options_.max_speculative} * c.HcDim() : 0;
  for (const auto& linear : session.linear_)
    if (linear.state)
      floats +=
          std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels() +
          std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  if (c.ple_layer >= 0)
    floats += std::size_t{c.PleConvHistory()} * c.HcDim();
  return floats * sizeof(float);
}

bool Executor::ReservePrefillCheckpoint(const Session& session) const {
  if (checkpoint_storage_[0])
    return true;
  try {
    // Forward scratch is shared by the executor. The checkpoint is frozen
    // into private snapshot storage before another session can reuse it.
    // DeferredScratchBytes reserved it, so it may take its own reservation.
    checkpoint_storage_[0] =
        GetSnapshotAllocator()->AllocateReserved(CheckpointSlotBytes(session));
  } catch (const SnapshotDeviceExhausted&) {
    return false;
  }
  return true;
}

void Executor::ReleasePassCheckpointStorage() const noexcept {
  for (std::uint32_t slot = 1; slot < kMaxPassCheckpoints; ++slot)
    checkpoint_storage_[slot].reset();
}

std::unique_ptr<PrefillCheckpoint> Executor::MakePrefillCheckpoint(
    Session& source, std::span<const std::int32_t> tokens, std::uint32_t prefix,
    std::string* error_msg, std::uint32_t slot, std::uint32_t previous) const {
  // Any prefix of a text pass: the recurrences store their state when they
  // reach its last row, convolution and PLE histories copy the rows before
  // it, attention splits its query groups there (as a pass ending there
  // would), and the K/V rows and raw indexer keys before it stay in place
  // because the ring holds top_k + max_batch rows.
  if (source.owner_ != this || prefix == 0 || prefix > tokens.size() ||
      slot >= kMaxPassCheckpoints || previous >= prefix ||
      !source.VisionLayout().images.empty()) {
    AssignError(error_msg, "prefill checkpoint must be in a text pass");
    return nullptr;
  }
  const auto& c = config();
  auto checkpoint = std::make_unique<PrefillCheckpoint>();
  checkpoint->source = &source;
  checkpoint->tokens = prefix;
  checkpoint->hidden_rows =
      source.mtp_enabled_
          ? std::min(prefix - previous, options_.max_speculative)
          : 0;
  checkpoint->logits.resize(c.vocab_size);
  checkpoint->state.reset(new Session);
  auto& view = *checkpoint->state;
  view.owner_ = this;
  view.max_context_ = source.max_context_;
  view.index_capacity_ = source.index_capacity_;
  view.position_ = source.position_ + prefix;
  view.mtp_enabled_ = source.mtp_enabled_;
  view.attention_ = source.attention_;
  view.linear_.resize(source.linear_.size());
  view.blocks_ = c.compress_ratio > 0 && view.position_ > c.indexer_top_k
                     ? view.position_ / c.compress_ratio
                     : source.blocks_;
  view.mtp_ = source.mtp_;
  if (source.mtp_enabled_) {
    view.mtp_.position = view.position_ - 1;
    view.mtp_.blocks = view.mtp_.position > c.indexer_top_k
                           ? view.mtp_.position / c.compress_ratio
                           : source.mtp_.blocks;
    if (prefix > 1)
      view.mtp_.residual_valid = false;
  }
  view.ngram_ = source.ngram_;
  std::vector<std::uint32_t> rows(std::size_t{prefix} * c.ple_heads);
  if (c.ple_layer >= 0)
    HashNgramRows(c, view.ngram_, tokens.first(prefix), rows);
  if (!source.snapshots_)
    source.snapshots_ =
        std::make_shared<SnapshotRegistry>(GetSnapshotAllocator());
  if (!source.snapshot_lineage_)
    source.snapshot_lineage_ = std::make_shared<SnapshotLineage>();
  view.snapshots_ = source.snapshots_;
  view.snapshot_lineage_ = source.snapshot_lineage_;
  const auto conv = std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const auto recurrent =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  if (slot == 0 && !checkpoint_storage_[0]) {
    AssignError(error_msg, "prefill checkpoint arena is not reserved");
    return nullptr;
  }
  if (!checkpoint_storage_[slot]) {
    // Slots above 0 are not reserved: without device headroom the pass ends
    // at the previous checkpoint instead.
    try {
      checkpoint_storage_[slot] =
          GetSnapshotAllocator()->Allocate(CheckpointSlotBytes(source));
    } catch (const std::exception& error) {
      AssignError(error_msg, error.what());
      return nullptr;
    }
  }
  auto* storage = static_cast<float*>(checkpoint_storage_[slot].get());
  for (std::size_t il = 0; il < source.linear_.size(); ++il) {
    if (!source.linear_[il].state)
      continue;
    view.linear_[il].conv_state = storage;
    storage += conv;
    view.linear_[il].state = storage;
    storage += recurrent;
  }
  if (c.ple_layer >= 0) {
    view.ple_history_ = storage;
    storage += std::size_t{c.PleConvHistory()} * c.HcDim();
  }
  if (source.mtp_enabled_)
    view.mtp_.target_hidden = storage;
  return checkpoint;
}

void Session::TrimRollback(std::uint32_t depth) noexcept {
  chain_rows_ = 0;
  gdn_conv_pending_ = 0;
  chain_spec_ = false;
  if (depth >= rollback_depth_)
    return;
  // Keep graphs whose rows still exist. Deeper verifier graphs capture
  // discarded pointers; ordinary decode and MTP graphs do not.
  for (auto it = graphs_.begin(); it != graphs_.end();) {
    if ((it->first & (std::uint64_t{1} << 32)) != 0 &&
        (it->first & (std::uint64_t{1} << 40)) == 0 &&
        (it->first & 0xFFFFU) > depth + 1) {
      (void)hipGraphExecDestroy(it->second);
      it = graphs_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto row = depth; row < rollback_depth_; ++row) {
    (void)hipFree(rollback_allocations_[row]);
    for (auto& layer : linear_) {
      layer.conv_snapshots.rows[row] = nullptr;
      layer.state_snapshots.rows[row] = nullptr;
    }
    ple_snapshots_.rows[row] = nullptr;
  }
  rollback_allocations_.resize(depth);
  rollback_depth_ = depth;
  rollback_bytes_ = 0;
  if (depth > 0) {
    const Config& c = owner_->config();
    const std::uint32_t states = loop_plan_.StateCount(c.num_layers);
    std::size_t linear = 0;
    for (std::uint32_t il = 0; il < states; ++il)
      linear += c.IsLinearLayer(loop_plan_.LayerOfState(c.num_layers, il)) ? 1 : 0;
    const std::size_t conv =
        static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
    const std::size_t ple =
        c.ple_layer >= 0 ? static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim() : 0;
    for (std::uint32_t row = 0; row < depth; ++row) {
      const auto state = GdnRollbackRowFloats(row, c.ssm_num_k_heads,
                                              c.ssm_num_v_heads, c.ssm_head_dim);
      rollback_bytes_ += (linear * (conv + state) + ple) * sizeof(float);
    }
  }
  ngram_snapshots_.resize(depth);
}

void Session::Reset(bool reuse_mtp) {
  // Reset leaves append-only rows intact. Preserve them at the first write
  // that would overwrite them, allowing cancellation to resume by rewind.
  // Scratch is overwritten by the next verification. Retaining its stable
  // addresses also retains the graphs; freeing it at every cache reassignment
  // makes later MTP requests allocate and record those shapes again. Its full
  // bound is already included in speculative SessionBytes and AllocatedBytes.
  if (!reuse_mtp || !mtp_enabled_)
    TrimRollback(0);
  chain_rows_ = 0;
  gdn_conv_pending_ = 0;
  chain_spec_ = false;
  snapshot_lineage_.reset();
  position_ = 0;
  spec_tokens_ = 0;
  ngram_.Reset();
  mtp_.position = 0;
  mtp_.residual_valid = false;
  mtp_.blocks = 0;
  const Config& c = owner_->config();
  const auto zero = [&](void* pointer, std::size_t bytes) {
    const auto result = hipMemsetAsync(pointer, 0, bytes, owner_->stream());
    // Adapter invalidation may report success only after every zero fill was
    // submitted and completed. Keep legacy cleanup's error policy unchanged.
    if (result != hipSuccess && continuation_hooks_)
      throw std::runtime_error(hipGetErrorString(result));
  };
  for (auto& l : linear_) {
    if (l.state != nullptr) {
      zero(l.conv_state, static_cast<std::size_t>(c.ssm_conv_kernel - 1) *
                             c.SsmConvChannels() * sizeof(float));
      zero(l.state, static_cast<std::size_t>(c.ssm_num_v_heads) *
                        c.ssm_head_dim * c.ssm_head_dim * sizeof(float));
    }
  }
  blocks_ = 0;
  if (ple_history_ != nullptr) {
    zero(ple_history_, static_cast<std::size_t>(c.PleConvHistory()) *
                           c.HcDim() * sizeof(float));
  }
}

void Executor::SetTeach(TeachSink* sink) noexcept { teach_sink = sink; }

std::uint32_t Executor::UsageLayers() const noexcept {
  return static_cast<std::uint32_t>(model_->layers().size()) + 1;
}

std::uint32_t* Executor::UsageRow(const DeviceLayer& l) const noexcept {
  if (usage_ == nullptr)
    return nullptr;
  const auto& layers = model_->layers();
  const bool mtp = &l == &model_->mtp();
  const std::size_t layer =
      mtp ? layers.size() : static_cast<std::size_t>(&l - layers.data());
  if (layer > layers.size())
    return nullptr;
  const std::size_t phase = mtp ? 2 : (prefill_phase ? 0 : 1);
  return usage_ + (phase * UsageLayers() + layer) * config().num_experts;
}

bool Executor::ReadExpertUsage(std::vector<std::uint32_t>* out, bool reset,
                               std::string* error_msg) const {
  out->clear();
  if (usage_ == nullptr)
    return true;
  const std::size_t n = 3 * std::size_t{UsageLayers()} * config().num_experts;
  out->resize(n);
  if (!Check(hipStreamSynchronize(stream_), "expert usage sync", error_msg) ||
      !Check(hipMemcpy(out->data(), usage_, n * sizeof(std::uint32_t),
                       hipMemcpyDeviceToHost),
             "expert usage download", error_msg))
    return false;
  return !reset || Check(hipMemset(usage_, 0, n * sizeof(std::uint32_t)),
                         "expert usage reset", error_msg);
}

Executor::~Executor() {
  (void)hipFree(usage_);
  // Readers write pinned staging memory; drain them before freeing it,
  // including when a forward failed before reaching PLE.
  if (ple_pending_ || prefetch_.pending) {
    (void)ngram_->WaitRead();
  }
  (void)hipFree(batch_logits_);
  (void)hipFree(wide_controls_);
  for (float* p : wide_allocations_)
    (void)hipFree(p);
  (void)hipFree(verification_penalties_);
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
  host_allocations_.Reset();
  if (side_blas_ != nullptr) {
    (void)hipblasDestroy(side_blas_);
  }
  if (blas_ != nullptr) {
    (void)hipblasDestroy(blas_);
  }
  if (counts_ready_ != nullptr) {
    (void)hipEventDestroy(counts_ready_);
  }
  for (hipEvent_t event :
       {side_start_, side_done_, prefetch_fork_, prefetch_done_}) {
    if (event != nullptr)
      (void)hipEventDestroy(event);
  }
  if (side_stream_ != nullptr)
    (void)hipStreamDestroy(side_stream_);
  if (prefetch_stream_ != nullptr)
    (void)hipStreamDestroy(prefetch_stream_);
  if (stream_ != nullptr) {
    fniq_mmq_release_stream(stream_);
    (void)hipStreamDestroy(stream_);
  }
}

std::unique_ptr<Executor> Executor::Create(const DeviceModel& model,
                                           NgramTable* ngram, Options options,
                                           std::string* error_msg) {
  std::unique_ptr<Executor> e(new Executor());
  e->model_ = &model;
  e->ngram_ = ngram;
  e->options_ = options;
  e->options_.max_batch = std::max<std::uint32_t>(1, options.max_batch);
  e->options_.max_logit_rows = std::clamp<std::uint32_t>(
      options.max_logit_rows, 1, e->options_.max_batch);
  e->options_.max_speculative = std::clamp<std::uint32_t>(
      options.max_speculative, 1, e->options_.max_logit_rows);
  if (fniq_mmq_init(0) != 0) {
    AssignError(error_msg, "quantized GEMM tier initialization failed");
    return nullptr;
  }
  if (!Check(PrepareW8A8GemmWave64(), "wide Q8 GEMM preparation", error_msg))
    return nullptr;
  // The first greedy verification otherwise resolves the shared argmax
  // module on the decode path. Preparation launches no trial kernels.
  if (e->has_mtp() && !Check(gufo::hip_iq::PrepareBatchedGPUArgmax(),
                             "MTP argmax preparation", error_msg))
    return nullptr;
  if (!Check(hipStreamCreate(&e->stream_), "hipStreamCreate", error_msg)) {
    return nullptr;
  }
  if (!Check(hipEventCreateWithFlags(&e->counts_ready_, hipEventDisableTiming),
             "expert counts event", error_msg) ||
      !Check(hipStreamCreate(&e->side_stream_), "side stream", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->side_start_, hipEventDisableTiming),
             "side stream fork event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->side_done_, hipEventDisableTiming),
             "side stream join event", error_msg) ||
      !Check(hipStreamCreate(&e->prefetch_stream_), "prefetch stream",
             error_msg) ||
      !Check(hipEventCreateWithFlags(&e->prefetch_fork_, hipEventDisableTiming),
             "prefetch fork event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->prefetch_done_, hipEventDisableTiming),
             "prefetch join event", error_msg)) {
    return nullptr;
  }
  if (const char* pe = std::getenv("TOBU_FNX_PREFETCH"); pe != nullptr) {
    e->decode_prefetch_ = std::strcmp(pe, "0") != 0;
  } else {
    e->decode_prefetch_ = true;
  }
  if (hipblasCreate(&e->blas_) != HIPBLAS_STATUS_SUCCESS ||
      hipblasSetStream(e->blas_, e->stream_) != HIPBLAS_STATUS_SUCCESS ||
      hipblasCreate(&e->side_blas_) != HIPBLAS_STATUS_SUCCESS ||
      hipblasSetStream(e->side_blas_, e->side_stream_) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error_msg, "hipblasCreate failed");
    return nullptr;
  }
  const Config& c = model.config();
  if (options.max_context > c.MaxContextLength()) {
    AssignError(error_msg, "executor context exceeds the model context");
    return nullptr;
  }
  e->context_capacity_ = std::max(c.context_length, options.max_context);
  e->yarn_ = MakeYarnRope(c.rope_scaling, c.rotary_dim, c.rope_theta);
  // With YaRN configured, a session runs unscaled while it fits the native
  // context and takes the smallest whole factor covering its positions past
  // it, up to the configured one (SetYarnFactor re-rotates its cached keys).
  if (c.rope_scaling.Enabled()) {
    e->dynamic_yarn_ = true;
    e->yarn_max_ = c.rope_scaling;
    e->yarn_ = YarnRope{};  // every session starts unscaled
  }
  const std::size_t T = e->options_.max_batch;
  e->blaslt_ = BlasLt::Create(e->stream_, error_msg);
  if (e->blaslt_ == nullptr) {
    return nullptr;
  }
  if (MatrixRows(T)) {
    // The first indexer heuristic query also loads the library's code object.
    // Do that before readiness instead of leaving a ~100 ms GPU idle gap in
    // the first prefill. Exact geometry still determines every plan; no trial
    // GEMM runs and no model activations or session state are touched.
    for (const auto& layer : model.layers()) {
      for (const auto* tensor : {&layer.indexer_k, &layer.indexer_q}) {
        if (!tensor->empty() &&
            (tensor->type == GgmlType::kBF16 ||
             tensor->type == GgmlType::kF16) &&
            !e->blaslt_->Prepare(
                tensor->type == GgmlType::kBF16 ? HIP_R_16BF : HIP_R_16F,
                tensor->rows, T, tensor->cols, error_msg)) {
          return nullptr;
        }
      }
    }
  }
  const std::size_t hc_dim = c.HcDim();
  const std::size_t hidden = c.hidden_size;
  const std::size_t slots = T * c.num_experts_used;
  auto& a = e->allocations_;
  Scratch& s = e->s_;
  auto f32 = [&](std::size_t n) { return Alloc<float>(a, n, error_msg); };
  s.tokens = Alloc<std::int32_t>(a, T, error_msg);
  s.x_half = Alloc<std::uint16_t>(a, T * model.max_half_cols(), error_msg);
  for (void*& slot : s.x_q8) {
    slot = Alloc<std::uint8_t>(
        a,
        fniq_mmq_q8_1_bytes(static_cast<int>(kVecBatch),
                           static_cast<int>(model.max_q8_cols())),
        error_msg);
  }
  const auto q8_1 = [&](std::size_t k) {
    return Alloc<std::uint8_t>(
        a, fniq_mmq_q8_1_bytes(static_cast<int>(kVecBatch), static_cast<int>(k)),
        error_msg);
  };
  s.xn_q8_1 = q8_1(hc_dim);
  s.lo_q8_1 = q8_1(c.hc_low_rank);
  s.mixed_q8_1 = q8_1(hidden);
  s.gdn_q8_1 = q8_1(c.SsmValueDim());
  s.ctx_q8_1 = q8_1(c.AttentionQDim());
  s.x_q8t =
      Alloc<std::uint8_t>(a, Q8TiledBytes(T, model.max_q8_cols()), error_msg);
  s.res = f32(T * hc_dim);
  const bool alloc_res_bf16 = [] {
    if (const char* e = std::getenv("TOBU_FNX_RES_BF16")) {
      return e[0] != '0';
    }
    const char* fast = std::getenv("TOBU_Q4_FAST");
    return fast != nullptr && fast[0] == '1';
  }();
  s.res_bf16 = alloc_res_bf16
                   ? Alloc<std::uint16_t>(a, T * hc_dim, error_msg)
                   : nullptr;
  s.xn = f32(T * hc_dim);
  s.xn_half = Alloc<__half>(a, T * hc_dim, error_msg);
  s.xn_q8t = Alloc<std::uint8_t>(a, Q8TiledBytes(T, hc_dim), error_msg);
  s.lo = f32(T * c.hc_low_rank);
  s.mixed = f32(T * hidden);
  s.inject = f32(T * c.hc_count * HcInjectParts(hidden));
  s.block_out = f32(T * hidden);
  s.hc_defer_w = f32(T * c.hc_count);
  e->hc_fused_state_ =
      Alloc<std::uint8_t>(a, HcMixQ8FusedStateBytes(), error_msg);
  e->gdn_fused_state_ =
      Alloc<std::uint8_t>(a, GdnFusedStateBytes(), error_msg);
  e->router_fused_state_ =
      Alloc<std::uint8_t>(a, RouterFusedStateBytes(), error_msg);
  e->mask_words_ = c.SparseMaskWords(e->context_capacity_);
  const std::size_t linear_projection = std::max<std::size_t>(
      c.SsmConvChannels() + c.SsmValueDim(), c.ple_layer >= 0 ? hc_dim : 0);
  const std::size_t linear_floats =
      T * (linear_projection + 2 * c.ssm_num_v_heads + 2 * c.SsmKeyDim() +
           2 * c.SsmValueDim()) +
      (T + c.ssm_conv_kernel) * c.SsmConvChannels();
  const std::size_t attention_floats =
      T * (5 * c.AttentionQDim() + 4 * c.AttentionKvDim() +
           c.indexer_heads * c.indexer_head_dim + c.indexer_head_dim +
           e->mask_words_);
  const std::size_t expert_floats = slots * (2 * c.expert_ff + hidden);
  // Linear/full attention and routed experts run sequentially on stream_.
  // Their intermediates die before the next stage, including batched rows,
  // MTP catch-up and the deferred MoE epilogue consumed by Combine. Keep
  // stable addresses for graph replay without reserving all three stages.
  float* const stage =
      f32(std::max({linear_floats, attention_floats, expert_floats,
                    T * (linear_projection + hc_dim)}));
  if (stage == nullptr) {
    return nullptr;
  }
  // Mixer gates die before attention/experts start. PLE also uses this
  // buffer as its key, so keep it beyond PLE's gated output at stage.
  s.hc_gate = stage + T * linear_projection;
  float* cursor = stage;
  const auto take = [&](std::size_t count) {
    float* result = cursor;
    cursor += count;
    return result;
  };
  // Stacked and separate SSM projections are mutually exclusive. MTP's
  // projected embedding is consumed before attention and reuses this space.
  s.qkvz = take(T * linear_projection);
  s.qkv = s.qkvz;
  s.z = s.qkvz != nullptr ? s.qkvz + T * c.SsmConvChannels() : nullptr;
  s.alpha_beta = take(T * 2 * c.ssm_num_v_heads);
  s.conv_scratch = take((T + c.ssm_conv_kernel) * c.SsmConvChannels());
  s.qn = take(T * c.SsmKeyDim());
  s.kn = take(T * c.SsmKeyDim());
  s.gdn_raw = take(T * c.SsmValueDim());
  s.gdn_out = take(T * c.SsmValueDim());
  cursor = stage;
  s.qg = take(T * (2 * c.AttentionQDim() + 2 * c.AttentionKvDim()));
  s.q = take(T * c.AttentionQDim());
  s.attn_gate = take(T * c.AttentionQDim());
  s.k = take(T * c.AttentionKvDim());
  s.v = take(T * c.AttentionKvDim());
  s.iq = take(T * c.indexer_heads * c.indexer_head_dim);
  s.ik = take(T * c.indexer_head_dim);
  s.mask = reinterpret_cast<std::uint32_t*>(take(T * e->mask_words_));
  s.ctx = take(T * c.AttentionQDim());
  // Keep score/selection traffic near the device cache size. Captured
  // verification still needs all its rows at the maximum context.
  const std::size_t score_stride = std::size_t{e->mask_words_} * 32;
  e->select_score_floats_ =
      std::max(kVecBatch * score_stride,
               std::min(std::size_t{5 * 1024 * 1024}, 512 * score_stride));
  s.scores = f32(e->select_score_floats_);
  s.attn_partials = f32(static_cast<std::size_t>(kVecBatch) * c.num_heads *
                        kAttnSplits * (c.head_dim + 2));
  s.attn_lists = Alloc<std::uint32_t>(
      a, std::size_t{kVecBatch} * (c.indexer_top_k / c.compress_ratio),
      error_msg);
  s.attn_counts = Alloc<std::uint32_t>(a, kVecBatch, error_msg);
  if (c.ple_layer >= 0) {
    // PLE finishes before this layer's mixer/SSM. Its gate consumes key
    // and query before normalization/convolution reuse those two buffers.
    // The gated input stays separate until PleInject consumes both outputs.
    s.ple_key = s.hc_gate;
    s.ple_value = s.block_out;
    s.ple_query = s.xn;
    s.ple_gated = s.qkvz;
    s.ple_norm = s.hc_gate;
    s.ple_conv = s.xn;
    s.ple_history_scratch =
        f32(static_cast<std::size_t>(c.PleConvHistory()) * hc_dim);
    // Optional GTT-resident PLE table on Strix Halo UMA (TOBU_FNX_PLE_GPU=1|0|auto):
    // uploads the quantized n-gram table once to device GTT, frees the 128 NVMe
    // reader threads, and merges trunk replay into a single uninterrupted HIP graph.
    bool use_gpu_ple = false;
    e->ple_status_reason_ = ngram == nullptr ? "no_ngram" : "cpu_default";
    if (ngram != nullptr) {
      const char* pe = std::getenv("TOBU_FNX_PLE_GPU");
      const bool force_off = pe != nullptr && std::strcmp(pe, "0") == 0;
      const bool force_on = pe != nullptr && std::strcmp(pe, "1") == 0;
      const std::uint64_t tbl_bytes = ngram->TotalBytes();
      const auto ng_type = ngram->Type();
      const bool type_ok = ng_type == core::GgmlType::kIQ4_NL ||
                           ng_type == core::GgmlType::kQ8_0 ||
                           ng_type == core::GgmlType::kBF16;
      if (force_off) {
        e->ple_status_reason_ = "disabled_env";
      } else if (!type_ok || tbl_bytes == 0) {
        e->ple_status_reason_ = "unsupported_format";
      } else {
        int dev = 0;
        hipDeviceProp_t prop{};
        std::size_t free_b = 0, total_b = 0;
        if (hipGetDevice(&dev) == hipSuccess &&
            hipGetDeviceProperties(&prop, dev) == hipSuccess &&
            hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
          const std::uint64_t reserve =
              force_on ? (8ULL << 30) : (48ULL << 30);
          const bool auto_ok = prop.integrated != 0 &&
                               tbl_bytes <= (14ULL << 30) &&
                               free_b >= tbl_bytes + reserve;
          const bool forced_ok = force_on && free_b >= tbl_bytes + reserve;
          if (auto_ok || forced_ok) {
            void* tbl_dev = nullptr;
            if (hip::AllocateDevice(&tbl_dev, tbl_bytes) == hipSuccess &&
                tbl_dev != nullptr) {
              const bool loaded = ngram->ReadWholeTable(
                  [&](std::uint64_t off, const void* src, std::size_t len) {
                    return hipMemcpy(static_cast<std::uint8_t*>(tbl_dev) + off,
                                     src, len, hipMemcpyHostToDevice) ==
                           hipSuccess;
                  });
              if (loaded) {
                e->allocations_.push_back(tbl_dev);
                e->ple_gpu_table_ = tbl_dev;
                e->ple_gpu_type_ = ng_type == core::GgmlType::kIQ4_NL
                                       ? WeightType::kIQ4_NL
                                       : ng_type == core::GgmlType::kQ8_0
                                             ? WeightType::kQ8_0
                                             : WeightType::kBF16;
                ngram->ReleaseCpuResources();
                use_gpu_ple = true;
                e->ple_status_reason_ = "gpu_resident";
                hipPointerAttribute_t pattr{};
                const bool is_managed =
                    hipPointerGetAttributes(&pattr, tbl_dev) == hipSuccess &&
                    pattr.isManaged != 0;
                std::fprintf(
                    stderr,
                    "tobu-fnx: PLE table GPU-resident in %s (%.2f GiB, "
                    "free=%.2f GiB, single-graph trunk)\n",
                    is_managed ? "managed-mem" : "GTT",
                    static_cast<double>(tbl_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0));
              } else {
                (void)hipFree(tbl_dev);
                e->ple_status_reason_ = "upload_failed";
                std::fprintf(stderr,
                             "tobu-fnx: PLE GPU upload failed; falling back to CPU PLE\n");
              }
            } else {
              e->ple_status_reason_ = "alloc_failed";
              if (force_on) {
                std::fprintf(stderr,
                             "tobu-fnx: TOBU_FNX_PLE_GPU=1 allocation failed (%.2f GiB); falling back to CPU PLE\n",
                             static_cast<double>(tbl_bytes) / (1024.0 * 1024.0 * 1024.0));
              }
            }
          } else {
            e->ple_status_reason_ =
                (prop.integrated == 0 && !force_on) ? "discrete_gpu_auto_skip"
                : (tbl_bytes > (14ULL << 30) && !force_on) ? "table_exceeds_auto_cap"
                                                           : "insufficient_free_mem";
            if (force_on) {
              std::fprintf(stderr,
                           "tobu-fnx: TOBU_FNX_PLE_GPU=1 skipped (free=%.2f GiB < table %.2f GiB + reserve %.2f GiB); falling back to CPU PLE\n",
                           static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0),
                           static_cast<double>(tbl_bytes) / (1024.0 * 1024.0 * 1024.0),
                           static_cast<double>(reserve) / (1024.0 * 1024.0 * 1024.0));
            }
          }
        } else {
          e->ple_status_reason_ = "hip_query_failed";
        }
      }
    }
    if (use_gpu_ple) {
      s.ple_emb = f32(T * c.PleEmbeddingDim());
      void* pinned_rows = nullptr;
      if (!Check(e->host_allocations_.Allocate(
                     &pinned_rows, T * c.ple_heads * sizeof(std::uint32_t),
                     hipHostMallocMapped | hipHostMallocCoherent),
                 "pinned n-gram row ids", error_msg)) {
        return nullptr;
      }
      e->ple_rows_host_ = static_cast<std::uint32_t*>(pinned_rows);
      if (!Check(hipHostGetDevicePointer(
                     reinterpret_cast<void**>(&e->ple_rows_dev_), pinned_rows,
                     0),
                 "mapped n-gram row ids", error_msg)) {
        return nullptr;
      }
    } else {
      // The quantizer reads each n-gram row once. On this UMA target it can
      // consume the coherent reader buffer directly, without another device
      // allocation or upload. Its address stays fixed for graph replay; the
      // next-chunk prefetch uses separate storage until this forward finishes.
      void* pinned = nullptr;
      if (!Check(e->host_allocations_.Allocate(
                     &pinned, T * c.PleEmbeddingDim() * sizeof(float),
                     hipHostMallocMapped | hipHostMallocCoherent),
                 "pinned n-gram buffer", error_msg)) {
        return nullptr;
      }
      e->host_emb_ = static_cast<float*>(pinned);
      if (!Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&s.ple_emb),
                                         pinned, 0),
                 "mapped n-gram buffer", error_msg)) {
        return nullptr;
      }
      e->host_rows_.resize(T * c.ple_heads);
      if (ngram)
        ngram->ReserveGather(T * c.ple_heads);
    }
  }
  s.router = f32(T * (c.num_experts + 1));
  s.ids = Alloc<std::int32_t>(a, slots, error_msg);
  s.expert_counts = Alloc<std::uint32_t>(a, c.num_experts, error_msg);
  {
    const std::size_t compact = RoutedCompactRows(slots, c.num_experts);
    s.routed_bounds = Alloc<std::int32_t>(a, c.num_experts + 1, error_msg);
    s.routed_cursors = Alloc<std::int32_t>(a, c.num_experts, error_msg);
    s.rows_token = Alloc<std::int32_t>(a, compact, error_msg);
    s.rows_slot = Alloc<std::int32_t>(a, compact, error_msg);
    s.routed_tiles =
        Alloc<std::int32_t>(a, 3 * RoutedTileCapacity(slots, c), error_msg);
  }
  s.weights = f32(slots);
  cursor = stage;
  s.gate_e = take(slots * c.expert_ff);
  s.up_e = take(slots * c.expert_ff);
  s.down_e = take(slots * hidden);
  s.shexp_gate = f32(T * c.shared_expert_ff);
  s.shexp_up = f32(T * c.shared_expert_ff);
  s.shexp_out = f32(T * hidden);
  s.shexp_half = Alloc<__half>(a, T * c.shared_expert_ff, error_msg);
  s.logits =
      f32(static_cast<std::size_t>(e->options_.max_logit_rows) * c.vocab_size);
  if (model.has_head_screen()) {
    s.head_screen.max_tokens = kVecBatch;
    s.head_screen.rough =
        f32(static_cast<std::size_t>(kVecBatch) * c.vocab_size);
    s.head_screen.peaks =
        f32(static_cast<std::size_t>(kVecBatch) *
            fniq_mmq::Q6kHeadScreenScratch::kSeeds);
    s.head_screen.cutoff = Alloc<float2>(a, kVecBatch, error_msg);
  }
  {
    void* control = nullptr;
    void* tokens = nullptr;
    void* logits = nullptr;
    if (!Check(
            e->host_allocations_.Allocate(&control, sizeof(Session::Control)),
            "pinned control buffer", error_msg) ||
        !Check(e->host_allocations_.Allocate(&tokens, T * sizeof(std::int32_t)),
               "pinned token buffer", error_msg) ||
        !Check(
            e->host_allocations_.Allocate(
                &logits, static_cast<std::size_t>(e->options_.max_logit_rows) *
                             c.vocab_size * sizeof(float)),
            "pinned logits buffer", error_msg)) {
      return nullptr;
    }
    void* counts = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &counts, c.num_experts * sizeof(std::uint32_t)),
               "pinned expert counts", error_msg)) {
      return nullptr;
    }
    e->counts_host_ = static_cast<std::uint32_t*>(counts);
    void* tiles = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &tiles,
                   3 * RoutedTileCapacity(slots, c) * sizeof(std::int32_t)),
               "pinned routed tile map", error_msg)) {
      return nullptr;
    }
    e->tiles_host_ = static_cast<std::int32_t*>(tiles);
    e->control_host_ = static_cast<Session::Control*>(control);
    e->tokens_host_ = static_cast<std::int32_t*>(tokens);
    e->logits_host_ = static_cast<float*>(logits);
    void* mtp_kv_control = nullptr;
    void* mtp_kv_tokens = nullptr;
    if (!Check(e->host_allocations_.Allocate(&mtp_kv_control,
                                             sizeof(Session::Control)),
               "pinned mtp kv control buffer", error_msg) ||
        !Check(e->host_allocations_.Allocate(&mtp_kv_tokens,
                                             kVecBatch * sizeof(std::int32_t)),
               "pinned mtp kv token buffer", error_msg)) {
      return nullptr;
    }
    e->mtp_kv_control_host_ = static_cast<Session::Control*>(mtp_kv_control);
    e->mtp_kv_tokens_host_ = static_cast<std::int32_t*>(mtp_kv_tokens);
  }
  // The wide mixer route (F16 norm for the epilogue, tiled Q8 norm for the
  // W8A8 down projection) needs the four-stream geometry, 32-wide blocks and
  // a Q8_0 down projection.
  e->wide_mixer_ = c.hc_count == 4 && c.hidden_size % 32 == 0 &&
                   !model.layers().empty() &&
                   model.layers()[0].hc_ffn.down.type == GgmlType::kQ8_0;
  if (model.has_mtp()) {
    // The trunk's kept rows are session-owned. Its transient residual and
    // mixer buffers are free while MTP constructs its input. The split
    // projections consume h/embd before the first mixer rewrites xn/mixed.
    s.mtp_h = s.xn;
    s.mtp_embd = s.mixed;
    s.mtp_eproj = s.qkvz;
    s.mtp_res = s.res;
    s.mtp_argmax = Alloc<ArgmaxCandidate>(a, kArgmaxParts, error_msg);
    // The draft token and its confidence (float bits), one host transfer.
    s.mtp_token = Alloc<std::int32_t>(a, 2, error_msg);
    const auto candidate_ids = std::max<std::size_t>(
        MtpCandidateWorkspaceSize(c.vocab_size),
        e->options_.max_speculative * kArgmaxParts *
            sizeof(PenaltyArgmaxCandidate) / sizeof(std::uint32_t));
    s.mtp_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    s.mtp_scratch_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    // Final selection consumes intermediate IDs before writing its scores.
    // Pack those scores behind the 64 returned IDs for one host transfer.
    s.mtp_scores = reinterpret_cast<float*>(s.mtp_ids + kMtpCandidates);
    if (!Check(e->host_allocations_.Allocate(&e->mtp_token_host_,
                                             2 * sizeof(std::int32_t)),
               "pinned draft token", error_msg) ||
        !Check(e->host_allocations_.Allocate(&e->mtp_candidates_host_,
                                             sizeof(MtpCandidateLogits)),
               "pinned draft candidates", error_msg)) {
      return nullptr;
    }
    std::construct_at(e->mtp_candidates_host_);
    e->mtp_candidates_host_->size =
        std::min<std::size_t>(c.vocab_size, kMtpCandidates);
    const auto rows = std::min<std::size_t>(8, e->options_.max_speculative);
    if (rows != 0) {
      e->verification_ids_ = Alloc<std::uint32_t>(
          a, rows * MtpCandidateWorkspaceSize(c.vocab_size), error_msg);
      e->verification_scratch_ids_ = Alloc<std::uint32_t>(
          a, rows * MtpCandidateWorkspaceSize(c.vocab_size), error_msg);
      const auto candidates = rows * (kMtpCandidates + kCompactPenaltyLimit);
      e->verification_candidates_ =
          Alloc<sampling::LogitCandidate>(a, candidates, error_msg);
      if (!Check(e->host_allocations_.Allocate(
                     &e->verification_candidates_host_,
                     candidates * sizeof(sampling::LogitCandidate)),
                 "pinned verification candidates", error_msg) ||
          !Check(hip::AllocateDevice(&e->verification_penalties_,
                                     rows * kCompactPenaltyLimit *
                                         sizeof(sampling::TokenPenalty)),
                 "verification penalties", error_msg))
        return nullptr;
      e->verification_penalty_capacity_ = rows * kCompactPenaltyLimit;
      e->verification_penalty_host_.reserve(e->verification_penalty_capacity_);
    }
  }
  for (void* p : a) {
    if (p == nullptr) {
      return nullptr;
    }
  }
  if (const char* u = std::getenv("TOBU_FNX_EXPERT_USAGE"); u && u[0] == '1') {
    const std::size_t n = 3 * std::size_t{e->UsageLayers()} * c.num_experts;
    if (!Check(hipMalloc(&e->usage_, n * sizeof(std::uint32_t)), "expert usage", error_msg) ||
        !Check(hipMemset(e->usage_, 0, n * sizeof(std::uint32_t)), "expert usage", error_msg))
      return nullptr;
  }
  // tobu (TOB-88, Experiment): Looped Layers. Ohne TOBU_FNX_LOOP (oder mit T = 1) bleibt alles wie bisher.
  {
    const auto plan = loop::Parse(std::getenv("TOBU_FNX_LOOP"), error_msg);
    if (!plan || !loop::Validate(*plan, c.num_layers, c.ple_layer, error_msg))
      return nullptr;
    if (plan->Active()) {
      if (e->options_.max_speculative > 1 || e->has_mtp()) {
        AssignError(error_msg, "TOBU_FNX_LOOP: nur ohne MTP/Spekulation (Experiment, TOB-88)");
        return nullptr;
      }
      e->loop_ = *plan;
      std::size_t rows = e->options_.max_batch;
      e->loop_in_ = Alloc<float>(e->allocations_, rows * c.HcDim(), error_msg);
      if (e->loop_in_ == nullptr)
        return nullptr;
      const char* rank_env = std::getenv("TOBU_FNX_LOOP_RANK");
      if (const char* path = std::getenv("TOBU_FNX_LOOP_ADAPTER"); path != nullptr && *path != '\0') {
        const auto adapter = loop::LoadAdapter(path, error_msg);
        if (!adapter || !loop::AdapterMatches(*adapter, *plan, c.HcDim(), error_msg))
          return nullptr;
        const std::size_t per = adapter->FloatsPerIteration();
        e->loop_rank_ = adapter->rank;
        e->loop_params_ = Alloc<float>(e->allocations_, (plan->iterations - 1) * per, error_msg);
        e->loop_u_ = Alloc<float>(e->allocations_, rows * std::max<std::uint32_t>(1, adapter->rank), error_msg);
        if (e->loop_params_ == nullptr || e->loop_u_ == nullptr)
          return nullptr;
        e->loop_tag_ = e->LoopTagBase();
        for (std::uint32_t t = 1; t < plan->iterations; ++t) {
          if (!Check(hipMemcpy(e->loop_params_ + (t - 1) * per, adapter->per_iteration[t - 1].data(),
                               per * sizeof(float), hipMemcpyHostToDevice),
                     "loop adapter upload", error_msg))
            return nullptr;
          e->loop_tag_ = loop::Fnv1a(adapter->per_iteration[t - 1].data(), per * sizeof(float), e->loop_tag_);
        }
      } else if (rank_env != nullptr && *rank_env != '\0') {
        // Null-Adapter (exakt reines Looping), Werte kommen zur Laufzeit (SetLoopAdapter, Training).
        const long rank = std::strtol(rank_env, nullptr, 10);
        if (rank < 0 || rank > static_cast<long>(loop::kMaxRank)) {
          AssignError(error_msg, "TOBU_FNX_LOOP_RANK: 0 bis " + std::to_string(loop::kMaxRank));
          return nullptr;
        }
        e->loop_rank_ = static_cast<std::uint32_t>(rank);
        const std::size_t per = c.HcDim() + 2 * std::size_t{e->loop_rank_} * c.HcDim();
        e->loop_params_ = Alloc<float>(e->allocations_, (plan->iterations - 1) * per, error_msg);
        e->loop_u_ = Alloc<float>(e->allocations_, rows * std::max<std::uint32_t>(1, e->loop_rank_), error_msg);
        if (e->loop_params_ == nullptr || e->loop_u_ == nullptr)
          return nullptr;
        // Alloc füllt mit Nullen: Kennung wie ein Null-Adapter aus der Datei.
        const std::vector<float> zeros((plan->iterations - 1) * per, 0.0f);
        e->loop_tag_ = loop::Fnv1a(zeros.data(), zeros.size() * sizeof(float), e->LoopTagBase());
      } else {
        e->loop_tag_ = e->LoopTagBase();
      }
      std::fprintf(stderr, "tobu-fnx: Looped Layers %u..%u x %u (Experiment TOB-88), Adapter: %s\n", plan->first,
                   plan->end - 1, plan->iterations, e->loop_params_ ? "ja" : "nein (reines Looping)");
    }
  }
  // tobu (Experiment): HF-Looped-Adapter, nur mit TOBU_FNX_LOOP_T ≥ 2 (Standard 1: nichts geschieht).
  if (!e->SetupHc(error_msg))
    return nullptr;
  return e;
}

bool Executor::SetLoopAdapter(std::span<const float> params, std::string* error_msg) {
  const Config& c = config();
  const std::size_t per = c.HcDim() + 2 * std::size_t{loop_rank_} * c.HcDim();
  if (loop_params_ == nullptr || params.size() != (loop_.iterations - 1) * per) {
    AssignError(error_msg, "Loop-Adapter: kein Adapter angelegt oder falsche Anzahl Werte");
    return false;
  }
  if (!Check(hipStreamSynchronize(stream_), "loop adapter sync", error_msg) ||
      !Check(hipMemcpy(loop_params_, params.data(), params.size() * sizeof(float), hipMemcpyHostToDevice),
             "loop adapter upload", error_msg))
    return false;
  loop_tag_ = loop::Fnv1a(params.data(), params.size() * sizeof(float), LoopTagBase());
  return true;
}

std::uint64_t Executor::LoopTagBase() const noexcept {
  const std::uint32_t head[4] = {loop_.first, loop_.end, loop_.iterations, loop_rank_};
  return loop::Fnv1a(head, sizeof(head));
}

bool Executor::LoopRefuse(const char* what, std::string* error_msg) const {
  if (!loop_.Active())
    return false;
  AssignError(error_msg, std::string("TOBU_FNX_LOOP: ") + what + " ist mit Looped Layers noch nicht möglich (TOB-88)");
  return true;
}

void Executor::LoopAdapt(std::uint32_t iteration, std::uint32_t n) const {
  if (loop_params_ == nullptr || iteration == 0)
    return;
  const Config& c = config();
  const std::size_t dim = c.HcDim();
  const float* p = loop_params_ + (iteration - 1) * (dim + 2 * std::size_t{loop_rank_} * dim);
  const float* decay = p;
  const float* a = p + dim;
  const float* b = a + std::size_t{loop_rank_} * dim;
  loop_kernels::LoraDown(s_.res, a, loop_u_, n, c.HcDim(), loop_rank_, stream_);
  loop_kernels::MixApply(s_.res, loop_in_, decay, b, loop_u_, n, c.HcDim(), loop_rank_, stream_);
}

// ---- tobu (Experiment): HF-Looped-Adapter (loop_hc.hpp). Ohne TOBU_FNX_LOOP_T ≥ 2 läuft hiervon nichts.

bool Executor::SetupHc(std::string* error_msg) {
  const Config& c = config();
  const char* t_env = std::getenv("TOBU_FNX_LOOP_T");
  const long passes = (t_env != nullptr && *t_env != '\0') ? std::strtol(t_env, nullptr, 10) : 1;
  if (passes < 1 || passes > 3) {
    AssignError(error_msg, "TOBU_FNX_LOOP_T: 1, 2 oder 3");
    return false;
  }
  // T je Anfrage: mit Checkpoint werden die Sätze für T = 2 … TMAX geladen (Standard max(T, 2)); TOBU_FNX_LOOP_T ist
  // nur die Vorgabe ohne Anfrage-Wert. Ohne Checkpoint (Produktion heute) bleibt alles wie bisher.
  const char* ckpt_env = std::getenv("TOBU_FNX_LOOP_CKPT");
  const bool has_ckpt = ckpt_env != nullptr && *ckpt_env != '\0';
  long tmax = has_ckpt ? std::max(passes, 2L) : passes;
  if (const char* m = std::getenv("TOBU_FNX_LOOP_TMAX"); m != nullptr && *m != '\0')
    tmax = std::strtol(m, nullptr, 10);
  if (tmax < passes || tmax > 3) {
    AssignError(error_msg, "TOBU_FNX_LOOP_TMAX: TOBU_FNX_LOOP_T … 3");
    return false;
  }
  // Messhilfe: breite Kopie-Prüfung begrenzen (gleiche Bedingungen für T = 1 und T ≥ 2); ohne Variable unverändert.
  if (const char* r = std::getenv("TOBU_FNX_COPY_ROWS"); r != nullptr && *r != '\0')
    copy_rows_cap_ = std::max<std::uint32_t>(1, static_cast<std::uint32_t>(std::strtoul(r, nullptr, 10)));
  if (tmax == 1)
    return true;  // Standard: unverändert
  if (loop_.Active()) {
    AssignError(error_msg, "TOBU_FNX_LOOP_T und TOBU_FNX_LOOP schließen sich aus");
    return false;
  }
  const char* ckpt = std::getenv("TOBU_FNX_LOOP_CKPT");
  if (ckpt == nullptr || *ckpt == '\0') {
    AssignError(error_msg, "TOBU_FNX_LOOP_T ≥ 2 braucht TOBU_FNX_LOOP_CKPT (safetensors des Adapters)");
    return false;
  }
  unsigned first = 16, end = 32, coda = 8;
  if (const char* r = std::getenv("TOBU_FNX_LOOP_RANGE"); r != nullptr && *r != '\0' &&
                                                          std::sscanf(r, "%u:%u", &first, &end) != 2) {
    AssignError(error_msg, "TOBU_FNX_LOOP_RANGE: first:end");
    return false;
  }
  if (const char* r = std::getenv("TOBU_FNX_LOOP_CODA"); r != nullptr && *r != '\0')
    coda = static_cast<unsigned>(std::strtoul(r, nullptr, 10));
  loop::Plan plan;
  plan.first = first;
  plan.end = end;
  plan.iterations = static_cast<std::uint32_t>(tmax);
  if (!loop::Validate(plan, c.num_layers, c.ple_layer, error_msg))
    return false;
  loop_hc::Reader reader;
  if (!reader.Load(ckpt, error_msg))
    return false;
  loop_hc::Dims d{c.hidden_size, c.HcDim(), c.SsmKeyDim(), c.SsmValueDim(), c.ssm_num_v_heads, c.ssm_num_k_heads,
                  c.ssm_head_dim, 2 * c.AttentionQDim(), c.AttentionKvDim(), c.AttentionQDim(), c.num_experts,
                  c.shared_expert_ff};
  std::vector<bool> linear(c.num_layers);
  for (std::uint32_t il = 0; il < c.num_layers; ++il)
    linear[il] = c.IsLinearLayer(il);
  const std::uint32_t hc = c.HcDim();
  const std::size_t rows = options_.max_batch;
  float cd_key[5]{};
  bool cd_keyed = false;
  // LoopCD-Hidden (optional, Standard 0 = aus): nach der letzten Kernschicht des letzten Durchgangs
  // Referenz wie loop_cd_ref "prev" (Ausgang des vorletzten Durchgangs = hc_m_), "first" = Ausgang von Durchgang 0
  if (const char* w = std::getenv("TOBU_FNX_LOOP_CD_OMEGA"); w != nullptr && w[0] != 0) {
    hc_cd_omega_ = std::strtof(w, nullptr);
    if (hc_cd_omega_ != 0.0f) {
      const char* ref = std::getenv("TOBU_FNX_LOOP_CD_REF");
      if (ref != nullptr && std::string_view(ref) == "first") {
        hc_m0_ = Alloc<float>(allocations_, rows * hc, error_msg);
        if (!hc_m0_)
          return false;
      }
      if (const char* o = std::getenv("TOBU_FNX_LOOP_CD_OUTLIER"); o != nullptr && o[0] != 0)
        hc_cd_outlier_ = std::strtof(o, nullptr);
      if (const char* th = std::getenv("TOBU_FNX_LOOP_CD_THINK"); th != nullptr && th[0] != 0) {
        char* rest = nullptr;
        hc_think_start_ = static_cast<std::int32_t>(std::strtol(th, &rest, 10));
        hc_think_end_ = (rest != nullptr && *rest == ',') ? static_cast<std::int32_t>(std::strtol(rest + 1, nullptr, 10)) : -1;
        if (hc_think_end_ < 0) {
          AssignError(error_msg, "TOBU_FNX_LOOP_CD_THINK erwartet <think-id>,<end-think-id>");
          return false;
        }
        hc_cd_mask_ = Alloc<float>(allocations_, rows, error_msg);
        if (!hc_cd_mask_)
          return false;
      }
      const float key[5] = {hc_cd_omega_, hc_cd_outlier_, float(hc_think_start_), float(hc_think_end_),
                            hc_m0_ != nullptr ? 1.0f : 0.0f};
      std::memcpy(cd_key, key, sizeof key);
      cd_keyed = true;
    }
  }
  auto f32_to_f16 = [](float f) -> std::uint16_t {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
      if (exp < -10) return static_cast<std::uint16_t>(sign);
      mant |= 0x00800000u;
      const std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
      const std::uint32_t round = (mant >> (shift - 1)) & 1u;
      const std::uint32_t sticky = (mant & ((1u << (shift - 1)) - 1u)) != 0 ? 1u : 0u;
      std::uint32_t h = mant >> shift;
      if (round && (sticky || (h & 1u))) ++h;
      return static_cast<std::uint16_t>(sign | h);
    }
    if (exp >= 31)
      return static_cast<std::uint16_t>(sign | 0x7BFFu);
    const std::uint32_t round = (mant >> 12) & 1u;
    const std::uint32_t sticky = (mant & 0xFFFu) != 0 ? 1u : 0u;
    std::uint32_t h = (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13);
    if (round && (sticky || (h & 1u))) ++h;
    return static_cast<std::uint16_t>(sign | h);
  };
  std::uint64_t tag = 0;
  const auto upload = [&](const std::vector<float>& v) -> float* {
    float* p = Alloc<float>(allocations_, v.size(), error_msg);
    if (p == nullptr ||
        !Check(hipMemcpy(p, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice), "loop ckpt upload", error_msg))
      return nullptr;
    tag = loop::Fnv1a(v.data(), v.size() * sizeof(float), tag);
    return p;
  };
  const auto upload_f16 = [&](const std::vector<float>& v) -> __half* {
    std::vector<std::uint16_t> h(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
      h[i] = f32_to_f16(v[i]);
    __half* p = Alloc<__half>(allocations_, h.size(), error_msg);
    if (p == nullptr ||
        !Check(hipMemcpy(p, h.data(), h.size() * sizeof(__half), hipMemcpyHostToDevice), "loop ckpt upload f16",
               error_msg))
      return nullptr;
    tag = loop::Fnv1a(h.data(), h.size() * sizeof(std::uint16_t), tag);
    return p;
  };
  // Upload [rows, cols] transposed to [cols, rows] in F16 for coalesced decode loads & OP_N hipblasGemmEx.
  const auto upload_f16_t = [&](const std::vector<float>& v, std::uint32_t rows, std::uint32_t cols) -> __half* {
    std::vector<std::uint16_t> h(v.size());
    for (std::uint32_t r = 0; r < rows; ++r)
      for (std::uint32_t c_i = 0; c_i < cols; ++c_i)
        h[std::size_t{c_i} * rows + r] = f32_to_f16(v[std::size_t{r} * cols + c_i]);
    __half* p = Alloc<__half>(allocations_, h.size(), error_msg);
    if (p == nullptr ||
        !Check(hipMemcpy(p, h.data(), h.size() * sizeof(__half), hipMemcpyHostToDevice), "loop ckpt upload f16t",
               error_msg))
      return nullptr;
    tag = loop::Fnv1a(h.data(), h.size() * sizeof(std::uint16_t), tag);
    return p;
  };
  const auto tensor_f16 = [&](const std::vector<float>& v, std::uint32_t rows, std::uint32_t cols, DeviceTensor* t) {
    t->data = upload_f16(v);
    t->type = GgmlType::kF16;
    t->rows = rows;
    t->cols = cols;
    return t->data != nullptr;
  };
  struct HostQ8_0Block {
    std::uint16_t d;
    std::int8_t qs[32];
  };
  static_assert(sizeof(HostQ8_0Block) == 34);
  const auto tensor_q8_0 = [&](const std::vector<float>& v, std::uint32_t rows, std::uint32_t cols, DeviceTensor* t) {
    if (cols % 32 != 0)
      return tensor_f16(v, rows, cols, t);
    const std::size_t n_blocks = std::size_t{rows} * (cols / 32);
    std::vector<HostQ8_0Block> blk(n_blocks);
    for (std::size_t b = 0; b < n_blocks; ++b) {
      const float* src = v.data() + b * 32;
      float amax = 0.0f;
      for (int j = 0; j < 32; ++j)
        amax = std::max(amax, std::fabs(src[j]));
      const float d = amax / 127.0f;
      const float inv = amax == 0.0f ? 0.0f : (127.0f / amax);
      blk[b].d = f32_to_f16(d);
      for (int j = 0; j < 32; ++j) {
        const long q = std::lrintf(src[j] * inv);
        blk[b].qs[j] = static_cast<std::int8_t>(std::max(-127L, std::min(127L, q)));
      }
    }
    void* p = Alloc<std::uint8_t>(allocations_, n_blocks * sizeof(HostQ8_0Block), error_msg);
    if (p == nullptr ||
        !Check(hipMemcpy(p, blk.data(), n_blocks * sizeof(HostQ8_0Block), hipMemcpyHostToDevice),
               "loop ckpt upload q8_0", error_msg))
      return false;
    tag = loop::Fnv1a(blk.data(), n_blocks * sizeof(HostQ8_0Block), tag);
    t->data = p;
    t->type = GgmlType::kQ8_0;
    t->rows = rows;
    t->cols = cols;
    return true;
  };
  // Upload [rows, cols] transposed to [cols, rows] in per-k-row int8 + FP32 scale for coalesced char4 decode loads.
  const auto upload_i8_t = [&](const std::vector<float>& v, std::uint32_t rows, std::uint32_t cols,
                               const std::int8_t** q_out, const float** sc_out) -> bool {
    std::vector<std::int8_t> q(v.size());
    std::vector<float> sc(cols);
    for (std::uint32_t c_i = 0; c_i < cols; ++c_i) {
      float amax = 0.0f;
      for (std::uint32_t r = 0; r < rows; ++r)
        amax = std::max(amax, std::fabs(v[std::size_t{r} * cols + c_i]));
      sc[c_i] = amax / 127.0f;
      const float inv = amax == 0.0f ? 0.0f : (127.0f / amax);
      for (std::uint32_t r = 0; r < rows; ++r) {
        const long qv = std::lrintf(v[std::size_t{r} * cols + c_i] * inv);
        q[std::size_t{c_i} * rows + r] = static_cast<std::int8_t>(std::max(-127L, std::min(127L, qv)));
      }
    }
    std::int8_t* qp = Alloc<std::int8_t>(allocations_, q.size(), error_msg);
    if (qp == nullptr ||
        !Check(hipMemcpy(qp, q.data(), q.size(), hipMemcpyHostToDevice), "loop ckpt upload i8t", error_msg))
      return false;
    tag = loop::Fnv1a(q.data(), q.size(), tag);
    const float* sp = upload(sc);
    if (sp == nullptr)
      return false;
    *q_out = qp;
    *sc_out = sp;
    return true;
  };
  const auto stack_pair = [&](std::initializer_list<const loop_hc::LoraHost*> parts, DeviceTensor* t_f16,
                              DeviceTensor* t_q8) {
    std::vector<float> v;
    std::uint32_t rows = 0, cols = 0;
    for (const auto* p : parts) {
      v.insert(v.end(), p->a.begin(), p->a.end());
      rows += p->rank;
      cols = p->in;
    }
    return tensor_f16(v, rows, cols, t_f16) && tensor_q8_0(v, rows, cols, t_q8);
  };
  // A je Schicht einmal (F16 Prefill + Q8_0 Decode); B transponiert [rank][out] (F16 Prefill + int8 Decode).
  const auto layer = [&](const loop_hc::LayerHost& h, bool is_linear, std::uint32_t passes_b,
                         std::vector<HcLora>* out) {
    HcLora base;
    base.linear = is_linear;
    using T = loop_hc::Target;
    base.rank = h.t[T::kRouter].rank;
    bool ok = is_linear
                  ? stack_pair({&h.t[T::kQkv], &h.t[T::kZ], &h.t[T::kA], &h.t[T::kB]}, &base.a_in, &base.a_in_q8) &&
                        tensor_f16(h.t[T::kSsmOut].a, h.t[T::kSsmOut].rank, h.t[T::kSsmOut].in, &base.a_mid) &&
                        tensor_q8_0(h.t[T::kSsmOut].a, h.t[T::kSsmOut].rank, h.t[T::kSsmOut].in, &base.a_mid_q8)
                  : stack_pair({&h.t[T::kQ], &h.t[T::kK], &h.t[T::kV]}, &base.a_in, &base.a_in_q8) &&
                        tensor_f16(h.t[T::kO].a, h.t[T::kO].rank, h.t[T::kO].in, &base.a_mid) &&
                        tensor_q8_0(h.t[T::kO].a, h.t[T::kO].rank, h.t[T::kO].in, &base.a_mid_q8);
    ok = ok && stack_pair({&h.t[T::kRouter], &h.t[T::kShGate], &h.t[T::kShUp]}, &base.a_ffn, &base.a_ffn_q8) &&
         tensor_f16(h.t[T::kShDown].a, h.t[T::kShDown].rank, h.t[T::kShDown].in, &base.a_down) &&
         tensor_q8_0(h.t[T::kShDown].a, h.t[T::kShDown].rank, h.t[T::kShDown].in, &base.a_down_q8);
    if (!ok)
      return false;
    for (std::uint32_t q = 0; q < passes_b; ++q) {
      HcLora l = base;
      for (int t = 0; t < T::kTargets; ++t) {
        if (h.t[t].rank == 0)
          continue;
        if (h.t[t].rank != base.rank) {
          AssignError(error_msg, "Loop-Checkpoint: verschiedene LoRA-Ränge in einer Schicht");
          return false;
        }
        l.b[t] = upload_f16_t(h.t[t].b[q], h.t[t].out, h.t[t].rank);
        l.out[t] = h.t[t].out;
        if (l.b[t] == nullptr || !upload_i8_t(h.t[t].b[q], h.t[t].out, h.t[t].rank, &l.b_q8[t], &l.b_scale[t]))
          return false;
      }
      out->push_back(l);
    }
    return true;
  };
  std::uint32_t entry_rank = 0, mixer_rank = 0;
  std::size_t max_mix_a_floats = 0;
  bool all_batched_mix_a = true;
  for (std::uint32_t t = 2; t <= static_cast<std::uint32_t>(tmax); ++t) {
    loop::Plan tp = plan;
    tp.iterations = t;
    loop_hc::Builder builder(reader, d, t);
    if (const char* a = std::getenv("TOBU_FNX_LOOP_ALPHA"); a != nullptr && *a != '\0')
      builder.SetAlpha(std::strtof(a, nullptr));
    const auto host = builder.Build(first, end, coda, linear, error_msg);
    if (!host)
      return false;
    tag = LoopTagBase();  // wie bisher über den (noch) inaktiven Plan
    const std::uint32_t width = end - first;
    hc_v4_ = host->v4_rms_match;
    if (!host->core.empty()) {
      hc_core_.assign(tp.iterations - 1, {});
      for (std::uint32_t i = 0; i < width; ++i) {
        std::vector<HcLora> per_pass;
        if (!layer(host->core[i], linear[first + i], tp.iterations - 1, &per_pass))
          return false;
        for (std::uint32_t q = 0; q + 1 < tp.iterations; ++q)
          hc_core_[q].push_back(per_pass[q]);
      }
    }
    for (std::size_t j = 0; j < host->coda.size(); ++j)
      if (!layer(host->coda[j], linear[end + j], 1, &hc_coda_))
        return false;
    if (!tensor_q8_0(host->entry_as, host->entry_rank, hc, &hc_entry_as_) ||
        !tensor_q8_0(host->entry_aa, host->entry_rank, hc, &hc_entry_aa_) ||
        !tensor_q8_0(host->entry_b, hc, host->entry_rank, &hc_entry_b_) || !(hc_norm_s_ = upload(host->norm_s)) ||
        !(hc_norm_a_ = upload(host->norm_a)))
      return false;
    for (std::uint32_t q = 0; q + 1 < tp.iterations; ++q) {
      hc_gs_.push_back(upload(host->gs[q]));
      hc_gm_.push_back(upload(host->gm[q]));
      if (!hc_gs_.back() || !hc_gm_.back())
        return false;
    }
    // Exact algebraic identity: fold each active mixer's norm.weight into its A columns once at load time,
    // and stack all active core steps' A into hc_mix_a_all_ [active * mixer_rank, hc] when outputs + F16 copy fit.
    std::uint32_t active_mixers = 0;
    for (const auto& m : host->mixers)
      if (m.present)
        ++active_mixers;
    const bool batch_mix_a =
        active_mixers > 0 && std::size_t{3} * active_mixers * host->mixer_rank <= std::size_t{2} * hc;
    std::vector<float> mix_a_all;
    if (batch_mix_a)
      mix_a_all.reserve(std::size_t{active_mixers} * host->mixer_rank * hc);
    std::uint32_t active_idx = 0;
    for (const auto& m : host->mixers) {
      HcMixer x;
      if (!m.present) {
        x.present = false;
        hc_mixers_.push_back(std::move(x));
        continue;
      }
      x.present = true;
      x.batch_idx = active_idx++;
      std::vector<float> a_folded(m.a.size());
      for (std::uint32_t r_i = 0; r_i < host->mixer_rank; ++r_i)
        for (std::uint32_t j = 0; j < hc; ++j)
          a_folded[std::size_t{r_i} * hc + j] = m.a[std::size_t{r_i} * hc + j] * m.norm[j];
      if (batch_mix_a) {
        mix_a_all.insert(mix_a_all.end(), a_folded.begin(), a_folded.end());
      } else if (!tensor_q8_0(a_folded, host->mixer_rank, hc, &x.a)) {
        return false;
      }
      x.b_t = upload_f16_t(m.b, hc, host->mixer_rank);
      if (x.b_t == nullptr || !upload_i8_t(m.b, hc, host->mixer_rank, &x.b_q8, &x.b_scale))
        return false;
      for (std::uint32_t q = 0; q + 1 < tp.iterations; ++q) {
        x.g.push_back(upload(m.g[q]));
        x.dk.push_back(upload(m.dk[q]));
        if (!x.g.back() || !x.dk.back())
          return false;
      }
      hc_mixers_.push_back(std::move(x));
    }
    if (batch_mix_a) {
      if (!tensor_q8_0(mix_a_all, active_mixers * host->mixer_rank, hc, &hc_mix_a_all_))
        return false;
      const std::size_t out_rows = std::size_t{active_mixers} * host->mixer_rank;
      // F32 outputs [rows][out_rows] + F16 copy [rows][out_rows] packed directly behind it for hipblasGemmEx.
      max_mix_a_floats = std::max(max_mix_a_floats, out_rows + (out_rows + 1) / 2);
    } else if (active_mixers > 0) {
      all_batched_mix_a = false;
    }
    hc_mixer_rank_ = host->mixer_rank;
    if (cd_keyed)
      tag = loop::Fnv1a(cd_key, sizeof cd_key, tag);
    entry_rank = host->entry_rank;
    mixer_rank = host->mixer_rank;
    loop_ = tp;
    loop_tag_ = tag;
    SwapHc(hc_sets_[t]);  // Satz ablegen, Felder wieder leer (T 1)
  }
  if (entry_rank > 256 || mixer_rank > 256) {
    AssignError(error_msg, "Loop-Checkpoint: Rang > 256");
    return false;
  }
  loop_in_ = Alloc<float>(allocations_, rows * hc, error_msg);
  // hc_m_ is only needed if LoopCD (ref=prev) or unbatched per-step mixer A reads m_prev after EntryCombine.
  const bool need_hc_m = (hc_cd_omega_ != 0.0f && hc_m0_ == nullptr) || !all_batched_mix_a;
  if (need_hc_m) {
    hc_m_ = Alloc<float>(allocations_, rows * hc, error_msg);
    if (!hc_m_)
      return false;
  }
  // hc_a_ only holds batched mix_a_all outputs (3072 floats/row vs 10240 -> saves ~115 MiB at max_batch=4224).
  if (max_mix_a_floats > 0) {
    hc_a_ = Alloc<float>(allocations_, rows * max_mix_a_floats, error_msg);
    if (!hc_a_)
      return false;
  }
  // hc_b_ is transient inside HcEntry / HcCrossMix (before HcMix/Attention/MoE): alias dead s_.qkvz (saves ~165 MiB).
  const std::size_t qkvz_cols =
      std::max<std::size_t>(c.SsmConvChannels() + c.SsmValueDim(), c.ple_layer >= 0 ? hc : 0);
  hc_b_ = (s_.qkvz != nullptr && qkvz_cols >= hc) ? s_.qkvz : Alloc<float>(allocations_, rows * hc, error_msg);
  hc_u_ = Alloc<float>(allocations_, rows * 256, error_msg);
  hc_u2_ = Alloc<float>(allocations_, rows * 256, error_msg);
  if (!loop_in_ || !hc_b_ || !hc_u_ || !hc_u2_)
    return false;
  // Diagnose: ||h_k − h_(k−1)|| / ||h_(k−1)|| je Token am Ausgang des Kerns (ändert nur die Fusion der Norm danach)
  if (const char* f = std::getenv("TOBU_FNX_LOOP_DELTA_LOG"); f != nullptr && f[0] != 0) {
    hc_dlog_ = std::fopen(f, "a");
    if (hc_dlog_ == nullptr) {
      AssignError(error_msg, std::string("TOBU_FNX_LOOP_DELTA_LOG: kann nicht schreiben: ") + f);
      return false;
    }
  }
  hc_tmax_ = static_cast<std::uint32_t>(tmax);
  hc_default_t_ = static_cast<std::uint32_t>(passes);
  hc_t_ = 1;
  ActivateLoop(hc_default_t_);
  std::fprintf(stderr, "tobu-fnx: Looped-Adapter %s: Schichten %u..%u, T bis %ld (Vorgabe %ld), Coda %zu, Entry-Rang %u, Mixer-Rang %u, LoopCD %.3f (Ausreißer %.1f, Denk-Maske %s, Ref %s)\n",
               ckpt, first, end - 1, tmax, passes, hc_sets_[2].coda.size() + hc_coda_.size(), entry_rank, mixer_rank,
               static_cast<double>(hc_cd_omega_), static_cast<double>(hc_cd_outlier_), hc_cd_mask_ ? "ja" : "nein",
               hc_m0_ ? "first" : "prev");
  return true;
}

void Executor::SwapHc(HcSet& set) const noexcept {
  std::swap(loop_, set.plan);
  std::swap(loop_tag_, set.tag);
  std::swap(hc_v4_, set.v4);
  std::swap(hc_entry_as_, set.entry_as);
  std::swap(hc_entry_aa_, set.entry_aa);
  std::swap(hc_entry_b_, set.entry_b);
  std::swap(hc_mix_a_all_, set.mix_a_all);
  std::swap(hc_mixer_rank_, set.mixer_rank);
  std::swap(hc_norm_s_, set.norm_s);
  std::swap(hc_norm_a_, set.norm_a);
  std::swap(hc_gs_, set.gs);
  std::swap(hc_gm_, set.gm);
  std::swap(hc_mixers_, set.mixers);
  std::swap(hc_core_, set.core);
  std::swap(hc_coda_, set.coda);
}

// T je Sitzung: aktiven Satz tauschen. T 1 = alle Felder leer, Plan inaktiv, Kopie-Grenze wie vor dem Umschalten
// (der Normalweg rechnet dann genau wie ohne Adapter). T ≥ 2: Kopie-Ketten höchstens max_speculative lang (die breite
// Kopie-Prüfung ForwardWide kennt den Plan nicht).
bool Executor::ActivateLoop(std::uint32_t t) const noexcept {
  if (t == hc_t_)
    return true;
  if (t < 1 || t > hc_tmax_)
    return false;
  if (hc_t_ > 1)
    SwapHc(hc_sets_[hc_t_]);
  if (t > 1)
    SwapHc(hc_sets_[t]);
  hc_ = t > 1;
  hc_t_ = t;
  if (hc_dlog_ != nullptr)
    hc_dpass_.assign(t, {});
  return true;
}

void Executor::HcDeltaGrab(std::uint32_t pass, std::uint32_t n) const {
  const std::size_t count = std::size_t{n} * config().HcDim();
  hc_dpass_[pass].resize(count);
  (void)hipStreamSynchronize(stream_);
  (void)hipMemcpy(hc_dpass_[pass].data(), s_.res, count * sizeof(float), hipMemcpyDeviceToHost);
}

// Eine Zeile je Token: n, Zeile, dann je k = 1..T−1 drei Werte wie norm_gated_echolock_halt (je Token):
// step_ratio = ||h_k − h_(k−1)|| / ||h_(k−1)||, sr_clean = dasselbe ohne Ausreißer-Kanäle von h_k (|x| > 8·rms),
// exit_cos = cos(h_(k−1), h_k). HC-Residuum nach der letzten Kernschicht, alle Ströme.
void Executor::HcDeltaWrite(std::uint32_t n) const {
  const std::size_t hc = config().HcDim();
  for (std::uint32_t t = 0; t < n; ++t) {
    std::fprintf(hc_dlog_, "%u %u", n, t);
    for (std::size_t k = 1; k < hc_dpass_.size(); ++k) {
      const float* a = hc_dpass_[k - 1].data() + t * hc;
      const float* b = hc_dpass_[k].data() + t * hc;
      double bb = 0.0;
      for (std::size_t i = 0; i < hc; ++i)
        bb += double(b[i]) * double(b[i]);
      const double lim = 8.0 * std::sqrt(bb / double(hc) + 1e-6);
      double d = 0.0, r = 0.0, dc = 0.0, rc = 0.0, ab = 0.0;
      for (std::size_t i = 0; i < hc; ++i) {
        const double x = a[i], y = b[i], e = (y - x) * (y - x);
        d += e;
        r += x * x;
        ab += x * y;
        if (std::fabs(y) <= lim) {
          dc += e;
          rc += x * x;
        }
      }
      std::fprintf(hc_dlog_, " %.5f %.5f %.6f", std::sqrt(d) / (std::sqrt(r) + 1e-6), std::sqrt(dc) / (std::sqrt(rc) + 1e-6),
                   ab / (std::sqrt(r) * std::sqrt(bb) + 1e-30));
    }
    std::fputc('\n', hc_dlog_);
  }
  std::fflush(hc_dlog_);
}

const Executor::HcLora* Executor::HcLoraFor(std::uint32_t il, std::uint32_t iteration) const noexcept {
  if (!hc_)
    return nullptr;
  if (il >= loop_.first && il < loop_.end)
    return (iteration == 0 || hc_core_.empty()) ? nullptr : &hc_core_[iteration - 1][il - loop_.first];
  if (il >= loop_.end && il - loop_.end < hc_coda_.size())
    return &hc_coda_[il - loop_.end];
  return nullptr;
}

// F16 dense projection helper safe for wide columns (6144, 10240) where k > model_->max_half_cols():
// uses s_.xn_half (allocated to max_batch * hc_dim halves) when k > max_half_cols(), otherwise reuses Dense()'s s_.x_half.
bool Executor::HcDenseF16(const DeviceTensor& w, const float* x, float* out, std::uint32_t n,
                          std::string* error_msg) const {
  if (!MatrixRows(n)) {
    SmallGemm(w.data, WeightType::kF16, x, out, n, w.rows, w.cols, stream_);
    return true;
  }
  if (w.cols <= model_->max_half_cols()) {
    return Dense(w, x, out, n, error_msg);
  }
  xn_half_ = false;
  loop_hc_kernels::CastF32ToF16(x, s_.xn_half, std::size_t{n} * w.cols, stream_);
  const float alpha = 1.0f, beta = 0.0f;
  if (hipblasGemmEx(ActiveBlas(), HIPBLAS_OP_T, HIPBLAS_OP_N, static_cast<int>(w.rows), static_cast<int>(n),
                    static_cast<int>(w.cols), &alpha, w.data, HIP_R_16F, static_cast<int>(w.cols), s_.xn_half,
                    HIP_R_16F, static_cast<int>(w.cols), &beta, out, HIP_R_32F, static_cast<int>(w.rows),
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error_msg, "loop F16 GEMM failed");
    return false;
  }
  return true;
}

// x = h0 + gs ⊙ (gnorm_s(m) · rms_stream(h0) − h0) + gm ⊙ B_e·(A_s·gnorm_s(m) + A_a·gnorm_a(h0)); m liegt in s_.res.
// Computes batched cross-pass mixer A projections directly from s_.res BEFORE EntryCombine overwrites s_.res,
// eliminating the hc_m_ copy/buffer when LoopCD is off; uses dead s_.xn (ns) and hc_b_ (s_.qkvz) as transients.
bool Executor::HcEntry(std::uint32_t iteration, std::uint32_t n, std::string* error_msg) const {
  const Config& c = config();
  const std::size_t hc = c.HcDim();
  if (hc_m_ != nullptr &&
      !Check(hipMemcpyAsync(hc_m_, s_.res, n * hc * sizeof(float), hipMemcpyDeviceToDevice, stream_), "loop m",
             error_msg))
    return false;
  if (iteration == 1 && hc_m0_ != nullptr &&
      !Check(hipMemcpyAsync(hc_m0_, s_.res, n * hc * sizeof(float), hipMemcpyDeviceToDevice, stream_), "loop m0",
             error_msg))
    return false;
  // Precompute all core steps' cross-pass mixer projections (m_unit @ mix_a_all^T) while s_.res still holds m_prev.
  if (!hc_mix_a_all_.empty()) {
    RmsNormRows(s_.res, nullptr, hc_b_, n, c.HcDim(), c.hc_count, c.rms_eps, stream_);  // unit-RMS m_prev
    q8t_src_ = nullptr;
    half_src_ = nullptr;
    if (!Dense(hc_mix_a_all_, hc_b_, hc_a_, n, error_msg))
      return false;
    if (MatrixRows(n) || hc_v4_) {
      const std::size_t total = std::size_t{n} * hc_mix_a_all_.rows;
      loop_hc_kernels::CastF32ToF16(hc_a_, reinterpret_cast<__half*>(hc_a_ + total), total, stream_);
    }
  }
  xn_half_ = false;
  xn_q8_ready_ = {};
  RmsNormRows(s_.res, hc_norm_s_, s_.xn, n, c.HcDim(), c.hc_count, c.rms_eps, stream_);    // ns (s_.xn is dead here)
  RmsNormRows(loop_in_, hc_norm_a_, hc_b_, n, c.HcDim(), c.hc_count, c.rms_eps, stream_);  // na (hc_b_ = s_.qkvz)
  q8t_src_ = nullptr;
  half_src_ = nullptr;
  if (!Dense(hc_entry_as_, s_.xn, hc_u_, n, error_msg) || !Dense(hc_entry_aa_, hc_b_, hc_u2_, n, error_msg))
    return false;
  loop_hc_kernels::AddInPlace(hc_u_, hc_u2_, std::size_t{n} * hc_entry_as_.rows, stream_);
  q8t_src_ = nullptr;
  half_src_ = nullptr;
  if (!Dense(hc_entry_b_, hc_u_, hc_b_, n, error_msg))  // delta
    return false;
  if (hc_v4_) {
    loop_hc_kernels::EntryCombineV4(s_.res, loop_in_, s_.xn, hc_b_, hc_gs_[iteration - 1], hc_gm_[iteration - 1], n,
                                    c.hidden_size, c.hc_count, stream_);
  } else {
    loop_hc_kernels::EntryCombine(s_.res, loop_in_, s_.xn, hc_b_, hc_gs_[iteration - 1], hc_gm_[iteration - 1], n,
                                  c.hidden_size, c.hc_count, stream_);
  }
  xn_half_ = false;
  xn_q8_ready_ = {};
  q8t_src_ = nullptr;
  half_src_ = nullptr;
  return Check(hipGetLastError(), "loop entry", error_msg);
}

// res += dk ⊙ res + g ⊙ B·(A·gnorm(m)); on decode batches uses int8 char4 + fused 640-thread RMSNorm + Q8_1!
bool Executor::HcCrossMix(std::uint32_t step, std::uint32_t iteration, std::uint32_t n, std::string* error_msg,
                          const float* next_gamma, bool* next_normed) const {
  const Config& c = config();
  const std::uint32_t hc = c.HcDim();
  const HcMixer& m = hc_mixers_[step];
  if (!m.present)
    return true;
  const std::uint32_t rank = hc_mixer_rank_;
  const float* u_src = hc_a_;
  std::uint32_t u_stride = hc_mix_a_all_.rows;
  std::uint32_t u_off = m.batch_idx * rank;
  const __half* u_half = nullptr;
  if (!hc_mix_a_all_.empty()) {
    if (MatrixRows(n) || hc_v4_)
      u_half = reinterpret_cast<const __half*>(hc_a_ + std::size_t{n} * u_stride) + u_off;
  } else {
    RmsNormRows(hc_m_, nullptr, hc_b_, n, hc, c.hc_count, c.rms_eps, stream_);
    q8t_src_ = nullptr;
    half_src_ = nullptr;
    if (!Dense(m.a, hc_b_, hc_u_, n, error_msg))
      return false;
    u_src = hc_u_;
    u_stride = rank;
    u_off = 0;
    if (MatrixRows(n) || hc_v4_) {
      loop_hc_kernels::CastF32ToF16(hc_u_, reinterpret_cast<__half*>(hc_u2_), std::size_t{n} * rank, stream_);
      u_half = reinterpret_cast<const __half*>(hc_u2_);
    }
  }
  if (!MatrixRows(n) && !hc_v4_) {
    if (next_gamma != nullptr && next_normed != nullptr && UnpaddedQ8(hc) &&
        loop_hc_kernels::MixerUpCombineNormQ8I8(s_.res, u_src, u_stride, u_off, m.b_q8, m.b_scale, rank,
                                                m.g[iteration - 1], m.dk[iteration - 1], next_gamma, s_.xn,
                                                s_.xn_q8_1, n, c.hidden_size, c.hc_count, c.rms_eps, stream_)) {
      xn_half_ = false;
      xn_q8_ready_ = {s_.xn, s_.xn_q8_1, n, hc};
      *next_normed = true;
      return Check(hipGetLastError(), "loop mixer norm", error_msg);
    }
    loop_hc_kernels::MixerUpCombineI8(s_.res, u_src, u_stride, u_off, m.b_q8, m.b_scale, rank, m.g[iteration - 1],
                                      m.dk[iteration - 1], n, hc, stream_);
    return Check(hipGetLastError(), "loop mixer", error_msg);
  }
  const float alpha = 1.0f, beta = 0.0f;
  if (hipblasGemmEx(ActiveBlas(), HIPBLAS_OP_N, HIPBLAS_OP_N, static_cast<int>(hc), static_cast<int>(n),
                    static_cast<int>(rank), &alpha, m.b_t, HIP_R_16F, static_cast<int>(hc), u_half, HIP_R_16F,
                    static_cast<int>(u_stride), &beta, hc_b_, HIP_R_32F, static_cast<int>(hc), HIPBLAS_COMPUTE_32F,
                    HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error_msg, "loop mixer F16 GEMM failed");
    return false;
  }
  if (hc_v4_) {
    loop_hc_kernels::MixerCombineV4(s_.res, hc_b_, m.g[iteration - 1], m.dk[iteration - 1], n, c.hidden_size,
                                    c.hc_count, stream_);
    xn_half_ = false;
    xn_q8_ready_ = {};
    if (next_normed != nullptr)
      *next_normed = false;
  } else {
    loop_hc_kernels::MixerCombine(s_.res, hc_b_, m.g[iteration - 1], m.dk[iteration - 1], n, hc, stream_);
  }
  return Check(hipGetLastError(), "loop mixer", error_msg);
}

// u = A·x für die gestapelten A (in hc_u_, Zeilenbreite a.rows):
// Decode: Q8_0 GEMV (nutzt fertige Q8_1-Zeilen ohne Extra-Quantisierung); Prefill: F16 GEMM + F16-Kopie in hc_u2_.
bool Executor::HcLoraAdd(const DeviceTensor& a_f16, const DeviceTensor& a_q8, const float* x, std::uint32_t n,
                         std::string* error_msg, const Q8Input* pre_q8) const {
  if (!MatrixRows(n)) {
    if (pre_q8 != nullptr && pre_q8->data != nullptr && a_q8.type == GgmlType::kQ8_0)
      return Dense(a_q8, *pre_q8, hc_u_, error_msg);
    return Dense(a_q8, x, hc_u_, n, error_msg);
  }
  if (!HcDenseF16(a_f16, x, hc_u_, n, error_msg))
    return false;
  loop_hc_kernels::CastF32ToF16(hc_u_, reinterpret_cast<__half*>(hc_u2_), std::size_t{n} * a_f16.rows, stream_);
  return true;
}

bool Executor::HcUpMulti(std::uint32_t u_stride, const std::uint32_t* targets, const std::uint32_t* u_offs,
                         float* const* ys, const std::uint32_t* y_strides, const std::uint32_t* y_offs,
                         std::uint32_t count, std::uint32_t n, std::string* error_msg) const {
  const HcLora& l = *hc_cur_;
  if (!MatrixRows(n)) {
    loop_hc_kernels::LoraUpTargetI8 desc[4]{};
    std::uint32_t nd = 0;
    for (std::uint32_t i = 0; i < count && nd < 4; ++i) {
      const std::uint32_t tg = targets[i];
      if (l.b_q8[tg] == nullptr)
        continue;
      desc[nd++] = {l.b_q8[tg], l.b_scale[tg], ys[i], u_offs[i], y_strides[i], y_offs[i], l.out[tg]};
    }
    loop_hc_kernels::LoraUpAddMultiI8(hc_u_, u_stride, desc, nd, l.rank, n, stream_);
    return true;
  }
  const __half* u_half = reinterpret_cast<const __half*>(hc_u2_);
  const float alpha = 1.0f, beta = 1.0f;
  for (std::uint32_t i = 0; i < count; ++i) {
    const std::uint32_t tg = targets[i];
    if (l.b[tg] == nullptr || l.out[tg] == 0)
      continue;
    if (hipblasGemmEx(ActiveBlas(), HIPBLAS_OP_N, HIPBLAS_OP_N, static_cast<int>(l.out[tg]), static_cast<int>(n),
                      static_cast<int>(l.rank), &alpha, l.b[tg], HIP_R_16F, static_cast<int>(l.out[tg]),
                      u_half + u_offs[i], HIP_R_16F, static_cast<int>(u_stride), &beta, ys[i] + y_offs[i], HIP_R_32F,
                      static_cast<int>(y_strides[i]), HIPBLAS_COMPUTE_32F,
                      HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
      AssignError(error_msg, "loop LoRA F16 GEMM failed");
      return false;
    }
  }
  return true;
}

bool Executor::HcUp(std::uint32_t target, std::uint32_t u_stride, std::uint32_t u_off, float* y,
                    std::uint32_t y_stride, std::uint32_t y_off, std::uint32_t n, std::string* error_msg) const {
  return HcUpMulti(u_stride, &target, &u_off, &y, &y_stride, &y_off, 1, n, error_msg);
}

// GDN-Eingangsprojektionen selbst rechnen und die LoRA-Deltas addieren; LinearAttention läuft danach mit
// projections_ready.
bool Executor::HcLinearProject(const DeviceLayer& l, std::uint32_t n, std::string* error_msg) const {
  const Config& c = config();
  using T = loop_hc::Target;
  const float* x = s_.mixed;
  float* qkv = s_.qkv;
  float* z = s_.z;
  std::uint32_t qs = c.SsmConvChannels(), zs = c.SsmValueDim();
  if (!l.ssm_in.empty()) {
    if (!Dense(l.ssm_in, x, s_.qkvz, n, error_msg))
      return false;
    qkv = s_.qkvz;
    z = s_.qkvz + c.SsmConvChannels();
    qs = zs = l.ssm_in.rows;
  } else if (!Dense(l.ssm_qkv, x, s_.qkv, n, error_msg) || !Dense(l.ssm_gate, x, s_.z, n, error_msg)) {
    return false;
  }
  if (!Dense(l.ssm_alpha_beta, x, s_.alpha_beta, n, error_msg) ||
      !HcLoraAdd(hc_cur_->a_in, hc_cur_->a_in_q8, x, n, error_msg))
    return false;
  const std::uint32_t r = hc_cur_->rank, us = hc_cur_->a_in.rows, ab = l.ssm_alpha_beta.rows;
  const std::uint32_t tg[4] = {T::kQkv, T::kZ, T::kA, T::kB};
  const std::uint32_t uo[4] = {0, r, 2 * r, 3 * r};
  float* const ys[4] = {qkv, z, s_.alpha_beta, s_.alpha_beta};
  const std::uint32_t yst[4] = {qs, zs, ab, ab};
  const std::uint32_t yo[4] = {0, 0, 0, c.ssm_num_v_heads};
  if (!HcUpMulti(us, tg, uo, ys, yst, yo, 4, n, error_msg))
    return false;
  return Check(hipGetLastError(), "loop GDN LoRA", error_msg);
}

bool Executor::HcAttentionProject(const DeviceLayer& l, std::uint32_t n, std::string* error_msg) const {
  const Config& c = config();
  using T = loop_hc::Target;
  const float* x = s_.mixed;
  const std::uint32_t q_rows = 2 * c.AttentionQDim(), kv = c.AttentionKvDim();
  if (!HcLoraAdd(hc_cur_->a_in, hc_cur_->a_in_q8, x, n, error_msg))
    return false;
  const std::uint32_t r = hc_cur_->rank, us = hc_cur_->a_in.rows;
  const std::uint32_t tg[3] = {T::kQ, T::kK, T::kV};
  const std::uint32_t uo[3] = {0, r, 2 * r};
  if (!l.attn_qkv.empty()) {
    if (!Dense(l.attn_qkv, x, s_.qg, n, error_msg))
      return false;
    const std::uint32_t st = l.attn_qkv.rows;
    float* const ys[3] = {s_.qg, s_.qg, s_.qg};
    const std::uint32_t yst[3] = {st, st, st};
    const std::uint32_t yo[3] = {0, q_rows, q_rows + kv};
    if (!HcUpMulti(us, tg, uo, ys, yst, yo, 3, n, error_msg))
      return false;
  } else {
    if (!Dense(l.attn_q, x, s_.qg, n, error_msg) || !Dense(l.attn_k, x, s_.k, n, error_msg) ||
        !Dense(l.attn_v, x, s_.v, n, error_msg))
      return false;
    float* const ys[3] = {s_.qg, s_.k, s_.v};
    const std::uint32_t yst[3] = {q_rows, kv, kv};
    const std::uint32_t yo[3] = {0, 0, 0};
    if (!HcUpMulti(us, tg, uo, ys, yst, yo, 3, n, error_msg))
      return false;
  }
  return Check(hipGetLastError(), "loop attention LoRA", error_msg);
}

// Shared Expert mit LoRA auf gate/up/down; bei WidePrefill direkt auf side_stream_ über s_.x_half / s_.shexp_half
// ohne Konflikt mit RoutedExperts (main stream). Router-LoRA schon in Moe addiert.
bool Executor::HcSharedExpert(const DeviceLayer& l, const float* x, std::uint32_t n, std::string* error_msg) const {
  using T = loop_hc::Target;
  const Config& c = config();
  const std::uint32_t ff = c.shared_expert_ff, r = hc_cur_->rank, us = hc_cur_->a_ffn.rows;
  const bool side_f16 =
      stream_ == side_stream_ && MatrixRows(n) && n <= options_.max_batch &&
      DenseF16Route(l.shexp_gate, n) && DenseF16Route(l.shexp_up, n) && DenseF16Route(l.shexp_down, n);
  if (side_f16) {
    // s_.x_half was prepared on main stream before the side-stream fork (read-only here and in RoutedExperts).
    const auto* xh = static_cast<const __half*>(s_.x_half);
    if (!DenseF16Gemm(l.shexp_gate.data, xh, s_.shexp_up, n, l.shexp_gate.rows, l.shexp_gate.cols, stream_, 0,
                      static_cast<WeightType>(l.shexp_gate.type)) ||
        !DenseF16Gemm(l.shexp_up.data, xh, s_.shexp_gate, n, l.shexp_up.rows, l.shexp_up.cols, stream_, 0,
                      static_cast<WeightType>(l.shexp_up.type))) {
      AssignError(error_msg, "loop shared expert F16 GEMM failed");
      return false;
    }
    const std::uint32_t tg[2] = {T::kShGate, T::kShUp};
    const std::uint32_t uo[2] = {r, 2 * r};
    float* const ys[2] = {s_.shexp_up, s_.shexp_gate};
    const std::uint32_t yst[2] = {ff, ff};
    const std::uint32_t yo[2] = {0, 0};
    if (!HcUpMulti(us, tg, uo, ys, yst, yo, 2, n, error_msg))
      return false;
    // Write SwiGLU output directly to private F16 s_.shexp_half (never touches s_.x_half / s_.x_q8t!).
    SwigluHalf(s_.shexp_up, s_.shexp_gate, s_.shexp_half, std::size_t{n} * ff, stream_);
    if (!DenseF16Gemm(l.shexp_down.data, s_.shexp_half, s_.shexp_out, n, l.shexp_down.rows, l.shexp_down.cols,
                      stream_)) {
      AssignError(error_msg, "loop shared expert down F16 GEMM failed");
      return false;
    }
    const float one = 1.0f, zero = 0.0f;
    const auto& ad = hc_cur_->a_down;
    if (hipblasGemmEx(ActiveBlas(), HIPBLAS_OP_T, HIPBLAS_OP_N, static_cast<int>(ad.rows), static_cast<int>(n),
                      static_cast<int>(ad.cols), &one, ad.data, HIP_R_16F, static_cast<int>(ad.cols), s_.shexp_half,
                      HIP_R_16F, static_cast<int>(ad.cols), &zero, hc_u_, HIP_R_32F, static_cast<int>(ad.rows),
                      HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
      AssignError(error_msg, "loop shared expert down LoRA A failed");
      return false;
    }
    loop_hc_kernels::CastF32ToF16(hc_u_, reinterpret_cast<__half*>(hc_u2_), std::size_t{n} * ad.rows, stream_);
    if (!HcUp(T::kShDown, ad.rows, 0, s_.shexp_out, c.hidden_size, 0, n, error_msg))
      return false;
    return Check(hipGetLastError(), "loop shared expert LoRA", error_msg);
  }
  if (!Dense(l.shexp_gate, x, s_.shexp_up, n, error_msg) || !Dense(l.shexp_up, x, s_.shexp_gate, n, error_msg))
    return false;
  // hc_u_ (und hc_u2_ als F16) hält noch A_ffn·x aus Moe (Router, gate, up).
  const std::uint32_t tg[2] = {T::kShGate, T::kShUp};
  const std::uint32_t uo[2] = {r, 2 * r};
  float* const ys[2] = {s_.shexp_up, s_.shexp_gate};
  const std::uint32_t yst[2] = {ff, ff};
  const std::uint32_t yo[2] = {0, 0};
  if (!HcUpMulti(us, tg, uo, ys, yst, yo, 2, n, error_msg))
    return false;
  Swiglu(s_.shexp_up, s_.shexp_gate, std::size_t{n} * ff, stream_);
  if (!MatrixRows(n) && (l.shexp_down.type == GgmlType::kQ8_0 || l.shexp_down.type == GgmlType::kQ6_K) &&
      l.shexp_down.cols == ff) {
    Q8Input xq;
    if (!Quantize(s_.shexp_up, n, ff, &xq, error_msg) || !Dense(l.shexp_down, xq, s_.shexp_out, error_msg) ||
        !HcLoraAdd(hc_cur_->a_down, hc_cur_->a_down_q8, s_.shexp_up, n, error_msg, &xq) ||
        !HcUp(T::kShDown, hc_cur_->a_down.rows, 0, s_.shexp_out, c.hidden_size, 0, n, error_msg))
      return false;
    return Check(hipGetLastError(), "loop shared expert LoRA", error_msg);
  }
  if (!Dense(l.shexp_down, s_.shexp_up, s_.shexp_out, n, error_msg) ||
      !HcLoraAdd(hc_cur_->a_down, hc_cur_->a_down_q8, s_.shexp_up, n, error_msg) ||
      !HcUp(T::kShDown, hc_cur_->a_down.rows, 0, s_.shexp_out, c.hidden_size, 0, n, error_msg))
    return false;
  return Check(hipGetLastError(), "loop shared expert LoRA", error_msg);
}

std::unique_ptr<Session> Executor::CreateSession(core::SessionMode mode,
                                                 std::uint32_t max_context,
                                                 std::string* error_msg) const {
  std::unique_ptr<Session> s(new Session());
  s->owner_ = this;
  s->mtp_enabled_ = mode == core::SessionMode::kSpeculative;
  if (s->mtp_enabled_ && !has_mtp()) {
    AssignError(error_msg, "MTP session requires a loaded predictor");
    return nullptr;
  }
  const Config& c = config();
  if (max_context == 0 || max_context > context_capacity_) {
    AssignError(error_msg, "session context exceeds the model context");
    return nullptr;
  }
  s->max_context_ = max_context;
  // Before sparse attention starts, pooling can lag by indexer_top_k
  // rows. Afterwards only an incomplete block precedes the current batch.
  // Completed block keys remain in block_k; their raw rows are dead.
  s->index_capacity_ = IndexerCapacity(c, options_.max_batch, max_context);
  // tobu (TOB-88): mit aktivem Loop-Plan je Wiederholung t ≥ 1 eigene Zustände hinter den Rumpfschichten.
  s->loop_plan_ = loop_;  // Kapazität: Zustände für den beim Anlegen aktiven Plan
  const std::uint32_t states = c.num_layers + loop_.ExtraStates();
  s->linear_.resize(states);
  s->attention_.resize(states);
  auto& a = s->allocations_;
  const std::size_t kv_row = c.AttentionKvDim();
  const std::size_t conv_elems =
      static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
  const std::size_t state_elems = static_cast<std::size_t>(c.ssm_num_v_heads) *
                                  c.ssm_head_dim * c.ssm_head_dim;
  for (std::uint32_t il = 0; il < states; ++il) {
    if (c.IsLinearLayer(loop_.LayerOfState(c.num_layers, il))) {
      auto& l = s->linear_[il];
      l.conv_state =
          Alloc<float>(a, conv_elems, error_msg, &s->allocated_bytes_);
      l.state = Alloc<float>(a, state_elems, error_msg, &s->allocated_bytes_);
    } else {
      auto& at = s->attention_[il];
      at.k_cache =
          Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                        error_msg, &s->allocated_bytes_);
      at.v_cache =
          Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                        error_msg, &s->allocated_bytes_);
      at.index_k = Alloc<float>(
          a, static_cast<std::size_t>(s->index_capacity_) * c.indexer_head_dim,
          error_msg, &s->allocated_bytes_);
      at.block_k = Alloc<__half>(
          a,
          static_cast<std::size_t>(max_context / c.compress_ratio + 1) *
              c.indexer_head_dim,
          error_msg, &s->allocated_bytes_);
    }
  }
  if (c.ple_layer >= 0) {
    const std::size_t hist =
        static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim();
    s->ple_history_ = Alloc<float>(a, hist, error_msg, &s->allocated_bytes_);
  }
  s->control_ = Alloc<Session::Control>(a, 1, error_msg, &s->allocated_bytes_);
  if (s->mtp_enabled_) {
    // Wide copy verification keeps every row for the draft catch-up (sized for T=1 capacity
    // even when a looped slot is created while T>=2 is active).
    s->mtp_.target_hidden =
        Alloc<float>(a,
                     static_cast<std::size_t>(
                         std::max(options_.max_speculative, max_copy_rows_capacity())) *
                         c.HcDim(),
                     error_msg, &s->allocated_bytes_);
    s->mtp_.k_cache =
        Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                      error_msg, &s->allocated_bytes_);
    s->mtp_.v_cache =
        Alloc<__half>(a, static_cast<std::size_t>(max_context) * kv_row,
                      error_msg, &s->allocated_bytes_);
    s->mtp_.index_k =
        Alloc<float>(a, std::size_t{s->index_capacity_} * c.indexer_head_dim,
                     error_msg, &s->allocated_bytes_);
    s->mtp_.block_k = Alloc<__half>(
        a, std::size_t{max_context / c.compress_ratio + 1} * c.indexer_head_dim,
        error_msg, &s->allocated_bytes_);
    s->mtp_.h = Alloc<float>(a, c.HcDim(), error_msg, &s->allocated_bytes_);
    s->deferred_logits_ =
        Alloc<float>(a, c.vocab_size, error_msg, &s->allocated_bytes_);
    if (!model_->draft_output().empty()) {
      s->mtp_.draft_rows =
          Alloc<std::uint8_t>(a,
                              std::size_t{speculative_iq::kDraftVocabExtraRows} *
                                      model_->output_row_bytes() +
                                  4096,
                              error_msg, &s->allocated_bytes_);
      s->mtp_.draft_ids =
          Alloc<std::int32_t>(a, speculative_iq::kDraftVocabExtraRows, error_msg,
                              &s->allocated_bytes_);
    }
  }
  for (void* p : a) {
    if (p == nullptr) {
      return nullptr;
    }
  }
  // The zero fills above run on the null stream; nothing may read the new
  // buffers until they have landed.
  if (!Check(hipDeviceSynchronize(), "session init", error_msg)) {
    return nullptr;
  }
  // The table starts with the special tokens; every other slot is empty.
  if (s->mtp_.draft_rows != nullptr &&
      (!ClearDraftRows(*s, 0, error_msg) ||
       !AppendDraftRows(*s, 0, model_->draft_specials(), error_msg) ||
       !Check(hipStreamSynchronize(stream_), "draft table init", error_msg))) {
    return nullptr;
  }
  const bool gdn_chain_eager = [] {
    const char* ef = std::getenv("TOBU_FNX_GDN_FUSED");
    const char* ec = std::getenv("TOBU_FNX_GDN_CHAIN");
    return (ef == nullptr || ef[0] != '0') && (ec == nullptr || ec[0] != '0');
  }();
  if (gdn_chain_eager && IsWave32Device() && loop_.iterations <= 1 &&
      c.ssm_head_dim == 128 && c.ssm_conv_kernel == 4 &&
      c.ssm_num_v_heads <= 64 && c.SsmConvChannels() % 256 == 0 &&
      s->linear_.size() == c.num_layers) {
    if (!AllocateGdnRing(*s, error_msg)) {
      return nullptr;
    }
  }
  return s;
}

bool Executor::AppendDraftRows(Session& session, std::uint32_t first,
                               std::span<const std::int32_t> ids,
                               std::string* error_msg) const {
  if (ids.empty())
    return true;
  if (session.owner_ != this || session.mtp_.draft_rows == nullptr ||
      first > speculative_iq::kDraftVocabExtraRows ||
      ids.size() > speculative_iq::kDraftVocabExtraRows - first) {
    AssignError(error_msg, "invalid draft table append");
    return false;
  }
  const auto& output = model_->output();
  const std::size_t row_bytes = model_->output_row_bytes();
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] < 0 || static_cast<std::uint32_t>(ids[i]) >= output.rows) {
      AssignError(error_msg, "draft table token out of range");
      return false;
    }
    // The ID goes by value, so no host buffer has to outlive the call.
    if (!Check(hipMemcpyAsync(session.mtp_.draft_rows + (first + i) * row_bytes,
                              static_cast<const std::uint8_t*>(output.data) +
                                  static_cast<std::size_t>(ids[i]) * row_bytes,
                              row_bytes, hipMemcpyDeviceToDevice, stream_),
               "draft table row", error_msg) ||
        !Check(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(
                                     session.mtp_.draft_ids + first + i),
                                 ids[i], 1, stream_),
               "draft table id", error_msg))
      return false;
  }
  return true;
}

bool Executor::ClearDraftRows(Session& session, std::uint32_t first,
                              std::string* error_msg) const {
  if (session.owner_ != this || session.mtp_.draft_ids == nullptr ||
      first > speculative_iq::kDraftVocabExtraRows) {
    AssignError(error_msg, "invalid draft table clear");
    return false;
  }
  // Stale rows stay; an ID of -1 masks the slot.
  return first == speculative_iq::kDraftVocabExtraRows ||
         Check(hipMemsetAsync(session.mtp_.draft_ids + first, 0xFF,
                              (speculative_iq::kDraftVocabExtraRows - first) *
                                  sizeof(std::int32_t),
                              stream_),
               "draft table clear", error_msg);
}

DeviceTensor Executor::DraftTable(const Session& session) const noexcept {
  DeviceTensor table = model_->output();
  table.data = session.mtp_.draft_rows;
  table.rows = speculative_iq::kDraftVocabExtraRows;
  return table;
}

bool Executor::DraftLogits(const Session& session, const float* x,
                           float* logits, std::string* error_msg) const {
  const auto& prefix = model_->draft_output();
  if (!Dense(prefix, x, logits, 1, error_msg) ||
      !Dense(DraftTable(session), x, logits + prefix.rows, 1, error_msg))
    return false;
  MaskDraftLogits(logits + prefix.rows, session.mtp_.draft_ids,
                  speculative_iq::kDraftVocabExtraRows, stream_);
  return true;
}

bool Executor::EnsureRollback(Session& session, std::uint32_t depth,
                              std::string* error_msg) const {
  if (depth <= session.rollback_depth_)
    return true;
  if (depth >= options_.max_speculative ||
      depth > std::size(session.ple_snapshots_.rows) ||
      session.spec_tokens_ != 0) {
    AssignError(error_msg, "invalid rollback allocation depth");
    return false;
  }
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  // tobu: mit Loop-Plan auch die Zustände der Wiederholungen (inaktiv: genau die Rumpfschichten). Plan der
  // Sitzung (Kapazität beim Anlegen), nicht der gerade aktive: T kann je Anfrage kleiner sein.
  const loop::Plan& lp = session.loop_plan_;
  const std::uint32_t states = lp.StateCount(c.num_layers);
  std::size_t linear = 0;
  for (std::uint32_t il = 0; il < states; ++il)
    linear += c.IsLinearLayer(lp.LayerOfState(c.num_layers, il)) ? 1 : 0;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  session.rollback_allocations_.reserve(depth);
  session.ngram_snapshots_.resize(depth);
  for (auto row = session.rollback_depth_; row < depth; ++row) {
    const auto state = GdnRollbackRowFloats(row, c.ssm_num_k_heads,
                                            c.ssm_num_v_heads, c.ssm_head_dim);
    const auto bytes = (linear * (conv + state) + ple) * sizeof(float);
    float* allocation = nullptr;
    if (!Check(hip::AllocateDevice(&allocation, bytes), "rollback allocation",
               error_msg))
      return false;
    session.rollback_allocations_.push_back(allocation);
    session.rollback_bytes_ += bytes;
    auto* next = allocation;
    for (std::uint32_t il = 0; il < states; ++il) {
      if (!c.IsLinearLayer(lp.LayerOfState(c.num_layers, il)))
        continue;
      session.linear_[il].conv_snapshots.rows[row] = next;
      next += conv;
      session.linear_[il].state_snapshots.rows[row] = next;
      next += state;
    }
    if (ple != 0) {
      session.ple_snapshots_.rows[row] = next;
    }
    session.rollback_depth_ = row + 1;
  }
  static const bool gdn_chain_env = [] {
    const char* ef = std::getenv("TOBU_FNX_GDN_FUSED");
    const char* ec = std::getenv("TOBU_FNX_GDN_CHAIN");
    return (ef == nullptr || ef[0] != '0') && (ec == nullptr || ec[0] != '0');
  }();
  if (gdn_chain_env && IsWave32Device() && loop_.iterations <= 1 &&
      c.ssm_head_dim == 128 && c.ssm_conv_kernel == 4 &&
      c.ssm_num_v_heads <= 64 && c.SsmConvChannels() % 256 == 0) {
    return UploadRollbackTable(session, error_msg);
  }
  return true;
}

bool Executor::AllocateGdnRing(Session& session, std::string* error_msg) const {
  const Config& c = config();
  const std::size_t ring =
      kGdnChainSlots *
      GdnRollbackRowFloats(1, c.ssm_num_k_heads, c.ssm_num_v_heads,
                           c.ssm_head_dim);
  std::size_t layers = 0;
  for (const auto& l : session.linear_)
    layers += l.state != nullptr ? 1 : 0;
  if (layers == 0)
    return true;
  const std::size_t bytes = layers * ring * sizeof(float);
  float* allocation = nullptr;
  if (!Check(hip::AllocateDevice(&allocation, bytes),
             "recurrent chain allocation", error_msg))
    return false;
  session.ring_allocation_ = allocation;
  session.allocated_bytes_ += bytes;
  for (auto& l : session.linear_) {
    if (l.state == nullptr)
      continue;
    l.ring = allocation;
    allocation += ring;
  }
  return true;
}

bool Executor::UploadRollbackTable(Session& session,
                                   std::string* error_msg) const {
  const std::size_t n_states = session.linear_.size();
  if (n_states == 0)
    return true;
  const std::size_t table_bytes = 2 * n_states * sizeof(RollbackRows);
  if (session.rollback_table_ == nullptr) {
    if (!Check(hip::AllocateDevice(&session.rollback_table_, table_bytes),
               "rollback table", error_msg))
      return false;
    session.allocated_bytes_ += table_bytes;
  }
  std::vector<RollbackRows> table(2 * n_states);
  for (std::size_t il = 0; il < n_states; ++il) {
    table[il] = session.linear_[il].state_snapshots;
    table[n_states + il] = session.linear_[il].conv_snapshots;
  }
  return Check(hipMemcpyAsync(session.rollback_table_, table.data(),
                              table.size() * sizeof(RollbackRows),
                              hipMemcpyHostToDevice, stream_),
               "rollback table", error_msg) &&
         Check(hipStreamSynchronize(stream_), "rollback table", error_msg);
}

bool Executor::MaterializeGdn(const Session& session,
                              std::string* error_msg) const {
  if (session.chain_rows_ == 0 && session.gdn_conv_pending_ == 0)
    return true;
  const Config& c = config();
  if (session.chain_rows_ != 0) {
    GdnChainLayers layers;
    for (const auto& l : session.linear_) {
      if (l.state == nullptr)
        continue;
      if (layers.count == GdnChainLayers::kMax) {
        AssignError(error_msg, "too many recurrent layers to chain");
        return false;
      }
      layers.state[layers.count] = l.state;
      layers.ring[layers.count++] = l.ring;
    }
    ApplyGdnChains(layers, session.chain_start_, session.chain_rows_,
                   c.ssm_num_k_heads, c.ssm_num_v_heads, stream_);
    session.chain_start_ =
        (session.chain_start_ + session.chain_rows_) % kGdnChainSlots;
    session.chain_rows_ = 0;
  }
  if (const auto conv = std::exchange(session.gdn_conv_pending_, 0)) {
    const std::size_t conv_elems =
        static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
    for (const auto& l : session.linear_) {
      if (l.state != nullptr &&
          !Check(hipMemcpyAsync(l.conv_state, l.conv_snapshots.rows[conv - 1],
                                conv_elems * sizeof(float),
                                hipMemcpyDeviceToDevice, stream_),
                 "conv rollback", error_msg))
        return false;
    }
  }
  session.chain_spec_ = false;
  return Check(hipGetLastError(), "materialize GDN chain", error_msg);
}

GdnPending Executor::PendingFor(
    const Session::LinearState& s) const noexcept {
  if (gdn_chain_ == nullptr || gdn_layers_ == nullptr)
    return {};
  const auto il = static_cast<std::size_t>(&s - gdn_layers_);
  const std::size_t n_states = config().num_layers;
  return {nullptr, nullptr,
          gdn_table_ != nullptr ? gdn_table_ + n_states + il : nullptr,
          gdn_chain_, s.ring};
}

std::size_t Executor::WideSegmentFloats() const {
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t full = GdnRollbackRowFloats(
      0, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim);
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  constexpr std::uint32_t kRows =
      static_cast<std::uint32_t>(sizeof(RollbackRows::rows) / sizeof(float*));
  std::size_t floats = ple * (kRows + 1);
  for (std::uint32_t il = 0; il < loop_.StateCount(c.num_layers); ++il) {
    if (!c.IsLinearLayer(loop_.LayerOfState(c.num_layers, il)))
      continue;
    floats += conv * (kRows + 1) + full;
    for (std::uint32_t row = 0; row < kRows; ++row)
      floats += GdnRollbackRowFloats(row, c.ssm_num_k_heads, c.ssm_num_v_heads,
                                     c.ssm_head_dim);
  }
  return floats;
}

bool Executor::EnsureWideSegments(std::uint32_t segments,
                                  std::string* error_msg) const {
  if (wide_controls_ == nullptr &&
      !Check(hip::AllocateDevice(&wide_controls_, std::size_t{kWideRows / 8} *
                                                      sizeof(Session::Control)),
             "wide verification controls", error_msg))
    return false;
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t full = GdnRollbackRowFloats(
      0, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim);
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  constexpr std::uint32_t kRows =
      static_cast<std::uint32_t>(sizeof(RollbackRows::rows) / sizeof(float*));
  while (wide_segments_.size() < segments) {
    const std::size_t floats = WideSegmentFloats();
    float* allocation = nullptr;
    if (!Check(hip::AllocateDevice(&allocation, floats * sizeof(float)),
               "wide rollback allocation", error_msg))
      return false;
    wide_allocations_.push_back(allocation);
    WideSegment seg;
    const std::uint32_t states = loop_.StateCount(c.num_layers);
    seg.conv.resize(states);
    seg.state.resize(states);
    seg.conv_start.resize(states, nullptr);
    seg.state_start.resize(states, nullptr);
    auto* next = allocation;
    for (std::uint32_t il = 0; il < states; ++il) {
      if (!c.IsLinearLayer(loop_.LayerOfState(c.num_layers, il)))
        continue;
      seg.conv_start[il] = next;
      next += conv;
      seg.state_start[il] = next;
      next += full;
      for (std::uint32_t row = 0; row < kRows; ++row) {
        seg.conv[il].rows[row] = next;
        next += conv;
        seg.state[il].rows[row] = next;
        next += GdnRollbackRowFloats(row, c.ssm_num_k_heads, c.ssm_num_v_heads,
                                     c.ssm_head_dim);
      }
    }
    if (ple != 0) {
      seg.ple_start = next;
      next += ple;
      for (std::uint32_t row = 0; row < kRows; ++row) {
        seg.ple.rows[row] = next;
        next += ple;
      }
    }
    wide_segments_.push_back(std::move(seg));
  }
  return true;
}

std::size_t Executor::SessionBytes(
    core::SessionMode mode, std::uint32_t max_context,
    std::uint32_t rollback_depth) const noexcept {
  const auto& c = config();
  std::size_t attention = c.num_layers / c.full_attention_interval;
  std::size_t linear = c.num_layers - attention;
  // tobu (TOB-88): Zustände der Wiederholungen t ≥ 1 (inaktiver Plan: keine).
  for (std::uint32_t i = 0; i < loop_.ExtraStates(); ++i) {
    if (c.IsLinearLayer(loop_.LayerOfState(c.num_layers, c.num_layers + i)))
      ++linear;
    else
      ++attention;
  }
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t state =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  const std::size_t kv =
      2 * std::size_t{max_context} * c.AttentionKvDim() * sizeof(__half);
  const std::size_t index =
      std::size_t{IndexerCapacity(c, options_.max_batch, max_context)} *
          c.indexer_head_dim * sizeof(float) +
      std::size_t{max_context / c.compress_ratio + 1} * c.indexer_head_dim *
          sizeof(__half);
  const auto rollback_state =
      rollback_depth == 0
          ? 0
          : state + (rollback_depth - 1) *
                        GdnRollbackRowFloats(1, c.ssm_num_k_heads,
                                             c.ssm_num_v_heads, c.ssm_head_dim);
  static const bool gdn_chain_budget = [] {
    const char* ef = std::getenv("TOBU_FNX_GDN_FUSED");
    const char* ec = std::getenv("TOBU_FNX_GDN_CHAIN");
    return (ef == nullptr || ef[0] != '0') && (ec == nullptr || ec[0] != '0');
  }();
  const std::size_t ring_bytes =
      (gdn_chain_budget && IsWave32Device() && loop_.iterations <= 1 &&
       c.ssm_head_dim == 128 && c.ssm_conv_kernel == 4 &&
       c.ssm_num_v_heads <= 64 && c.SsmConvChannels() % 256 == 0)
          ? linear * kGdnChainSlots *
                    GdnRollbackRowFloats(1, c.ssm_num_k_heads, c.ssm_num_v_heads,
                                         c.ssm_head_dim) *
                    sizeof(float) +
                2 * c.num_layers * sizeof(RollbackRows)
          : 0;
  // MTP keeps every verified trunk hidden row (target_hidden: the verifier
  // width, or a wide copy's) plus the draft block's own row (h).
  const std::size_t hidden_rows =
      std::size_t{std::max(options_.max_speculative, max_copy_rows_capacity())} + 1;
  return ((linear * conv + ple) * (rollback_depth + 1) +
          linear * (state + rollback_state)) *
             sizeof(float) +
         ring_bytes +
         attention * (kv + index) + sizeof(Session::Control) +
         (mode == core::SessionMode::kSpeculative
              ? kv + index + hidden_rows * c.HcDim() * sizeof(float) +
                    std::size_t{c.vocab_size} * sizeof(float) +
                    (model_->draft_output().empty()
                         ? 0
                         : std::size_t{speculative_iq::kDraftVocabExtraRows} *
                                   (model_->output_row_bytes() +
                                    sizeof(std::int32_t)) +
                               4096)
              : 0);
}

std::size_t Executor::DeferredScratchBytes() const {
  const auto& c = config();
  std::size_t bytes = batch_logits_ == nullptr
                          ? std::size_t{8} *
                                std::min(8U, options_.max_logit_rows) *
                                c.vocab_size * sizeof(float)
                          : 0;
  auto linear = c.num_layers - c.num_layers / c.full_attention_interval;
  // tobu (TOB-88): GDN-Zustände der Wiederholungen frieren Checkpoints/Snapshots mit ein (inaktiver Plan: keine).
  for (std::uint32_t i = 0; i < loop_.ExtraStates(); ++i)
    linear += c.IsLinearLayer(loop_.LayerOfState(c.num_layers, c.num_layers + i)) ? 1 : 0;
  const auto conv = std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const auto state =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  const auto ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  const auto mutable_bytes = (linear * (conv + state) + ple) * sizeof(float);
  // Slot 0 holds a pass's first in-pass checkpoint. A pass with more takes
  // the others only while it runs (ReleasePassCheckpointStorage).
  if (!checkpoint_storage_[0]) {
    bytes +=
        mutable_bytes + (has_mtp() ? std::size_t{options_.max_speculative} *
                                         c.HcDim() * sizeof(float)
                                   : 0);
  }
  // Rollback rows of a wide copy verification's later segments.
  const std::size_t wide_segments = max_copy_rows_capacity() / 8;
  if (wide_segments > 1 + wide_segments_.size())
    bytes += (wide_segments - 1 - wide_segments_.size()) * WideSegmentFloats() *
             sizeof(float);
  // Committed spare blocks for captures, whether or not they exist yet.
  return bytes + SnapshotAllocator::SpareBytes(mutable_bytes);
}

/// Column-tile width for the routed expert GEMMs: the tile at or above twice
/// the mean bucket, so most experts fit one tile with little padding.
int RoutedTileCols(std::uint32_t n_tokens, std::uint32_t n_used,
                   std::uint32_t n_experts) {
  const std::uint32_t mean =
      std::max<std::uint32_t>(1, n_tokens * n_used / std::max(n_experts, 1u));
  for (int cols = 16; cols < 80; cols += 16) {
    if (static_cast<std::uint32_t>(cols) >= 2 * mean) {
      return cols;
    }
  }
  return 80;
}

const void* Executor::ReadyQ8(const float* x, std::uint32_t n_tokens,
                              std::uint32_t k) const {
  for (const ReadyRows* r : {&xn_q8_ready_, &mixed_q8_ready_}) {
    if (r->src != nullptr && r->src == x && r->n == n_tokens && r->k == k) {
      return r->data;
    }
  }
  return nullptr;
}

void Executor::DropReadyQ8() const {
  xn_q8_ready_ = {};
  mixed_q8_ready_ = {};
  pending_combine_ = {};  // a cancelled pass may have left one
}

bool Executor::Quantize(const float* x, std::uint32_t n_tokens, std::uint32_t k,
                        Q8Input* q, std::string* error_msg) const {
  q->x = x;
  q->data = nullptr;
  q->n = n_tokens;
  q->k = k;
  if (MatrixRows(n_tokens)) {
    return true;  // the tiled path quantizes per call
  }
  if (const void* ready = ReadyQ8(x, n_tokens, k)) {
    q->data = ready;
    return true;
  }
  // Two slots alternate, so an input stays valid across one other
  // quantization; captured graphs replay the same alternation.
  void* slot = s_.x_q8[q8_slot_];
  q8_slot_ ^= 1u;
  if (fniq_mmq_quantize_q8_1(x, slot, static_cast<int>(n_tokens),
                            static_cast<int>(k), stream_) != 0) {
    AssignError(error_msg, "activation quantization failed");
    return false;
  }
  q->data = slot;
  return true;
}

float Executor::YarnLevelFor(std::size_t end_position) const noexcept {
  if (!dynamic_yarn_ || yarn_max_.original_context == 0) {
    return 1.0F;
  }
  if (end_position <= yarn_max_.original_context) {
    return 1.0F;
  }
  const std::size_t native = yarn_max_.original_context;
  const float level = static_cast<float>((end_position + native - 1) / native);
  return std::min(level, yarn_max_.factor);
}

bool Executor::SetYarnFactor(Session& s, float factor, std::string* error_msg) {
  if (!dynamic_yarn_ || factor == s.yarn_factor_) {
    return true;
  }
  const Config& c = config();
  YarnRope to{};
  if (factor != 1.0F) {
    RopeScaling scaling = yarn_max_;
    scaling.factor = factor;
    to = MakeYarnRope(scaling, c.rotary_dim, c.rope_theta);
  }
  const YarnRope from = s.yarn_rope_;
  // Re-rotation rewrites rows that readers may still hold: retained snapshots
  // and the rows the cache borrowed or is copying out.
  s.PreserveSnapshots(0, 0);
  if (s.continuation_hooks_) {
    s.continuation_hooks_->BeforeWrite(false, 0, s.position_, 0, s.blocks_);
    s.continuation_hooks_->BeforeWrite(true, 0, s.mtp_.position, 0,
                                       s.mtp_.blocks);
  }
  // A prefill checkpoint over these rows is consumed before the next
  // forward, which this precedes.
  for (auto& a : s.attention_) {
    if (a.k_cache != nullptr && s.position_ != 0)
      RerotateKeys(a.k_cache, a.k_cache, 0, s.position_, c.num_kv_heads,
                   c.head_dim, c.rotary_dim, 1, c.rope_theta, a.rope, from, to,
                   stream_);
    if (a.block_k != nullptr && s.blocks_ != 0 && c.compress_ratio != 0)
      RerotateKeys(a.block_k, a.block_k, 0, s.blocks_, 1, c.indexer_head_dim,
                   c.rotary_dim, c.compress_ratio, c.rope_theta, a.rope, from,
                   to, stream_);
  }
  const auto* mtp_rope = s.vision_input_.rope();
  if (s.mtp_.k_cache != nullptr && s.mtp_.position != 0)
    RerotateKeys(s.mtp_.k_cache, s.mtp_.k_cache, 0, s.mtp_.position,
                 c.num_kv_heads, c.head_dim, c.rotary_dim, 1, c.rope_theta,
                 mtp_rope, from, to, stream_);
  if (s.mtp_.block_k != nullptr && s.mtp_.blocks != 0 && c.compress_ratio != 0)
    RerotateKeys(s.mtp_.block_k, s.mtp_.block_k, 0, s.mtp_.blocks, 1,
                 c.indexer_head_dim, c.rotary_dim, c.compress_ratio,
                 c.rope_theta, mtp_rope, from, to, stream_);
  if (hipStreamSynchronize(stream_) != hipSuccess ||
      hipGetLastError() != hipSuccess) {
    AssignError(error_msg, "dynamic YaRN re-rotation failed");
    return false;
  }
  // Captured decode graphs carry the old constants by value.
  for (auto& [key, exec] : s.graphs_)
    (void)hipGraphExecDestroy(exec);
  s.graphs_.clear();
  s.warmed_.clear();
  s.yarn_factor_ = factor;
  s.yarn_rope_ = to;
  UseYarn(s);
  return true;
}

void Executor::CopyNativeKeys(const Session& s, const __half* rows,
                              std::uint32_t first, std::uint32_t count,
                              bool pooled, const qwen_iq::vision::DeviceRope* rope,
                              __half* destination, hipStream_t stream) const {
  const Config& c = config();
  const auto heads = pooled ? 1U : c.num_kv_heads;
  const auto dim = pooled ? c.indexer_head_dim : c.head_dim;
  RerotateKeys(rows + std::size_t{first} * heads * dim, destination, first,
               count, heads, dim, c.rotary_dim, pooled ? c.compress_ratio : 1,
               c.rope_theta, rope, s.yarn_rope_, YarnRope{}, stream);
}

void Executor::AdoptYarnFactor(Session& s, float factor) {
  if (!dynamic_yarn_)
    return;
  const Config& c = config();
  YarnRope rope{};
  if (factor != 1.0F) {
    RopeScaling scaling = yarn_max_;
    scaling.factor = factor;
    rope = MakeYarnRope(scaling, c.rotary_dim, c.rope_theta);
  }
  if (factor != s.yarn_factor_) {
    for (auto& [key, exec] : s.graphs_)
      (void)hipGraphExecDestroy(exec);
    s.graphs_.clear();
    s.warmed_.clear();
  }
  s.yarn_factor_ = factor;
  s.yarn_rope_ = rope;
  UseYarn(s);
}

bool Executor::iq_pair_enabled() const noexcept {
  const char* v = std::getenv("TOBU_FNX_IQ_PAIR");
  return !(v != nullptr && v[0] == '0');
}

bool Executor::iq_down_enabled() const noexcept {
  const char* v = std::getenv("TOBU_FNX_IQ_DOWN");
  return !(v != nullptr && v[0] == '0');
}

bool Executor::gdn_fused_enabled() const noexcept {
  const char* ef = std::getenv("TOBU_FNX_GDN_FUSED");
  return ef == nullptr || ef[0] != '0';
}

bool Executor::gdn_chain_enabled() const noexcept {
  const char* ec = std::getenv("TOBU_FNX_GDN_CHAIN");
  return gdn_fused_enabled() && (ec == nullptr || ec[0] != '0') &&
         IsWave32Device() && loop_.iterations <= 1;
}

bool Executor::hc_moe_fused_enabled() const noexcept {
  const char* e = std::getenv("TOBU_FNX_HC_MOE_FUSED");
  return e == nullptr || std::strcmp(e, "0") != 0;
}

bool Executor::Dense(const DeviceTensor& w, const Q8Input& q, float* out,
                     std::string* error_msg) const {
  if ((w.type == GgmlType::kQ6_K || w.type == GgmlType::kQ4_K ||
       w.type == GgmlType::kQ5_0) &&
      q.data != nullptr) {
    if (w.cols != q.k ||
        fniq_mmq_dense_vec_preq(static_cast<int>(w.type), w.data, q.data, out,
                               static_cast<int>(w.rows), static_cast<int>(q.n),
                               static_cast<int>(w.cols), stream_) != 0) {
      AssignError(error_msg, "dense quantized GEMV failed");
      return false;
    }
    return true;
  }
  if (w.type == GgmlType::kQ8_0 && q.data != nullptr) {
    if (w.cols != q.k) {
      AssignError(error_msg, "quantized input width mismatch");
      return false;
    }
    if (fniq_mmq_q8_0_dense_vec_preq(
            w.data, nullptr, q.data, out, static_cast<int>(w.rows),
            static_cast<int>(q.n), static_cast<int>(w.cols), stream_) != 0) {
      AssignError(error_msg, "Q8_0 GEMV failed");
      return false;
    }
    return true;
  }
  return Dense(w, q.x, out, q.n, error_msg);
}

bool Executor::GatedDense(const DeviceTensor& up, const DeviceTensor& gate,
                          const float* x, float* out, std::uint32_t n_tokens,
                          const DeviceTensor* down,
                          std::string* error_msg) const {
  // Decode and verification use the same fused projections and activation.
  // A different SwiGLU rounding can change later activation quantization.
  if (!MatrixRows(n_tokens) && up.type == gate.type &&
      (up.type == GgmlType::kQ8_0 || up.type == GgmlType::kQ6_K ||
       up.type == GgmlType::kQ4_K || up.type == GgmlType::kQ5_0) &&
      up.rows == gate.rows && up.cols == gate.cols) {
    Q8Input xq;
    if (!Quantize(x, n_tokens, up.cols, &xq, error_msg)) {
      return false;
    }
    const int rc =
        up.type == GgmlType::kQ8_0
            ? fniq_mmq_q8_0_dense_vec_preq(
                  up.data, gate.data, xq.data, out, static_cast<int>(up.rows),
                  static_cast<int>(n_tokens), static_cast<int>(up.cols),
                  stream_)
            : fniq_mmq_dense_gated_vec_preq(
                  static_cast<int>(up.type), gate.data, up.data, xq.data, out,
                  static_cast<int>(up.rows), static_cast<int>(n_tokens),
                  static_cast<int>(up.cols), stream_);
    if (rc != 0) {
      AssignError(error_msg, "gated dense GEMV failed");
      return false;
    }
    return true;
  }
  // Swiglu is in place over its first operand.
  if (!Dense(gate, x, out, n_tokens, error_msg) ||
      !Dense(up, x, s_.shexp_gate, n_tokens, error_msg)) {
    return false;
  }
  // A wide batch writes the down projection's staged input directly (the
  // F32 rows are read by nothing else): F16 rows for the F16 route, else
  // the tiled Q8 layout; the cache lets Dense skip its activation pass.
  if (down != nullptr && down->cols == up.rows && MatrixRows(n_tokens) &&
      n_tokens <= options_.max_batch) {
    if (DenseF16Route(*down, n_tokens)) {
      // A private F16 buffer: s_.x_half keeps the narrowed token rows the
      // router left there, which the routed experts read next.
      SwigluHalf(out, s_.shexp_gate, s_.shexp_half,
                 static_cast<std::size_t>(n_tokens) * up.rows, stream_);
      shexp_half_ready_ = true;
      return true;
    }
    if (down->type == GgmlType::kQ8_0 &&
        SwigluQ8Tiled(out, s_.shexp_gate, s_.x_q8t, n_tokens, up.rows,
                      stream_)) {
      q8t_src_ = out;
      q8t_rows_ = n_tokens;
      q8t_cols_ = up.rows;
      return true;
    }
  }
  Swiglu(out, s_.shexp_gate, static_cast<std::size_t>(n_tokens) * up.rows,
         stream_);
  return true;
}

void Executor::PrepareHalfInput(const float* x, std::uint32_t rows,
                                std::uint32_t cols) const {
  if (half_src_ == x && half_rows_ == rows && half_cols_ == cols &&
      !half_bf16_) {
    return;
  }
  NarrowActivations(x, s_.x_half, false, static_cast<std::size_t>(rows) * cols,
                    stream_);
  half_src_ = x;
  half_rows_ = rows;
  half_cols_ = cols;
  half_bf16_ = false;
}

bool Executor::DenseF16Route(const DeviceTensor& w,
                             std::uint32_t n_tokens) const {
  if (w.type == GgmlType::kQ6_K) {
    // Q6_K (the UD 3.1 trunk) has no int8 WMMA route: every wide prefill
    // shape takes the F16 matrix cores. Decode and verification batches
    // keep the single-row GEMV arithmetic.
    return WidePrefill(n_tokens) && w.cols % 256 == 0 &&
           w.cols <= kDenseF16MaxCols && w.cols <= model_->max_half_cols();
  }
  return w.type == GgmlType::kQ8_0 && MatrixRows(n_tokens) &&
         w.rows >= kDenseF16MinRows && w.cols <= kDenseF16MaxCols &&
         w.cols <= model_->max_half_cols();
}

bool Executor::Dense(const DeviceTensor& w, const float* x, float* out,
                     std::uint32_t n_tokens, std::string* error_msg) const {
  if (w.type == GgmlType::kQ6_K || w.type == GgmlType::kQ4_K ||
      w.type == GgmlType::kQ5_0) {
    // Q6_K covers the trunk's attention, shared experts and the logits head;
    // Q4_K and Q5_0 arrive through the Q4_K_M MTP sidecar's attention,
    // hyperconnected mixers and eh_proj. Wide prefill runs Q6_K on the F16
    // matrix cores (as Q8_0 runs its F16/W8A8 routes) and the other shapes
    // and formats on the tiled MMQ GEMM. Decode and verification rows keep
    // the single-row GEMV arithmetic so they agree bit for bit, eight rows
    // per launch.
    if (WidePrefill(n_tokens)) {
      if (DenseF16Route(w, n_tokens)) {
        const auto piece = static_cast<std::uint32_t>(options_.max_batch);
        for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += piece) {
          const std::uint32_t rows = std::min(piece, n_tokens - r0);
          const float* src = x + static_cast<std::size_t>(r0) * w.cols;
          PrepareHalfInput(src, rows, w.cols);
          if (!DenseF16Gemm(w.data, static_cast<const __half*>(s_.x_half),
                            out + static_cast<std::size_t>(r0) * w.rows, rows,
                            w.rows, w.cols, stream_, 0,
                            static_cast<WeightType>(w.type))) {
            AssignError(error_msg, "dense Q6_K F16 GEMM failed");
            return false;
          }
        }
        return true;
      }
      if (fniq_mmq_dense(static_cast<int>(w.type), w.data, x, out,
                         static_cast<int>(w.rows), static_cast<int>(n_tokens),
                         static_cast<int>(w.cols), stream_) != 0) {
        AssignError(error_msg, "dense quantized GEMM failed");
        return false;
      }
      return true;
    }
    for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += kVecBatch) {
      const std::uint32_t rows = std::min(kVecBatch, n_tokens - r0);
      const float* src = x + static_cast<std::size_t>(r0) * w.cols;
      const void* ready = ReadyQ8(src, rows, w.cols);
      if (ready == nullptr) {
        void* slot = s_.x_q8[q8_slot_];
        q8_slot_ ^= 1u;
        if (fniq_mmq_quantize_q8_1(src, slot, static_cast<int>(rows),
                                  static_cast<int>(w.cols), stream_) != 0) {
          AssignError(error_msg, "activation quantization failed");
          return false;
        }
        ready = slot;
      }
      Q8Input q{src, ready, rows, w.cols};
      if (!Dense(w, q, out + static_cast<std::size_t>(r0) * w.rows,
                 error_msg)) {
        return false;
      }
    }
    return true;
  }
  if (w.type == GgmlType::kQ8_0) {
    if (!MatrixRows(n_tokens)) {
      Q8Input q;
      return Quantize(x, n_tokens, w.cols, &q, error_msg) &&
             Dense(w, q, out, error_msg);
    }
    // Wide batches: the F16 route for the shapes it wins (F16 rows in
    // s_.x_half, often left there by a producer), else activations
    // quantized per 32-wide block into the tiled layout and the int8 WMMA
    // GEMM. Both staging buffers hold max_batch rows; a wider call (the
    // draft block folds its streams into rows) runs in pieces.
    const bool f16 = DenseF16Route(w, n_tokens);
    const std::uint32_t piece = static_cast<std::uint32_t>(options_.max_batch);
    for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += piece) {
      const std::uint32_t rows = std::min(piece, n_tokens - r0);
      // The staging buffer may already hold this input (a producer wrote
      // it, or the previous projection read the same rows).
      const float* src = x + static_cast<std::size_t>(r0) * w.cols;
      if (f16) {
        PrepareHalfInput(src, rows, w.cols);
        if (!DenseF16Gemm(w.data, static_cast<const __half*>(s_.x_half),
                          out + static_cast<std::size_t>(r0) * w.rows, rows,
                          w.rows, w.cols, stream_)) {
          AssignError(error_msg, "dense F16 GEMM failed");
          return false;
        }
        continue;
      }
      if (!(q8t_src_ == src && q8t_rows_ == rows && q8t_cols_ == w.cols)) {
        QuantizeQ8Tiled(src, s_.x_q8t, rows, w.cols, stream_);
        q8t_src_ = src;
        q8t_rows_ = rows;
        q8t_cols_ = w.cols;
      }
      if (!W8A8Gemm(w.data, s_.x_q8t,
                    out + static_cast<std::size_t>(r0) * w.rows, rows, w.rows,
                    w.cols, stream_)) {
        AssignError(error_msg, "W8A8 GEMM failed");
        return false;
      }
    }
    return true;
  }
  if (!MatrixRows(n_tokens)) {
    SmallGemm(w.data, SmallType(w.type), x, out, n_tokens, w.rows, w.cols,
              stream_);
    return true;
  }
  // Wide batches of the unquantized projections (router, alpha/beta,
  // indexer): out[t][m] = sum_k w[m][k] x[t][k].
  const int m = static_cast<int>(w.rows);
  const int k = static_cast<int>(w.cols);
  const int n = static_cast<int>(n_tokens);
  if (w.type == GgmlType::kF32) {
    const float alpha = 1.0F;
    const float beta = 0.0F;
    if (hipblasSgemm(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, m, n, k, &alpha,
                     static_cast<const float*>(w.data), k, x, k, &beta, out,
                     m) != HIPBLAS_STATUS_SUCCESS) {
      AssignError(error_msg, "hipBLAS GEMM failed");
      return false;
    }
    return true;
  }
  const bool bf16 = w.type == GgmlType::kBF16;
  const hipDataType type = bf16 ? HIP_R_16BF : HIP_R_16F;
  if (!(half_src_ == x && half_rows_ == n_tokens && half_cols_ == w.cols &&
        half_bf16_ == bf16)) {
    NarrowActivations(x, s_.x_half, bf16, static_cast<std::size_t>(n) * k,
                      stream_);
    half_src_ = x;
    half_rows_ = n_tokens;
    half_cols_ = w.cols;
    half_bf16_ = bf16;
  }
  return blaslt_->Gemm(w.data, s_.x_half, out, type, m, n, k, error_msg);
}

void Executor::RoutedHints(const DeviceTensor& w,
                           std::uint32_t n_tokens) const {
  // The column grid is bounded by the largest expert bucket and the tile
  // width fitted to the whole distribution (see RouteHints); the fallback
  // bound is the token count with a tile near twice the mean bucket.
  if (routed_max_rows_ > 0) {
    fniq_mmq_set_routed_max_expert_rows(static_cast<int>(routed_max_rows_));
    fniq_mmq_set_routed_tile_cols(routed_tile_cols_);
    return;
  }
  fniq_mmq_set_routed_max_expert_rows(static_cast<int>(n_tokens));
  fniq_mmq_set_routed_tile_cols(
      RoutedTileCols(n_tokens, config().num_experts_used, w.experts));
}

bool Executor::RouteHints(std::uint32_t n_tokens, bool paired_wide,
                          std::string* error_msg) const {
  // Every column tile past an expert's bucket still costs a dispatch and a
  // full shared-memory reservation, so the grid is cut to the real largest
  // bucket. Counts are downloaded before the shared expert; wait only for
  // that download while the shared expert continues (on the side stream in
  // overlapped passes, joined by JoinSide).
  const Config& c = config();
  routed_max_rows_ = 0;
  routed_n_tiles_ = 0;
  routed_wide_tiles_ = 0;
  routed_wide_offset_ = 0;
  if (!ExpertMatrixRows(n_tokens)) {
    return true;
  }
  // The counts download is awaited by the event, but that event has been
  // observed to complete while related staging copies were still queued on
  // this driver (opposite-direction copies on the same stream are not
  // ordered against events). Full stream drain is the only operation
  // guaranteed to have retired the download before the host buffer is read.
  // (Approach adopted from the mikealanni/gufo fork, "route staging drain".)
  if (!Check(hipStreamSynchronize(stream_), "route staging drain", error_msg)) {
    return false;
  }
  // The F16 expert GEMM launches one block per (expert, row tile of its
  // 16-padded bucket): the map is built here and uploaded ahead of the
  // launches on the same stream. Tile heights are multiples of 16, so a
  // bucket's tile count follows from its unpadded rows.
  std::uint32_t max_rows = 0;
  std::uint32_t n_tiles = 0;
  routed_tile_rows_ = RoutedTileRows(
      static_cast<std::size_t>(n_tokens) * c.num_experts_used, c);
  for (std::uint32_t e = 0; e < c.num_experts; ++e) {
    max_rows = std::max(max_rows, counts_host_[e]);
  }
  routed_max_rows_ = std::max<std::uint32_t>(1, max_rows);
  const auto append = [&](std::uint32_t tile_rows) {
    for (std::uint32_t e = 0; e < c.num_experts; ++e) {
      for (std::uint32_t j = 0;
           j < (counts_host_[e] + tile_rows - 1) / tile_rows; ++j) {
        tiles_host_[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
      }
    }
  };
  if (WidePrefill(n_tokens)) {
    if (paired_wide) {
      // Paired gate/up and down share one map of 128-token tiles.
      append(128);
      routed_wide_tiles_ = n_tiles;
    } else {
      // Formats without a paired kernel (or TOBU_FNX_IQ_PAIR=0): the dual
      // gate/up projection runs on the 16/48-row map at offset 0, and the
      // down pass reads the 128-row map that follows it in the same upload.
      append(routed_tile_rows_);
      routed_n_tiles_ = n_tiles;
      routed_wide_offset_ = n_tiles;
      append(128);
      routed_wide_tiles_ = n_tiles - routed_wide_offset_;
    }
  } else {
    append(routed_tile_rows_);
    routed_n_tiles_ = n_tiles;
  }
  routed_tile_cols_ = fniq_mmq_routed_tile_cols_for_counts(
      counts_host_, static_cast<int>(c.num_experts));
  return n_tiles == 0 || Check(hipMemcpyAsync(s_.routed_tiles, tiles_host_,
                                              n_tiles * sizeof(std::int32_t),
                                              hipMemcpyHostToDevice, stream_),
                               "routed tile map upload", error_msg);
}

bool Executor::Experts(const DeviceTensor& w, const float* x,
                       const std::int32_t* ids, float* out,
                       std::uint32_t n_rows, std::uint32_t n_used,
                       std::uint32_t n_tokens, std::string* error_msg) const {
  const int M = static_cast<int>(w.rows);
  const int K = static_cast<int>(w.cols);
  const int E = static_cast<int>(w.experts);
  const int T = static_cast<int>(n_rows);
  const int U = static_cast<int>(n_used);
  // The vector entries loop over column chunks, so the decode-time down
  // projection (top-k rows, one expert each) stays on them as well.
  // Verification keeps the same quantization and reduction as single-token
  // decoding even when top-k expansion produces more than 32 slot rows.
  const bool tiled =
      (prefill_phase || n_rows > 4 * kVecBatch) && MatrixRows(n_tokens);
  if (tiled) {
    RoutedHints(w, n_tokens);
  }
  int rc = -1;
  if (!tiled) {
    rc = fniq_mmq_moe_vec(static_cast<int>(w.type), w.data, x, ids, out, M, K, T,
                         E, U, stream_);
  } else {
    switch (w.type) {
      case GgmlType::kQ4_K:
        rc = fniq_mmq_q4_K_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ5_K:
        rc = fniq_mmq_q5_K_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ6_K:
        rc = fniq_mmq_q6_K_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ5_1:
        rc = fniq_mmq_q5_1_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ8_0:
        rc = fniq_mmq_q8_0_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kIQ3_S:
        rc = fniq_mmq_iq3_s_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kIQ4_NL:
        rc =
            fniq_mmq_iq4_nl_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kIQ4_XS:
        rc =
            fniq_mmq_iq4_xs_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kIQ3_XXS:
        rc =
            fniq_mmq_iq3_xxs_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kIQ2_S:
        rc =
            fniq_mmq_iq2_s_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ5_0:
        rc =
            fniq_mmq_q5_0_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case kGgmlQ2_0:
        rc =
            fniq_mmq_q2_0_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      default:
        break;
    }
  }
  if (rc != 0) {
    AssignError(error_msg, "expert GEMM failed");
    return false;
  }
  return true;
}

bool Executor::GatedExperts(const DeviceTensor& a, const DeviceTensor& b,
                            const float* x, const std::int32_t* ids, float* out,
                            std::uint32_t n_tokens, std::uint32_t n_used,
                            std::string* error_msg) const {
  const bool same_shape = a.type == b.type && a.rows == b.rows &&
                          a.cols == b.cols && a.experts == b.experts;
  if (!MatrixRows(n_tokens) && n_used <= 32 && same_shape &&
      (a.type == GgmlType::kQ4_K || a.type == GgmlType::kQ5_K ||
       a.type == GgmlType::kQ8_0 || a.type == GgmlType::kIQ3_S ||
       a.type == GgmlType::kIQ4_NL || a.type == GgmlType::kIQ4_XS ||
       a.type == GgmlType::kIQ3_XXS || a.type == GgmlType::kIQ2_S)) {
    // The shared expert quantized the same rows (or their producer did).
    const void* ready = ReadyQ8(x, n_tokens, a.cols);
    if ((ready != nullptr
             ? fniq_mmq_moe_gated_vec_preq(
                   static_cast<int>(a.type), a.data, b.data, ready, ids, out,
                   static_cast<int>(a.rows), static_cast<int>(a.cols),
                   static_cast<int>(n_tokens), static_cast<int>(a.experts),
                   static_cast<int>(n_used), stream_)
             : fniq_mmq_moe_gated_vec(
                   static_cast<int>(a.type), a.data, b.data, x, ids, out,
                   static_cast<int>(a.rows), static_cast<int>(a.cols),
                   static_cast<int>(n_tokens), static_cast<int>(a.experts),
                   static_cast<int>(n_used), stream_)) != 0) {
      AssignError(error_msg, "gated expert vector projection failed");
      return false;
    }
    return true;
  }
  if (!ExpertMatrixRows(n_tokens) && same_shape) {
    if (fniq_mmq_moe_vec(static_cast<int>(a.type), a.data, x, ids, out,
                        static_cast<int>(a.rows), static_cast<int>(a.cols),
                        static_cast<int>(n_tokens), static_cast<int>(a.experts),
                        static_cast<int>(n_used), stream_, b.data,
                        s_.up_e) != 0) {
      AssignError(error_msg, "expert vector pair GEMM failed");
      return false;
    }
  } else if (same_shape && a.type == GgmlType::kQ4_K) {
    // The wide Q4_K path shares its gather and tiled quantization as well.
    RoutedHints(a, n_tokens);
    if (fniq_mmq_q4_K_moe_pair_unique(
            a.data, b.data, x, ids, out, s_.up_e, static_cast<int>(a.rows),
            static_cast<int>(a.cols), static_cast<int>(n_tokens),
            static_cast<int>(a.experts), static_cast<int>(n_used),
            stream_) != 0) {
      AssignError(error_msg, "expert pair GEMM failed");
      return false;
    }
  } else if (!Experts(a, x, ids, out, n_tokens, n_used, n_tokens, error_msg) ||
             !Experts(b, x, ids, s_.up_e, n_tokens, n_used, n_tokens,
                      error_msg)) {
    return false;
  }
  Swiglu(out, s_.up_e, static_cast<std::size_t>(n_tokens) * n_used * a.rows,
         stream_);
  return true;
}

namespace {

/// A mixer's F32 inject weights, which its combine can apply (see Combine).
const float* InjectWeights(const DeviceMixer& m) {
  return !m.inject.empty() && m.inject.type == GgmlType::kF32 ? m.inject.f32()
                                                              : nullptr;
}

}  // namespace

bool Executor::FusedMixer(const DeviceMixer& m, std::uint32_t n_tokens) const {
  // Model geometry and Q8_0 projections only: a mixer in another format
  // keeps the separate kernels.
  const Config& c = config();
  const bool hc_shape = (c.hidden_size == 2560 && c.hc_low_rank == 320) ||
                        (c.hidden_size == 2048 && c.hc_low_rank == 256);
  return hc_fused_state_ != nullptr && !MatrixRows(n_tokens) &&
         n_tokens <= kVecBatch && c.hc_count == 4 && hc_shape &&
         m.down.type == GgmlType::kQ8_0 && m.down.rows == c.hc_low_rank &&
         m.down.cols == c.HcDim() && m.up.type == GgmlType::kQ8_0 &&
         m.up.rows == c.HcDim() && m.up.cols == c.hc_low_rank;
}

void Executor::Combine(float* res, const float* gamma, std::uint32_t n_tokens,
                       const float* inject_w, const DeviceMixer* next) const {
  const Config& c = config();
  inject_fused_ = nullptr;
  // Wide batches hand the next mixer an F16 norm for its epilogue and the
  // same norm quantized into the tiled Q8 layout for its W8A8 down
  // projection: half the bytes for the combine and the epilogue, and no
  // separate activation pass for the projection. The next mixer may only
  // take this route when both of its projections are Q8_0: the F16 route
  // skips the F32 norm the generic Dense() path reads, and W8A8Gemm would
  // misread K-quant (or Q4_K sidecar) blocks as int8 rows.
  const bool next_w8_ok =
      next == nullptr || (next->down.type == GgmlType::kQ8_0 &&
                          next->up.type == GgmlType::kQ8_0);
  xn_half_ =
      wide_mixer_ && MatrixRows(n_tokens) && gamma != nullptr && next_w8_ok;
  xn_q8_ready_ = {};  // s_.xn is rewritten (or left stale) below
  // The next mixer's inject pass reads only the F16 norm written here.
  const float* fused_inject = xn_half_ && n_tokens >= 96 ? inject_w : nullptr;
  const bool defer = defer_residual_;
  defer_residual_ = false;
  const bool deferred = res_deferred_;
  res_deferred_ = false;
  const bool moe_vec = moe_vec_pending_;
  moe_vec_pending_ = false;
  const auto sync_res_f32 = [&] {
    if (res_bf16_active_ && res == s_.res && s_.res_bf16 != nullptr) {
      CastBf16ToF32(s_.res_bf16, s_.res,
                    std::size_t{res_bf16_rows_} * c.HcDim(), stream_);
      res_bf16_active_ = false;
    }
  };
  if (moe_pending_) {
    // The MoE epilogue was deferred to this combine (see Moe), and with it
    // the previous combine's residual update when that was deferred too.
    moe_pending_ = false;
    const auto* down = reinterpret_cast<const __half*>(s_.down_e);
    const float* fused_w = deferred ? fused_inject : nullptr;
    const bool use_bf16 =
        res_bf16_active_ && res == s_.res && s_.res_bf16 != nullptr;
    if (wide_mixer_ && next_w8_ok && MatrixRows(n_tokens) &&
        HcCombineMoeF16(
            res, down, s_.weights, s_.shexp_out, s_.router + c.num_experts,
            c.num_experts + 1, c.num_experts_used, s_.inject, inject_parts_,
            gamma, s_.xn_half, s_.xn_q8t, n_tokens, c.hidden_size, c.hc_count,
            c.rms_eps, stream_, deferred ? s_.block_out : nullptr,
            deferred ? s_.hc_defer_w : nullptr, s_.inject, fused_w,
            use_bf16 ? s_.res_bf16 : nullptr)) {
      inject_fused_ = fused_w;
      return;
    }
    sync_res_f32();
    if (deferred) {
      HcApplyDeferred(res, s_.block_out, s_.hc_defer_w, n_tokens, c.hidden_size,
                      stream_);
    }
    MoeEpilogueVec4F16(down, s_.weights, s_.shexp_out,
                       s_.router + c.num_experts, c.num_experts + 1,
                       s_.block_out, n_tokens, c.num_experts_used,
                       c.hidden_size, stream_);
  }
  if (deferred) {
    // Only a fused MoE combine follows a deferring one; settle the update
    // before anything else reads the residual.
    sync_res_f32();
    HcApplyDeferred(res, s_.block_out, s_.hc_defer_w, n_tokens, c.hidden_size,
                    stream_);
  }
  if (xn_half_) {
    // The FFN combine that follows rereads this block output (42 MB at
    // 4,096 tokens) instead of this combine writing the residual and the
    // next reading it back (168 MB each).
    const bool defer_now = defer && c.hc_count == 4;
    const bool use_bf16 = res_bf16_active_ && res == s_.res &&
                          s_.res_bf16 != nullptr && defer_now &&
                          fused_inject != nullptr && gamma != nullptr &&
                          c.hidden_size <= 2048;
    if (!use_bf16)
      sync_res_f32();
    res_deferred_ =
        HcCombineF16(res, s_.block_out, s_.inject, inject_parts_, gamma,
                     s_.xn_half, s_.xn_q8t, n_tokens, c.hidden_size, c.hc_count,
                     c.rms_eps, stream_, defer_now ? s_.hc_defer_w : nullptr,
                     s_.inject, defer_now ? fused_inject : nullptr,
                     use_bf16 ? s_.res_bf16 : nullptr);
    if (res_deferred_)
      inject_fused_ = fused_inject;
    return;
  }
  sync_res_f32();
  // A decode batch's next mixer quantizes xn for its down projection: the
  // combine writes those rows as well, or joins that mixer's single launch.
  if (next != nullptr && gamma != nullptr && FusedMixer(*next, n_tokens)) {
    pending_combine_ = {next,         res,        gamma,
                        s_.block_out, s_.inject,  inject_parts_,
                        s_.xn,        s_.xn_q8_1, n_tokens,
                        moe_vec};
    xn_q8_ready_ = {s_.xn, s_.xn_q8_1, n_tokens, c.HcDim()};
    return;
  }
  if (moe_vec) {
    MoeEpilogue(s_.down_e, s_.weights, s_.shexp_out, s_.router + c.num_experts,
                c.num_experts + 1, s_.block_out, n_tokens, c.num_experts_used,
                c.hidden_size, stream_);
  }
  if (!MatrixRows(n_tokens) && UnpaddedQ8(c.HcDim()) &&
      HcCombineQ8_1(res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn,
                    s_.xn_q8_1, n_tokens, c.hidden_size, c.hc_count, c.rms_eps,
                    stream_)) {
    xn_q8_ready_ = {s_.xn, s_.xn_q8_1, n_tokens, c.HcDim()};
    return;
  }
  HcCombine(res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn, n_tokens,
            c.hidden_size, c.hc_count, c.rms_eps, stream_);
}

bool Executor::HcMix(const DeviceMixer& m, const float* res, bool normed,
                     float* mixed, float* inject, std::uint32_t n_tokens,
                     std::string* error_msg, bool half_only,
                     bool no_f32) const {
  const Config& c = config();
  mixed_q8_ready_ = {};  // `mixed` is rewritten below
  if (pending_combine_.mixer != nullptr) {
    const PendingCombine p = pending_combine_;
    pending_combine_ = {};
    const bool fused_inject = inject != nullptr && !m.inject.empty() &&
                              m.inject.type == GgmlType::kF32;
    if (normed && p.mixer == &m && p.res == res && p.n == n_tokens &&
        !half_only && !no_f32) {
      // The combine, both projections, SiLU and the epilogue in one launch,
      // with the outputs and producer-written Q8_1 rows of the kernels below.
      HcFusedMix mix{
          m.down.data,
          m.up.data,
          p.res,
          p.block_out,
          p.inject,
          p.inject_parts,
          p.gamma,
          p.xn,
          p.xn_q8,
          s_.lo,
          s_.lo_q8_1,
          static_cast<std::uint32_t>(
              fniq_mmq_q8_1_bytes(1, static_cast<int>(c.hc_low_rank)) / 36 * 32),
          fused_inject ? m.inject.f32() : nullptr,
          mixed,
          s_.mixed_q8_1,
          fused_inject ? inject : nullptr,
          c.hidden_size,
          c.hc_count,
          c.hc_low_rank,
          c.rms_eps,
          1.0F / static_cast<float>(c.hc_count)};
      if (p.moe) {
        mix.moe_out = s_.down_e;
        mix.moe_weights = s_.weights;
        mix.moe_shared = s_.shexp_out;
        mix.moe_gate = s_.router + c.num_experts;
        mix.moe_gate_stride = c.num_experts + 1;
        mix.moe_k = c.num_experts_used;
        mix.moe_block_out = s_.block_out;
      }
      if (!HcMixQ8Fused(hc_fused_state_, mix, n_tokens, stream_)) {
        AssignError(error_msg, "fused HC mixer failed");
        return false;
      }
      inject_fused_ = nullptr;
      q8t_src_ = nullptr;
      half_src_ = nullptr;
      mixed_q8_ready_ = {mixed, s_.mixed_q8_1, n_tokens, c.hidden_size};
      inject_parts_ = fused_inject ? HcInjectParts(c.hidden_size) : 1;
      return inject == nullptr || m.inject.empty() || fused_inject ||
             Dense(m.inject, s_.xn, inject, n_tokens, error_msg);
    }
    // Another mixer follows after all: run the combine Combine left.
    if (p.moe) {
      MoeEpilogue(s_.down_e, s_.weights, s_.shexp_out,
                  s_.router + c.num_experts, c.num_experts + 1, s_.block_out,
                  p.n, c.num_experts_used, c.hidden_size, stream_);
    }
    HcCombineQ8_1(p.res, p.block_out, p.inject, p.inject_parts, p.gamma, p.xn,
                  p.xn_q8, p.n, c.hidden_size, c.hc_count, c.rms_eps, stream_);
  }
  // Without `normed` this mixer's grouped norm of res is computed here (F32);
  // otherwise the previous combine produced it, as F16 plus tiled Q8 on the
  // wide route or as F32 in s_.xn (with its Q8_1 rows on a decode batch).
  if (!normed) {
    xn_half_ = false;
    xn_q8_ready_ = {};
    RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                c.rms_eps, stream_);
  }
  const bool extras = n_tokens <= options_.max_batch &&
                      c.hidden_size <= model_->max_half_cols();
  const bool hc_shape = (c.hidden_size == 2560 && c.hc_low_rank == 320) ||
                        (c.hidden_size == 2048 && c.hc_low_rank == 256);
  const bool fused_projection =
      xn_half_ && n_tokens >= 96 && extras && c.hc_count == 4 && hc_shape &&
      m.up.type == GgmlType::kQ8_0 && m.up.rows == c.HcDim() &&
      m.up.cols == c.hc_low_rank;
  if (fused_projection) {
    // The up projection writes x_half; keep its input in the gate buffer.
    if (!HcDownF16Gemm(m.down.data, s_.xn_q8t,
                       reinterpret_cast<__half*>(s_.hc_gate), n_tokens,
                       stream_, c.hc_low_rank, c.HcDim())) {
      AssignError(error_msg, "fused HC down projection failed");
      return false;
    }
  } else {
    if (xn_half_) {
      if (!W8A8Gemm(m.down.data, s_.xn_q8t, s_.lo, n_tokens, m.down.rows,
                    m.down.cols, stream_)) {
        AssignError(error_msg, "W8A8 mixer down projection failed");
        return false;
      }
    } else if (!Dense(m.down, s_.xn, s_.lo, n_tokens, error_msg)) {
      return false;
    }
    const float scale = 1.0F / static_cast<float>(c.hc_count);
    const std::uint32_t lo_q8_cols = static_cast<std::uint32_t>(
        fniq_mmq_q8_1_bytes(1, static_cast<int>(c.hc_low_rank)) / 36 * 32);
    if (!MatrixRows(n_tokens) && m.up.type == GgmlType::kQ8_0 &&
        m.up.cols == c.hc_low_rank &&
        SiluScaleQ8_1(s_.lo, scale, n_tokens, c.hc_low_rank, lo_q8_cols,
                      s_.lo_q8_1, stream_)) {
      const Q8Input lo{s_.lo, s_.lo_q8_1, n_tokens, c.hc_low_rank};
      if (!Dense(m.up, lo, s_.hc_gate, error_msg)) {
        return false;
      }
    } else {
      SiluScale(s_.lo, scale,
                static_cast<std::size_t>(n_tokens) * c.hc_low_rank, stream_);
      if (!Dense(m.up, s_.lo, s_.hc_gate, n_tokens, error_msg)) {
        return false;
      }
    }
  }
  const bool fused_inject =
      inject != nullptr && !m.inject.empty() && m.inject.type == GgmlType::kF32;
  // The previous combine already wrote these partials from the same norm.
  const bool inject_done = fused_inject && inject == s_.inject &&
                           inject_fused_ != nullptr &&
                           inject_fused_ == m.inject.f32();
  inject_fused_ = nullptr;
  // A separate inject projection (BF16 or F16 rows) narrows its own input
  // into the cached half buffer. Keep the full mixed row available for the
  // projections that follow in that case: they narrow it again.
  const bool separate_inject =
      inject != nullptr && !m.inject.empty() && !fused_inject;
  half_only = half_only && !separate_inject;
  no_f32 = no_f32 && !separate_inject;
  const float* xn = s_.xn;
  const bool vectorized =
      xn_half_ ||
      (MatrixRows(n_tokens) && c.hc_count == 4 && c.hidden_size % 4 == 0);
  // `mixed` is being rewritten: whatever the input caches held of it is
  // stale. The wide F16 route also emits the F16 and tiled Q8 copies the
  // projections that follow read.
  q8t_src_ = nullptr;
  half_src_ = nullptr;
  if (xn_half_) {
    if (fused_projection) {
      if (!HcMixF16Gemm(m.up.data, reinterpret_cast<const __half*>(s_.hc_gate),
                        s_.xn_half,
                        fused_inject && !inject_done ? m.inject.f32() : nullptr,
                        half_only || no_f32 ? nullptr : mixed,
                        static_cast<__half*>(s_.x_half),
                        half_only ? nullptr : s_.x_q8t, inject, n_tokens,
                        c.hidden_size, c.hc_low_rank, stream_)) {
        AssignError(error_msg, "fused HC projection failed");
        return false;
      }
    } else {
      HcMixEpilogueVec4F16(s_.xn_half, s_.hc_gate,
                           fused_inject ? m.inject.f32() : nullptr, mixed,
                           extras ? static_cast<__half*>(s_.x_half) : nullptr,
                           extras ? s_.x_q8t : nullptr, inject, n_tokens,
                           c.hidden_size, stream_);
    }
    if (extras) {
      half_src_ = mixed;
      half_rows_ = n_tokens;
      half_cols_ = c.hidden_size;
      half_bf16_ = false;
      if (!half_only || !fused_projection) {
        q8t_src_ = mixed;
        q8t_rows_ = n_tokens;
        q8t_cols_ = c.hidden_size;
      }
    }
  } else if (vectorized) {
    HcMixEpilogueVec4(xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                      mixed, inject, n_tokens, c.hidden_size, c.hc_count,
                      stream_);
  } else {
    // A decode batch's projections of `mixed` share its Q8_1 rows, which
    // the epilogue writes as it stores them.
    const bool q8 = !MatrixRows(n_tokens) && UnpaddedQ8(c.hidden_size);
    HcMixEpilogue(xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                  mixed, inject, n_tokens, c.hidden_size, c.hc_count, stream_,
                  q8 ? s_.mixed_q8_1 : nullptr);
    if (q8) {
      mixed_q8_ready_ = {mixed, s_.mixed_q8_1, n_tokens, c.hidden_size};
    }
  }
  inject_parts_ = fused_inject ? (vectorized ? HcInjectPartsVec4(c.hidden_size)
                                             : HcInjectParts(c.hidden_size))
                               : 1;
  if (separate_inject) {
    // A quantized inject projection (the draft block's) reads an F32 norm;
    // on the wide route the combine only produced F16, so norm again.
    if (xn_half_) {
      xn_q8_ready_ = {};
      RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                  c.rms_eps, stream_);
    }
    if (!Dense(m.inject, xn, inject, n_tokens, error_msg)) {
      return false;
    }
  }
  return true;
}

bool Executor::PleFetch(Session& session, std::span<const std::int32_t> tokens,
                        bool speculative, std::string* error_msg) const {
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  if (ple_gpu_table_ != nullptr) {
    if (speculative) {
      for (std::uint32_t i = 0; i < n; ++i) {
        HashNgramRows(c, session.ngram_, tokens.subspan(i, 1),
                      std::span<std::uint32_t>(
                          ple_rows_host_ + i * c.ple_heads, c.ple_heads));
        if (i + 1 < n) {
          session.ngram_snapshots_[i] = session.ngram_;
        }
      }
    } else {
      HashNgramRows(c, session.ngram_, tokens,
                    std::span<std::uint32_t>(ple_rows_host_, n * c.ple_heads));
    }
    NgramTable::CountGpuGather(static_cast<std::size_t>(n) * c.ple_heads,
                               &session.ngram_counters_);
    ple_pending_ = false;
    return true;
  }
  if (ple_pending_ && !WaitPle(error_msg)) {
    return false;
  }
  if ((prefetch_.pending || prefetch_.ready) && !speculative &&
      session.ngram_ == prefetch_.before) {
    // A cache checkpoint or another step budget can end this chunk before
    // or after the hinted one. Rows are per token, so a common prefix still
    // serves every token both cover.
    const auto shared = static_cast<std::size_t>(
        std::ranges::mismatch(tokens, prefetch_.tokens).in1 - tokens.begin());
    if (shared == tokens.size() || shared == prefetch_.tokens.size()) {
      prefetch_.claimed = shared;
      ple_pending_ = true;
      if (shared == prefetch_.tokens.size()) {
        session.ngram_ = prefetch_.after;
      } else {
        HashNgramRows(
            c, session.ngram_, tokens,
            std::span<std::uint32_t>(host_rows_.data(), n * c.ple_heads));
      }
      if (shared == tokens.size())
        return true;
      // Only one table read runs at a time: finish the prefetch, which had a
      // whole chunk to complete, then read the rows past it.
      FinishPrefetch();
      const auto rest = tokens.subspan(shared);
      const auto rows = rest.size() * c.ple_heads;
      HashNgramRows(c, session.ngram_, rest,
                    std::span<std::uint32_t>(host_rows_.data(), rows));
      const NgramGatherOwner owner{rows, &session.ngram_counters_};
      prefetch_.tail = ngram_->StartRead(
          std::span<const std::uint32_t>(host_rows_.data(), rows),
          std::span<float>(host_emb_ + shared * c.PleEmbeddingDim(),
                           rest.size() * c.PleEmbeddingDim()),
          std::span(&owner, 1));
      if (!prefetch_.tail) {
        prefetch_.claimed = 0;
        prefetch_.ready = false;
        ple_pending_ = false;
        AssignError(error_msg, "n-gram table read could not start");
      }
      return prefetch_.tail;
    }
  }
  FinishPrefetch();
  // Only proper prefixes need snapshots; the full batch keeps its live state.
  if (speculative) {
    for (std::uint32_t i = 0; i < n; ++i) {
      HashNgramRows(c, session.ngram_, tokens.subspan(i, 1),
                    std::span<std::uint32_t>(
                        host_rows_.data() + i * c.ple_heads, c.ple_heads));
      if (i + 1 < n) {
        session.ngram_snapshots_[i] = session.ngram_;
      }
    }
  } else {
    HashNgramRows(c, session.ngram_, tokens,
                  std::span<std::uint32_t>(host_rows_.data(), n * c.ple_heads));
  }
  const NgramGatherOwner owner{n * c.ple_heads, &session.ngram_counters_};
  ple_pending_ = ngram_->StartRead(
      std::span<const std::uint32_t>(host_rows_.data(), n * c.ple_heads),
      std::span<float>(host_emb_,
                       static_cast<std::size_t>(n) * c.PleEmbeddingDim()),
      std::span(&owner, 1));
  if (!ple_pending_) {
    AssignError(error_msg, "n-gram table read could not start");
  }
  return ple_pending_;
}

bool Executor::WaitPle(std::string* error_msg) const {
  bool ok = ple_pending_;
  if (ok && prefetch_.claimed != 0) {
    FinishPrefetch();
    ok = prefetch_.ready;
    if (ok) {
      std::copy_n(prefetch_.rows.data(),
                  prefetch_.claimed * config().PleEmbeddingDim(), host_emb_);
    }
    if (prefetch_.tail)
      ok = ngram_->WaitRead() && ok;
    prefetch_.ready = false;
    prefetch_.claimed = 0;
    prefetch_.tail = false;
  } else if (ok) {
    ok = ngram_->WaitRead();
  }
  ple_pending_ = false;
  if (!ok) {
    AssignError(error_msg, "n-gram table read failed");
  }
  return ok;
}

void Executor::PrefetchPle(const Session& session,
                           std::span<const std::int32_t> next) const {
  const Config& c = config();
  if (ple_pending_ || prefetch_.pending || next.empty() ||
      next.size() > options_.max_batch) {
    return;
  }
  // Hashed from the history after this batch, which PleFetch already
  // advanced; the session keeps it until the next batch claims the rows.
  prefetch_.ready = false;
  prefetch_.before = session.ngram_;
  prefetch_.after = session.ngram_;
  const std::span<std::uint32_t> rows(host_rows_.data(),
                                      next.size() * c.ple_heads);
  HashNgramRows(c, prefetch_.after, next, rows);
  prefetch_.tokens.assign(next.begin(), next.end());
  const std::size_t count = next.size() * c.PleEmbeddingDim();
  if (prefetch_.rows.size() < count) {
    prefetch_.rows.resize(count);
  }
  const NgramGatherOwner owner{rows.size(), &session.ngram_counters_};
  prefetch_.pending =
      ngram_->StartRead(rows, std::span<float>(prefetch_.rows.data(), count),
                        std::span(&owner, 1));
}

void Executor::FinishPrefetch() const {
  if (prefetch_.pending) {
    prefetch_.ready = ngram_->WaitRead();
    prefetch_.pending = false;
  }
}

bool Executor::Ple(const DeviceLayer& l, Session& session, std::uint32_t n,
                   float* res, bool speculative, std::string* error_msg,
                   bool embeddings_ready,
                   std::span<PrefillCheckpoint* const> checkpoints) const {
  const Config& c = config();
  if (ple_gpu_table_ != nullptr) {
    if (!embeddings_ready) {
      PleGather(ple_gpu_table_, ple_gpu_type_, ple_rows_dev_, s_.ple_emb,
                n * c.ple_heads, c.ple_head_dim, stream_);
    }
  } else {
    if (!embeddings_ready && !WaitPle(error_msg)) {
      return false;
    }
    if (!embeddings_ready && !prefetch_next_.empty()) {
      PrefetchPle(session, prefetch_next_);
      prefetch_next_ = {};
    }
  }
  const std::uint32_t hc_dim = c.HcDim();
  Q8Input emb;
  if (!Quantize(s_.ple_emb, n, c.PleEmbeddingDim(), &emb, error_msg) ||
      !Dense(l.ple_key, emb, s_.ple_key, error_msg) ||
      !Dense(l.ple_value, emb, s_.ple_value, error_msg)) {
    return false;
  }
  RmsNormRows(s_.ple_key, l.ple_norm_key.f32(), s_.ple_key, n, hc_dim,
              c.hc_count, c.rms_eps, stream_);
  RmsNormRows(res, l.ple_norm_query.f32(), s_.ple_query, n, hc_dim, c.hc_count,
              c.rms_eps, stream_);
  PleGate(s_.ple_key, s_.ple_query, s_.ple_value, s_.ple_gated, n,
          c.hidden_size, c.hc_count, stream_);
  RmsNormRows(s_.ple_gated, l.ple_norm_conv.f32(), s_.ple_norm, n, hc_dim,
              c.hc_count, c.rms_eps, stream_);
  for (const auto* checkpoint : checkpoints)
    HistoryPrefix(s_.ple_norm, hc_dim, session.ple_history_,
                  checkpoint->state->ple_history_, checkpoint->tokens, hc_dim,
                  c.PleConvHistory(), stream_);
  PleConv(s_.ple_norm, l.ple_conv1d.f32(), session.ple_history_,
          s_.ple_history_scratch, s_.ple_conv,
          speculative ? session.ple_snapshots_ : RollbackRows{}, n, hc_dim,
          c.ple_conv_kernel, c.ple_ngram_size, stream_);
  PleInject(res, s_.ple_gated, s_.ple_conv,
            static_cast<std::size_t>(n) * hc_dim, stream_);
  return true;
}

bool Executor::LinearAttention(const DeviceLayer& l, Session::LinearState& s,
                               const float* x, float* out,
                               std::uint32_t n_tokens, bool speculative,
                               std::string* error_msg, bool projections_ready,
                               bool project_output,
                               GdnCheckpoint checkpoint) const {
  const Config& c = config();
  const std::uint32_t channels = c.SsmConvChannels();
  const float* qkv = s_.qkv;
  const float* z = s_.z;
  std::uint32_t qkv_stride = channels;
  std::uint32_t z_stride = c.SsmValueDim();
  bool convolved = false;
  hipEvent_t z_ready = nullptr;
  // Until GatedDeltaNet queues its wait for the Z rows, every exit orders
  // the main stream after them: the side stream still writes s_.qkvz.
  struct ZJoin {
    hipStream_t stream;
    hipEvent_t event = nullptr;
    ~ZJoin() {
      if (event != nullptr)
        (void)hipStreamWaitEvent(stream, event, 0);
    }
  } z_join{stream_};
  if (!l.ssm_in.empty()) {
    // Wide prefill convolves QKV in the projection's LDS tile. The raw
    // boundary rows remain available for the rolling history update.
    if (!projections_ready && !speculative && WidePrefill(n_tokens) &&
        n_tokens <= options_.max_batch && DenseF16Route(l.ssm_in, n_tokens)) {
      PrepareHalfInput(x, n_tokens, l.ssm_in.cols);
      // The Z rows feed only the output norm: the side stream computes them
      // beside the convolution boundary, the alpha/beta GEMM and the
      // recurrence; the epilogue waits for them before it reads z. With the
      // shared-expert overlap on ROCm 10.1: pp512 1,287 -> 1,330 tok/s,
      // pp2048 and pp4096 within 1 %.
      convolved = DenseF16SsmGemm(
          l.ssm_in.data, static_cast<const __half*>(s_.x_half),
          l.ssm_conv1d.f32(), s.conv_state, s_.qkvz, s_.conv_scratch, n_tokens,
          l.ssm_in.rows, l.ssm_in.cols, channels, c.ssm_conv_kernel, stream_,
          [&] {
            PassCheckpoints rows;
            rows.count = checkpoint.count;
            for (std::uint32_t i = 0; i < checkpoint.count; ++i)
              rows.tokens[i] = checkpoint.tokens[i];
            return rows;
          }(),
          side_stream_, side_start_, static_cast<WeightType>(l.ssm_in.type));
      if (convolved) {
        if (!Check(hipEventRecord(side_done_, side_stream_), "side stream join",
                   error_msg)) {
          (void)hipStreamSynchronize(side_stream_);
          return false;
        }
        z_ready = side_done_;
        z_join.event = side_done_;
      }
    }
    if (!projections_ready && !convolved &&
        !Dense(l.ssm_in, x, s_.qkvz, n_tokens, error_msg)) {
      return false;
    }
    qkv = s_.qkvz;
    z = s_.qkvz + channels;
    qkv_stride = z_stride = l.ssm_in.rows;
  } else if (!projections_ready) {
    Q8Input xq;
    if (!Quantize(x, n_tokens, c.hidden_size, &xq, error_msg) ||
        !Dense(l.ssm_qkv, xq, s_.qkv, error_msg) ||
        !Dense(l.ssm_gate, xq, s_.z, error_msg)) {
      return false;
    }
  }
  // Keep the same activation precision across prefill chunk boundaries.
  // The F16 epilogue reuses the F32 output allocation. Switching this
  // projection to Q8 for a short tail changes every subsequent layer.
  const bool tiled = hc_cur_ == nullptr && MatrixRows(n_tokens) &&
                     l.ssm_out.type == GgmlType::kQ8_0 &&
                     n_tokens <= options_.max_batch;
  const bool half_output =
      tiled && ((l.ssm_out.rows == 2560 && l.ssm_out.cols == 6144) ||
                (l.ssm_out.rows == 2048 && l.ssm_out.cols == 4096));
  static const bool gdn_fused_env = [] {
    const char* e = std::getenv("TOBU_FNX_GDN_FUSED");
    return e == nullptr || e[0] != '0';
  }();
  // Gate strictly on decode predicate (!prefill_phase && !MatrixRows) and full
  // GdnDecodeFusedKernel architecture/shape constraints so 1-8 token prefill
  // tails stay on the exact F16 Dense path and incompatible shapes fall back.
  const bool use_gdn_fused =
      gdn_fused_env && IsWave32Device() && !prefill_phase &&
      !MatrixRows(n_tokens) && n_tokens <= kVecBatch && hc_cur_ == nullptr &&
      !convolved && !tiled && !half_output && checkpoint.count == 0 &&
      z_ready == nullptr && c.ssm_head_dim == 128 && c.ssm_conv_kernel == 4 &&
      c.ssm_num_v_heads <= 64 && c.SsmConvChannels() % 256 == 0;
  GdnAlphaBeta alpha_beta{};
  const bool fuse_ab =
      use_gdn_fused && !projections_ready && l.ssm_alpha_beta.data != nullptr &&
      x != nullptr &&
      (l.ssm_alpha_beta.type == GgmlType::kF32 ||
       l.ssm_alpha_beta.type == GgmlType::kF16 ||
       l.ssm_alpha_beta.type == GgmlType::kBF16) &&
      l.ssm_alpha_beta.cols % (32 * 4 * 4) == 0 &&
      ((reinterpret_cast<std::uintptr_t>(l.ssm_alpha_beta.data) |
        reinterpret_cast<std::uintptr_t>(x)) &
       15u) == 0;
  if (fuse_ab) {
    alpha_beta = {l.ssm_alpha_beta.data, SmallType(l.ssm_alpha_beta.type), x,
                  s_.alpha_beta, l.ssm_alpha_beta.cols};
  } else if (!projections_ready &&
             !Dense(l.ssm_alpha_beta, x, s_.alpha_beta, n_tokens, error_msg)) {
    return false;
  }
  if (project_output)
    Prefetch(n_tokens, &l.hc_ffn.down, std::size_t{4} << 20, &l.ssm_out,
             std::size_t{12} << 20);
  auto* out_half =
      half_output ? reinterpret_cast<__half*>(s_.gdn_out) : nullptr;
  // Shift successive rows off the 12 KiB pitch while retaining every half.
  // The existing F32 scratch has room for these slightly padded F16 rows.
  const std::uint32_t half_stride =
      half_output && n_tokens >= 1024 ? l.ssm_out.cols + 32 : 0;
  // A decode batch's output projection reads the epilogue's Q8_1 rows (also for LoRA layers: GdnEpilogue writes both F32 out & Q8_1!).
  const std::uint32_t value_dim = c.SsmValueDim();
  const bool out_q8_1 = (project_output || hc_cur_ != nullptr) && !tiled &&
                        !MatrixRows(n_tokens) && c.ssm_head_dim == 128 &&
                        (l.ssm_out.type == GgmlType::kQ8_0 ||
                         l.ssm_out.type == GgmlType::kQ6_K) &&
                        l.ssm_out.cols == value_dim && UnpaddedQ8(value_dim);
  if (!GatedDeltaNet(qkv, qkv_stride, z, z_stride, s_.alpha_beta,
                     l.ssm_conv1d.f32(), l.ssm_a.f32(), l.ssm_dt.f32(),
                     l.ssm_norm.f32(), s.conv_state, s_.conv_scratch, s_.qn,
                     s_.kn, s_.gdn_raw, s.state, s_.gdn_out,
                     tiled && !half_output ? s_.x_q8t : nullptr,
                     speculative ? s.state_snapshots : RollbackRows{},
                     speculative ? s.conv_snapshots : RollbackRows{}, n_tokens,
                     c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim,
                     c.ssm_conv_kernel, MatrixRows(n_tokens) && !speculative,
                     convolved, c.rms_eps, stream_, out_half, checkpoint,
                     half_stride, out_q8_1 ? s_.gdn_q8_1 : nullptr, z_ready,
                     use_gdn_fused ? gdn_fused_state_ : nullptr, alpha_beta,
                     use_gdn_fused ? PendingFor(s) : GdnPending{})) {
    AssignError(error_msg, "DeltaNet launch failed");
    return false;
  }
  z_join.event = nullptr;  // GatedDeltaNet waited for the Z rows
  if (!project_output) {
    return true;
  }
  if (half_output) {
    if (!DenseF16Gemm(l.ssm_out.data, out_half, out, n_tokens, l.ssm_out.rows,
                      l.ssm_out.cols, stream_, half_stride)) {
      AssignError(error_msg, "SSM output F16 GEMM failed");
      return false;
    }
    return true;
  }
  if (tiled) {
    q8t_src_ = nullptr;
    if (!W8A8Gemm(l.ssm_out.data, s_.x_q8t, out, n_tokens, l.ssm_out.rows,
                  l.ssm_out.cols, stream_)) {
      AssignError(error_msg, "W8A8 GEMM failed");
      return false;
    }
    return true;
  }
  if (out_q8_1) {
    return Dense(l.ssm_out,
                 Q8Input{s_.gdn_out, s_.gdn_q8_1, n_tokens, value_dim}, out,
                 error_msg);
  }
  return Dense(l.ssm_out, s_.gdn_out, out, n_tokens, error_msg);
}

bool Executor::Attention(const DeviceLayer& l, Session::AttentionState& s,
                         const float* x, float* out, std::uint32_t n_tokens,
                         const std::uint32_t* pos,
                         const std::uint32_t* first_block,
                         std::uint32_t start_pos, std::uint32_t pool_grid,
                         std::uint32_t max_context, bool sparse,
                         std::string* error_msg, bool last_only,
                         bool projections_ready, bool project_output,
                         PassCheckpoints checkpoints) const {
  const Config& c = config();
  const std::uint32_t kv_row = c.AttentionKvDim();
  const std::uint32_t index_capacity =
      IndexerCapacity(c, options_.max_batch, max_context);
  bool prepared = false;
  if (!l.attn_qkv.empty()) {
    const bool attn_shape =
        (l.attn_qkv.rows == 13312 && l.attn_qkv.cols == 2560 &&
         c.num_heads == 24) ||
        (l.attn_qkv.rows == 9216 && l.attn_qkv.cols == 2048 &&
         c.num_heads == 16);
    const bool fused_projection =
        !projections_ready && WidePrefill(n_tokens) &&
        n_tokens <= options_.max_batch && DenseF16Route(l.attn_qkv, n_tokens) &&
        attn_shape && c.num_kv_heads == 2 && c.head_dim == 256 &&
        c.rotary_dim == 64;
    if (fused_projection) {
      PrepareHalfInput(x, n_tokens, l.attn_qkv.cols);
      prepared = AttentionF16Gemm(
          l.attn_qkv.data, static_cast<const __half*>(s_.x_half),
          l.attn_q_norm.f32(), l.attn_k_norm.f32(), s_.q, s_.attn_gate,
          s.k_cache, s.v_cache, n_tokens, pos, c.rope_theta, c.rms_eps, stream_,
          s.rope, yarn_, static_cast<WeightType>(l.attn_qkv.type),
          c.num_heads, c.hidden_size);
      if (!prepared) {
        AssignError(error_msg, "fused attention projection failed");
        return false;
      }
    } else {
      if (!projections_ready &&
          !Dense(l.attn_qkv, x, s_.qg, n_tokens, error_msg)) {
        return false;
      }
      prepared = PrepareAttention(
          s_.qg, l.attn_qkv.rows, l.attn_q_norm.f32(), l.attn_k_norm.f32(),
          s_.q, s_.attn_gate, s.k_cache, s.v_cache, n_tokens, c.num_heads,
          c.num_kv_heads, c.head_dim, c.rotary_dim, pos, c.rope_theta,
          c.rms_eps, stream_, s.rope, prefill_phase, yarn_);
      if (!prepared) {
        UnpackQGate(s_.qg, l.attn_qkv.rows, s_.q, s_.attn_gate, s_.k, s_.v,
                    n_tokens, c.num_heads, c.head_dim, kv_row, stream_);
      }
    }
  } else {
    Q8Input xq;
    if (!projections_ready &&
        (!Quantize(x, n_tokens, c.hidden_size, &xq, error_msg) ||
         !Dense(l.attn_q, xq, s_.qg, error_msg) ||
         !Dense(l.attn_k, xq, s_.k, error_msg) ||
         !Dense(l.attn_v, xq, s_.v, error_msg))) {
      return false;
    }
    UnpackQGate(s_.qg, 2 * c.AttentionQDim(), s_.q, s_.attn_gate, nullptr,
                nullptr, n_tokens, c.num_heads, c.head_dim, 0, stream_);
  }
  if (!prepared) {
    RmsNormRows(s_.q, l.attn_q_norm.f32(), s_.q, n_tokens * c.num_heads,
                c.head_dim, 1, c.rms_eps, stream_);
    RmsNormRows(s_.k, l.attn_k_norm.f32(), s_.k, n_tokens * c.num_kv_heads,
                c.head_dim, 1, c.rms_eps, stream_);
    Rope(s_.q, n_tokens, c.num_heads, c.head_dim, c.rotary_dim, pos,
         c.rope_theta, stream_, s.rope, yarn_);
    Rope(s_.k, n_tokens, c.num_kv_heads, c.head_dim, c.rotary_dim, pos,
         c.rope_theta, stream_, s.rope, yarn_);
    StoreKv(s_.k, s.k_cache, n_tokens, kv_row, pos, stream_);
    StoreKv(s_.v, s.v_cache, n_tokens, kv_row, pos, stream_);
  }
  // Upstream gufo #1433 + #1453: warm next HC mixer (and attn_out only when
  // attention is dense; sparse attention already saturates memory bandwidth).
  if (project_output) {
    Prefetch(n_tokens, &l.hc_ffn.down, std::size_t{4} << 20,
             sparse ? nullptr : &l.attn_out,
             sparse ? 0 : (std::size_t{12} << 20));
  }

  // Raw keys survive only until pooling. The ring holds the initial
  // pre-budget backlog and a batch, independently for trunk and predictor.
  if (s.index_k != nullptr) {
    if (!(projections_ready
              ? DenseBatch(l.indexer_k, x, s_.ik, n_tokens, error_msg)
              : Dense(l.indexer_k, x, s_.ik, n_tokens, error_msg))) {
      return false;
    }
    StoreRows(s_.ik, s.index_k, n_tokens, c.indexer_head_dim, pos,
              index_capacity, stream_);
  }
  const std::uint32_t* mask = nullptr;
  if (sparse) {
    if (!Dense(l.indexer_q, x, s_.iq, n_tokens, error_msg)) {
      return false;
    }
    RmsNormRows(s_.iq, l.indexer_q_norm.f32(), s_.iq,
                n_tokens * c.indexer_heads, c.indexer_head_dim, 1, c.rms_eps,
                stream_);
    Rope(s_.iq, n_tokens, c.indexer_heads, c.indexer_head_dim, c.rotary_dim,
         pos, c.rope_theta, stream_, s.rope, yarn_);
    PoolIndexerBlocks(s.index_k, l.indexer_k_norm.f32(), s.block_k, first_block,
                      pos, n_tokens, pool_grid, c.compress_ratio,
                      c.indexer_head_dim, c.rotary_dim, c.rope_theta, c.rms_eps,
                      index_capacity, stream_, s.rope, yarn_);
    // Align score rows to full cache lines. The selector still considers
    // only complete causal blocks, so padding cannot change the ranking.
    // Wide prefill is never captured: compact score rows to the populated
    // context. Graphs retain the maximum stride for replay at later positions.
    const auto score_context =
        n_tokens > kVecBatch ? start_pos + n_tokens : max_context;
    const std::uint32_t blocks =
        (score_context + c.compress_ratio - 1) / c.compress_ratio;
    const std::uint32_t max_blocks = (blocks + 31) / 32 * 32;
    // Query rows are independent; rounding down to a power of two wasted
    // up to half the bounded scratch and doubled launches above 160K.
    const auto select_chunk = static_cast<std::uint32_t>(
        std::min(std::size_t{512}, select_score_floats_ / max_blocks));
    // Catch-up consumes only the final attention tile. Cover its masks even
    // when the dense/sparse boundary shifts the four-query sparse groups.
    const auto first_query = last_only && n_tokens > 16 ? n_tokens - 16 : 0U;
    for (std::uint32_t t0 = first_query; t0 < n_tokens; t0 += select_chunk) {
      const std::uint32_t n = std::min(select_chunk, n_tokens - t0);
      // Batches wider than kVecBatch are never captured, so the host
      // position bounds the scored range (a replayed graph must cover
      // max_blocks).
      const std::uint32_t live =
          n_tokens > kVecBatch ? (start_pos + t0 + n) / c.compress_ratio : 0;
      SelectBlocks(s_.iq + static_cast<std::size_t>(t0) * c.indexer_heads *
                               c.indexer_head_dim,
                   s.block_k,
                   s_.mask + static_cast<std::size_t>(t0) * mask_words_,
                   s_.scores, n, pos, t0, c.indexer_heads, c.indexer_head_dim,
                   c.compress_ratio, c.indexer_top_k / c.compress_ratio,
                   mask_words_, max_blocks, stream_, live);
    }
    mask = s_.mask;
  }
  // Wide batches run the fused WMMA kernel (never inside a graph: the kv
  // extent is a host value), output gate included, skipping the key tiles
  // no query of a block selected; the per-token kernel covers the rest.
  if (last_only &&
      !Check(hipMemsetAsync(s_.ctx, 0,
                            static_cast<std::size_t>(n_tokens) *
                                c.AttentionQDim() * sizeof(float),
                            stream_),
             "partial attention output initialization", error_msg)) {
    return false;
  }
  // Queries before the token budget always take the dense tiles, also in a
  // batch that crosses it, so each position's key sweep (and its rounding)
  // does not depend on where the prefill chunks fall. The sparse part goes
  // first: it is the launch that can be refused.
  const auto attend = [&](std::uint32_t first, std::uint32_t rows, bool last) {
    const std::uint32_t pos = start_pos + first;
    const std::uint32_t dense_rows = mask != nullptr && pos < c.indexer_top_k
                                         ? std::min(rows, c.indexer_top_k - pos)
                                         : 0;
    const auto at = [&](std::uint32_t row) {
      return std::size_t{first + row} * c.AttentionQDim();
    };
    static const bool qsa_union_env = [] {
      if (const char* e = std::getenv("TOBU_FNX_QSA_UNION")) {
        return e[0] != '0';
      }
      const char* fast = std::getenv("TOBU_Q4_FAST");
      return fast != nullptr && fast[0] == '1';
    }();
    const std::size_t qg_bytes =
        static_cast<std::size_t>(options_.max_batch) *
        (2 * c.AttentionQDim() + 2 * c.AttentionKvDim()) * sizeof(float);
    const auto run_sparse = [&] {
      const std::uint32_t sp_rows = rows - dense_rows;
      const std::uint32_t sp_pos = pos + dense_rows;
      const std::uint32_t* sp_mask =
          mask ? mask + std::size_t{first + dense_rows} * mask_words_ : nullptr;
      if (qsa_union_env && sp_mask != nullptr && !last && IsWave32Device() &&
          sp_rows > 4 && LaunchQsaUnion8Attention(
                             s_.q + at(dense_rows),
                             s_.attn_gate + at(dense_rows), s.k_cache,
                             s.v_cache, sp_mask, mask_words_,
                             s_.ctx + at(dense_rows), s_.qg, qg_bytes, sp_rows,
                             sp_pos, c.num_heads, c.num_kv_heads, c.head_dim,
                             c.compress_ratio, stream_)) {
        return true;
      }
      return WmmaCausalAttention(
          s_.q + at(dense_rows), s_.attn_gate + at(dense_rows), s.k_cache,
          s.v_cache, sp_mask, mask_words_, s_.ctx + at(dense_rows), sp_rows,
          sp_pos, c.num_heads, c.num_kv_heads, c.head_dim, c.compress_ratio,
          stream_, last);
    };
    return (dense_rows == rows || run_sparse()) &&
           (dense_rows == 0 || (last && dense_rows != rows) ||
            WmmaCausalAttention(s_.q + at(0), s_.attn_gate + at(0), s.k_cache,
                                s.v_cache, nullptr, mask_words_, s_.ctx + at(0),
                                dense_rows, pos, c.num_heads, c.num_kv_heads,
                                c.head_dim, c.compress_ratio, stream_, last));
  };
  if (checkpoints.count != 0 && checkpoints.tokens[0] < n_tokens) {
    // Sparse tiles compact the union of their queries' selected keys.
    // Keep each checkpoint's query grouping identical to a pass ending
    // there.
    std::uint32_t first = 0;
    for (std::uint32_t i = 0; i <= checkpoints.count; ++i) {
      const auto end = i < checkpoints.count
                           ? std::min(checkpoints.tokens[i], n_tokens)
                           : n_tokens;
      if (end > first && !attend(first, end - first, false)) {
        AssignError(error_msg, "checkpoint attention geometry is unsupported");
        return false;
      }
      first = std::max(first, end);
    }
    return !project_output || AttentionOutput(l, out, n_tokens, error_msg);
  }
  if (MatrixRows(n_tokens) && attend(0, n_tokens, last_only)) {
    return !project_output || AttentionOutput(l, out, n_tokens, error_msg);
  }
  // Narrow batches split each row's key tiles over kAttnSplits blocks so a
  // decode step at depth fills the device.
  const bool split = !MatrixRows(n_tokens);
  rocm::Attention(s_.q, s.k_cache, s.v_cache, mask, mask_words_, s_.ctx,
                  split ? s_.attn_partials : nullptr, kAttnSplits, n_tokens,
                  pos, c.num_heads, c.num_kv_heads, c.head_dim,
                  c.compress_ratio, stream_, split ? s_.attn_lists : nullptr,
                  split ? s_.attn_counts : nullptr,
                  c.compress_ratio > 0 ? c.indexer_top_k / c.compress_ratio : 0,
                  c.indexer_top_k);
  const std::uint32_t q_dim = c.AttentionQDim();
  const std::size_t ctx_count = static_cast<std::size_t>(n_tokens) * q_dim;
  // A decode batch's output projection reads the gate's Q8_1 rows (also for LoRA layers: SigmoidMulQ8_1 writes both F32 ctx & Q8_1!).
  if ((project_output || hc_cur_ != nullptr) && split &&
      (l.attn_out.type == GgmlType::kQ8_0 ||
       l.attn_out.type == GgmlType::kQ6_K) &&
      l.attn_out.cols == q_dim && UnpaddedQ8(q_dim) &&
      SigmoidMulQ8_1(s_.ctx, s_.attn_gate, ctx_count, s_.ctx_q8_1, stream_)) {
    return !project_output ||
           Dense(l.attn_out, Q8Input{s_.ctx, s_.ctx_q8_1, n_tokens, q_dim}, out,
                 error_msg);
  }
  SigmoidMul(s_.ctx, s_.attn_gate, ctx_count, stream_);
  return !project_output || AttentionOutput(l, out, n_tokens, error_msg);
}

bool Executor::AttentionOutput(const DeviceLayer& l, float* out,
                               std::uint32_t n_tokens,
                               std::string* error_msg) const {
  const Config& c = config();
  const std::uint32_t q_dim = c.AttentionQDim();
  // The UD 3.1 Q6_K output projection (K = 6144) is wider than the F16
  // staging rows, so wide prefill narrows the gated context into the Q/gate
  // projection rows instead: s_.qg is dead once attention has consumed q
  // and the gate, and holds T * 13312 floats, room for T * 6144 halves.
  if (l.attn_out.type == GgmlType::kQ6_K && WidePrefill(n_tokens) &&
      n_tokens <= options_.max_batch && l.attn_out.cols == q_dim &&
      q_dim % 256 == 0 && s_.qg != nullptr) {
    auto* ctx_half = reinterpret_cast<__half*>(s_.qg);
    NarrowActivations(s_.ctx, ctx_half, false,
                      static_cast<std::size_t>(n_tokens) * q_dim, stream_);
    if (!DenseF16Gemm(l.attn_out.data, ctx_half, out, n_tokens,
                      l.attn_out.rows, q_dim, stream_, 0, WeightType::kQ6_K)) {
      AssignError(error_msg, "attention output Q6_K F16 GEMM failed");
      return false;
    }
    return true;
  }
  return Dense(l.attn_out, s_.ctx, out, n_tokens, error_msg);
}

bool Executor::Moe(const DeviceLayer& l, const float* x, float* out,
                   std::uint32_t n_tokens, std::string* error_msg,
                   bool last_only, bool defer_epilogue) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  // Router logits and the shared-expert gate come out of one GEMM.
  static const bool router_fused_env = [] {
    const char* e = std::getenv("TOBU_FNX_ROUTER_FUSED");
    return e == nullptr || e[0] != '0';
  }();
  // Gate strictly on decode predicate (!prefill_phase && !MatrixRows) so 1-8
  // token prefill tails stay on the exact Dense F16 prefill path.
  const bool router_fused =
      router_fused_env && !prefill_phase && !MatrixRows(n_tokens) &&
      hc_cur_ == nullptr && UsageRow(l) == nullptr && n_tokens <= kVecBatch &&
      (l.router.type == GgmlType::kF32 || l.router.type == GgmlType::kF16 ||
       l.router.type == GgmlType::kBF16) &&
      RouterFused(l.router.data, SmallType(l.router.type), x, s_.router,
                  s_.ids, s_.weights, n_tokens, l.router.rows, l.router.cols,
                  c.num_experts, used, router_fused_state_, stream_);
  if (!router_fused) {
    if (!Dense(l.router, x, s_.router, n_tokens, error_msg)) {
      return false;
    }
    if (hc_cur_ != nullptr) {
      // tobu (Experiment): Router-LoRA auf die 512 Logits (die Zeile des Shared-Expert-Gatters bleibt).
      if (!HcLoraAdd(hc_cur_->a_ffn, hc_cur_->a_ffn_q8, x, n_tokens, error_msg) ||
          !HcUp(loop_hc::kRouter, hc_cur_->a_ffn.rows, 0, s_.router, c.num_experts + 1, 0, n_tokens, error_msg))
        return false;
    }
    RouterTopK(s_.router, c.num_experts + 1, s_.ids, s_.weights, n_tokens,
               c.num_experts, used, stream_, UsageRow(l), usage_skip_rows);
  }
  if (ExpertMatrixRows(n_tokens)) {
    ExpertCounts(s_.ids, s_.expert_counts, n_tokens, c.num_experts, used,
                 stream_);
    if (!Check(hipMemcpyAsync(counts_host_, s_.expert_counts,
                              c.num_experts * sizeof(std::uint32_t),
                              hipMemcpyDeviceToHost, stream_),
               "expert counts download", error_msg) ||
        !Check(hipEventRecord(counts_ready_, stream_), "expert counts event",
               error_msg)) {
      return false;
    }
  }
  // The shared expert (gated by the last router row) does not depend on
  // routing. Queue its GEMMs after the count download, then prepare the
  // routed dispatch on the CPU without waiting for these GEMMs to finish.
  // A wide batch runs them on the side stream beside the routed experts,
  // which leave compute idle while they stream expert weights. The shared
  // expert writes its own scratch and may quantize x into s_.x_q8t, so no
  // main-stream work may use s_.x_q8t before JoinSide.
  // Only the Q8_0 shared expert overlaps: its kernels take stream_, while
  // the BF16, F16 and F32 routes go through BLAS handles bound to the main
  // stream. The UD 3.1 Q6_K gate/up overlap too when both take the F16
  // matrix-core route: they read the F16 rows of x from s_.x_half, which
  // the main stream prepares before the fork and the routed experts only
  // read, so neither stream writes a buffer the other uses.
  const bool q6k_shared =
      l.shexp_gate.type == GgmlType::kQ6_K &&
      l.shexp_up.type == GgmlType::kQ6_K &&
      l.shexp_down.type == GgmlType::kQ8_0 &&
      l.shexp_gate.cols == c.hidden_size && l.shexp_up.cols == c.hidden_size &&
      n_tokens <= options_.max_batch && DenseF16Route(l.shexp_gate, n_tokens) &&
      DenseF16Route(l.shexp_up, n_tokens);
  const bool hc_shared_overlap =
      q6k_shared && DenseF16Route(l.shexp_down, n_tokens);
  const bool overlap =
      ExpertMatrixRows(n_tokens) && !last_only &&
      (hc_cur_ != nullptr
           ? hc_shared_overlap
           : ((l.shexp_gate.type == GgmlType::kQ8_0 &&
               l.shexp_up.type == GgmlType::kQ8_0 &&
               l.shexp_down.type == GgmlType::kQ8_0) ||
              q6k_shared));
  const hipStream_t main = stream_;
  if (overlap && q6k_shared) {
    PrepareHalfInput(x, n_tokens, c.hidden_size);
  }
  if (overlap) {
    if (!Check(hipEventRecord(side_start_, main), "side stream fork",
               error_msg) ||
        !Check(hipStreamWaitEvent(side_stream_, side_start_, 0),
               "side stream wait", error_msg)) {
      return false;
    }
    stream_ = side_stream_;
  }
  const auto shared_expert = [&] {
    shexp_half_ready_ = false;
    if (hc_cur_ != nullptr)
      return HcSharedExpert(l, x, n_tokens, error_msg);
    if (!GatedDense(l.shexp_up, l.shexp_gate, x, s_.shexp_up, n_tokens,
                    &l.shexp_down, error_msg)) {
      return false;
    }
    if (shexp_half_ready_) {
      shexp_half_ready_ = false;
      if (!DenseF16Gemm(l.shexp_down.data, s_.shexp_half, s_.shexp_out,
                        n_tokens, l.shexp_down.rows, l.shexp_down.cols,
                        stream_)) {
        AssignError(error_msg, "shared expert F16 GEMM failed");
        return false;
      }
      return true;
    }
    return Dense(l.shexp_down, s_.shexp_up, s_.shexp_out, n_tokens, error_msg);
  };
  const bool shared_ok = shared_expert();
  stream_ = main;
  if (overlap) {
    if (!Check(hipEventRecord(side_done_, side_stream_), "side stream join",
               error_msg)) {
      // Nothing to join: wait for the whole side stream instead.
      (void)hipStreamSynchronize(side_stream_);
      return false;
    }
    side_pending_ = true;
  }
  // Every exit, including errors, orders the main stream after the shared
  // expert: its side-stream writes must not race the next pass.
  struct JoinGuard {
    const Executor* executor;
    ~JoinGuard() { (void)executor->JoinSide(nullptr); }
  } join_guard{this};
  if (!shared_ok) {
    return false;
  }
  if (last_only && l.ffn_gate_exps.type == GgmlType::kQ8_0 &&
      l.ffn_up_exps.type == GgmlType::kQ8_0 &&
      l.ffn_down_exps.type == GgmlType::kQ8_0) {
    // Catch-up retains only the final predictor residual. Keep the router
    // and shared-expert shapes, then run its routed experts with the same
    // tiled quantization and accumulation as the complete prompt batch.
    const auto base = s_;
    UseScratch(RowScratch(base, n_tokens - 1));
    PrefillPhase phase(true);
    try {
      const std::size_t offset =
          static_cast<std::size_t>(n_tokens - 1) * c.hidden_size;
      const bool ok = MoeExperts(l, x + offset, out + offset, 1, error_msg);
      UseScratch(base);
      return ok;
    } catch (...) {
      UseScratch(base);
      throw;
    }
  }
  return MoeExperts(l, x, out, n_tokens, error_msg, defer_epilogue) &&
         JoinSide(error_msg);
}

void Executor::Prefetch(std::uint32_t n_tokens, const DeviceTensor* a,
                        std::size_t a_bytes, const DeviceTensor* b,
                        std::size_t b_bytes) const {
  if (!decode_prefetch_ || prefill_phase || n_tokens > kVecBatch ||
      prefetch_stream_ == nullptr)
    return;
  const auto weight_bytes = [](const DeviceTensor& w) -> std::size_t {
    const std::size_t n = std::size_t{w.rows} * w.cols * w.experts;
    switch (w.type) {
      case GgmlType::kQ8_0:
        return (n / 32) * 34;
      case GgmlType::kQ6_K:
        return (n / 256) * 210;
      case GgmlType::kF16:
      case GgmlType::kBF16:
        return n * 2;
      case GgmlType::kF32:
        return n * 4;
      default:
        return 0;
    }
  };
  PrefetchRanges ranges;
  for (auto [w, bytes] : {std::pair{a, a_bytes}, std::pair{b, b_bytes}}) {
    if (w == nullptr || w->empty() || bytes == 0)
      continue;
    const std::size_t total = weight_bytes(*w);
    bytes = std::min(bytes, total) / 16 * 16;
    if (bytes == 0)
      continue;
    ranges.data[ranges.count] = w->data;
    ranges.bytes[ranges.count++] = bytes;
  }
  if (ranges.count == 0)
    return;
  if (hipEventRecord(prefetch_fork_, stream_) != hipSuccess ||
      hipStreamWaitEvent(prefetch_stream_, prefetch_fork_, 0) != hipSuccess)
    return;
  PrefetchRangesKernelLaunch(ranges, 40, prefetch_stream_);
  prefetch_pending_ = true;
}

void Executor::JoinPrefetch() const {
  if (!prefetch_pending_)
    return;
  prefetch_pending_ = false;
  if (hipEventRecord(prefetch_done_, prefetch_stream_) != hipSuccess ||
      hipStreamWaitEvent(stream_, prefetch_done_, 0) != hipSuccess)
    (void)hipStreamSynchronize(prefetch_stream_);
}

bool Executor::JoinSide(std::string* error_msg) const {
  if (!side_pending_)
    return true;
  side_pending_ = false;
  return Check(hipStreamWaitEvent(stream_, side_done_, 0),
               "side stream join wait", error_msg);
}

bool Executor::WmmaExperts(const DeviceLayer& l, std::uint32_t n_tokens) const {
  static const bool q6k_down_wmma = [] {
    const char* env = std::getenv("TOBU_FNX_Q6K_DOWN_WMMA");
    return env == nullptr || env[0] != '0';
  }();
  const Config& c = config();
  const GgmlType gate_format = l.ffn_gate_exps.type;
  const GgmlType down_format = l.ffn_down_exps.type;
  return ExpertMatrixRows(n_tokens) &&
         (gate_format == GgmlType::kQ4_K || gate_format == GgmlType::kQ5_K ||
          gate_format == GgmlType::kIQ3_S || gate_format == GgmlType::kIQ4_XS ||
          gate_format == GgmlType::kIQ3_XXS ||
          gate_format == GgmlType::kIQ2_S) &&
         l.ffn_up_exps.type == gate_format &&
         (down_format == GgmlType::kQ5_1 || down_format == GgmlType::kQ8_0 ||
          down_format == GgmlType::kIQ4_NL || down_format == GgmlType::kQ5_0 ||
          down_format == kGgmlQ2_0 ||
          ((down_format == GgmlType::kQ4_K || down_format == GgmlType::kQ5_K ||
            (down_format == GgmlType::kQ6_K && q6k_down_wmma)) &&
           c.expert_ff % 256 == 0)) &&
         c.hidden_size % 256 == 0 && c.expert_ff % 64 == 0;
}

bool Executor::MoeExperts(const DeviceLayer& l, const float* x, float* out,
                          std::uint32_t n_tokens,
                          std::string* error_msg,
                          bool defer_epilogue) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  const std::uint32_t slots = n_tokens * used;
  // Only the paired kernels consume the single wide map; other formats
  // need RouteHints to keep the narrow map for the dual pass.
  const bool paired_wide =
      WidePrefill(n_tokens) && PairedGateUp(l.ffn_gate_exps.type);
  if (!RouteHints(n_tokens, paired_wide, error_msg)) {
    return false;
  }
  // Tiled batches take the WMMA route: assignments compacted by expert
  // into 16-row padded buckets, token rows narrowed to F16 once, then the
  // F16 matrix-core GEMM per (expert, row tile).
  const bool wmma_experts = WmmaExperts(l, n_tokens);
  if (wmma_experts) {
    RoutedCompact(s_.ids, s_.expert_counts, s_.routed_bounds, s_.routed_cursors,
                  s_.rows_token, s_.rows_slot, n_tokens, used, c.num_experts,
                  stream_);
    // The GEMMs read F16 token rows: the router's F16 GEMM (or the mix)
    // usually left them in s_.x_half already.
    if (!(half_src_ == x && half_rows_ == n_tokens &&
          half_cols_ == c.hidden_size && !half_bf16_)) {
      NarrowActivations(x, s_.x_half, false,
                        static_cast<std::size_t>(n_tokens) * c.hidden_size,
                        stream_);
      half_src_ = x;
      half_rows_ = n_tokens;
      half_cols_ = c.hidden_size;
      half_bf16_ = false;
    }
    const auto* x_half = static_cast<const __half*>(s_.x_half);
    // Prefill pairs the gate/up projections and applies SwiGLU without
    // materializing the gate; decode-time batches keep separate projections.
    auto* up_half = reinterpret_cast<__half*>(s_.up_e);
    const GgmlType gate_format = l.ffn_gate_exps.type;
    const WeightType gate_type = static_cast<WeightType>(gate_format);
    // The paired 128-row kernels cover Q4_K/Q5_K and IQ3_S/IQ4_XS; other
    // formats (or TOBU_FNX_IQ_PAIR=0) take the two-pass route through the
    // format-generic RoutedF16 kernel.
    const bool paired = paired_wide && routed_wide_tiles_ != 0;
    const bool gated_ok =
        paired
            ? RoutedGatedF16Gemm(l.ffn_gate_exps.data, l.ffn_up_exps.data,
                                 gate_type, x_half, s_.routed_tiles,
                                 routed_wide_tiles_, s_.routed_bounds,
                                 s_.rows_token, s_.rows_slot, up_half,
                                 c.expert_ff, c.hidden_size, stream_)
            : (RoutedF16Gemm(l.ffn_gate_exps.data, gate_type, x_half,
                             s_.routed_tiles, routed_n_tiles_,
                             routed_tile_rows_, s_.routed_bounds, s_.rows_token,
                             s_.rows_slot, nullptr, s_.gate_e, nullptr,
                             c.expert_ff, c.hidden_size, stream_) &&
               RoutedF16Gemm(l.ffn_up_exps.data, gate_type, x_half,
                             s_.routed_tiles, routed_n_tiles_,
                             routed_tile_rows_, s_.routed_bounds, s_.rows_token,
                             s_.rows_slot, s_.gate_e, nullptr, up_half,
                             c.expert_ff, c.hidden_size, stream_));
    if (!gated_ok) {
      std::fprintf(stderr,
                   "routed gate/up GEMM rejected: gate=%d down=%d n_tokens=%u "
                   "tile_rows=%u n_tiles=%u wide_tiles=%u\n",
                   static_cast<int>(gate_format),
                   static_cast<int>(l.ffn_down_exps.type), n_tokens,
                   routed_tile_rows_, routed_n_tiles_, routed_wide_tiles_);
      AssignError(error_msg, "routed F16 gate/up GEMM failed");
      return false;
    }
    const GgmlType down_format = l.ffn_down_exps.type;
    const WeightType down_type = static_cast<WeightType>(down_format);
    // Prefill takes the gate/up map's 128-token tiles: each wave decodes its
    // rows' weights once for up to 128 tokens.
    const bool wide_down = routed_wide_tiles_ != 0;
    // The down projection's rows are F16 too: the epilogue reads half the
    // bytes of the largest routed intermediate.
    // IQ4_NL takes the register-resident wide kernel (TOBU_FNX_IQ_DOWN);
    // Q5_1/Q8_0 get it inside RoutedF16Gemm's 128-row route.
    const bool iq_down =
        wide_down && down_format == GgmlType::kIQ4_NL && WideDownIq4Nl();
    if (!(iq_down
              ? RoutedDownWideF16Gemm(
                    l.ffn_down_exps.data, down_type, up_half,
                    s_.routed_tiles + routed_wide_offset_, routed_wide_tiles_,
                    s_.routed_bounds, s_.rows_slot, s_.rows_slot,
                    reinterpret_cast<__half*>(s_.down_e), c.hidden_size,
                    c.expert_ff, stream_)
              : RoutedF16Gemm(l.ffn_down_exps.data, down_type, up_half,
                              wide_down ? s_.routed_tiles + routed_wide_offset_
                                        : s_.routed_tiles,
                              wide_down ? routed_wide_tiles_ : routed_n_tiles_,
                              wide_down ? 128 : routed_tile_rows_,
                              s_.routed_bounds, s_.rows_slot, s_.rows_slot,
                              nullptr, nullptr,
                              reinterpret_cast<__half*>(s_.down_e),
                              c.hidden_size, c.expert_ff, stream_))) {
      AssignError(error_msg, "routed F16 down GEMM failed");
      return false;
    }
  } else {
    if (!GatedExperts(l.ffn_gate_exps, l.ffn_up_exps, x, s_.ids, s_.gate_e,
                      n_tokens, used, error_msg)) {
      return false;
    }
    // The down projection sees one (token, slot) row per expert id.
    if (!Experts(l.ffn_down_exps, s_.gate_e, s_.ids, s_.down_e, slots, 1,
                 n_tokens, error_msg)) {
      return false;
    }
  }
  // The epilogue reads the shared expert's output.
  if (!JoinSide(error_msg))
    return false;
  if (wmma_experts) {
    // The combine that follows folds this epilogue into its own pass when
    // it takes the F16 route (Combine); otherwise it runs here.
    moe_pending_ = out == s_.block_out;
    if (!moe_pending_) {
      MoeEpilogueVec4F16(reinterpret_cast<const __half*>(s_.down_e), s_.weights,
                         s_.shexp_out, s_.router + c.num_experts,
                         c.num_experts + 1, out, n_tokens, used, c.hidden_size,
                         stream_);
    }
  } else if (MatrixRows(n_tokens)) {
    MoeEpilogueVec4(s_.down_e, s_.weights, s_.shexp_out,
                    s_.router + c.num_experts, c.num_experts + 1, out, n_tokens,
                    used, c.hidden_size, stream_);
  } else {
    static const bool hc_moe_fused = [] {
      const char* e = std::getenv("TOBU_FNX_HC_MOE_FUSED");
      return e == nullptr || std::strcmp(e, "0") != 0;
    }();
    moe_vec_pending_ = hc_moe_fused && defer_epilogue && !prefill_phase &&
                       out == s_.block_out && used <= 16 && n_tokens <= 8;
    if (!moe_vec_pending_) {
      MoeEpilogue(s_.down_e, s_.weights, s_.shexp_out, s_.router + c.num_experts,
                  c.num_experts + 1, out, n_tokens, used, c.hidden_size,
                  stream_);
    }
  }
  return true;
}

bool Executor::KeepHiddenRow(Session& session, std::uint32_t row,
                             std::string* error_msg) const {
  if (!session.mtp_enabled_ || session.owner_ != this ||
      row >= std::max(options_.max_speculative, max_copy_rows())) {
    AssignError(error_msg, "invalid kept trunk hidden row");
    return false;
  }
  if (row == 0)
    return true;
  const auto dim = std::size_t{config().HcDim()};
  return Check(
      hipMemcpyAsync(session.mtp_.target_hidden,
                     session.mtp_.target_hidden + row * dim,
                     dim * sizeof(float), hipMemcpyDeviceToDevice, stream_),
      "kept hidden row", error_msg);
}

bool Executor::CopyTrunkHidden(const Session& session, std::span<float> hidden,
                               std::string* error_msg) const {
  if (!session.mtp_enabled_ || session.owner_ != this ||
      session.position_ == 0 || hidden.empty() ||
      hidden.size() % config().HcDim() != 0 ||
      hidden.size() / config().HcDim() >
          std::min(session.position_, options_.max_speculative)) {
    AssignError(error_msg, "invalid trunk hidden diagnostic input");
    return false;
  }
  return Check(hipMemcpyAsync(hidden.data(), session.mtp_.target_hidden,
                              hidden.size_bytes(), hipMemcpyDeviceToHost,
                              stream_),
               "trunk hidden download", error_msg) &&
         Check(hipStreamSynchronize(stream_), "trunk hidden", error_msg);
}

bool Executor::MtpHead(const DeviceMixer& head, const float* res, bool token,
                       bool candidates, const Session* draft,
                       std::uint8_t draft_tier, std::string* error_msg) const {
  ++logit_epoch_;
  const std::uint32_t prefix = model_->draft_output().rows;
  const std::uint32_t rows =
      draft_tier == 2
          ? model_->draft_latin_output().rows
          : (draft_tier == 1 && draft != nullptr
                 ? prefix + speculative_iq::kDraftVocabExtraRows
                 : model_->output().rows);
  if (!HcMix(head, res, false, s_.mixed, nullptr, 1, error_msg)) {
    return false;
  }
  const auto count = std::min<std::uint32_t>(rows, kMtpCandidates);
  const std::int32_t* remap_table =
      draft_tier == 2
          ? model_->draft_latin_ids_dev()
          : (draft_tier == 1 && draft != nullptr ? draft->mtp_.draft_ids
                                                 : nullptr);
  const std::uint32_t remap_rows =
      draft_tier == 2
          ? static_cast<std::uint32_t>(model_->draft_latin_ids().size())
          : speculative_iq::kDraftVocabExtraRows;
  static const bool draft_q3_env = [] {
    const char* e = std::getenv("TOBU_FNX_DRAFT_Q3_HEAD");
    return !(e != nullptr && e[0] == '0');
  }();
  if (draft_q3_env && model_->has_head_screen() && model_->head_screen().is_q3) {
    const std::uint32_t hidden = config().hidden_size;
    const void* ready = ReadyQ8(s_.mixed, 1, hidden);
    if (ready == nullptr) {
      void* slot = s_.x_q8[q8_slot_];
      q8_slot_ ^= 1u;
      if (fniq_mmq_quantize_q8_1(s_.mixed, slot, 1, static_cast<int>(hidden),
                                 stream_) != 0) {
        AssignError(error_msg, "draft q3 activation quantization failed");
        return false;
      }
      ready = slot;
    }
    const int p_rows = (remap_table != nullptr) ? static_cast<int>(prefix)
                                                : static_cast<int>(rows);
    const int r_rows = (remap_table != nullptr) ? static_cast<int>(remap_rows) : 0;
    fniq_mmq::fniq_head_screen_draft_q3(
        model_->head_screen(), ready, s_.logits, 1,
        static_cast<int>(hidden / 32), p_rows, remap_table, r_rows, stream_);
  } else if (!(draft_tier == 2
                   ? Dense(model_->draft_latin_output(), s_.mixed, s_.logits, 1,
                           error_msg)
                   : (draft_tier == 1 && draft != nullptr
                          ? DraftLogits(*draft, s_.mixed, s_.logits, error_msg)
                          : Dense(model_->output(), s_.mixed, s_.logits, 1,
                                  error_msg)))) {
    return false;
  }
  if (candidates) {
    MtpTopCandidates(s_.logits, s_.mtp_ids, s_.mtp_scratch_ids, s_.mtp_scores,
                     rows, stream_);
    if (remap_table != nullptr)
      RemapDraftIds(s_.mtp_ids, count, prefix, remap_table, remap_rows,
                    stream_);
  }
  if (token) {
    Argmax(s_.logits, s_.mtp_argmax, s_.mtp_token, 1, rows, stream_);
    ArgmaxConfidence(s_.logits, s_.mtp_token, rows, stream_);
    if (remap_table != nullptr)
      RemapDraftIds(reinterpret_cast<std::uint32_t*>(s_.mtp_token), 1, prefix,
                    remap_table, remap_rows, stream_);
    if (!Check(hipMemcpyAsync(mtp_token_host_, s_.mtp_token,
                              2 * sizeof(std::int32_t), hipMemcpyDeviceToHost,
                              stream_),
               "draft token download", error_msg)) {
      return false;
    }
  }
  if (candidates) {
    static_assert(offsetof(MtpCandidateLogits, logits) ==
                  kMtpCandidates * sizeof(std::uint32_t));
    const auto bytes =
        offsetof(MtpCandidateLogits, logits) + count * sizeof(float);
    if (!Check(hipMemcpyAsync(mtp_candidates_host_, s_.mtp_ids, bytes,
                              hipMemcpyDeviceToHost, stream_),
               "draft candidates download", error_msg)) {
      return false;
    }
  }
  return true;
}

bool Executor::Run(Session& session, std::uint64_t key, bool graph,
                   const std::function<bool()>& pass, std::string* error_msg,
                   bool synchronize) const {
  // Upstream gufo #1433: join any decode weight prefetches before graph end.
  const auto body = [&] {
    struct Join {
      const Executor* executor;
      ~Join() { executor->JoinPrefetch(); }
    } join{this};
    return pass();
  };
  // tobu (Looped-Adapter): Denk-Maske von LoopCD und Delta-Log lesen Token bzw. Residuum auf dem Host – das geht
  // nur ohne Graph-Aufzeichnung (beim Abspielen liefe der Host-Teil nicht mit). Ohne diese Schalter unverändert.
  if (hc_cd_mask_ != nullptr || hc_dlog_ != nullptr)
    graph = false;
  // T je Sitzung: Graphen von T 2 und T 3 sind verschiedene Befehlsfolgen -> T im Schlüssel (T 1: unverändert).
  if (hc_t_ > 1)
    key ^= std::uint64_t{hc_t_} << 56;
  // A batch shape runs eagerly once before it is captured: the first pass
  // grows the GEMM tier's arena, which capture forbids.
  if (graph && session.warmed_.contains(key)) {
    hipGraphExec_t exec = nullptr;
    bool enqueued = false;
    if (const auto it = session.graphs_.find(key);
        it != session.graphs_.end()) {
      exec = it->second;
    } else {
      // A warmed target shape may need its first graph or a replacement
      // after rollback storage was released. Queue this pass first, then
      // record identical commands while the GPU executes it. Short prefix
      // and draft graphs keep their existing route. No second pass is launched.
      if ((key & ((std::uint64_t{1} << 40) | (std::uint64_t{1} << 35))) == 0) {
        auto dispatch = std::tie(
            moe_pending_, defer_residual_, res_deferred_, shexp_half_ready_,
            q8t_src_, q8t_rows_, q8t_cols_, half_src_, half_rows_, half_cols_,
            half_bf16_, xn_half_, inject_parts_, inject_fused_, q8_slot_,
            xn_q8_ready_, mixed_q8_ready_, pending_combine_);
        const auto before = std::apply(
            [](const auto&... fields) { return std::make_tuple(fields...); },
            dispatch);
        if (!body())
          return false;
        // Producer readiness and alternating scratch addresses must match
        // the executed pass when the graph records its kernel arguments.
        dispatch = before;
        enqueued = true;
      }
      hipGraph_t captured = nullptr;
      // Frozen peer sessions can copy snapshots on independent nonblocking
      // streams while the scheduler records this session's decode graph.
      if (!Check(
              hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal),
              "graph capture", error_msg)) {
        return false;
      }
      const bool ok = body();
      if (!Check(hipStreamEndCapture(stream_, &captured), "graph capture end",
                 error_msg) ||
          !ok) {
        if (captured != nullptr) {
          (void)hipGraphDestroy(captured);
        }
        return false;
      }
      const bool instantiated =
          Check(hipGraphInstantiate(&exec, captured, nullptr, nullptr, 0),
                "graph instantiate", error_msg);
      (void)hipGraphDestroy(captured);
      if (!instantiated) {
        return false;
      }
      session.graphs_.emplace(key, exec);
    }
    if (!enqueued &&
        !Check(hipGraphLaunch(exec, stream_), "graph launch", error_msg)) {
      return false;
    }
  } else {
    if (!body()) {
      return false;
    }
    session.warmed_.insert(key);
  }
  if (!synchronize)
    return true;
  const bool synced = Check(hipStreamSynchronize(stream_), "forward", error_msg);
  if (synced)
    mtp_kv_pending_ = false;
  return synced;
}

bool Executor::Forward(Session& session, std::span<const std::int32_t> tokens,
                       std::uint32_t n_logits, float* logits, ForwardMode mode,
                       std::string* error_msg,
                       std::span<PrefillCheckpoint* const> checkpoints,
                       std::span<const std::int32_t> next,
                       bool screen_logits) const {
  // Only this call's PLE layer may start the prefetch of `next`.
  struct NextHint {
    std::span<const std::int32_t>& hint;
    ~NextHint() { hint = {}; }
  } next_hint{prefetch_next_};
  if (mode == ForwardMode::kPrefill) {
    prefetch_next_ = next;
  }
  const bool speculative = mode == ForwardMode::kVerify;
  PrefillPhase phase(mode == ForwardMode::kPrefill);
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  ++logit_epoch_;
  DropReadyQ8();
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  for (std::size_t i = 0; i < checkpoints.size(); ++i) {
    const auto* checkpoint = checkpoints[i];
    if (checkpoints.size() > kMaxPassCheckpoints || checkpoint == nullptr ||
        mode != ForwardMode::kPrefill || checkpoint->source != &session ||
        checkpoint->tokens > n ||
        (i != 0 && checkpoint->tokens <= checkpoints[i - 1]->tokens) ||
        checkpoint->state->position_ !=
            session.position_ + checkpoint->tokens) {
      AssignError(error_msg, "prefill checkpoint does not match this pass");
      return false;
    }
  }
  if (n == 0 || n > options_.max_batch ||
      (speculative && n > options_.max_speculative)) {
    AssignError(error_msg, "token batch is empty or exceeds the batch limit");
    return false;
  }
  if (n_logits > n || n_logits > options_.max_logit_rows) {
    AssignError(error_msg, "requested logit rows exceed the batch or limit");
    return false;
  }
  if (session.owner_ != this || session.position_ + n > session.max_context_) {
    AssignError(error_msg, "session context is full");
    return false;
  }
  for (auto t : tokens) {
    if (t < 0 || static_cast<std::uint32_t>(t) >= c.vocab_size) {
      AssignError(error_msg, "token out of range");
      return false;
    }
  }
  const std::uint32_t start_pos = session.position_;
  if (!session.CheckCancellation(error_msg))
    return false;
  if (session.mtp_enabled_ && prefill_phase &&
      session.mtp_.position != start_pos) {
    AssignError(error_msg,
                "MTP must consume the preceding frontier before prefill");
    return false;
  }
  if (speculative && !EnsureRollback(session, n - 1, error_msg))
    return false;
  // Failed eager/captured work can still be reading pinned inputs. Drain it
  // before another request reuses those buffers; successful forwards already
  // synchronize below and need no additional wait.
  struct PinnedInputGuard {
    hipStream_t stream;
    bool completed{false};
    ~PinnedInputGuard() {
      if (!completed)
        (void)hipStreamSynchronize(stream);
    }
  } pinned_inputs{stream_};
  // Start the disk rows before protecting checkpoint rows, which can commit
  // device pages: layer 0 alone cannot hide the whole read.
  if (session.continuation_hooks_) {
    const auto end =
        session.position_ + static_cast<std::uint32_t>(tokens.size());
    session.continuation_hooks_->BeforeWrite(
        false, session.position_, end, session.blocks_,
        end > c.indexer_top_k ? end / c.compress_ratio : session.blocks_);
  }
  const auto ngram = session.ngram_;
  if (c.ple_layer >= 0) {
    if (ngram_ == nullptr) {
      AssignError(error_msg, "n-gram table is not open");
      return false;
    }
    if (!PleFetch(session, tokens, speculative, error_msg)) {
      return false;
    }
  }
  try {
    session.PreserveSnapshots(session.position_, session.mtp_.position);
  } catch (...) {
    // The forward never ran; leave the n-gram window where it was.
    (void)WaitPle(nullptr);
    session.ngram_ = ngram;
    throw;
  }
  ++session.mutation_epoch_;
  session.spec_base_ = start_pos;
  session.spec_tokens_ = speculative ? n : 0;
  // Everything the launched work reads from the host sits in pinned
  // buffers the graph nodes point at: tokens, the control block (positions
  // the kernels read on the device) and the n-gram rows.
  std::copy(tokens.begin(), tokens.end(), tokens_host_);
  static const bool gdn_chain_env = [] {
    const char* ef = std::getenv("TOBU_FNX_GDN_FUSED");
    const char* ec = std::getenv("TOBU_FNX_GDN_CHAIN");
    return (ef == nullptr || ef[0] != '0') && (ec == nullptr || ec[0] != '0');
  }();
  const bool chain = gdn_chain_env && IsWave32Device() && !prefill_phase &&
                     checkpoints.empty() && n <= kVecBatch &&
                     loop_.iterations <= 1 && c.ssm_head_dim == 128 &&
                     c.ssm_conv_kernel == 4 && c.ssm_num_v_heads <= 64 &&
                     c.SsmConvChannels() % 256 == 0 &&
                     session.linear_.size() == c.num_layers;
  if (!chain && !MaterializeGdn(session, error_msg))
    return false;
  if (chain) {
    if (session.ring_allocation_ == nullptr &&
        !AllocateGdnRing(session, error_msg))
      return false;
    if (session.rollback_table_ == nullptr &&
        !UploadRollbackTable(session, error_msg))
      return false;
  }
  const bool flush = chain && (session.chain_rows_ + n > kGdnChainRows);
  control_host_->position = start_pos;
  control_host_->blocks = session.blocks_;
  control_host_->mtp_position = session.mtp_.position;
  control_host_->mtp_blocks = session.mtp_.blocks;
  control_host_->hidden_row = -1;
  control_host_->gdn_chain = {chain ? session.gdn_conv_pending_ : 0u,
                              session.chain_start_,
                              chain ? session.chain_rows_ : 0u,
                              flush ? 1u : 0u};
  if (chain)
    session.gdn_conv_pending_ = 0;
  struct GdnChainScope {
    const GdnChainWords*& chain_ptr;
    const RollbackRows*& table_ptr;
    const Session::LinearState*& layers_ptr;
    ~GdnChainScope() {
      chain_ptr = nullptr;
      table_ptr = nullptr;
      layers_ptr = nullptr;
    }
  } gdn_chain_scope{gdn_chain_, gdn_table_, gdn_layers_};
  gdn_chain_ = chain ? &session.control_->gdn_chain : nullptr;
  gdn_table_ = chain ? session.rollback_table_ : nullptr;
  gdn_layers_ = chain ? session.linear_.data() : nullptr;
  // Sparse selection only changes the result once a query can see more
  // than the token budget; every layer of this model shares one ratio.
  const bool sparse = c.compress_ratio > 0 && start_pos + n > c.indexer_top_k;
  const std::uint32_t complete =
      c.compress_ratio > 0 ? (start_pos + n) / c.compress_ratio : 0;
  const std::uint32_t pool_grid =
      sparse && complete > session.blocks_ ? complete - session.blocks_ : 0;
  // Decode-sized batches replay as graphs; a pooling backlog (the first
  // batch past the budget) needs the wider eager grid.
  const std::uint32_t graph_pool_grid = n / std::max(c.compress_ratio, 1u) + 1;
  const bool graph = !prefill_phase && n <= kVecBatch &&
                     pool_grid <= graph_pool_grid &&
                     session.position_ >= session.VisionLayout().PrefixLength();
  const std::uint64_t key = static_cast<std::uint64_t>(n) |
                            (static_cast<std::uint64_t>(n_logits) << 16) |
                            (static_cast<std::uint64_t>(speculative) << 32) |
                            (static_cast<std::uint64_t>(sparse) << 33) |
                            (std::uint64_t{logits != nullptr} << 34) |
                            (std::uint64_t{taps_on_} << 36) |
                            (std::uint64_t{screen_logits} << 37) |
                            (static_cast<std::uint64_t>(loop_.iterations) << 48);
  // PLE first consumes the disk rows at its injection layer. Queue the
  // preceding layers before waiting, including on captured graph replay.
  // When PLE is GPU-resident (ple_gpu_table_ != nullptr), PleGather runs on
  // device inside one single uninterrupted trunk graph (first_layer = 0).
  const std::uint32_t first_layer =
      graph && c.ple_layer > 0 && ple_gpu_table_ == nullptr
          ? static_cast<std::uint32_t>(c.ple_layer)
          : 0;
  if (first_layer > 0) {
    const auto prefix = [&] {
      return ForwardBody(session, n, 0, false, speculative, sparse, start_pos,
                         graph_pool_grid, 0, first_layer, error_msg);
    };
    constexpr std::uint64_t kPrefixKey = std::uint64_t{1} << 35;
    if (!Run(session, key | kPrefixKey, graph, prefix, error_msg, false)) {
      return false;
    }
  }
  const auto body = [&] {
    return ForwardBody(session, n, n_logits, logits != nullptr, speculative,
                       sparse, start_pos, graph ? graph_pool_grid : pool_grid,
                       first_layer, c.num_layers, error_msg, checkpoints,
                       graph && ple_gpu_table_ == nullptr, screen_logits);
  };
  // The prefix is already queued. Wait once before the suffix so recording
  // its graph can reuse these pinned rows while the eager pass executes.
  if (graph && ple_pending_ && !WaitPle(error_msg)) {
    return false;
  }
  // GPU verification (logits == nullptr, n >= 2) immediately queues Argmax or
  // candidate selection on the same stream and synchronizes there, so skip the
  // intermediate stream drain here.
  const bool sync_after =
      !(speculative && logits == nullptr && n >= 2 && !prefill_phase);
  if (!Run(session, key, graph, body, error_msg, sync_after)) {
    return false;
  }
  if (chain) {
    if (flush) {
      session.chain_start_ =
          (session.chain_start_ + session.chain_rows_) % kGdnChainSlots;
      session.chain_rows_ = 0;
    }
    session.chain_rows_ += n;
  }
  session.chain_spec_ = chain && speculative;
  if (n_logits > 0 && logits != nullptr) {
    std::copy_n(logits_host_, static_cast<std::size_t>(n_logits) * c.vocab_size,
                logits);
  }

  if (taps_on_)
    tap_rows_ = std::min(n, tap_max_rows_);
  session.position_ += n;
  if (sparse) {
    session.blocks_ = complete;
  }
  if (session.mtp_enabled_ && prefill_phase && n > 1) {
    // Every successor except the last one is already known. Consume it while
    // the trunk residual is still in shared scratch. MtpBody reads that
    // residual into xn before reusing res for the predictor output.
    PrefillPhase draft_phase(false);
    if (teach_sink != nullptr && teach_sink->want_ty) {
      bool any = false;
      for (const auto& [b, e] : teach_sink->spans)
        any = any || (b < start_pos + (n - 1) && e > start_pos);
      if (any) {
        if (!HcMix(model_->hc_head(), s_.res + config().HcDim(), false, s_.mixed,
                   nullptr, n - 1, error_msg) ||
            !TeachRowsTo(stream_, start_pos, n - 1, s_.mixed, config().hidden_size,
                         &teach_sink->ty, error_msg))
          return false;
      }
    }
    if (!MtpForward(session, tokens.subspan(1), 0, {.kv_only = teach_sink == nullptr},
                    error_msg, s_.res))
      return false;
    if (teach_sink != nullptr && !TeachCopy(start_pos, n - 1, error_msg))
      return false;
  }
  pinned_inputs.completed = true;
  return true;
}

void Executor::ReadTap(std::uint32_t il, const float* res, const float* mixed, std::uint32_t rows) const {
  if (!taps_on_)
    return;
  for (std::size_t k = 0; k < tap_layers_.size(); ++k) {
    if (tap_layers_[k] + 1 != il)
      continue;
    const Config& c = config();
    const std::uint32_t skip = rows > tap_max_rows_ ? rows - tap_max_rows_ : 0;
    float* dst = tap_out_ + k * tap_max_rows_ * c.hidden_size;
    if (tap_mixed_ && mixed != nullptr) {
      (void)hipMemcpyAsync(dst, mixed + std::size_t{skip} * c.hidden_size,
                           std::size_t{rows - skip} * c.hidden_size * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_);
    } else {
      dflash_kernels::MeanStreams(res + std::size_t{skip} * c.HcDim(), dst, rows - skip, c.hc_count,
                                  c.hidden_size, stream_);
    }
  }
}

bool Executor::ForwardBody(Session& session, std::uint32_t n,
                           std::uint32_t n_logits, bool download_logits,
                           bool speculative, bool sparse,
                           std::uint32_t start_pos, std::uint32_t pool_grid,
                           std::uint32_t first_layer, std::uint32_t end_layer,
                           std::string* error_msg,
                           std::span<PrefillCheckpoint* const> checkpoints,
                           bool embeddings_ready,
                           bool screen_logits) const {
  UseYarn(session);
  const Config& c = config();
  if (first_layer == 0) {
    if (!Check(hipMemcpyAsync(session.control_, control_host_,
                              sizeof(Session::Control), hipMemcpyHostToDevice,
                              stream_),
               "control upload", error_msg) ||
        !Check(hipMemcpyAsync(s_.tokens, tokens_host_, n * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               "token upload", error_msg)) {
      return false;
    }
    EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
                s_.tokens, s_.res, n, c.hidden_size, c.hc_count, stream_);
    session.vision_input_.Inject(s_.res, start_pos, n, c.hidden_size,
                                 c.hc_count, stream_);
  }
  const auto& layers = model_->layers();
  PassCheckpoints pass_rows;
  for (const auto* checkpoint : checkpoints)
    pass_rows.tokens[pass_rows.count++] = checkpoint->tokens;
  // tobu (TOB-88): Schichtfolge aus dem Loop-Plan. Inaktiv (T = 1) ist sie genau first_layer … end_layer-1 mit
  // next_il = il + 1; mit Plan läuft [loop_.first, loop_.end) T-mal, jede Wiederholung mit eigenem Zustand.
  const bool looped = loop_.Inside(first_layer, end_layer);
  // Prefill-Checkpoints gehen (Zustand je Wiederholung, siehe GdnCheckpoint unten); n ≤ max_batch prüft Forward().
  if (looped && speculative && !hc_) {
    AssignError(error_msg, "TOBU_FNX_LOOP: spekulative Runden sind mit Looped Layers noch nicht möglich (TOB-88)");
    return false;
  }
  const std::uint32_t steps = loop_.Steps(first_layer, end_layer);
  res_bf16_active_ = false;
  res_bf16_rows_ = 0;
  static const bool res_bf16_env = [] {
    if (const char* e = std::getenv("TOBU_FNX_RES_BF16")) {
      return e[0] != '0';
    }
    const char* fast = std::getenv("TOBU_Q4_FAST");
    return fast != nullptr && fast[0] == '1';
  }();
  bool normed = false;  ///< xn holds the next mixer's grouped norm of res
  for (std::uint32_t step = 0; step < steps; ++step) {
    if (!session.CheckCancellation(error_msg))
      return false;
    const loop::Step at = loop_.At(first_layer, end_layer, step);
    const std::uint32_t il = at.layer;
    const std::uint32_t iteration = at.iteration;
    const std::uint32_t next_il = loop_.NextLayer(first_layer, end_layer, step);
    const std::uint32_t state_il = loop_.StateIndex(c.num_layers, il, iteration);
    // An den Grenzen des Bereichs liegt das Residuum fertig in s_.res (Combine ohne Norm, wie vor der PLE-Schicht):
    // Eingang h0 merken bzw. vor jeder Wiederholung den Adapter anwenden.
    const bool loop_entry = looped && il == loop_.first;
    // DFlash2 taps record layer (il - 1)'s clean output:
    // - At loop_entry (il == loop_.first), layer (il - 1) is the last prelude layer (outside the core), so its
    //   output is materialized in s_.res at iteration == 0 (anchor), BEFORE HcEntry overwrites s_.res on pass >= 1.
    // - Inside the core (loop_.first < il < loop_.end) on the final pass (iteration + 1 == loop_.iterations),
    //   layer (il - 1)'s output is materialized in s_.res BEFORE HcCrossMix modifies s_.res.
    const bool early_tap = looped && ((il == loop_.first && iteration == 0) ||
                                      (hc_ && il > loop_.first && il < loop_.end && iteration > 0 &&
                                       loop_.FinalVisit(il - 1, iteration)));
    if (early_tap && !tap_mixed_)
      ReadTap(il, s_.res, nullptr, n);
    if (loop_entry && iteration == 0 &&
        !Check(hipMemcpyAsync(loop_in_, s_.res, std::size_t{n} * c.HcDim() * sizeof(float),
                              hipMemcpyDeviceToDevice, stream_),
               "loop input", error_msg))
      return false;
    if (loop_entry && iteration > 0)
      LoopAdapt(iteration, n);
    // tobu (Experiment, HF-Looped-Adapter): Eingang und Cross-Pass-Mixer vor jeder Schicht der Wiederholungen
    // t ≥ 1; LoRA der Schicht für Projektionen und FFN. Ohne Adapter (hc_ falsch) ist hc_lora immer null.
    const HcLora* hc_lora = HcLoraFor(il, iteration);
    struct HcReset {
      const Executor* e;
      ~HcReset() { e->hc_cur_ = nullptr; }
    } hc_reset{this};
    if (hc_ && looped && iteration > 0) {
      if (loop_entry && hc_dlog_ != nullptr)
        HcDeltaGrab(iteration - 1, n);
      if (loop_entry && !HcEntry(iteration, n, error_msg))
        return false;
      const float* fuse_gamma =
          !MatrixRows(n) && !c.IsPleLayer(il) ? layers[il].hc_attn.norm.f32() : nullptr;
      if (!HcCrossMix(il - loop_.first, iteration, n, error_msg, fuse_gamma, &normed))
        return false;
    }
    const bool hc_next_mix = hc_ && looped && step + 1 < steps && [&]() {
      const loop::Step nxt = loop_.At(first_layer, end_layer, step + 1);
      return nxt.iteration > 0 && (nxt.layer == loop_.first || hc_mixers_[nxt.layer - loop_.first].present);
    }();
    const bool loop_boundary = looped && next_il == loop_.first;
    // LoopCD: Residuum nach der letzten Kernschicht des letzten Durchgangs fertig (ohne Norm), dann korrigieren
    const bool last_exit = hc_ && looped && iteration + 1 == loop_.iterations && il + 1 == loop_.end;
    const bool cd_exit = hc_cd_omega_ != 0.0f && last_exit;
    const bool delta_exit = hc_dlog_ != nullptr && last_exit;
    const DeviceLayer& l = layers[il];
    if (c.IsPleLayer(il) && !Ple(l, session, n, s_.res, speculative, error_msg,
                                 embeddings_ready, checkpoints)) {
      return false;
    }
    // Both stacked SSM projections (and F16 LoRA a_in) consume the same F16 input. Avoid writing
    // unused F32/Q8 copies when the wide mixer can supply that input directly.
    const bool need_mixed_tap = taps_on_ && tap_mixed_ && HasTapAt(il);
    const bool half_only = !need_mixed_tap && WidePrefill(n) && n <= options_.max_batch &&
                           l.linear && DenseF16Route(l.ssm_in, n) &&
                           l.ssm_alpha_beta.type == GgmlType::kF16 &&
                           l.ssm_alpha_beta.cols == l.ssm_in.cols &&
                           (hc_lora == nullptr ||
                            (hc_lora->a_in.type == GgmlType::kF16 &&
                             hc_lora->a_in.cols == l.ssm_in.cols));
    if (!HcMix(l.hc_attn, s_.res, normed, s_.mixed, s_.inject, n, error_msg,
               half_only)) {
      return false;
    }
    if (tap_mixed_) {
      if (!looped || il < loop_.first || il >= loop_.end || loop_.FinalVisit(il, iteration))
        ReadTap(il, s_.res, s_.mixed, n);
    } else if (!early_tap && (!looped || il < loop_.first || il >= loop_.end ||
                              (!hc_ && loop_.FinalVisit(il - 1, iteration)))) {
      ReadTap(il, s_.res, nullptr, n);
    }
    hc_cur_ = hc_lora;
    // The last target layer's query outputs have no later cache consumer.
    // Preserve all K/V/indexer rows and the final query's original tile.
    const bool last_attention = WidePrefill(n) && !session.mtp_enabled_ &&
                                next_il == c.num_layers && n_logits == 1 &&
                                checkpoints.empty();
    if (l.linear) {
      GdnCheckpoint capture;
      for (const auto* checkpoint : checkpoints) {
        // tobu (TOB-88): Zustand dieser Wiederholung (ohne Plan state_il == il).
        capture.state[capture.count] = checkpoint->state->linear_[state_il].state;
        capture.history[capture.count] =
            checkpoint->state->linear_[state_il].conv_state;
        capture.tokens[capture.count++] = checkpoint->tokens;
      }
      if (hc_lora != nullptr && !HcLinearProject(l, n, error_msg))
        return false;
      if (!LinearAttention(l, session.linear_[state_il], s_.mixed, s_.block_out, n,
                           speculative, error_msg, hc_lora != nullptr, hc_lora == nullptr, capture)) {
        return false;
      }
      if (hc_lora != nullptr) {
        // f32-Ausgang der GDN (und Q8_1 bei Decode-Batches direkt aus GdnEpilogue), dann out_proj + LoRA.
        const std::uint32_t value_dim = c.SsmValueDim();
        const bool use_q8 = !MatrixRows(n) && c.ssm_head_dim == 128 &&
                            (l.ssm_out.type == GgmlType::kQ8_0 || l.ssm_out.type == GgmlType::kQ6_K) &&
                            l.ssm_out.cols == value_dim && UnpaddedQ8(value_dim);
        const Q8Input gdn_q8{s_.gdn_out, s_.gdn_q8_1, n, value_dim};
        const bool out_ok = use_q8 ? Dense(l.ssm_out, gdn_q8, s_.block_out, error_msg)
                                   : Dense(l.ssm_out, s_.gdn_out, s_.block_out, n, error_msg);
        if (!out_ok ||
            !HcLoraAdd(hc_lora->a_mid, hc_lora->a_mid_q8, s_.gdn_out, n, error_msg, use_q8 ? &gdn_q8 : nullptr) ||
            !HcUp(loop_hc::kSsmOut, hc_lora->a_mid.rows, 0, s_.block_out, c.hidden_size, 0, n, error_msg))
          return false;
      }
    } else {
      if (hc_lora != nullptr && !HcAttentionProject(l, n, error_msg))
        return false;
      if (!Attention(l, session.attention_[state_il], s_.mixed, s_.block_out, n,
                     &session.control_->position,
                     &session.control_->blocks, start_pos, pool_grid,
                     session.max_context_, sparse, error_msg,
                     last_attention, hc_lora != nullptr, hc_lora == nullptr, pass_rows)) {
        return false;
      }
      if (hc_lora != nullptr) {
        // s_.ctx hält den gegateten Kontext (f32, plus Q8_1 bei Decode-Batches aus SigmoidMulQ8_1).
        const std::uint32_t q_dim = c.AttentionQDim();
        const bool use_q8 = !MatrixRows(n) &&
                            (l.attn_out.type == GgmlType::kQ8_0 || l.attn_out.type == GgmlType::kQ6_K) &&
                            l.attn_out.cols == q_dim && UnpaddedQ8(q_dim);
        const Q8Input ctx_q8{s_.ctx, s_.ctx_q8_1, n, q_dim};
        const bool out_ok = use_q8 ? Dense(l.attn_out, ctx_q8, s_.block_out, error_msg)
                                   : AttentionOutput(l, s_.block_out, n, error_msg);
        if (!out_ok ||
            !HcLoraAdd(hc_lora->a_mid, hc_lora->a_mid_q8, s_.ctx, n, error_msg, use_q8 ? &ctx_q8 : nullptr) ||
            !HcUp(loop_hc::kO, hc_lora->a_mid.rows, 0, s_.block_out, c.hidden_size, 0, n, error_msg))
          return false;
      }
    }

    const float* next_norm =
        next_il < c.num_layers
            ? (c.IsPleLayer(next_il) || loop_boundary || hc_next_mix || cd_exit || delta_exit
                   ? nullptr
                   : layers[next_il].hc_attn.norm.f32())
            : nullptr;
    const float* next_inject =
        next_norm != nullptr ? InjectWeights(layers[next_il].hc_attn) : nullptr;
    // Cache updates precede the FFN. Without MTP, only requested head rows
    // and each checkpoint's frontier row consume the final layer's residual.
    // Keep aligned tiles and at least 96 rows to retain the wide arithmetic.
    const auto needed = std::max(96U, n_logits);
    const auto skipped = prefill_phase && !session.mtp_enabled_ &&
                                 next_il == c.num_layers && n > needed
                             ? (n - needed) / 128 * 128
                             : 0U;
    const auto finish = [&](std::uint32_t rows) {
      defer_residual_ = WmmaExperts(l, rows);
      // The wide FFN reads the mix only through its F16 rows (router, routed
      // experts) and tiled Q8 rows (shared expert).
      const bool no_f32 = hc_lora == nullptr && prefill_phase && defer_residual_ &&
                          rows <= options_.max_batch &&
                          l.router.type == GgmlType::kF16 &&
                          l.shexp_gate.type == GgmlType::kQ8_0 &&
                          l.shexp_up.type == GgmlType::kQ8_0;
      const bool defer_moe =
          step + 1 < steps && next_norm != nullptr &&
          FusedMixer(layers[next_il].hc_attn, rows);
      Combine(s_.res, l.hc_ffn.norm.f32(), rows, InjectWeights(l.hc_ffn),
              &l.hc_ffn);
      if (!HcMix(l.hc_ffn, s_.res, true, s_.mixed, s_.inject, rows, error_msg,
                 false, no_f32) ||
          !Moe(l, s_.mixed, s_.block_out, rows, error_msg, false, defer_moe))
        return false;
      // Upstream gufo #1433: warm next layer's attention HC mixer after MoE.
      if (step + 1 < steps)
        Prefetch(rows, &layers[next_il].hc_attn.down, std::size_t{4} << 20);
      // The next layer's mixer follows in this pass (without a PLE step:
      // next_norm is null before a PLE layer).
      Combine(s_.res, next_norm, rows, next_inject,
              step + 1 < steps ? &layers[next_il].hc_attn : nullptr);
      return true;
    };
    if (skipped != 0) {
      // Row windows to finish: one ending at each checkpoint frontier (at
      // least 96 rows from a 128-row tile start) and the requested tail.
      std::vector<std::pair<std::uint32_t, std::uint32_t>> windows;
      for (const auto* checkpoint : checkpoints) {
        const auto end = checkpoint->tokens;
        if (end > skipped)
          break;
        windows.emplace_back(end > 96 ? (end - 96) / 128 * 128 : 0U, end);
      }
      windows.emplace_back(skipped, n);
      std::vector<std::pair<std::uint32_t, std::uint32_t>> merged;
      for (const auto& window : windows) {
        if (!merged.empty() && window.first <= merged.back().second)
          merged.back().second = std::max(merged.back().second, window.second);
        else
          merged.push_back(window);
      }
      struct RestoreScratch {
        const Executor* executor;
        Scratch scratch;
        ~RestoreScratch() { executor->UseScratch(scratch); }
      } restore{this, s_};
      const Scratch base = s_;
      if (res_bf16_active_ && base.res_bf16 != nullptr) {
        for (const auto& [first, end] : merged) {
          CastBf16ToF32(base.res_bf16 + std::size_t{first} * c.HcDim(),
                        base.res + std::size_t{first} * c.HcDim(),
                        std::size_t{end - first} * c.HcDim(), stream_);
        }
        res_bf16_active_ = false;
      }
      for (const auto& [first, end] : merged) {
        if (first == 0) {
          UseScratch(base);
        } else {
          auto rows = RowScratch(base, first);
          rows.inject =
              base.inject + std::size_t{first} * c.hc_count * inject_parts_;
          UseScratch(rows);
        }
        if (!finish(end - first))
          return false;
      }
    } else {
      if (res_bf16_active_ && next_norm == nullptr && s_.res_bf16 != nullptr) {
        CastBf16ToF32(s_.res_bf16, s_.res,
                      std::size_t{res_bf16_rows_} * c.HcDim(), stream_);
        res_bf16_active_ = false;
      }
      if (!finish(n))
        return false;
      if (!res_bf16_active_ && res_bf16_env && s_.res_bf16 != nullptr &&
          WidePrefill(n) && n >= 1024 && !looped && !taps_on_ &&
          hc_cur_ == nullptr && c.hc_count == 4 && c.hidden_size == 2048 &&
          c.num_experts_used == 8 && checkpoints.empty() &&
          next_norm != nullptr && next_il < c.num_layers &&
          (c.ple_layer < 0 || static_cast<int>(il) >= c.ple_layer)) {
        CastF32ToBf16(s_.res, s_.res_bf16, std::size_t{n} * c.HcDim(), stream_);
        res_bf16_active_ = true;
        res_bf16_rows_ = n;
      }
    }
    normed = next_norm != nullptr;
    if (delta_exit) {  // vor LoopCD: reiner Ausgang des letzten Durchgangs
      HcDeltaGrab(loop_.iterations - 1, n);
      HcDeltaWrite(n);
    }
    if (cd_exit) {
      const float* mask = nullptr;
      if (hc_cd_mask_ != nullptr) {  // Denk-Zustand je Position aus den Token dieses Durchlaufs
        auto& st = session.hc_think_;
        if (st.size() < std::size_t{start_pos} + n)
          st.resize(std::size_t{start_pos} + n, 0);
        hc_cd_mask_host_.resize(n);
        for (std::uint32_t t = 0; t < n; ++t) {
          const std::size_t p = std::size_t{start_pos} + t;
          const std::int32_t tok = tokens_host_[t];
          const std::uint8_t s = tok == hc_think_start_ ? 1 : tok == hc_think_end_ ? 0 : (p > 0 ? st[p - 1] : 0);
          st[p] = s;
          hc_cd_mask_host_[t] = s != 0 ? 1.0f : 0.0f;
        }
        if (!Check(hipMemcpy(hc_cd_mask_, hc_cd_mask_host_.data(), n * sizeof(float), hipMemcpyHostToDevice),
                   "loop cd mask", error_msg))
          return false;
        mask = hc_cd_mask_;
      }
      loop_hc_kernels::LoopCd(s_.res, hc_m0_ != nullptr ? hc_m0_ : hc_m_, mask, hc_cd_omega_, hc_cd_outlier_, n,
                              static_cast<std::uint32_t>(c.HcDim()), stream_);
      if (!Check(hipGetLastError(), "loop cd", error_msg))
        return false;
    }
  }
  if (res_bf16_active_ && s_.res_bf16 != nullptr) {
    CastBf16ToF32(s_.res_bf16, s_.res,
                  std::size_t{res_bf16_rows_} * c.HcDim(), stream_);
    res_bf16_active_ = false;
  }
  if (end_layer < c.num_layers) {
    return true;
  }
  for (auto* checkpoint : checkpoints) {
    if (checkpoint->hidden_rows != 0 &&
        !Check(hipMemcpyAsync(checkpoint->state->mtp_.target_hidden,
                              s_.res + std::size_t{checkpoint->tokens -
                                                   checkpoint->hidden_rows} *
                                           c.HcDim(),
                              std::size_t{checkpoint->hidden_rows} * c.HcDim() *
                                  sizeof(float),
                              hipMemcpyDeviceToDevice, stream_),
               "checkpoint hidden rows", error_msg))
      return false;
    PrefillPhase head_phase(false);
    if (!HcMix(model_->hc_head(),
               s_.res + std::size_t{checkpoint->tokens - 1} * c.HcDim(), false,
               s_.mixed, nullptr, 1, error_msg) ||
        !Dense(model_->output(), s_.mixed, s_.logits, 1, error_msg) ||
        !Check(hipMemcpyAsync(checkpoint->logits.data(), s_.logits,
                              std::size_t{c.vocab_size} * sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               "checkpoint logits", error_msg))
      return false;
  }
  // Prefill catches up immediately from shared scratch. Only the short tail
  // needed across calls belongs to this session.
  const auto kept =
      std::min(!checkpoints.empty() && checkpoints.back()->tokens < n
                   ? n - checkpoints.back()->tokens
                   : n,
               options_.max_speculative);
  if (session.mtp_enabled_ &&
      !Check(hipMemcpyAsync(
                 session.mtp_.target_hidden,
                 s_.res + static_cast<std::size_t>(n - kept) * c.HcDim(),
                 static_cast<std::size_t>(kept) * c.HcDim() * sizeof(float),
                 hipMemcpyDeviceToDevice, stream_),
             "hidden keep", error_msg)) {
    return false;
  }
  if (n_logits > 0) {
    PrefillPhase head_phase(false);
    // Only the requested tail needs the head's normalization.
    const std::size_t skip = static_cast<std::size_t>(n - n_logits);
    const DeviceMixer& head = model_->hc_head();
    if (!HcMix(head, s_.res + skip * c.HcDim(), false, s_.mixed, nullptr,
               n_logits, error_msg)) {
      return false;
    }
    const bool use_screen =
        screen_logits && model_->has_head_screen() &&
        n_logits >= 1 && n_logits <= kVecBatch &&
        s_.head_screen.rough != nullptr;
    if (use_screen) {
      const void* ready = ReadyQ8(s_.mixed, n_logits, c.hidden_size);
      if (ready == nullptr) {
        void* slot = s_.x_q8[q8_slot_];
        q8_slot_ ^= 1u;
        if (fniq_mmq_quantize_q8_1(s_.mixed, slot, static_cast<int>(n_logits),
                                   static_cast<int>(c.hidden_size), stream_) != 0) {
          AssignError(error_msg, "head screen activation quantization failed");
          return false;
        }
        ready = slot;
      }
      fniq_mmq::fniq_head_screen_q6k_run(
          model_->output().data, model_->head_screen(), s_.head_screen,
          ready, s_.logits, static_cast<int>(n_logits),
          static_cast<int>(c.hidden_size / 32), 0.0, stream_);
    } else if (!Dense(model_->output(), s_.mixed, s_.logits, n_logits,
                      error_msg)) {
      return false;
    }
    if (download_logits &&
        !Check(hipMemcpyAsync(logits_host_, s_.logits,
                              static_cast<std::size_t>(n_logits) *
                                  c.vocab_size * sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               "logits download", error_msg)) {
      return false;
    }
  }
  return true;
}

bool Executor::Rollback(Session& session, std::uint32_t keep,
                        std::string* error_msg, float* logits,
                        bool defer_to_session) const {
  const Config& c = config();
  const std::uint32_t n = session.spec_tokens_;
  if (n == 0 || keep == 0 || keep > n) {
    AssignError(error_msg, "rollback outside the pending speculative batch");
    return false;
  }
  const bool chained = std::exchange(session.chain_spec_, false);
  if (session.continuation_hooks_ && keep < n) {
    const auto end = session.spec_base_ + keep;
    session.continuation_hooks_->BeforeWrite(
        false, end, session.position_,
        std::min(session.blocks_, end / c.compress_ratio), session.blocks_);
  }
  session.spec_tokens_ = 0;
  if (logits != nullptr) {
    if (!Check(hipMemcpyAsync(
                   logits_host_,
                   VerificationLogits() +
                       static_cast<std::size_t>(keep - 1) * c.vocab_size,
                   c.vocab_size * sizeof(float), hipMemcpyDeviceToHost, stream_),
               "frontier download", error_msg)) {
      return false;
    }
  } else if (defer_to_session) {
    if (session.deferred_logits_ == nullptr) {
      AssignError(error_msg, "session has no deferred logits buffer");
      return false;
    }
    if (!Check(hipMemcpyAsync(
                   session.deferred_logits_,
                   VerificationLogits() +
                       static_cast<std::size_t>(keep - 1) * c.vocab_size,
                   c.vocab_size * sizeof(float), hipMemcpyDeviceToDevice,
                   stream_),
               "deferred frontier copy", error_msg)) {
      return false;
    }
  }
  if (keep == n && logits == nullptr) {
    return true;
  }
  if (keep < n) {
    const std::size_t conv_elems =
        static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
    const std::size_t state_elems = GdnRollbackRowFloats(
        0, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim);
    // A wide verification (ForwardWide) ran consecutive segments of at most
    // eight rows. Cut back within the segment holding the last kept row;
    // keeping a whole segment restores the next one's starting state.
    constexpr std::uint32_t kSegment =
        static_cast<std::uint32_t>(sizeof(RollbackRows::rows) /
                                   sizeof(float*)) +
        1;
    const std::uint32_t segment = (keep - 1) / kSegment;
    const std::uint32_t local = keep - segment * kSegment;
    const bool whole = local == std::min(kSegment, n - segment * kSegment);
    if (segment != 0 || whole) {
      if (n <= kSegment || wide_segments_.size() < (n - 1) / kSegment) {
        AssignError(error_msg, "rollback outside the wide verification");
        return false;
      }
    }
    const WideSegment* start = whole ? &wide_segments_[segment] : nullptr;
    const WideSegment* rows =
        !whole && segment != 0 ? &wide_segments_[segment - 1] : nullptr;
    const std::size_t slot = local - 1;
    const std::size_t active_states = std::min(
        session.linear_.size(),
        static_cast<std::size_t>(loop_.StateCount(c.num_layers)));
    // Upstream gufo #1459: if the verified pass was chained, dropping the
    // rejected tail rows from the ring + deferring conv_state is O(1) host work!
    bool batched_gdn = false;
    if (chained) {
      if (start != nullptr || rows != nullptr ||
          session.chain_rows_ < n - keep) {
        AssignError(error_msg, "chained rollback outside its pass");
        return false;
      }
      session.chain_rows_ -= n - keep;
      session.gdn_conv_pending_ = keep;
      batched_gdn = true;
    }
    // Upstream gufo #1433: restore every linear-attention layer's state and
    // convolution history in a single GPU launch when aligned.
    if (!batched_gdn && start == nullptr) {
      GdnRestoreLayers batch;
      bool fits = true;
      for (std::size_t il = 0; il < active_states && fits; ++il) {
        auto& l = session.linear_[il];
        if (l.state == nullptr)
          continue;
        if (batch.count == GdnRestoreLayers::kMax) {
          fits = false;
          break;
        }
        const auto& conv_rows = rows ? rows->conv[il] : l.conv_snapshots;
        batch.state[batch.count] = l.state;
        batch.rows[batch.count] = rows ? rows->state[il] : l.state_snapshots;
        batch.conv[batch.count] = l.conv_state;
        batch.conv_src[batch.count++] = conv_rows.rows[slot];
      }
      batched_gdn =
          fits && batch.count > 0 && conv_elems <= UINT32_MAX &&
          RestoreGdnLayers(batch, local, c.ssm_num_k_heads, c.ssm_num_v_heads,
                           static_cast<std::uint32_t>(conv_elems), stream_);
      if (batched_gdn && !Check(hipGetLastError(), "state rollback", error_msg))
        return false;
    }
    for (std::size_t il = 0; il < active_states && !batched_gdn; ++il) {
      auto& l = session.linear_[il];
      if (l.state == nullptr) {
        continue;
      }
      if (start != nullptr) {
        if (!Check(hipMemcpyAsync(l.state, start->state_start[il],
                                  state_elems * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream_),
                   "state rollback", error_msg) ||
            !Check(hipMemcpyAsync(l.conv_state, start->conv_start[il],
                                  conv_elems * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream_),
                   "conv rollback", error_msg))
          return false;
        continue;
      }
      const auto& state_rows = rows ? rows->state[il] : l.state_snapshots;
      const auto& conv_rows = rows ? rows->conv[il] : l.conv_snapshots;
      RestoreGdnState(l.state, state_rows, local, c.ssm_num_k_heads,
                      c.ssm_num_v_heads, stream_);
      if (!Check(hipGetLastError(), "state rollback", error_msg) ||
          !Check(hipMemcpyAsync(l.conv_state, conv_rows.rows[slot],
                                conv_elems * sizeof(float),
                                hipMemcpyDeviceToDevice, stream_),
                 "conv rollback", error_msg)) {
        return false;
      }
    }
    if (session.ple_history_ != nullptr) {
      const std::size_t hist =
          static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim();
      const float* source = start  ? start->ple_start
                            : rows ? rows->ple.rows[slot]
                                   : session.ple_snapshots_.rows[slot];
      if (!Check(
              hipMemcpyAsync(session.ple_history_, source, hist * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_),
              "PLE rollback", error_msg)) {
        return false;
      }
      session.ngram_ = session.ngram_snapshots_[keep - 1];
    }
    session.position_ = session.spec_base_ + keep;
    // Pooled block keys past the kept prefix are stale; they are rebuilt
    // from the raw keys when needed.
    session.blocks_ =
        c.compress_ratio == 0
            ? 0
            : std::min(session.blocks_, session.position_ / c.compress_ratio);
  }
  if (logits != nullptr) {
    if (!Check(hipStreamSynchronize(stream_), "rollback", error_msg)) {
      return false;
    }
    mtp_kv_pending_ = false;
    std::copy_n(logits_host_, c.vocab_size, logits);
  }
  return true;
}

constexpr std::array<char, 8> kSnapshotMagic{'Q', 'F', 'N', 'S',
                                             'N', 'A', 'P', '6'};

/// Fixed header ahead of the section bytes. It carries every geometry
/// value the section sizes derive from, so a payload of another artifact
/// or executor configuration is rejected before anything is copied.
struct SnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t num_layers;
  std::uint32_t full_attention_interval;
  std::uint32_t conv_elems;
  std::uint32_t state_elems;
  std::uint32_t kv_row;
  std::uint32_t indexer_head_dim;
  std::uint32_t compress_ratio;
  std::uint32_t hc_dim;
  std::uint32_t ple_elems;
  std::uint32_t has_mtp;
  std::uint32_t position;
  std::uint32_t blocks;
  std::uint32_t mtp_position;
  std::uint32_t mtp_blocks;
  std::uint32_t mtp_residual_valid;
  std::uint32_t hidden_rows;
  std::uint32_t image_count;
  // Rotated K depends on the rope scaling at every position.
  float rope_factor;
  std::uint32_t rope_original_context;
  float rope_beta_fast;
  float rope_beta_slow;
  std::array<std::int32_t, Config::kMaxPleNgram - 1> ngram_prev;
  std::uint64_t payload_bytes;
};
static_assert(std::is_trivially_copyable_v<SnapshotHeader>);
// The four rope fields must not push payload_bytes off its 8-byte alignment.
static_assert(offsetof(SnapshotHeader, payload_bytes) == 104);

namespace {

SnapshotHeader MakeSnapshotHeader(const Config& c, bool has_mtp,
                                  const Session& session,
                                  const loop::Plan& loop) {
  SnapshotHeader h{};
  // tobu (TOB-88): ohne Loop-Plan unverändert kSnapshotMagic; mit Plan steht er in der Kennung (WalkSnapshot).
  h.magic = loop::SnapshotMagic(loop, kSnapshotMagic);
  h.num_layers = c.num_layers;
  h.full_attention_interval = c.full_attention_interval;
  h.conv_elems = (c.ssm_conv_kernel - 1) * c.SsmConvChannels();
  h.state_elems = c.ssm_num_v_heads * c.ssm_head_dim * c.ssm_head_dim;
  h.kv_row = c.AttentionKvDim();
  h.indexer_head_dim = c.indexer_head_dim;
  h.compress_ratio = c.compress_ratio;
  h.hc_dim = c.HcDim();
  h.ple_elems = c.ple_layer >= 0 ? c.PleConvHistory() * c.HcDim() : 0;
  h.has_mtp = has_mtp ? 1 : 0;
  h.position = session.position();
  h.image_count = std::ranges::count_if(
      session.VisionLayout().images,
      [&](const auto& image) { return image.offset < h.position; });
  // Disabled scaling has one disk-cache identity ("absolute-v1" from
  // RopePositionPolicy) regardless of whatever original_context/beta the
  // config happens to carry, so the header must normalize to the same
  // defaults rather than echo them raw (else two "off" configs that differ
  // only in those unused fields would collide on identity but disagree on
  // SameGeometry, and neither could restore the other's snapshot).
  const RopeScaling rope = NormalizedRopeScaling(c.rope_scaling);
  h.rope_factor = rope.factor;
  h.rope_original_context = rope.original_context;
  h.rope_beta_fast = rope.beta_fast;
  h.rope_beta_slow = rope.beta_slow;
  return h;
}

/// Whether `h` describes this executor's geometry (positions aside).
bool SameGeometry(const SnapshotHeader& h, const SnapshotHeader& mine) {
  return h.magic == mine.magic && h.num_layers == mine.num_layers &&
         h.full_attention_interval == mine.full_attention_interval &&
         h.conv_elems == mine.conv_elems && h.state_elems == mine.state_elems &&
         h.kv_row == mine.kv_row &&
         h.indexer_head_dim == mine.indexer_head_dim &&
         h.compress_ratio == mine.compress_ratio && h.hc_dim == mine.hc_dim &&
         h.ple_elems == mine.ple_elems && h.has_mtp == mine.has_mtp &&
         h.rope_factor == mine.rope_factor &&
         h.rope_original_context == mine.rope_original_context &&
         h.rope_beta_fast == mine.rope_beta_fast &&
         h.rope_beta_slow == mine.rope_beta_slow;
}

}  // namespace

template<typename Visit>
std::uint64_t Executor::WalkSnapshot(const SnapshotHeader& h,
                                     const Session* session, Visit&& visit) {
  std::uint64_t offset = sizeof(SnapshotHeader);
  const auto region = [&](void* device, std::uint64_t bytes, const char* what,
                          std::uint64_t row_bytes = 0, bool draft = false,
                          bool pooled = false) {
    if (bytes != 0 &&
        !visit(device, offset, bytes, what, row_bytes, draft, pooled)) {
      return false;
    }
    offset += bytes;
    return true;
  };
  const auto linear = [&](std::uint32_t il) -> const Session::LinearState* {
    return session != nullptr ? &session->linear_[il] : nullptr;
  };
  const auto attention =
      [&](std::uint32_t il) -> const Session::AttentionState* {
    return session != nullptr ? &session->attention_[il] : nullptr;
  };
  // tobu (TOB-88): Zustände der Wiederholungen hinter den Rumpfschichten (inaktiver Plan: genau 0 … num_layers-1).
  const loop::Plan plan = loop::PlanFromSnapshotMagic(h.magic);
  const std::uint32_t states = plan.StateCount(h.num_layers);
  if (session != nullptr &&
      (session->linear_.size() < states || session->attention_.size() < states))
    return 0;
  for (std::uint32_t il = 0; il < states; ++il) {
    if (((plan.LayerOfState(h.num_layers, il) + 1) % h.full_attention_interval) != 0) {
      const auto* l = linear(il);
      if (!region(l != nullptr ? l->conv_state : nullptr,
                  std::uint64_t{h.conv_elems} * sizeof(float), "conv state") ||
          !region(l != nullptr ? l->state : nullptr,
                  std::uint64_t{h.state_elems} * sizeof(float),
                  "recurrent state")) {
        return 0;
      }
    }
  }
  if (!region(session != nullptr ? session->ple_history_ : nullptr,
              std::uint64_t{h.ple_elems} * sizeof(float), "PLE history")) {
    return 0;
  }
  const std::uint64_t kv_bytes =
      std::uint64_t{h.position} * h.kv_row * sizeof(__half);
  const std::uint64_t index_row_bytes =
      std::uint64_t{h.indexer_head_dim} * sizeof(float);
  const std::uint32_t index_begin = h.blocks * h.compress_ratio;
  const std::uint32_t index_rows = h.position - index_begin;
  const std::uint64_t block_bytes =
      std::uint64_t{h.blocks} * h.indexer_head_dim * sizeof(__half);
  for (std::uint32_t il = 0; il < states; ++il) {
    if (((plan.LayerOfState(h.num_layers, il) + 1) % h.full_attention_interval) == 0) {
      const auto* at = attention(il);
      if (!region(at != nullptr ? at->k_cache : nullptr, kv_bytes, "K cache",
                  std::uint64_t{h.kv_row} * sizeof(__half)) ||
          !region(at != nullptr ? at->v_cache : nullptr, kv_bytes, "V cache",
                  std::uint64_t{h.kv_row} * sizeof(__half))) {
        return 0;
      }
      // Serialize only unpooled rows, in chronological order. The physical
      // ring may wrap, and a destination session may have another capacity.
      if (session == nullptr) {
        if (!region(nullptr, index_rows * index_row_bytes, "indexer keys"))
          return 0;
      } else {
        const auto first = index_begin & (session->index_capacity_ - 1);
        const auto tail =
            std::min(index_rows, session->index_capacity_ - first);
        if (!region(at->index_k + std::size_t{first} * h.indexer_head_dim,
                    tail * index_row_bytes, "indexer tail") ||
            !region(at->index_k, (index_rows - tail) * index_row_bytes,
                    "indexer wrap"))
          return 0;
      }
      if (!region(at != nullptr ? at->block_k : nullptr, block_bytes,
                  "pooled block keys",
                  std::uint64_t{h.indexer_head_dim} * sizeof(__half), false,
                  true))
        return 0;
    }
  }
  if (h.has_mtp != 0) {
    const auto* mtp = session != nullptr ? &session->mtp_ : nullptr;
    const std::uint32_t begin = h.mtp_blocks * h.compress_ratio;
    const std::uint32_t rows = h.mtp_position - begin;
    if (session == nullptr) {
      if (!region(nullptr, rows * index_row_bytes, "draft indexer keys"))
        return 0;
    } else {
      const auto first = begin & (session->index_capacity_ - 1);
      const auto tail = std::min(rows, session->index_capacity_ - first);
      if (!region(mtp->index_k + std::size_t{first} * h.indexer_head_dim,
                  tail * index_row_bytes, "draft indexer tail") ||
          !region(mtp->index_k, (rows - tail) * index_row_bytes,
                  "draft indexer wrap"))
        return 0;
    }
    if (!region(
            mtp ? mtp->block_k : nullptr,
            std::uint64_t{h.mtp_blocks} * h.indexer_head_dim * sizeof(__half),
            "draft pooled keys",
            std::uint64_t{h.indexer_head_dim} * sizeof(__half), true, true))
      return 0;
    const std::uint64_t mtp_kv_bytes =
        std::uint64_t{h.mtp_position} * h.kv_row * sizeof(__half);
    if (!region(mtp != nullptr ? mtp->k_cache : nullptr, mtp_kv_bytes,
                "draft K cache", std::uint64_t{h.kv_row} * sizeof(__half),
                true) ||
        !region(mtp != nullptr ? mtp->v_cache : nullptr, mtp_kv_bytes,
                "draft V cache", std::uint64_t{h.kv_row} * sizeof(__half),
                true) ||
        !region(
            mtp != nullptr ? mtp->h : nullptr,
            h.mtp_residual_valid ? std::uint64_t{h.hc_dim} * sizeof(float) : 0,
            "draft residual") ||
        !region(mtp != nullptr ? mtp->target_hidden : nullptr,
                std::uint64_t{h.hidden_rows} * h.hc_dim * sizeof(float),
                "kept trunk rows")) {
      return 0;
    }
  }
  return offset +
         std::uint64_t{h.image_count} * sizeof(qwen_iq::vision::ImageGrid);
}

std::uint64_t Executor::SnapshotBytes(const Session& session,
                                      std::uint32_t hidden_rows) const {
  SnapshotHeader h =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session, loop_);
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.mtp_residual_valid = session.mtp_.residual_valid;
  h.hidden_rows = hidden_rows;
  return WalkSnapshot(h, nullptr,
                      [](void*, std::uint64_t, std::uint64_t, const char*,
                         std::uint64_t, bool, bool) { return true; });
}

bool Executor::SaveSnapshot(const Session& session, std::uint32_t hidden_rows,
                            std::span<std::uint8_t> payload,
                            std::string* error_msg,
                            std::shared_ptr<SnapshotState>* deferred,
                            std::shared_ptr<void> storage) const {
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  if (session.spec_tokens_ != 0) {
    AssignError(error_msg,
                "snapshot with a pending speculative batch; roll back first");
    return false;
  }
  if (!MaterializeGdn(session, error_msg))
    return false;
  if (hidden_rows > session.position_ ||
      hidden_rows > options_.max_speculative) {
    AssignError(error_msg, "kept trunk rows exceed the position or batch");
    return false;
  }
  SnapshotHeader h =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session, loop_);
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.mtp_residual_valid = session.mtp_.residual_valid;
  h.hidden_rows = hidden_rows;
  h.ngram_prev = session.ngram_.prev;
  h.payload_bytes = SnapshotBytes(session, hidden_rows);
  if (payload.size() != h.payload_bytes) {
    AssignError(error_msg, "snapshot buffer size does not match the payload");
    return false;
  }
  std::shared_ptr<SnapshotState> pending;
  const auto transfer = GetSnapshotAllocator()->Transfer();
  if (deferred) {
    if (!storage) {
      AssignError(error_msg, "borrowed snapshot needs owned payload storage");
      return false;
    }
    if (!session.snapshots_)
      session.snapshots_ =
          std::make_shared<SnapshotRegistry>(GetSnapshotAllocator());
    pending = std::make_shared<SnapshotState>();
    pending->registry_ = session.snapshots_;
    if (!session.snapshot_lineage_)
      session.snapshot_lineage_ = std::make_shared<SnapshotLineage>();
    pending->lineage_ = session.snapshot_lineage_;
    pending->storage_ = std::move(storage);
    pending->payload_ = payload.data();
    std::uint64_t mutable_prefix = sizeof(SnapshotHeader);
    (void)WalkSnapshot(h, nullptr,
                       [&](void*, std::uint64_t offset, std::uint64_t bytes,
                           const char*, std::uint64_t row_bytes, bool, bool) {
                         if (row_bytes != 0)
                           return false;
                         mutable_prefix = offset + bytes;
                         return true;
                       });
    std::uint64_t extra_bytes = 0;
    (void)WalkSnapshot(h, nullptr,
                       [&](void*, std::uint64_t offset, std::uint64_t bytes,
                           const char*, std::uint64_t row_bytes, bool, bool) {
                         if (row_bytes == 0 && offset >= mutable_prefix)
                           extra_bytes += bytes;
                         return true;
                       });
    pending->mutable_offset_ = sizeof(SnapshotHeader);
    pending->mutable_bytes_ = mutable_prefix - sizeof(SnapshotHeader);
    try {
      pending->mutable_storage_ =
          session.snapshots_->allocator->AllocateSpare(pending->mutable_bytes_);
      pending->mutable_device_ =
          static_cast<std::uint8_t*>(pending->mutable_storage_.get());
      if (extra_bytes != 0) {
        pending->extra_storage_ =
            session.snapshots_->allocator->Allocate(extra_bytes);
        pending->extra_bytes_ = extra_bytes;
      }
    } catch (const SnapshotDeviceExhausted&) {
      // No device room to freeze this capture: copy it to its host payload.
      pending.reset();
    }
  }
  if (!pending)
    PopulateSnapshotPrefix(payload.data(), payload.size());
  std::memcpy(payload.data(), &h, sizeof(h));
  const auto grid_bytes =
      std::size_t{h.image_count} * sizeof(qwen_iq::vision::ImageGrid);
  if (grid_bytes != 0) {
    std::memcpy(payload.data() + payload.size() - grid_bytes,
                session.VisionLayout().images.data(), grid_bytes);
  }
  std::uint64_t extra_used = 0;
  const bool saved =
      WalkSnapshot(
          h, &session,
          [&](void* device, std::uint64_t offset, std::uint64_t bytes,
              const char*, std::uint64_t row_bytes, bool draft, bool pooled) {
            if (!session.CheckCancellation(error_msg))
              return false;
            if (pending && row_bytes != 0) {
              pending->regions_.push_back({device,
                                           payload.data() + offset,
                                           bytes,
                                           bytes,
                                           bytes,
                                           row_bytes,
                                           draft,
                                           pooled,
                                           {}});
            } else {
              auto* destination = payload.data() + offset;
              auto kind = hipMemcpyDeviceToHost;
              if (pending && offset >= pending->mutable_offset_ &&
                  offset + bytes <=
                      pending->mutable_offset_ + pending->mutable_bytes_) {
                destination = pending->mutable_device_ + offset -
                              pending->mutable_offset_;
                kind = hipMemcpyDeviceToDevice;
              } else if (pending && pending->extra_storage_) {
                if (extra_used + bytes > pending->extra_bytes_)
                  throw std::logic_error("snapshot extra regions overflow");
                destination =
                    static_cast<std::uint8_t*>(pending->extra_storage_.get()) +
                    extra_used;
                kind = hipMemcpyDeviceToDevice;
                pending->extras_.push_back({offset, bytes, destination});
                extra_used += bytes;
              }
              if (pending)
                transfer->Enqueue(destination, device, bytes, kind);
              else
                transfer->Copy(destination, device, bytes);
            }
            return true;
          }) != 0;
  transfer->Finish();
  if (saved && pending) {
    std::lock_guard lock(session.snapshots_->mutex);
    std::erase_if(session.snapshots_->pending,
                  [](const auto& entry) { return entry.expired(); });
    session.snapshots_->pending.push_back(pending);
    session.snapshot_position_ =
        std::max(session.snapshot_position_, session.position_);
    session.snapshot_mtp_position_ =
        std::max(session.snapshot_mtp_position_, session.mtp_.position);
    *deferred = std::move(pending);
  }
  return saved;
}

std::uint64_t Executor::PrefillCheckpointBytes(const Session& session,
                                               std::uint32_t position) const {
  const auto& c = config();
  auto h = MakeSnapshotHeader(c, session.mtp_enabled_, session, loop_);
  h.position = position;
  h.blocks = c.compress_ratio > 0 && position > c.indexer_top_k
                 ? position / c.compress_ratio
                 : session.blocks_;
  if (session.mtp_enabled_) {
    h.mtp_position = position - 1;
    h.mtp_blocks = h.mtp_position > c.indexer_top_k
                       ? h.mtp_position / c.compress_ratio
                       : session.mtp_.blocks;
    h.hidden_rows =
        std::min(position - session.position_, options_.max_speculative);
  }
  return WalkSnapshot(h, nullptr,
                      [](void*, std::uint64_t, std::uint64_t, const char*,
                         std::uint64_t, bool, bool) { return true; });
}

bool Executor::RestoreSnapshot(Session& session,
                               std::span<const std::uint8_t> payload,
                               SnapshotInfo* info, std::string* error_msg,
                               std::uint32_t next_drafts,
                               const SnapshotState* deferred) const {
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  if (payload.size() < sizeof(SnapshotHeader)) {
    AssignError(error_msg, "snapshot payload is truncated");
    return false;
  }
  SnapshotHeader h{};
  std::memcpy(&h, payload.data(), sizeof(h));
  const SnapshotHeader mine =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session, loop_);
  if (!SameGeometry(h, mine)) {
    AssignError(error_msg, "snapshot was taken with another model geometry");
    return false;
  }
  const std::uint32_t max_blocks =
      h.compress_ratio == 0 ? 0 : h.position / h.compress_ratio;
  if (h.image_count > h.position || h.position == 0 ||
      h.position > session.max_context_ || h.blocks > max_blocks ||
      h.mtp_position > h.position ||
      h.mtp_blocks > h.mtp_position / h.compress_ratio ||
      h.mtp_position - h.mtp_blocks * h.compress_ratio >
          session.index_capacity_ ||
      h.hidden_rows > h.position || h.hidden_rows > options_.max_speculative ||
      h.mtp_residual_valid > 1 ||
      (h.mtp_residual_valid != 0 && h.mtp_position == 0) ||
      (h.has_mtp == 0 && (h.mtp_position != 0 || h.hidden_rows != 0 ||
                          h.mtp_residual_valid != 0))) {
    AssignError(error_msg, "snapshot positions do not fit this session");
    return false;
  }
  if (h.position - h.blocks * h.compress_ratio > session.index_capacity_) {
    AssignError(error_msg, "unpooled indexer rows exceed the ring capacity");
    return false;
  }
  if (h.payload_bytes != payload.size() ||
      WalkSnapshot(h, nullptr,
                   [](void*, std::uint64_t, std::uint64_t, const char*,
                      std::uint64_t, bool, bool) { return true; }) !=
          payload.size()) {
    AssignError(error_msg, "snapshot payload size does not match its header");
    return false;
  }
  qwen_iq::vision::RopeLayout layout;
  layout.images.resize(h.image_count);
  const auto grid_bytes =
      layout.images.size() * sizeof(qwen_iq::vision::ImageGrid);
  if (grid_bytes != 0) {
    std::memcpy(layout.images.data(),
                payload.data() + payload.size() - grid_bytes, grid_bytes);
  }
  try {
    layout.Validate(session.max_context_);
  } catch (const std::exception& e) {
    AssignError(error_msg, e.what());
    return false;
  }
  if (!layout.images.empty() &&
      layout.Prefix(h.position) != session.VisionLayout().Prefix(h.position)) {
    AssignError(error_msg,
                "image snapshot layout does not match its prompt attachment");
    return false;
  }
  if (layout.images.empty())
    session.ConfigureVision(nullptr, nullptr, stream_);
  // The session's queued work targets buffers the copies overwrite.
  if (!Check(hipStreamSynchronize(stream_), "restore drain", error_msg)) {
    return false;
  }
  const bool borrowed = deferred && deferred->registry_ == session.snapshots_;
  std::unique_lock<std::mutex> snapshot_lock;
  std::unique_lock<std::mutex> source_lock;
  if (session.snapshots_)
    snapshot_lock =
        std::unique_lock(session.snapshots_->mutex, std::defer_lock);
  if (deferred && !borrowed)
    source_lock = std::unique_lock(deferred->registry_->mutex, std::defer_lock);
  if (snapshot_lock.mutex() && source_lock.mutex())
    std::lock(snapshot_lock, source_lock);
  else if (snapshot_lock.mutex())
    snapshot_lock.lock();
  else if (source_lock.mutex())
    source_lock.lock();
  if (session.snapshots_ && session.snapshots_->failure)
    std::rethrow_exception(session.snapshots_->failure);
  if (deferred && deferred->registry_->failure)
    std::rethrow_exception(deferred->registry_->failure);
  // A same-session restore retains the still-live prefix. Only detached rows
  // are uploaded. Save other checkpoints' overwritten suffixes first.
  std::uint32_t trunk_keep = 0;
  std::uint32_t draft_keep = 0;
  std::uint32_t trunk_blocks = 0;
  std::uint32_t draft_blocks = 0;
  if (borrowed) {
    trunk_keep = h.position;
    draft_keep = h.mtp_position;
    trunk_blocks = h.blocks;
    draft_blocks = h.mtp_blocks;
    for (const auto& region : deferred->regions_) {
      const auto rows =
          static_cast<std::uint32_t>(region.live_bytes / region.row_bytes);
      if (region.pooled) {
        if (region.draft)
          draft_blocks = std::min(draft_blocks, rows);
        else
          trunk_blocks = std::min(trunk_blocks, rows);
      } else {
        if (region.draft)
          draft_keep = std::min(draft_keep, rows);
        else
          trunk_keep = std::min(trunk_keep, rows);
      }
    }
  } else if (deferred) {
    const auto common = SnapshotLineage::Common(
        session.snapshot_lineage_, deferred->lineage_,
        {std::min(session.position_, h.position),
         std::min(session.mtp_.position, h.mtp_position),
         std::min(session.blocks_, h.blocks),
         std::min(session.mtp_.blocks, h.mtp_blocks)});
    trunk_keep = common[0];
    draft_keep = common[1];
    trunk_blocks = common[2];
    draft_blocks = common[3];
  }
  trunk_blocks = h.compress_ratio
                     ? std::min(trunk_blocks, trunk_keep / h.compress_ratio)
                     : 0;
  draft_blocks = h.compress_ratio
                     ? std::min(draft_blocks, draft_keep / h.compress_ratio)
                     : 0;
  auto restored_lineage =
      deferred ? std::make_shared<SnapshotLineage>(
                     deferred->lineage_,
                     SnapshotLineage::Rows{h.position, h.mtp_position, h.blocks,
                                           h.mtp_blocks})
               : nullptr;
  if (session.snapshots_) {
    session.snapshots_->Preserve(trunk_keep, draft_keep, trunk_blocks,
                                 draft_blocks);
  }
  // If restoration fails after a partial write, no provenance may survive.
  session.snapshot_lineage_.reset();
  // Every live state region is overwritten below. Retain only scratch that
  // the restored operation can use; this never allocates new rollback rows.
  // Explicit reset and failed restoration still release all scratch.
  const auto remaining = session.max_context_ - h.position;
  session.TrimRollback(std::min({next_drafts, options_.max_speculative - 1,
                                 remaining ? remaining - 1 : 0}));
  // A borrowed restore may reuse its source slot. Keep recorded graphs, but
  // let unrecorded shapes run eagerly once in the restored request before
  // recording them, just as they would in a fresh execution slot.
  std::erase_if(session.warmed_,
                [&](const auto key) { return !session.graphs_.contains(key); });
  std::unique_ptr<gufo::hip::SnapshotTransfer> fork_transfer;
  const auto upload = [&](void* device, const std::uint8_t* source,
                          std::uint64_t bytes, const char* what,
                          hipMemcpyKind kind = hipMemcpyHostToDevice) {
    if (!session.CheckCancellation(error_msg))
      return false;
    if (deferred) {
      if (!fork_transfer)
        fork_transfer = GetSnapshotAllocator()->Transfer();
      fork_transfer->Enqueue(device, source, bytes, kind);
      return true;
    }
    return Check(hipMemcpy(device, source, bytes, hipMemcpyHostToDevice), what,
                 error_msg);
  };

  if (WalkSnapshot(
          h, &session,
          [&](void* device, std::uint64_t offset, std::uint64_t bytes,
              const char* what, std::uint64_t row_bytes, bool draft,
              bool pooled) {
            const auto original_offset = offset;
            const auto original_bytes = bytes;
            if (deferred && row_bytes != 0) {
              auto rows = draft ? draft_keep : trunk_keep;
              if (pooled)
                rows = draft ? draft_blocks : trunk_blocks;
              const auto skip =
                  std::min(bytes, std::uint64_t{rows} * row_bytes);
              device = static_cast<std::uint8_t*>(device) + skip;
              offset += skip;
              bytes -= skip;
            }
            if (deferred && !borrowed && row_bytes != 0) {
              // Fork directly from the source's still-live prefix.
              // Its detached tail is already present in the payload.
              // Hold both registries until the copy completes so a
              // reset or destruction cannot invalidate either side.
              for (const auto& region : deferred->regions_) {
                if (region.host != payload.data() + original_offset)
                  continue;
                const auto skip = offset - original_offset;
                const auto copied =
                    region.live_bytes > skip
                        ? std::min(bytes, region.live_bytes - skip)
                        : 0;
                if (copied != 0) {
                  if (!session.CheckCancellation(error_msg))
                    return false;
                  if (!fork_transfer)
                    fork_transfer = GetSnapshotAllocator()->Transfer();
                  fork_transfer->Enqueue(
                      device,
                      static_cast<const std::uint8_t*>(region.device) + skip,
                      copied, hipMemcpyDeviceToDevice);
                }
                device = static_cast<std::uint8_t*>(device) + copied;
                offset += copied;
                bytes -= copied;
                break;
              }
            }
            if (bytes == 0)
              return true;
            if (deferred && row_bytes != 0) {
              for (const auto& region : deferred->regions_) {
                if (region.host != payload.data() + original_offset ||
                    region.saved.empty())
                  continue;
                const auto skip = offset - original_offset;
                for (const auto& saved : region.saved) {
                  const auto begin = std::max(skip, saved.offset);
                  const auto end =
                      std::min(original_bytes, saved.offset + saved.bytes);
                  if (begin < end) {
                    if (!session.CheckCancellation(error_msg))
                      return false;
                    if (!fork_transfer)
                      fork_transfer = GetSnapshotAllocator()->Transfer();
                    fork_transfer->Enqueue(
                        static_cast<std::uint8_t*>(device) + begin - skip,
                        saved.chunk->device + begin - saved.offset, end - begin,
                        hipMemcpyDeviceToDevice);
                  }
                }
                return true;
              }
            }
            const auto* source = payload.data() + offset;
            auto kind = hipMemcpyHostToDevice;
            if (deferred && deferred->mutable_storage_ &&
                offset >= deferred->mutable_offset_ &&
                offset + bytes <=
                    deferred->mutable_offset_ + deferred->mutable_bytes_) {
              source = deferred->mutable_device_ + offset -
                       deferred->mutable_offset_;
              kind = hipMemcpyDeviceToDevice;
            } else if (deferred && deferred->extra_storage_ && row_bytes == 0) {
              // The destination may split a ring region differently from the
              // source, so copy every overlapping frozen piece.
              auto* target = static_cast<std::uint8_t*>(device);
              for (const auto& extra : deferred->extras_) {
                const auto begin = std::max(offset, extra.offset);
                const auto end =
                    std::min(offset + bytes, extra.offset + extra.bytes);
                if (begin < end &&
                    !upload(target + (begin - offset),
                            extra.device + (begin - extra.offset), end - begin,
                            what, hipMemcpyDeviceToDevice))
                  return false;
              }
              return true;
            }
            return upload(device, source, bytes, what, kind);
          }) == 0) {
    if (fork_transfer)
      fork_transfer->Finish();
    if (snapshot_lock.owns_lock())
      snapshot_lock.unlock();
    session.Reset();
    return false;
  }
  if (fork_transfer)
    fork_transfer->Finish();
  session.RestoreVisionLayout(layout, stream_);
  session.position_ = h.position;
  session.blocks_ = h.blocks;
  session.mtp_.position = h.mtp_position;
  session.mtp_.blocks = h.mtp_blocks;
  session.mtp_.residual_valid = h.mtp_residual_valid != 0;
  session.snapshot_lineage_ = std::move(restored_lineage);
  if (borrowed)
    for (auto& region : deferred->regions_)
      region.live_bytes = region.bytes;
  session.snapshot_position_ = borrowed ? h.position : trunk_keep;
  session.snapshot_mtp_position_ = borrowed ? h.mtp_position : draft_keep;
  session.spec_base_ = h.position;
  session.spec_tokens_ = 0;
  session.ngram_.prev = h.ngram_prev;
  if (info != nullptr) {
    info->position = h.position;
    info->hidden_rows = h.hidden_rows;
  }
  return true;
}

bool Executor::ReadDeferredLogits(const Session& session,
                                  std::span<float> logits,
                                  std::string* error_msg) const {
  const auto vocab = config().vocab_size;
  if (session.owner_ != this || session.deferred_logits_ == nullptr ||
      logits.size() != vocab) {
    AssignError(error_msg, "invalid deferred logits read");
    return false;
  }
  if (!Check(hipMemcpyAsync(logits_host_, session.deferred_logits_,
                            vocab * sizeof(float), hipMemcpyDeviceToHost,
                            stream_),
             "deferred logits download", error_msg) ||
      !Check(hipStreamSynchronize(stream_), "deferred logits sync",
             error_msg)) {
    return false;
  }
  mtp_kv_pending_ = false;
  std::copy_n(logits_host_, vocab, logits.data());
  return true;
}

bool Executor::ReadVerificationRows(std::uint32_t row, std::span<float> logits,
                                    std::string* error_msg) const {
  const auto vocab = config().vocab_size;
  const auto rows = std::max(options_.max_speculative, wide_rows_);
  if (row >= rows || logits.empty() || logits.size() % vocab != 0 ||
      logits.size() / vocab > rows - row) {
    AssignError(error_msg, "invalid verification row");
    return false;
  }
  return Check(hipMemcpyAsync(logits.data(), VerificationLogits() + row * vocab,
                              logits.size_bytes(), hipMemcpyDeviceToHost,
                              stream_),
               "constrained verification row download", error_msg) &&
         Check(hipStreamSynchronize(stream_), "constrained verification",
               error_msg);
}

bool Executor::GreedyMtpPredictions(std::span<ArgmaxCandidate> predictions,
                                    const sampling::SamplerState& sampler,
                                    std::span<const std::int32_t> drafts,
                                    std::string* error_msg) const {
  const auto rows = predictions.size();
  if (rows > 7 && rows < wide_rows_ && drafts.size() == rows &&
      selected_logits_ != nullptr) {
    // A wide copy verification: rows of at most seven at a time, each with
    // the penalty history of the drafts before it.
    const float* logits = selected_logits_;
    auto tentative = sampler.WithoutConstraint();
    bool ok = true;
    for (std::size_t first = 0; ok && first < rows; first += 7) {
      const auto count = std::min<std::size_t>(7, rows - first);
      selected_logits_ = logits + first * config().vocab_size;
      ok = GreedyMtpPredictions(predictions.subspan(first, count), tentative,
                                drafts.subspan(first, count), error_msg);
      for (std::size_t i = first; ok && i < first + count; ++i)
        tentative.Accept(static_cast<sampling::TokenId>(drafts[i]));
    }
    selected_logits_ = logits;
    return ok;
  }
  if (rows == 0 || rows > options_.max_logit_rows || rows > 8 ||
      (drafts.size() != rows && drafts.size() + 1 != rows) ||
      s_.mtp_ids == nullptr) {
    AssignError(error_msg, "invalid greedy MTP verification request");
    return false;
  }
  // Proposal selection has finished. Its two ID buffers and argmax scratch
  // can be reused until the next draft head overwrites them.
  const auto vocab = config().vocab_size;
  // Keep the host upload alive until the final stream synchronization. This
  // workspace is shared, never part of a session or its persistent snapshot.
  std::vector<sampling::TokenPenalty> penalties;
  if (sampler.config().penalties_enabled()) {
    penalties.reserve(rows * (sampler.penalties().size() + rows));
    // Drafts may violate the target grammar. Only their conditional penalty
    // history is needed here; FinishDecode checks each winner's grammar.
    auto tentative = sampler.WithoutConstraint();
    GreedyPenaltyRows batch{};
    for (std::size_t row = 0; row < rows; ++row) {
      const auto counts = tentative.penalties();
      penalties.insert(penalties.end(), counts.begin(), counts.end());
      batch.offsets[row + 1] = static_cast<std::uint32_t>(penalties.size());
      if (row + 1 < rows)
        tentative.Accept(static_cast<sampling::TokenId>(drafts[row]));
    }
    if (penalties.size() > verification_penalty_capacity_) {
      const auto capacity =
          std::max(penalties.size(), 2 * verification_penalty_capacity_);
      sampling::TokenPenalty* allocated = nullptr;
      if (!Check(hip::AllocateDevice(&allocated, capacity * sizeof(*allocated)),
                 "verification penalty allocation", error_msg))
        return false;
      (void)hipFree(verification_penalties_);
      verification_penalties_ = allocated;
      verification_penalty_capacity_ = capacity;
    }
    batch.penalties = verification_penalties_;
    if (!penalties.empty() &&
        !Check(hipMemcpyAsync(verification_penalties_, penalties.data(),
                              penalties.size() * sizeof(penalties.front()),
                              hipMemcpyHostToDevice, stream_),
               "verification penalty upload", error_msg))
      return false;
    const auto& config = sampler.config();
    PenalizedArgmax(
        VerificationLogits(), batch, config.repeat_penalty,
        config.frequency_penalty, config.presence_penalty,
        reinterpret_cast<PenaltyArgmaxCandidate*>(s_.mtp_scratch_ids),
        s_.mtp_argmax, rows, vocab, stream_);
  } else {
    gufo::hip_iq::LaunchBatchedGPUArgmax(
        VerificationLogits(), s_.mtp_ids, rows, vocab,
        {reinterpret_cast<float*>(s_.mtp_scratch_ids),
         MtpCandidateWorkspaceSize(vocab)},
        stream_);
    GatherArgmaxCandidates(VerificationLogits(), s_.mtp_ids, s_.mtp_argmax,
                           static_cast<std::uint32_t>(rows), vocab, stream_);
  }
  const bool copied = Check(
      hipMemcpyAsync(predictions.data(), s_.mtp_argmax,
                     predictions.size_bytes(), hipMemcpyDeviceToHost, stream_),
      "greedy MTP predictions download", error_msg);
  // Drain even after a failed download before releasing the upload source.
  const bool completed = Check(hipStreamSynchronize(stream_),
                               "greedy MTP verification", error_msg);
  if (completed)
    mtp_kv_pending_ = false;
  return copied && completed;
}

bool Executor::CanCompactWideVerification(const sampling::SamplerState& sampler,
                                          std::size_t rows) {
  return CanCompactMtpVerification(sampler) &&
         sampler.penalties().size() + rows + 8 <= kCompactPenaltyLimit;
}

bool Executor::CanCompactMtpVerification(
    const sampling::SamplerState& sampler) {
  const auto& config = sampler.config();
  return config.uses_random_sampling() && config.top_k > 0 &&
         std::size_t(config.top_k) <= kMtpCandidates &&
         config.min_keep <= kMtpCandidates &&
         sampler.penalties().size() + 8 <= kCompactPenaltyLimit &&
         !sampler.NeedsConstraintMask();
}

bool Executor::SampledMtpCandidates(
    std::span<std::span<const sampling::LogitCandidate>> output,
    const sampling::SamplerState& sampler, std::span<const std::int32_t> drafts,
    std::string* error_msg) const {
  const auto rows = output.size();
  if (rows > 7 && rows < wide_rows_ && drafts.size() == rows &&
      selected_logits_ != nullptr &&
      CanCompactWideVerification(sampler, rows)) {
    // A wide copy verification: rows of at most seven at a time, each with
    // the penalty history of the drafts before it, kept beyond the next
    // piece's download.
    const float* logits = selected_logits_;
    auto tentative = sampler.WithoutConstraint();
    wide_candidates_.resize(std::max(wide_candidates_.size(), rows));
    bool ok = true;
    for (std::size_t first = 0; ok && first < rows; first += 7) {
      const auto count = std::min<std::size_t>(7, rows - first);
      std::array<std::span<const sampling::LogitCandidate>, 7> piece{};
      selected_logits_ = logits + first * config().vocab_size;
      ok = SampledMtpCandidates(std::span(piece).first(count), tentative,
                                drafts.subspan(first, count), error_msg);
      for (std::size_t i = 0; ok && i < count; ++i) {
        auto& kept = wide_candidates_[first + i];
        kept.assign(piece[i].begin(), piece[i].end());
        output[first + i] = kept;
        tentative.Accept(static_cast<sampling::TokenId>(drafts[first + i]));
      }
    }
    selected_logits_ = logits;
    return ok;
  }
  if (rows == 0 || rows > 8 || rows > options_.max_speculative ||
      (drafts.size() != rows && drafts.size() + 1 != rows) ||
      verification_ids_ == nullptr || !CanCompactMtpVerification(sampler)) {
    AssignError(error_msg, "invalid compact MTP verification request");
    return false;
  }
  auto& penalties = verification_penalty_host_;
  penalties.clear();
  GreedyPenaltyRows batch{};
  auto tentative = sampler.WithoutConstraint();
  for (std::size_t row = 0; row < rows; ++row) {
    const auto counts = tentative.penalties();
    penalties.insert(penalties.end(), counts.begin(), counts.end());
    batch.offsets[row + 1] = penalties.size();
    if (row + 1 < rows)
      tentative.Accept(static_cast<sampling::TokenId>(drafts[row]));
  }
  batch.penalties = verification_penalties_;
  if (!penalties.empty() &&
      !Check(hipMemcpyAsync(verification_penalties_, penalties.data(),
                            penalties.size() * sizeof(penalties[0]),
                            hipMemcpyHostToDevice, stream_),
             "compact verification penalties", error_msg))
    return false;
  VerificationCandidates(VerificationLogits(), batch, verification_ids_,
                         verification_scratch_ids_, verification_candidates_,
                         rows, config().vocab_size, stream_);
  const auto count = rows * kMtpCandidates + penalties.size();
  const bool copied = Check(
      hipMemcpyAsync(verification_candidates_host_, verification_candidates_,
                     count * sizeof(sampling::LogitCandidate),
                     hipMemcpyDeviceToHost, stream_),
      "compact verification candidates", error_msg);
  const bool completed =
      Check(hipStreamSynchronize(stream_), "compact verification", error_msg);
  if (completed)
    mtp_kv_pending_ = false;
  if (!copied || !completed)
    return false;
  for (std::size_t row = 0; row < rows; ++row)
    output[row] = {
        verification_candidates_host_ + row * kMtpCandidates +
            batch.offsets[row],
        kMtpCandidates + batch.offsets[row + 1] - batch.offsets[row]};
  return true;
}

bool Executor::MtpForward(Session& session,
                          std::span<const std::int32_t> tokens,
                          std::int32_t hidden_row, MtpOutput output,
                          std::string* error_msg,
                          const float* hidden_source) const {
  DropReadyQ8();
  ++logit_epoch_;
  const auto n = static_cast<std::uint32_t>(tokens.size());
  if (session.owner_ != this ||
      std::any_of(tokens.begin(), tokens.end(), [&](auto t) {
        return t < 0 || static_cast<std::uint32_t>(t) >= config().vocab_size;
      })) {
    AssignError(error_msg, "invalid MTP session or token");
    return false;
  }
  if (!session.CheckCancellation(error_msg))
    return false;
  if (!session.mtp_enabled_) {
    AssignError(error_msg, "no MTP block loaded");
    return false;
  }

  if (n == 0 || n > options_.max_batch || (hidden_row < 0 && n != 1) ||
      (hidden_row >= 0 &&
       static_cast<std::uint32_t>(hidden_row) + n >
           (hidden_source
                ? options_.max_batch
                : std::max(options_.max_speculative, max_copy_rows())))) {
    AssignError(error_msg, "MTP batch outside the kept hidden rows");
    return false;
  }
  if (output.trace != nullptr &&
      !output.trace->Valid(config().hidden_size, config().HcDim())) {
    AssignError(error_msg, "invalid MTP trace destinations");
    return false;
  }
  if ((hidden_row < 0 && !session.mtp_.residual_valid) ||
      (output.kv_only &&
       (hidden_row < 0 || output.token != nullptr ||
        output.candidates != nullptr || output.trace != nullptr))) {
    AssignError(error_msg, "MTP residual requires a full known-hidden forward");
    return false;
  }
  const std::uint32_t pos = session.mtp_.position;
  if (pos + n > session.max_context_) {
    AssignError(error_msg, "MTP context is full");
    return false;
  }
  if (session.continuation_hooks_)
    session.continuation_hooks_->BeforeWrite(
        true, pos, pos + n, session.mtp_.blocks,
        pos + n > config().indexer_top_k ? (pos + n) / config().compress_ratio
                                         : session.mtp_.blocks);
  session.PreserveSnapshots(session.position_, session.mtp_.position);
  ++session.mutation_epoch_;
  session.mtp_.residual_valid = false;
  const auto& c = config();
  const bool sparse = pos + n > c.indexer_top_k;
  const auto complete = (pos + n) / c.compress_ratio;
  const auto pool = sparse ? complete - session.mtp_.blocks : 0;
  const auto graph_pool = n / c.compress_ratio + 1;
  const bool graph = teach_sink == nullptr && output.trace == nullptr && hidden_source == nullptr &&
                     n <= kVecBatch && pool <= graph_pool &&
                     pos + 1 >= session.VisionLayout().PrefixLength();
  static const bool async_kv_env = [] {
    const char* e = std::getenv("TOBU_FNX_ASYNC_MTP_KV");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  const bool async_kv = async_kv_env && output.kv_only && graph &&
                        output.token == nullptr && output.candidates == nullptr;
  if (async_kv && mtp_kv_pending_) {
    if (!Check(hipStreamSynchronize(stream_), "mtp kv sync", error_msg))
      return false;
    mtp_kv_pending_ = false;
  }
  Session::Control* ctrl_dst = async_kv ? mtp_kv_control_host_ : control_host_;
  std::int32_t* tok_dst = async_kv ? mtp_kv_tokens_host_ : tokens_host_;
  std::copy(tokens.begin(), tokens.end(), tok_dst);
  ctrl_dst->position = session.position_;
  ctrl_dst->blocks = session.blocks_;
  ctrl_dst->mtp_position = pos;
  ctrl_dst->hidden_row = hidden_row;
  ctrl_dst->mtp_blocks = session.mtp_.blocks;
  // Captured graphs bake in the head; key on the one this draft reads.
  const std::uint8_t draft_tier =
      (output.token != nullptr || output.candidates != nullptr)
          ? (output.draft_latin && !model_->draft_latin_output().empty()
                 ? 2U
                 : (UseDraftSubset(session, output.draft_subset) ? 1U : 0U))
          : 0U;
  const std::uint64_t key =
      static_cast<std::uint64_t>(n) |
      (static_cast<std::uint64_t>(hidden_row < 0) << 32) |
      (std::uint64_t{1} << 40) |
      (std::uint64_t{output.token != nullptr} << 41) |
      (std::uint64_t{output.candidates != nullptr} << 43) |
      (std::uint64_t{sparse} << 44) | (std::uint64_t{output.kv_only} << 45) |
      (static_cast<std::uint64_t>(draft_tier) << 46) |
      (std::uint64_t{async_kv} << 48);
  const auto body = [&] {
    return MtpBody(session, n, pos, output.token != nullptr,
                   output.candidates != nullptr, error_msg,
                   graph ? graph_pool : pool, hidden_source, output.trace,
                   output.kv_only, draft_tier, async_kv);
  };
  if (!Run(session, key, graph, body, error_msg, /*synchronize=*/!async_kv)) {
    return false;
  }
  if (async_kv)
    mtp_kv_pending_ = true;
  if (output.token != nullptr) {
    *output.token = mtp_token_host_[0];
    if (output.confidence != nullptr)
      *output.confidence = std::bit_cast<float>(mtp_token_host_[1]);
  }
  if (output.candidates != nullptr) {
    *output.candidates = *mtp_candidates_host_;
  }
  session.mtp_.position = pos + n;
  session.mtp_.residual_valid = !output.kv_only;
  if (sparse)
    session.mtp_.blocks = complete;
  return true;
}

bool Executor::MtpBody(Session& session, std::uint32_t n, std::uint32_t pos,
                       bool token, bool candidates, std::string* error_msg,
                       std::uint32_t pool_grid, const float* hidden_source,
                       MtpTrace* trace, bool kv_only, std::uint8_t draft_tier,
                       bool async_kv) const {
  UseYarn(session);
  const Config& c = config();
  const DeviceLayer& l = model_->mtp();
  const std::uint32_t hc_dim = c.HcDim();
  const std::size_t final_row = static_cast<std::size_t>(n - 1) * hc_dim;
  const Session::Control* ctrl_src =
      async_kv ? mtp_kv_control_host_ : control_host_;
  const std::int32_t* tok_src = async_kv ? mtp_kv_tokens_host_ : tokens_host_;
  const auto copy_trace = [&](const float* source,
                              std::span<float> destination) {
    return destination.empty() ||
           Check(hipMemcpyAsync(destination.data(), source,
                                destination.size_bytes(), hipMemcpyDeviceToHost,
                                stream_),
                 "MTP trace download", error_msg);
  };
  if (!Check(hipMemcpyAsync(session.control_, ctrl_src,
                            sizeof(Session::Control), hipMemcpyHostToDevice,
                            stream_),
             "control upload", error_msg) ||
      !Check(hipMemcpyAsync(s_.tokens, tok_src, n * sizeof(std::int32_t),
                            hipMemcpyHostToDevice, stream_),
             "token upload", error_msg)) {
    return false;
  }
  EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
              s_.tokens, s_.mtp_embd, n, c.hidden_size, 1, stream_);
  // MTP embeds shifted token IDs. Visual information arrives in the trunk
  // hidden stream; image embeddings belong only to the target input.
  RmsNormRows(s_.mtp_embd, l.nextn_enorm.f32(), s_.mtp_embd, n, c.hidden_size,
              1, c.rms_eps, stream_);
  // The hidden input: kept trunk rows from `hidden_row`, or the block's
  // own carried residual.
  const float* hidden = s_.mtp_h;
  if (hidden_source && ctrl_src->hidden_row >= 0) {
    // Eager catch-up can normalize the trunk rows directly. Graphs use the
    // device-selected source below because their hidden-row index can change
    // on replay. Neither path modifies the trunk residual.
    hidden = hidden_source +
             static_cast<std::size_t>(ctrl_src->hidden_row) * hc_dim;
  } else {
    MtpHidden(hidden_source ? hidden_source : session.mtp_.target_hidden,
              session.mtp_.h, &session.control_->hidden_row, s_.mtp_h, n,
              hc_dim, stream_);
  }
  // Unlike the HC mixers, this normalization spans the complete HC * H row.
  RmsNormRows(hidden, l.nextn_hnorm.f32(), s_.mtp_h, n, hc_dim, 1, c.rms_eps,
              stream_);
  if (trace && !copy_trace(s_.mtp_h + final_row, trace->normalized_hidden))
    return false;
  const bool fast_mtp = FastMtpWidePrefill() && n >= 96 &&
                        n <= options_.max_batch && !token && !candidates &&
                        trace == nullptr && teach_sink == nullptr;
  PrefillPhase mtp_phase(fast_mtp || prefill_phase);
  // These projections determine persistent draft KV. Use the same row-wise
  // activation quantization and reduction for prompt chunks and decode;
  // changing between F16 GEMM and Q8 GEMV changes sampled replay after reuse.
  if (fast_mtp) {
    if (!Dense(l.nextn_fc_embedding, s_.mtp_embd, s_.mtp_eproj, n, error_msg))
      return false;
    for (std::uint32_t s = 0; s < c.hc_count; ++s) {
      const auto in_off =
          static_cast<std::size_t>(s) * n * l.nextn_fc_hidden.cols;
      const auto out_off =
          static_cast<std::size_t>(s) * n * l.nextn_fc_hidden.rows;
      if (!Dense(l.nextn_fc_hidden, s_.mtp_h + in_off, s_.mtp_res + out_off, n,
                 error_msg))
        return false;
    }
  } else if (!DenseBatch(l.nextn_fc_embedding, s_.mtp_embd, s_.mtp_eproj, n,
                         error_msg) ||
             !DenseBatch(l.nextn_fc_hidden, s_.mtp_h, s_.mtp_res,
                         n * c.hc_count, error_msg)) {
    return false;
  }
  MtpAddEmbedding(s_.mtp_eproj, s_.mtp_res, n, c.hidden_size, c.hc_count,
                  stream_);
  if (trace && !copy_trace(s_.mtp_res + final_row, trace->fused))
    return false;
  Session::AttentionState attn;
  attn.rope = session.vision_input_.rope();
  attn.k_cache = session.mtp_.k_cache;
  attn.v_cache = session.mtp_.v_cache;
  attn.index_k = session.mtp_.index_k;
  attn.block_k = session.mtp_.block_k;
  // The draft block's attention runs at its own position.
  // Catch-up exports KV for every row but only carries its final residual.
  // Preserve that row's original query tile; earlier attention results
  // never contribute to the carried state.
  const bool last_only = teach_sink == nullptr &&
      !token && !candidates && n > 32 && ctrl_src->hidden_row >= 0;
  // Keep the final 128-column tile (and its predecessor for short tails).
  // At least 96 rows retain the wide mixer/projection arithmetic. Attention
  // still writes every KV/indexer row before the scratch view is narrowed.
  // Short catch-up also carries only its final row. Keep two rows so the
  // router and projections retain their multi-row arithmetic; the single
  // row route has a different floating-point reduction.
  const auto skipped =
      teach_sink != nullptr ? 0U
      : ctrl_src->hidden_row >= 0 && n > 2 && n <= kVecBatch
          ? n - 2
          : (last_only && n >= 224 ? (n - 96) / 128 * 128 : 0U);
  const bool cache_only = kv_only && !l.attn_qkv.empty();
  if (!(fast_mtp ? HcMix(l.hc_attn, s_.mtp_res, false, s_.mixed,
                         cache_only ? nullptr : s_.inject, n, error_msg)
                 : HcMixBatch(l.hc_attn, s_.mtp_res, false, s_.mixed,
                              cache_only ? nullptr : s_.inject, n,
                              error_msg))) {
    return false;
  }
  if (cache_only) {
    // Known trunk rows replace the predictor residual on the next forward.
    // Only K/V and pooled indexer keys survive this catch-up. Slice the
    // packed Q/gate/K/V weight without copying or changing its arithmetic.
    auto kv = l.attn_qkv;
    const TensorRef layout{.type = kv.type, .cols = kv.cols};
    kv.data = static_cast<std::uint8_t*>(kv.data) +
              std::size_t{2} * c.AttentionQDim() * layout.RowBytes();
    kv.rows = 2 * c.AttentionKvDim();
    if (!(fast_mtp ? Dense(kv, s_.mixed, s_.qg, n, error_msg)
                   : DenseBatch(kv, s_.mixed, s_.qg, n, error_msg)) ||
        !PrepareAttention(s_.qg, kv.rows, nullptr, l.attn_k_norm.f32(), nullptr,
                          nullptr, attn.k_cache, attn.v_cache, n, 0,
                          c.num_kv_heads, c.head_dim, c.rotary_dim,
                          &session.control_->mtp_position, c.rope_theta,
                          c.rms_eps, stream_, attn.rope, false, yarn_)) {
      AssignError(error_msg, "MTP cache projection failed");
      return false;
    }
    const auto capacity =
        IndexerCapacity(c, options_.max_batch, session.max_context_);
    if (!(fast_mtp ? Dense(l.indexer_k, s_.mixed, s_.ik, n, error_msg)
                   : DenseBatch(l.indexer_k, s_.mixed, s_.ik, n, error_msg)))
      return false;
    StoreRows(s_.ik, attn.index_k, n, c.indexer_head_dim,
              &session.control_->mtp_position, capacity, stream_);
    if (pos + n > c.indexer_top_k) {
      PoolIndexerBlocks(
          attn.index_k, l.indexer_k_norm.f32(), attn.block_k,
          &session.control_->mtp_blocks, &session.control_->mtp_position, n,
          pool_grid, c.compress_ratio, c.indexer_head_dim, c.rotary_dim,
          c.rope_theta, c.rms_eps, capacity, stream_, attn.rope, yarn_);
    }
    return true;
  }
  const bool mtp_fused_attn = fast_mtp && !l.attn_qkv.empty();
  if (!mtp_fused_attn) {
    if (!l.attn_qkv.empty()) {
      if (!DenseBatch(l.attn_qkv, s_.mixed, s_.qg, n, error_msg))
        return false;
    } else if (!DenseBatch(l.attn_q, s_.mixed, s_.qg, n, error_msg) ||
               !DenseBatch(l.attn_k, s_.mixed, s_.k, n, error_msg) ||
               !DenseBatch(l.attn_v, s_.mixed, s_.v, n, error_msg)) {
      return false;
    }
  }
  if (!Attention(l, attn, s_.mixed, s_.block_out, n,
                 &session.control_->mtp_position, &session.control_->mtp_blocks,
                 pos, pool_grid, session.max_context_,
                 pos + n > c.indexer_top_k, error_msg, last_only,
                 !mtp_fused_attn, skipped == 0)) {
    return false;
  }
  struct RestoreScratch {
    const Executor* executor;
    Scratch scratch;
    bool changed;
    ~RestoreScratch() {
      if (changed)
        executor->UseScratch(scratch);
    }
  } restore{this, s_, skipped != 0};
  const auto tail_rows = n - skipped;
  const auto tail_last = static_cast<std::size_t>(tail_rows - 1) * hc_dim;
  if (skipped != 0) {
    auto tail = RowScratch(s_, skipped);
    // Keep the producer's inject stride: it may use vectorized partials or
    // a single quantized projection rather than RowScratch's scalar layout.
    tail.inject = s_.inject + static_cast<std::size_t>(skipped) * c.hc_count *
                                  inject_parts_;
    UseScratch(tail);
    if (!Dense(l.attn_out, s_.ctx, s_.block_out, tail_rows, error_msg))
      return false;
  }
  // A trace reads the residual before the mixer.
  Combine(s_.mtp_res, l.hc_ffn.norm.f32(), tail_rows, nullptr,
          trace == nullptr ? &l.hc_ffn : nullptr);
  if (trace && !copy_trace(s_.mtp_res + tail_last, trace->attention))
    return false;
  if (!session.CheckCancellation(error_msg))
    return false;
  if (!HcMix(l.hc_ffn, s_.mtp_res, true, s_.mixed, s_.inject, tail_rows,
             error_msg) ||
      (trace && !copy_trace(s_.mixed + static_cast<std::size_t>(tail_rows - 1) *
                                           c.hidden_size,
                            trace->ffn_input))) {
    return false;
  }
  if (teach_sink != nullptr && teach_sink->stage_b &&
      (!TeachRowsTo(stream_, pos, tail_rows, s_.mtp_res, hc_dim, &teach_sink->a, error_msg) ||
       !TeachRowsTo(stream_, pos, tail_rows, s_.mixed, c.hidden_size, &teach_sink->m, error_msg)))
    return false;
  if (skipped != 0 && tail_rows == 2 &&
      !Check(hipMemcpyAsync(s_.mixed, s_.mixed + c.hidden_size,
                            c.hidden_size * sizeof(float),
                            hipMemcpyDeviceToDevice, stream_),
             "MTP tail padding", error_msg)) {
    return false;
  }
  // The discarded padding row shares the final row's routed experts, so
  // preserving multi-row arithmetic does not reread another expert set.
  usage_skip_rows = (skipped != 0 && tail_rows == 2) ? 1 : 0;
  const bool moe_ok = Moe(l, s_.mixed, s_.block_out, tail_rows, error_msg, last_only);
  usage_skip_rows = 0;
  if (!moe_ok) {
    return false;
  }
  if (teach_sink != nullptr && teach_sink->stage_b &&
      !TeachRowsTo(stream_, pos, tail_rows, s_.block_out, c.hidden_size, &teach_sink->o, error_msg))
    return false;
  Combine(s_.mtp_res, nullptr, tail_rows);
  if (trace &&
      !copy_trace(s_.block_out +
                      static_cast<std::size_t>(tail_rows - 1) * c.hidden_size,
                  trace->ffn_output))
    return false;
  if (trace && !copy_trace(s_.mtp_res + tail_last, trace->hidden))
    return false;
  if (trace && !trace->head.empty()) {
    if (!HcMix(l.nextn_head, s_.mtp_res + tail_last, false, s_.mixed, nullptr,
               1, error_msg) ||
        !copy_trace(s_.mixed, trace->head))
      return false;
  }
  const float* last = s_.mtp_res + tail_last;
  if (!Check(hipMemcpyAsync(session.mtp_.h, last, hc_dim * sizeof(float),
                            hipMemcpyDeviceToDevice, stream_),
             "MTP hidden carry", error_msg)) {
    return false;
  }
  return (!token && !candidates) ||
         MtpHead(l.nextn_head, last, token, candidates,
                 draft_tier == 1 ? &session : nullptr, draft_tier, error_msg);
}

// tobu (kaizen 1b): nach dem vollen MTP-Körper im Prefill (Zeilen j = 0..rows-1 an MTP-Position base + j) die
// Zeilen der gewünschten Spannen herunterladen: Residuum vor hc_head (s_.mtp_res) und hc_head-Ausgabe (y).
bool Executor::TeachCopy(std::uint32_t base, std::uint32_t rows,
                         std::string* error_msg) const {
  if (rows == 0)
    return true;
  const auto& c = config();
  const std::size_t hc_dim = c.HcDim();
  bool any = false;
  for (const auto& [b, e] : teach_sink->spans)
    any = any || (b < base + rows && e > base);
  if (!any)
    return true;
  if (!HcMix(model_->mtp().nextn_head, s_.mtp_res, false, s_.mixed, nullptr, rows,
             error_msg))
    return false;
  std::vector<float> r, y;
  for (const auto& [b, e] : teach_sink->spans) {
    const std::uint32_t lo = std::max(b, base), hi = std::min(e, base + rows);
    if (lo >= hi)
      continue;
    const std::size_t k = hi - lo, j = lo - base;
    r.resize(k * hc_dim);
    y.resize(k * c.hidden_size);
    if (!Check(hipMemcpyAsync(r.data(), s_.mtp_res + j * hc_dim, r.size() * sizeof(float),
                              hipMemcpyDeviceToHost, stream_), "teach r", error_msg) ||
        !Check(hipMemcpyAsync(y.data(), s_.mixed + j * c.hidden_size, y.size() * sizeof(float),
                              hipMemcpyDeviceToHost, stream_), "teach y", error_msg) ||
        !Check(hipStreamSynchronize(stream_), "teach sync", error_msg))
      return false;
    for (std::uint32_t p = lo; p < hi; ++p)
      teach_sink->pos.push_back(p);
    const auto h = [](float v) {  // fp16, auf nächstes gerade gerundet (_Float16)
      const _Float16 f = static_cast<_Float16>(v);
      std::uint16_t u;
      std::memcpy(&u, &f, sizeof(u));
      return u;
    };
    for (float v : r)
      teach_sink->r.push_back(h(v));
    for (float v : y)
      teach_sink->y.push_back(h(v));
  }
  return true;
}

}  // namespace gufo::models::flash_next_iq::rocm
