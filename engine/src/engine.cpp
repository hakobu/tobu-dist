// Parts from gufo / flash-next-iq-gufo-extension (storm1er 9ce08ce, MIT); see THIRD_PARTY.md. Changes: tobu.
#include "engine.hpp"

#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <chrono>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <limits>
#include <optional>
#include <type_traits>

#include "qwen/draft_vocab/draft_vocab.hpp"
#include "continuation_hooks.hpp"
#include "kernels/rocm/device_model.hpp"
#include "kernels/rocm/dflash.hpp"
#include "kernels/rocm/executor.hpp"
#include "kernels/rocm/kernels.hpp"
#include "mtp_sampling.hpp"
#include "ngram.hpp"
#include "weights.hpp"

namespace gufo::models::flash_next_iq {
namespace {

// gfx1151, served repository prompts: 4096-token chunks prefill 24K-102K
// tokens 6-11% faster than 2048 (pp4096 +5% at d0, +6% at d32K). 16,384-row
// passes prefill long prompts 3-5% faster, but their scratch holds 4.1 GiB
// more device memory from load (#952). Each chunk's n-gram gather grows with
// it; next-chunk prefetch overlaps that read. Prefill logits do not depend on
// the chunk size (pre-budget queries always take the dense attention tiles).
constexpr std::uint32_t kPrefillChunkDefault = 4096;
// tobu: Stückgröße per TOBU_FNX_PREFILL_CHUNK wählbar (Vielfaches von 1024, 1024..16384; Gufo: 16.384 Zeilen sind bei
// langen Prompts 3-5 % schneller, kosten aber ~4 GiB mehr Scratch). Die Prefill-Logits hängen nicht von der Stückgröße
// ab (s. o.), das SHA-Tor prüft es.
std::uint32_t PrefillChunkTokens() {
  static const std::uint32_t v = [] {
    const char* e = std::getenv("TOBU_FNX_PREFILL_CHUNK");
    const long n = e ? std::strtol(e, nullptr, 10) : 0;
    if (n >= 1024 && n <= 16384 && n % 1024 == 0)
      return static_cast<std::uint32_t>(n);
    const char* fast = std::getenv("TOBU_Q4_FAST");
    return (fast != nullptr && fast[0] == '1') ? 16384U : kPrefillChunkDefault;
  }();
  return v;
}
#define kPrefillChunkTokens PrefillChunkTokens()
// A prompt ending this close past a chunk finishes in that chunk: a separate
// tail pass costs about as much as this many more chunk rows.
constexpr std::uint32_t kPrefillTailTokens = 128;

void AssignError(std::string* error_msg, std::string_view message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

constexpr std::array<char, 8> kSessionSnapshotMagic{'Q', 'F', 'N', 'S',
                                                    'E', 'S', 'S', '1'};

/// Host-side session fields ahead of the executor payload: the token
/// history and the logits of the last token.
struct SessionSnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t version;
  std::uint32_t vocab_size;
  std::uint32_t token_count;
  std::uint32_t hidden_rows;
  std::uint64_t executor_bytes;
  MtpLengthState draft_policy;
  std::uint32_t image_identity_bytes;
  std::uint32_t policy_concurrency;
  /// Dynamic YaRN factor the saved keys are rotated with (1: native).
  float yarn_factor{1.0F};
  speculative::PromptLookup<>::State lookup;
};
static_assert(std::is_trivially_copyable_v<SessionSnapshotHeader>);

std::uint64_t SessionSnapshotHostBytes(std::uint32_t token_count,
                                       std::uint32_t vocab_size,
                                       std::size_t image_bytes) {
  return sizeof(SessionSnapshotHeader) + image_bytes +
         std::uint64_t{token_count} * sizeof(std::int32_t) +
         std::uint64_t{vocab_size} * sizeof(float);
}

}  // namespace

Model::~Model() = default;

std::shared_ptr<Model> Model::Load(const std::string& model_path,
                                   const ModelOptions& options,
                                   std::string* error_msg) {
  std::shared_ptr<Model> m(new Model());
  if (options.decode_concurrency == 0 || options.decode_concurrency > 8) {
    AssignError(error_msg, "decode concurrency must be between one and eight");
    return nullptr;
  }
  if (options.max_draft_tokens == 0) {
    AssignError(error_msg, "draft token limit must be positive");
    return nullptr;
  }
  if (!options.mtp_model_path.empty() &&
      options.max_draft_tokens > kMaxMtpDraftTokens) {
    AssignError(error_msg,
                "Flash-Next MTP supports at most seven draft tokens");
    return nullptr;
  }
  m->options_ = options;
  m->reader_ = core::GgufReader::OpenFile(model_path, error_msg,
                                          {.allow_unsized_tensors = true});
  if (!m->reader_) {
    return nullptr;
  }
  auto weights = ModelWeights::Bind(*m->reader_, error_msg);
  if (!weights) {
    return nullptr;
  }
  m->weights_ = std::make_unique<ModelWeights>(std::move(*weights));
  if (options.rope_scaling.has_value()) {
    if (!ValidateRopeScaling(*options.rope_scaling,
                             m->weights_->config.context_length, error_msg)) {
      return nullptr;
    }
    m->weights_->config.rope_scaling = *options.rope_scaling;
  }
  const Config& c = m->weights_->config;
  if (options.max_context == 0 || options.max_context > c.MaxContextLength()) {
    AssignError(error_msg, "context exceeds the model's " +
                               std::to_string(c.MaxContextLength()) +
                               " tokens");
    return nullptr;
  }
  try {
    m->vision_ = qwen_iq::vision::Encoder::Open(
        model_path, options.vision_model_path, c.hidden_size);
  } catch (const std::exception& e) {
    AssignError(error_msg, e.what());
    return nullptr;
  }
  m->tokenizer_ =
      tokenization_iq::QwenTokenizer::CreateFromGguf(*m->reader_, error_msg);
  if (!m->tokenizer_) {
    return nullptr;
  }
  if (c.ple_layer >= 0 && !options.ple_path.empty()) {
    // tobu (TOB-40): Tabelle aus eigener Datei (engram); gleiche Breite, mindestens so viele Zeilen wie gehasht.
    m->ple_reader_ = core::GgufReader::OpenFile(options.ple_path, error_msg, {.allow_unsized_tensors = true});
    if (!m->ple_reader_)
      return nullptr;
    const auto* info = m->ple_reader_->FindTensor("per_layer_token_embd.weight");
    const auto regions = m->ple_reader_->GetMappedRegions();
    if (info == nullptr || info->dimensions.size() != 2 || info->dimensions[0] != c.ple_head_dim ||
        info->dimensions[1] < c.ple_rows || regions.empty()) {
      AssignError(error_msg, "--ple: per_layer_token_embd.weight fehlt oder passt nicht zum Modell");
      return nullptr;
    }
    const auto base = reinterpret_cast<std::uintptr_t>(regions[0].data);
    const auto offset = reinterpret_cast<std::uintptr_t>(info->data) - base;
    m->ngram_ = NgramTable::Open(regions[0].file_descriptor, offset, info->dimensions[1], c.ple_head_dim,
                                 info->type, error_msg);
    if (!m->ngram_)
      return nullptr;
  } else if (c.ple_layer >= 0) {
    const auto& t = m->weights_->ple_table;
    m->ngram_ = NgramTable::Open(
        m->reader_->GetMappedRegions()[t.shard].file_descriptor, t.file_offset,
        t.rows, c.ple_head_dim, t.type, error_msg);
    if (!m->ngram_) {
      return nullptr;
    }
  }
  if (!options.mtp_model_path.empty()) {
    m->mtp_reader_ =
        core::GgufReader::OpenFile(options.mtp_model_path, error_msg,
                                   {.allow_unsized_tensors = true});
    if (!m->mtp_reader_) {
      return nullptr;
    }
    auto mtp = MtpWeights::Bind(*m->mtp_reader_, c, error_msg);
    if (!mtp) {
      return nullptr;
    }
    m->mtp_weights_ = std::make_unique<MtpWeights>(std::move(*mtp));
  }
  m->device_ = rocm::DeviceModel::Upload(*m->weights_, *m->reader_,
                                         m->mtp_weights_.get(),
                                         m->mtp_reader_.get(), error_msg);
  if (!m->device_) {
    return nullptr;
  }
  const bool drop_sidecar_cache = [] {
    const char* e = std::getenv("TOBU_FNX_DROP_SIDECAR_CACHE");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  if (drop_sidecar_cache && m->mtp_reader_) {
    m->mtp_reader_->DropPageCache();
    m->sidecar_cache_dropped_ = true;
  }
  m->batch_policy_.SetQwen4(m->weights_->config.hidden_size == 2048);
  const std::uint32_t draft_prefix =
      speculative_iq::ResolvedDraftVocabPrefix(m->device_->output().rows);
  m->draft_vocab_prefix_ = draft_prefix;
  if (m->mtp_weights_ && draft_prefix > 0 &&
      m->device_->output().rows > draft_prefix) {
    std::vector<std::int32_t> specials;
    for (std::uint32_t id = draft_prefix;
         id < m->device_->output().rows; ++id)
      if (m->tokenizer_->IsSpecialToken(id))
        specials.push_back(static_cast<std::int32_t>(id));
    // A vocabulary with more special tokens than table rows drafts over the
    // full head.
    if (specials.size() < speculative_iq::kDraftVocabExtraRows) {
      m->draft_specials_ = static_cast<std::uint32_t>(specials.size());
      if (!m->device_->SetDraftVocab(draft_prefix,
                                     std::move(specials), error_msg))
        return nullptr;
      m->draft_subset_ = true;
      // Tier-2 compacted Latin/German draft head (TOBU_FNX_DRAFT_LATIN, default 1):
      // Qwen4 places ~43k ASCII/German/Latin-1 tokens at [151k..248k), causing
      // Tier-1 (98k) to miss ~14% of German tokens and fall back to the 248k full head.
      static const bool draft_latin_on = [] {
        const char* e = std::getenv("TOBU_FNX_DRAFT_LATIN");
        return e == nullptr || std::strcmp(e, "0") != 0;
      }();
      const std::uint32_t vocab_rows = m->device_->output().rows;
      if (draft_latin_on && vocab_rows > draft_prefix + 32768) {
        const auto is_latin_piece = [](std::string_view s) noexcept -> bool {
          if (s.empty())
            return false;
          std::size_t i = 0;
          while (i < s.size()) {
            const auto b0 = static_cast<unsigned char>(s[i]);
            if (b0 < 0x80) {
              ++i;
            } else if ((b0 == 0xC2 || b0 == 0xC3) && i + 1 < s.size() &&
                       (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80) {
              // U+0080..U+00FF (Latin-1 incl. äöüßÄÖÜ, accented European chars)
              i += 2;
            } else if (b0 == 0xE2 && i + 2 < s.size()) {
              const auto b1 = static_cast<unsigned char>(s[i + 1]);
              const auto b2 = static_cast<unsigned char>(s[i + 2]);
              // General punctuation U+2013..U+2026 (–—‘’‚“”„…) and Euro U+20AC (€)
              if ((b1 == 0x80 && b2 >= 0x93 && b2 <= 0xA6) ||
                  (b1 == 0x82 && b2 == 0xAC)) {
                i += 3;
              } else {
                return false;
              }
            } else {
              return false;
            }
          }
          return true;
        };
        std::vector<std::int32_t> latin_ids;
        latin_ids.reserve(49152);
        m->draft_latin_mask_.assign(vocab_rows, 0);
        for (std::uint32_t id = 0; id < draft_prefix; ++id)
          m->draft_latin_mask_[id] = 1;
        for (std::uint32_t id = draft_prefix; id < vocab_rows; ++id) {
          if (m->tokenizer_->IsSpecialToken(id) ||
              is_latin_piece(m->TokenText(static_cast<std::int32_t>(id)))) {
            latin_ids.push_back(static_cast<std::int32_t>(id));
            m->draft_latin_mask_[id] = 1;
          }
        }
        if (!latin_ids.empty() &&
            draft_prefix + latin_ids.size() + 16384 < vocab_rows) {
          if (!m->device_->SetDraftLatinVocab(std::move(latin_ids), error_msg))
            return nullptr;
          m->draft_latin_ = !m->device_->draft_latin_output().empty();
          if (!m->draft_latin_)
            m->draft_latin_mask_.clear();
        } else {
          m->draft_latin_mask_.clear();
        }
      }
    }
  }
  rocm::Executor::Options exec;
  exec.max_batch = m->PrefillThroughCapacity();
  exec.max_logit_rows =
      m->mtp_weights_
          ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                exec.max_batch, std::uint64_t{options.max_draft_tokens} + 1))
          : 1;
  exec.max_speculative = exec.max_logit_rows;
  exec.max_context = options.max_context;
  m->executor_ =
      rocm::Executor::Create(*m->device_, m->ngram_.get(), exec, error_msg);
  if (!m->executor_) {
    return nullptr;
  }
  if (drop_sidecar_cache && m->ple_reader_ && m->executor_->ple_gpu_resident()) {
    m->ple_reader_->DropPageCache();
    m->sidecar_cache_dropped_ = true;
  }
  if (!options.dflash_model_path.empty()) {
    if (!m->mtp_weights_) {
      m->dflash_fallback_reason_ = "needs_mtp";
      std::fprintf(stderr, "tobu-fnx: DFlash2 deaktiviert (--dflash braucht --mtp), fahre ohne DFlash2 fort\n");
    } else {
      std::string df_err;
      m->dflash_reader_ = core::GgufReader::OpenFile(options.dflash_model_path, &df_err);
      if (!m->dflash_reader_) {
        m->dflash_fallback_reason_ = "open_failed: " + df_err;
        std::fprintf(stderr, "tobu-fnx: DFlash2 deaktiviert (Fallback auf MTP, Laden fehlgeschlagen): %s\n",
                     df_err.c_str());
      } else {
        m->dflash_ = rocm::Dflash::Create(*m->executor_, *m->device_, *m->dflash_reader_, &df_err);
        if (!m->dflash_) {
          m->dflash_fallback_reason_ = "init_failed: " + df_err;
          std::fprintf(stderr, "tobu-fnx: DFlash2 deaktiviert (Fallback auf MTP, Init fehlgeschlagen): %s\n",
                       df_err.c_str());
        }
        // Alles ist hochgeladen bzw. kopiert; Page-Cache freigeben und Abbildung schließen.
        if (drop_sidecar_cache) {
          m->dflash_reader_->DropPageCache();
          m->sidecar_cache_dropped_ = true;
        }
        m->dflash_reader_.reset();
      }
    }
  }
  return m;
}

std::unique_ptr<Session> Model::CreateSession(core::SessionMode mode,
                                              std::uint32_t max_context,
                                              std::string* error_msg) {
  if (max_context == 0 || max_context > options_.max_context) {
    AssignError(error_msg, "session context is outside the model limits");
    return nullptr;
  }
  auto native = executor_->CreateSession(mode, max_context, error_msg);
  if (!native) {
    return nullptr;
  }
  if (vision_) {
    // Image-capable slots can first serve text. Prepare the stable RoPE
    // descriptor before any graphs capture a null pointer: replacing it
    // later destroys those graphs during image admission (5–12 ms here).
    try {
      native->PrepareVision(executor_->stream());
    } catch (const std::exception& exception) {
      AssignError(error_msg, exception.what());
      return nullptr;
    }
  }
  std::unique_ptr<Session> session(
      new Session(shared_from_this(), std::move(native)));
  if (dflash_ && mode == core::SessionMode::kSpeculative) {
    std::string df_err;
    session->dflash_ = dflash_->CreateContext(&df_err);
    if (!session->dflash_) {
      session->dflash_init_failed_ = true;
      session->dflash_failed_ = true;
      std::fprintf(stderr, "tobu-fnx: DFlash2-Slot deaktiviert (Fallback auf MTP): %s\n", df_err.c_str());
    }
  }
  return session;
}

std::vector<std::int32_t> Model::Tokenize(std::string_view text) const {
  std::vector<std::int32_t> out;
  for (auto id : tokenizer_->Encode(text)) {
    out.push_back(static_cast<std::int32_t>(id));
  }
  return out;
}

std::string Model::Decode(std::span<const std::int32_t> tokens) const {
  std::vector<tokenization_iq::TokenId> ids(tokens.begin(), tokens.end());
  return tokenizer_->Decode(ids);
}

std::string Model::TokenText(std::int32_t token) const {
  return tokenizer_->DecodeTokenCopy(static_cast<tokenization_iq::TokenId>(token));
}

std::int32_t Model::EosToken() const noexcept {
  return static_cast<std::int32_t>(tokenizer_->GetEosTokenId());
}

bool Model::IsStopToken(std::int32_t token) const noexcept {
  return tokenizer_->IsStopToken(static_cast<tokenization_iq::TokenId>(token));
}

std::uint32_t Model::VocabSize() const noexcept {
  return weights_->config.vocab_size;
}

std::uint32_t Model::PrefillCapacity() const noexcept {
  return std::min(kPrefillChunkTokens, options_.max_context);
}

std::uint32_t Model::PrefillThroughCapacity() const noexcept {
  return std::min(kPrefillChunkTokens + kPrefillTailTokens,
                  options_.max_context);
}

bool Model::HasMtp() const noexcept {
  return device_->has_mtp();
}

std::size_t Model::ExpandedQ8_0Tensors() const noexcept {
  std::size_t count = 0;
  for (const LayerWeights& layer : weights_->layers) {
    count += flash_next_iq::ExpandedQ8_0Tensors(layer);
  }
  return count;
}

bool Model::InDraftSubset(std::int32_t token) const {
  return token >= 0 &&
         (static_cast<std::uint32_t>(token) < draft_vocab_prefix_ ||
          tokenizer_->IsSpecialToken(
              static_cast<tokenization_iq::TokenId>(token)));
}

bool Model::InDraftLatin(std::int32_t token) const noexcept {
  return token >= 0 &&
         static_cast<std::size_t>(token) < draft_latin_mask_.size() &&
         draft_latin_mask_[static_cast<std::size_t>(token)] != 0;
}

std::string Model::ModelName() const {
  return std::string(reader_->GetMetadataString("general.name")
                         .value_or("Qwen3.8-Flash-Next"));
}

const Config& Model::config() const noexcept {
  return weights_->config;
}

std::size_t Model::ResidentBytes() const noexcept {
  return device_->resident_bytes() + (vision_ ? vision_->ResidentBytes() : 0) +
         (dflash_ ? dflash_->resident_bytes() : 0);
}

std::size_t Model::SessionBytes(core::SessionMode mode,
                                std::uint32_t context) const noexcept {
  // PrepareVision() allocates only the 64-byte DeviceRope descriptor upfront;
  // per-image token embeddings and positions are allocated lazily when an image
  // is attached, rather than reserving full-context vision buffers per slot.
  const std::size_t vision = vision_ ? 64 : 0;
  return executor_->SessionBytes(mode, context,
                                 mode == core::SessionMode::kSpeculative
                                     ? executor_->max_speculative() - 1
                                     : 0) +
         (dflash_ && mode == core::SessionMode::kSpeculative
              ? dflash_->context_bytes()
              : 0) +
         vision;
}

std::string Model::EffectiveConfigJson() const {
  const auto esc = [](std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (const char ch : s) {
      if (ch == '"' || ch == '\\') {
        out.push_back('\\');
        out.push_back(ch);
      } else if (static_cast<unsigned char>(ch) < 0x20U) {
        out.push_back(' ');
      } else {
        out.push_back(ch);
      }
    }
    out.push_back('"');
    return out;
  };
  const auto b = [](bool v) -> const char* { return v ? "true" : "false"; };
  const auto suffix_on = [] {
    const char* e = std::getenv("TOBU_FNX_SUFFIX");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  const auto hc_q8_requant = [] {
    const char* e = std::getenv("TOBU_FNX_HC_Q8_REQUANT");
    return e != nullptr && std::strcmp(e, "1") == 0;
  }();
  const std::string df_mode = !dflash_ ? "off"
                              : !dflash_->auto_source() ? "always"
                              : dflash_->mtp_first() ? "mtp_first" : "auto";
  char num[512];
  std::string j = "{";
  j += "\"model\":{";
  std::snprintf(num, sizeof num,
                "\"hidden_size\":%u,\"num_layers\":%u,\"vocab_size\":%u,\"max_context\":%u,"
                "\"has_mtp\":%s,\"has_vision\":%s,\"vision_lazy\":true,"
                "\"sidecar_cache_dropped\":%s,\"resident_bytes\":%llu,\"session_bytes_max\":%llu",
                config().hidden_size, config().num_layers, VocabSize(), options_.max_context,
                b(HasMtp()), b(vision_ != nullptr), b(sidecar_cache_dropped_),
                static_cast<unsigned long long>(ResidentBytes()),
                static_cast<unsigned long long>(
                    SessionBytes(HasMtp() ? core::SessionMode::kSpeculative : core::SessionMode::kAutoregressive,
                                 options_.max_context)));
  j += num;
  j += "},\"draft_vocab\":{";
  std::snprintf(num, sizeof num,
                "\"enabled\":%s,\"prefix\":%u,\"specials\":%u,\"extra_rows\":%u,\"latin_rows\":%u",
                b(draft_subset_), draft_vocab_prefix_, draft_specials_,
                speculative_iq::kDraftVocabExtraRows,
                draft_latin_ ? device_->draft_latin_output().rows : 0U);
  j += num;
  j += "},\"ple\":{";
  j += "\"gpu_resident\":";
  j += b(executor_->ple_gpu_resident());
  j += ",\"reason\":";
  j += esc(executor_->ple_status_reason());
  j += "},\"dflash\":{";
  j += "\"loaded\":";
  j += b(dflash_ != nullptr);
  j += ",\"mode\":";
  j += esc(df_mode);
  j += ",\"weight_format\":";
  j += esc(dflash_ ? std::string_view(dflash_->weight_format()) : std::string_view("none"));
  std::snprintf(num, sizeof num,
                ",\"causal\":%s,\"small_head\":%s,\"sampled_allowed\":%s,\"grammar_mode\":%d,"
                "\"cut\":%.3f,\"sampled_cut\":%.3f,\"adaptive_width\":%s,\"pass_carry\":%s,"
                "\"plain_backoff\":%s,\"skip_mtp_catchup\":%s,\"resident_bytes\":%llu",
                b(dflash_ && dflash_->causal()),
                b(dflash_ && dflash_->small_head()),
                b(dflash_ && dflash_->sampled_allowed()),
                dflash_ ? dflash_->grammar_mode() : 0,
                dflash_ ? dflash_->cut() : 0.0F,
                dflash_ ? dflash_->sampled_cut() : 0.0F,
                b(dflash_ && dflash_->adaptive_width()),
                b(dflash_ && dflash_->pass_carry()),
                b(dflash_ && dflash_->plain_backoff()),
                b(dflash_ && dflash_->skip_mtp_catchup()),
                static_cast<unsigned long long>(dflash_ ? dflash_->resident_bytes() : 0));
  j += num;
  if (!dflash_fallback_reason_.empty()) {
    j += ",\"fallback_reason\":";
    j += esc(dflash_fallback_reason_);
  }
  j += "},\"speculative\":{";
  std::snprintf(num, sizeof num,
                "\"suffix\":%s,\"max_draft_tokens\":%u,\"max_copy_rows\":%u",
                b(suffix_on), options_.max_draft_tokens, executor_->max_copy_rows());
  j += num;
  j += "},\"kernels\":{";
  std::snprintf(num, sizeof num,
                "\"gdn_fused\":%s,\"gdn_chain\":%s,\"iq_pair\":%s,\"iq_down\":%s,"
                "\"hc_moe_fused\":%s,\"prefetch\":%s,\"hc_q8_requant\":%s",
                b(executor_->gdn_fused_enabled()), b(executor_->gdn_chain_enabled()),
                b(executor_->iq_pair_enabled()), b(executor_->iq_down_enabled()),
                b(executor_->hc_moe_fused_enabled()), b(executor_->decode_prefetch_enabled()),
                b(hc_q8_requant));
  j += num;
  j += "}}";
  return j;
}

void Model::SetTeach(::tobu::TeachSink* sink) noexcept { rocm::Executor::SetTeach(sink); }

bool Model::ExpertUsage(std::vector<std::uint32_t>* out, std::uint32_t* layers, bool reset,
                        std::string* error_msg) const {
  *layers = executor_->UsageLayers();
  return executor_->ReadExpertUsage(out, reset, error_msg);
}

std::size_t Model::DeferredScratchBytes() const {
  return executor_->DeferredScratchBytes();
}

void Model::LimitCopyRows(std::uint32_t rows) noexcept {
  executor_->LimitCopyRows(rows);
}

std::array<std::uint32_t, 5> Model::LoopInfo() const noexcept {
  const auto& p = executor_->LoopPlan();
  return {p.Active() ? p.iterations : 1U, p.first, p.end, executor_->LoopRank(), config().HcDim()};
}

std::uint64_t Model::LoopTag() const noexcept {
  return executor_->LoopTag();
}

bool Model::UseLoopT(std::uint32_t t) const noexcept {
  return executor_->ActivateLoop(t);
}

std::uint32_t Model::LoopMaxT() const noexcept {
  return executor_->LoopMaxT();
}

std::uint32_t Model::LoopDefaultT() const noexcept {
  return executor_->LoopDefaultT();
}

bool Model::SetLoopAdapter(std::span<const float> params, std::string* error_msg) {
  return executor_->SetLoopAdapter(params, error_msg);
}

std::size_t Session::AllocatedBytes() const noexcept {
  return session_->AllocatedBytes();
}

NgramTotals Session::NgramRowTotals() const noexcept {
  return session_->NgramRowTotals();
}

bool Session::MtpEnabled() const noexcept {
  return session_->mtp_enabled();
}

Session::Session(std::shared_ptr<Model> model,
                 std::unique_ptr<rocm::Session> session)
    : model_(std::move(model)),
      session_(std::move(session)),
      draft_length_(model_->options_.max_draft_tokens,
                    model_->DecodeConcurrency(),
                    model_->weights_->config.hidden_size == 2048),
      draft_vocab_(speculative_iq::kDraftVocabExtraRows -
                   model_->draft_specials_) {
  logits_.resize(model_->VocabSize());
  const auto tc = model_->Tokenize("<tool_call>");
  if (tc.size() == 1) tool_call_id_ = tc[0];
  const auto ts = model_->Tokenize("<think>");
  if (ts.size() == 1) think_start_id_ = ts[0];
  const auto te = model_->Tokenize("</think>");
  if (te.size() == 1) think_end_id_ = te[0];
}

bool Session::SyncDraftVocab(std::string* error_msg) {
  if (!model_->draft_subset_ || !MtpEnabled())
    return true;
  auto& exec = *model_->executor_;
  const auto first = model_->draft_specials_;
  if (draft_vocab_stale_ || draft_vocab_.scanned() > tokens_.size()) {
    if (!exec.ClearDraftRows(*session_, first, error_msg))
      return false;
    draft_vocab_.Reset();
    draft_latin_vocab_.Reset();
    draft_vocab_stale_ = false;
  }
  const auto tabled = static_cast<std::uint32_t>(draft_vocab_.rare().size());
  draft_added_.clear();
  draft_vocab_.CatchUp(
      tokens_, [&](std::int32_t token) { return model_->InDraftSubset(token); },
      &draft_added_);
  if (model_->draft_latin_) {
    draft_latin_vocab_.CatchUp(
        tokens_, [&](std::int32_t token) { return model_->InDraftLatin(token); },
        nullptr);
  }
  if (!draft_vocab_seed_.empty()) {
    draft_vocab_.Seed(
        draft_vocab_seed_,
        [&](std::int32_t token) { return model_->InDraftSubset(token); },
        &draft_added_);
    draft_vocab_seed_.clear();
  }
  return exec.AppendDraftRows(*session_, first + tabled, draft_added_,
                              error_msg);
}

Session::~Session() = default;

// ---- tobu (TOB-71): DFlash2 als zweite Entwurfsquelle -------------------------------------------------------------

namespace {
/// Ab so vielen übernommenen Zielzeilen (oder dem ganzen Verlauf) wird entworfen; vorher MTP.
constexpr std::uint32_t kDflashMinRows = 64;
/// So viele Tokens ohne neues seltenes Token, bevor DFlash2 über den kleinen Kopf entwirft.
/// SyncDraftVocab aktualisiert draft_vocab_.rare() bereits vor Draft(); 0 spart den 416-MiB-Vollkopf nach seltenen Tokens.
constexpr std::size_t kDflashQuietRows = 0;

/// Schaltet das Lesen der Taps für einen Durchgang ein und danach sicher wieder aus.
struct TapScope {
  const rocm::Executor& exec;
  TapScope(const rocm::Executor& e, bool on) : exec(e) { exec.CaptureTaps(on); }
  ~TapScope() { exec.CaptureTaps(false); }
};
}  // namespace

bool Session::DflashReady() const noexcept {
  if (!DflashOn() || dflash_->tip() != tokens_.size() || !session_->VisionLayout().images.empty())
    return false;
  const auto rows = dflash_->rows();
  return rows >= std::min<std::uint32_t>(kDflashMinRows, dflash_->tip()) && rows != 0;
}

void Session::DflashFail(const std::string& why) {
  dflash_failed_ = true;
  dflash_carry_.Clear();
  if (dflash_)
    dflash_->Reset();
  std::fprintf(stderr, "tobu-fnx: DFlash2 für diesen Slot abgeschaltet: %s\n", why.c_str());
}

void Session::DflashCommit(std::uint32_t pos, std::uint32_t rows, bool collect) {
  std::string error;
  if (!DflashOn() || rows == 0)
    return;
  const auto& d = *model_->dflash_;
  if (!(collect ? d.Hold(*dflash_, pos, rows, &error) : d.Commit(*dflash_, pos, rows, &error)))
    DflashFail(error);
}

void Session::ResetDraftPolicy() {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  draft_length_.Reset();
  dflash_auto_.Reset(model_->dflash_ && model_->dflash_->mtp_first(),
                     model_->dflash_ && model_->dflash_->plain_backoff());  // tobu (TOB-71): jede Anfrage wählt ihre Entwurfsquelle neu
  dflash_width_.Reset(model_->dflash_ && model_->dflash_->adaptive_width());
  dflash_carry_.Clear();
  dflash_run_ = 0;
  // A fully reused prompt can start decoding without SyncImpl. It still
  // starts a new request: do not inherit a copy cursor or widen its first step.
  lookup_.BeginRequest();
  corpus_resume_.Clear();
  copy_rows_ = 0;
  copy_streak_ = 0;
}

std::uint32_t Session::Position() const noexcept {
  return session_->position();
}
std::uint32_t Session::ContextSize() const noexcept {
  return session_->max_context();
}

void Session::Reset() {
  ResetImpl(true);
}

void Session::ResetImpl(bool reuse_mtp) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeReset();
  valid_ = false;
  session_->Reset(reuse_mtp);
  tokens_.clear();
  logits_deferred_ = false;
  dflash_failed_ = dflash_init_failed_;
  if (dflash_)
    dflash_->Reset();
  dflash_auto_.Reset(model_->dflash_ && model_->dflash_->mtp_first(),
                     model_->dflash_ && model_->dflash_->plain_backoff());
  dflash_width_.Reset(model_->dflash_ && model_->dflash_->adaptive_width());
  dflash_carry_.Clear();
  dflash_run_ = 0;
  ForgetDraftVocab();
  lookup_.Clear();
  corpus_resume_.Clear();
  hidden_base_ = 0;
  draft_length_.Reset();
  model_->executor_->MtpRewind(*session_, 0);
  if (continuation_hooks_)
    continuation_hooks_->AfterReset();
  valid_ = true;
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  session_->SetCancellationCheck(std::move(check));
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen_iq::vision::Prompt> prompt) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  const auto identity = prompt ? prompt->IdentityForPrefix(tokens_.size())
                               : std::span<const std::uint8_t>{};
  if (!tokens_.empty() &&
      !std::ranges::equal(identity, ImageIdentity(tokens_.size())))
    Reset();
  const bool was_valid = valid_;
  valid_ = false;
  session_->ConfigureVision(prompt, model_->vision_,
                            model_->executor_->stream());
  image_prompt_ = std::move(prompt);
  valid_ = was_valid;
}

std::span<const std::uint8_t> Session::ImageIdentity(
    std::size_t token_count) const {
  return image_prompt_ ? image_prompt_->IdentityForPrefix(token_count)
                       : std::span<const std::uint8_t>{};
}

std::uint32_t Session::KeptHiddenRows() const noexcept {
  return MtpEnabled()
             ? static_cast<std::uint32_t>(tokens_.size() - hidden_base_)
             : 0;
}

std::uint64_t Session::SnapshotBytes() const {
  if (!valid_)
    return 0;
  return SessionSnapshotHostBytes(static_cast<std::uint32_t>(tokens_.size()),
                                  model_->VocabSize(),
                                  ImageIdentity(tokens_.size()).size()) +
         model_->executor_->SnapshotBytes(*session_, KeptHiddenRows());
}

std::uint64_t Session::PrefillCheckpointBytes(std::uint32_t position) const {
  if (!session_->VisionLayout().images.empty())
    return 0;
  return SessionSnapshotHostBytes(position, model_->VocabSize(), 0) +
         model_->executor_->PrefillCheckpointBytes(*session_, position);
}

bool Session::MaterializeLogits(std::string* error_msg) const {
  if (!logits_deferred_)
    return true;
  static const bool trace = [] {
    const char* e = std::getenv("TOBU_FNX_DEFER_LOGITS_TRACE");
    return e != nullptr && std::strcmp(e, "1") == 0;
  }();
  if (!model_->executor_->ReadDeferredLogits(*session_, logits_, error_msg))
    return false;
  if (trace)
    std::fprintf(stderr, "tobu-fnx: materialize_logits=1 pos=%zu\n", tokens_.size());
  logits_deferred_ = false;
  return true;
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshot(
    std::string* error_msg, SnapshotMode mode) const {
  if (!valid_ || tokens_.empty() || tokens_.size() != session_->position() ||
      tokens_.size() > std::numeric_limits<std::uint32_t>::max()) {
    AssignError(error_msg, "snapshot needs a synced, non-empty context");
    return nullptr;
  }
  if (!session_->CheckCancellation(error_msg))
    return nullptr;
  if (!MaterializeLogits(error_msg))
    return nullptr;
  return SaveSnapshotImpl(*session_, tokens_, logits_, KeptHiddenRows(),
                          error_msg, mode);
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshotImpl(
    const rocm::Session& state, std::span<const std::int32_t> tokens,
    std::span<const float> logits, std::uint32_t hidden_rows,
    std::string* error_msg, SnapshotMode mode) const {
  const auto token_count = static_cast<std::uint32_t>(tokens.size());
  const auto identity = ImageIdentity(token_count);
  const std::uint64_t executor_bytes =
      model_->executor_->SnapshotBytes(state, hidden_rows);
  const std::uint64_t host_bytes = SessionSnapshotHostBytes(
      token_count, model_->VocabSize(), identity.size());
  std::unique_ptr<SessionSnapshot> snapshot(
      new SessionSnapshot(host_bytes + executor_bytes));
  std::uint8_t* out = snapshot->data_.get();
  const SessionSnapshotHeader header{
      .magic = kSessionSnapshotMagic,
      .version = kSnapshotPayloadVersion,
      .vocab_size = model_->VocabSize(),
      .token_count = token_count,
      .hidden_rows = hidden_rows,
      .executor_bytes = executor_bytes,
      .draft_policy = draft_length_.State(),
      .image_identity_bytes = static_cast<std::uint32_t>(identity.size()),
      .policy_concurrency = model_->DecodeConcurrency(),
      .yarn_factor = model_->executor_->YarnFactor(state),
      .lookup = lookup_.Save(),
  };
  std::memcpy(out, &header, sizeof(header));
  out += sizeof(header);
  if (!identity.empty())
    std::memcpy(out, identity.data(), identity.size());
  out += identity.size();
  std::memcpy(out, tokens.data(), tokens.size_bytes());
  out += tokens.size_bytes();
  std::memcpy(out, logits.data(), logits.size_bytes());
  out += logits.size_bytes();
  if (!model_->executor_->SaveSnapshot(
          state, hidden_rows,
          std::span<std::uint8_t>(out,
                                  static_cast<std::size_t>(executor_bytes)),
          error_msg,
          mode == SnapshotMode::kBorrowed ? &snapshot->deferred_ : nullptr,
          snapshot->data_)) {
    return nullptr;
  }
  return snapshot;
}

bool Session::RestoreSnapshot(const SessionSnapshot& snapshot,
                              std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeRestore();
  return RestoreSnapshotImpl({snapshot.data_.get(), snapshot.size_},
                             snapshot.deferred_.get(), error_msg);
}

bool Session::OwnsSnapshot(const SessionSnapshot& snapshot) const noexcept {
  return snapshot.deferred_ && session_->OwnsSnapshot(*snapshot.deferred_);
}

std::uint64_t SessionSnapshot::DeviceBytes() const {
  return deferred_ ? deferred_->DeviceBytes() : 0;
}

std::size_t Session::SnapshotHeaderSize() noexcept {
  static_assert(sizeof(SessionSnapshotHeader) <= kMaxSnapshotHeaderSize);
  return sizeof(SessionSnapshotHeader);
}

std::size_t Session::SnapshotImageIdOffset() noexcept {
  return offsetof(SessionSnapshotHeader, image_identity_bytes);
}

Session::SnapshotHeaderStatus Session::ValidateSnapshotHeaderStatus(
    std::span<const std::uint8_t> header_bytes,
    std::uint64_t total_bytes,
    std::string* error_msg) const {
  SessionSnapshotHeader header{};
  if (header_bytes.size() < sizeof(header) || total_bytes < sizeof(header)) {
    AssignError(error_msg, "session snapshot is truncated");
    return SnapshotHeaderStatus::kInvalid;
  }
  std::memcpy(&header, header_bytes.data(), sizeof(header));
  if (header.magic != kSessionSnapshotMagic ||
      header.version != kSnapshotPayloadVersion) {
    AssignError(error_msg, "session snapshot format is not supported");
    return SnapshotHeaderStatus::kInvalid;
  }
  if (header.vocab_size != model_->VocabSize() || header.token_count == 0 ||
      header.policy_concurrency != model_->DecodeConcurrency() ||
      (header.image_identity_bytes != 0 && header.image_identity_bytes != 32)) {
    AssignError(error_msg, "session snapshot does not fit this session");
    return SnapshotHeaderStatus::kInvalid;
  }
  const std::uint64_t host_bytes = SessionSnapshotHostBytes(
      header.token_count, header.vocab_size, header.image_identity_bytes);
  if (header.executor_bytes > std::numeric_limits<std::uint64_t>::max() - host_bytes ||
      total_bytes != host_bytes + header.executor_bytes) {
    AssignError(error_msg, "session snapshot size mismatch");
    return SnapshotHeaderStatus::kInvalid;
  }
  auto restored_policy = draft_length_;
  if (!restored_policy.Restore(header.draft_policy)) {
    AssignError(error_msg, "session snapshot draft policy is invalid");
    return SnapshotHeaderStatus::kInvalid;
  }
  if (!speculative::PromptLookup<>::Valid(header.lookup, header.token_count)) {
    AssignError(error_msg, "session snapshot prompt-lookup state is invalid");
    return SnapshotHeaderStatus::kInvalid;
  }
  if (header.token_count > ContextSize()) {
    AssignError(error_msg, "session snapshot exceeds slot context");
    return SnapshotHeaderStatus::kTooLargeForSlot;
  }
  return SnapshotHeaderStatus::kOk;
}

bool Session::ValidateSnapshotHeader(std::span<const std::uint8_t> header_bytes,
                                     std::uint64_t total_bytes,
                                     std::string* error_msg) const {
  return ValidateSnapshotHeaderStatus(header_bytes, total_bytes, error_msg) ==
         SnapshotHeaderStatus::kOk;
}

bool Session::RestoreSnapshot(std::span<const std::uint8_t> payload,
                              std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeRestore();
  return RestoreSnapshotImpl(payload, nullptr, error_msg);
}

bool Session::RestoreSnapshotImpl(std::span<const std::uint8_t> payload,
                                  const rocm::SnapshotState* deferred,
                                  std::string* error_msg) {
  SessionSnapshotHeader header{};
  if (payload.size() < sizeof(header)) {
    AssignError(error_msg, "session snapshot is truncated");
    return false;
  }
  std::memcpy(&header, payload.data(), sizeof(header));
  if (header.magic != kSessionSnapshotMagic ||
      header.version != kSnapshotPayloadVersion) {
    AssignError(error_msg, "session snapshot format is not supported");
    return false;
  }
  if (header.vocab_size != model_->VocabSize() || header.token_count == 0 ||
      header.policy_concurrency != model_->DecodeConcurrency() ||
      header.token_count > ContextSize() ||
      (header.image_identity_bytes != 0 && header.image_identity_bytes != 32) ||
      payload.size() != SessionSnapshotHostBytes(header.token_count,
                                                 header.vocab_size,
                                                 header.image_identity_bytes) +
                            header.executor_bytes) {
    AssignError(error_msg, "session snapshot does not fit this session");
    return false;
  }
  auto restored_policy = draft_length_;
  if (!restored_policy.Restore(header.draft_policy)) {
    AssignError(error_msg, "session snapshot draft policy is invalid");
    return false;
  }
  if (!speculative::PromptLookup<>::Valid(header.lookup, header.token_count)) {
    AssignError(error_msg, "session snapshot prompt-lookup state is invalid");
    return false;
  }
  const std::uint8_t* in = payload.data() + sizeof(header);
  std::vector<std::uint8_t> image_identity(in,
                                           in + header.image_identity_bytes);
  if (!image_identity.empty() &&
      !std::ranges::equal(image_identity, ImageIdentity(header.token_count))) {
    AssignError(error_msg,
                "image snapshot requires its matching prompt attachment");
    return false;
  }
  in += header.image_identity_bytes;
  std::vector<std::int32_t> tokens(header.token_count);
  std::memcpy(tokens.data(), in, tokens.size() * sizeof(std::int32_t));
  in += tokens.size() * sizeof(std::int32_t);
  std::vector<float> logits(header.vocab_size);
  std::memcpy(logits.data(), in, logits.size() * sizeof(float));
  in += logits.size() * sizeof(float);

  if (image_identity.empty())
    ConfigureVision(nullptr);
  valid_ = false;
  rocm::Executor::SnapshotInfo info;
  const auto remaining = ContextSize() - header.token_count;
  auto next_drafts = MtpEnabled()
                         ? restored_policy.Choose(remaining ? remaining - 1 : 0,
                                                  header.token_count)
                         : 0;
  if (MtpEnabled() && model_->draft_subset_) {
    // The next request's sampler/head is not known yet. Avoid discarding
    // existing scratch that either eligible policy can use after restore.
    next_drafts = std::max(next_drafts,
                           restored_policy.Choose(remaining ? remaining - 1 : 0,
                                                  header.token_count, 0, true));
  }
  if (!model_->executor_->RestoreSnapshot(
          *session_,
          std::span<const std::uint8_t>(
              in, static_cast<std::size_t>(header.executor_bytes)),
          &info, error_msg, next_drafts, deferred)) {
    Reset();
    return false;
  }
  if (info.position != header.token_count ||
      info.hidden_rows != header.hidden_rows) {
    Reset();
    AssignError(error_msg, "session snapshot positions are inconsistent");
    return false;
  }
  tokens_ = std::move(tokens);
  if (dflash_)
    dflash_->Reset();  // Snapshots tragen kein Entwurfsfenster; es füllt sich mit den nächsten Zeilen
  dflash_auto_.Reset(model_->dflash_ && model_->dflash_->mtp_first(),
                     model_->dflash_ && model_->dflash_->plain_backoff());
  dflash_width_.Reset(model_->dflash_ && model_->dflash_->adaptive_width());
  dflash_carry_.Clear();
  dflash_run_ = 0;
  ForgetDraftVocab();
  lookup_.Restore(header.lookup);
  corpus_resume_.Clear();
  logits_ = std::move(logits);
  logits_deferred_ = false;
  hidden_base_ = info.position - info.hidden_rows;
  draft_token_ = 0;
  draft_length_ = restored_policy;
  stats_ = {};
  valid_ = true;
  // The restored keys keep the factor they were saved with; the next Feed or
  // decode moves the session to the factor its positions need.
  model_->executor_->AdoptYarnFactor(*session_, header.yarn_factor);
  return true;
}

SessionSnapshot::SessionSnapshot(std::uint64_t size)
    : data_(new std::uint8_t[size]), size_(size) {
  // Leave append-only sections untouched: a warm checkpoint borrows those
  // rows from the live session, so faulting their pages here is wasted work.
}

SessionSnapshot::~SessionSnapshot() = default;

std::span<const std::uint8_t> SessionSnapshot::bytes() const {
  if (deferred_)
    deferred_->Materialize();
  return {data_.get(), size_};
}

bool SessionSnapshot::CopyTo(
    std::span<std::uint8_t> destination) const noexcept {
  if (destination.size() != size_)
    return false;
  try {
    const auto payload = bytes();
    std::memcpy(destination.data(), payload.data(), payload.size());
    return true;
  } catch (...) {
    return false;
  }
}

bool Session::DraftReplay(std::int32_t next_token,
                          std::vector<std::int32_t>* replay,
                          std::int32_t* hidden_row,
                          std::string* error_msg) const {
  // The draft block trails the trunk: MTP position i consumes token i+1 and
  // the trunk's hidden of position i, so positions up to the current one are
  // replayed once their successor token is known. The session keeps hidden
  // rows of positions [hidden_base_, tokens_.size()).
  rocm::Executor& exec = *model_->executor_;
  const auto size = static_cast<std::uint32_t>(tokens_.size());
  const std::uint32_t mp = exec.MtpPosition(*session_);
  if (mp >= size) {
    return true;
  }
  if (mp < hidden_base_) {
    AssignError(error_msg, "draft block fell behind the kept hidden rows");
    return false;
  }
  replay->assign(tokens_.begin() + mp + 1, tokens_.end());
  replay->push_back(next_token);
  *hidden_row = static_cast<std::int32_t>(mp - hidden_base_);
  return true;
}

bool Session::DraftCatchUp(std::int32_t next_token, bool propose,
                           std::string* error_msg,
                           MtpCandidateLogits* candidates, bool draft_subset,
                           bool draft_latin) {
  std::vector<std::int32_t> replay;
  std::int32_t hidden_row = 0;
  if (!DraftReplay(next_token, &replay, &hidden_row, error_msg))
    return false;
  if (replay.empty())
    return true;
  auto& exec = *model_->executor_;
  if (!exec.MtpForward(
          *session_, replay, hidden_row,
          {.token = propose && candidates == nullptr ? &draft_token_ : nullptr,
           .confidence = &draft_confidence_,
           .candidates = candidates,
           .kv_only = !propose,
           .draft_subset = draft_subset,
           .draft_latin = draft_latin},
          error_msg)) {
    return false;
  }
  return true;
}

bool Session::DraftCatchUpBatch(std::span<const AdvanceRequest> requests,
                                std::string* error_msg,
                                std::span<const std::uint8_t> propose) {
  if (requests.empty())
    return true;
  if (!propose.empty() && propose.size() != requests.size()) {
    AssignError(error_msg, "draft catch-up head count differs from requests");
    return false;
  }
  auto& exec = *requests.front().session->model_->executor_;
  std::vector<std::vector<std::int32_t>> replays(requests.size());
  std::vector<rocm::Executor::MtpBatchItem> items;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    if (!session.MtpEnabled())
      continue;
    std::int32_t hidden_row = 0;
    if (!session.DraftReplay(requests[i].token, &replays[i], &hidden_row,
                             error_msg))
      return false;
    if (replays[i].empty())
      continue;
    items.push_back({session.session_.get(), replays[i], hidden_row,
                     propose.empty() || !propose[i]});
  }
  return items.empty() || exec.MtpForwardBatch(items, error_msg);
}

bool Session::Feed(std::span<const std::int32_t> tokens, std::string* error_msg,
                   bool prefill, std::span<const std::uint32_t> boundaries,
                   std::vector<std::unique_ptr<SessionSnapshot>>* checkpoints,
                   double* capture_ms, std::span<const std::int32_t> after,
                   const PrefillCapture& consume, bool screen_logits) {
  const bool capturing = checkpoints != nullptr || bool(consume);
  if (checkpoints != nullptr)
    checkpoints->resize(boundaries.size());
  // The first boundary no pass has captured yet.
  std::size_t next_boundary = 0;
  rocm::Executor& exec = *model_->executor_;
  const std::size_t ratio =
      std::max<std::uint32_t>(1, model_->config().compress_ratio);
  for (std::size_t off = 0; off < tokens.size();) {
    const auto remaining = tokens.size() - off;
    const auto capacity = remaining <= exec.max_batch()
                              ? exec.max_batch()
                              : model_->PrefillCapacity();
    std::size_t n = std::min<std::size_t>(capacity, remaining);
    // A following pass starts on a selection block (WmmaCausalAttention).
    if (const auto end = tokens_.size() + n;
        prefill && off + n < tokens.size() && end % ratio != 0 &&
        n > end % ratio)
      n -= end % ratio;
    // This pass captures boundaries [next_boundary, last_boundary) in place.
    std::size_t last_boundary = next_boundary;
    // True when the pass ends at its only boundary and the live session is
    // captured there, without an in-pass checkpoint.
    bool live = false;
    if (capturing) {
      while (last_boundary < boundaries.size() &&
             boundaries[last_boundary] <= tokens_.size() + n)
        ++last_boundary;
      // A pass holds a bounded number of checkpoints; the next one starts
      // where the last of them ends.
      if (last_boundary - next_boundary > rocm::kMaxPassCheckpoints) {
        last_boundary = next_boundary + rocm::kMaxPassCheckpoints;
        n = boundaries[last_boundary - 1] - tokens_.size();
      }
      // Extended-context attention can fall back from WMMA to the per-token
      // kernel. Its checkpoint must end a pass: the fused in-pass path
      // requires WMMA for every query group. Preserve ordinary split-pass
      // arithmetic on either side of the boundary. Use the actual launch
      // capability rather than the model's independently configured native
      // context length.
      if (last_boundary > next_boundary &&
          boundaries[next_boundary] < tokens_.size() + n &&
          tokens_.size() + n >
              rocm::WmmaCausalAttentionContextLimit(
                  model_->config().num_heads, model_->config().num_kv_heads,
                  model_->config().head_dim, model_->config().compress_ratio)) {
        n = boundaries[next_boundary] - tokens_.size();
        last_boundary = next_boundary + 1;
      }
      // Without device room for the checkpoint arena, end the pass at the
      // first boundary and capture the live session there instead:
      // split-pass rows are the same as in-pass rows.
      if (last_boundary > next_boundary &&
          !exec.ReservePrefillCheckpoint(*session_)) {
        n = boundaries[next_boundary] - tokens_.size();
        last_boundary = next_boundary + 1;
        live = true;
      }
    }
    const auto chunk = tokens.subspan(off, n);
    if (exec.DynamicYarn() &&
        !exec.SetYarnFactor(*session_, exec.YarnLevelFor(tokens_.size() + n),
                            error_msg)) {
      return false;
    }
    if (MtpEnabled() && !tokens_.empty() &&
        !DraftCatchUp(chunk[0], false, error_msg)) {
      return false;
    }
    const auto mode = prefill ? rocm::Executor::ForwardMode::kPrefill
                              : rocm::Executor::ForwardMode::kDecode;
    std::vector<std::unique_ptr<rocm::PrefillCheckpoint>> captures;
    std::vector<rocm::PrefillCheckpoint*> views;
    for (auto i = next_boundary; !live && i < last_boundary; ++i) {
      const auto prefix =
          static_cast<std::uint32_t>(boundaries[i] - tokens_.size());
      auto capture = exec.MakePrefillCheckpoint(
          *session_, chunk.first(n), prefix, error_msg,
          static_cast<std::uint32_t>(i - next_boundary),
          views.empty() ? 0 : views.back()->tokens);
      if (!capture) {
        if (views.empty())
          return false;
        // No device room for another checkpoint in this pass: end it at
        // the previous one, which the next pass follows.
        if (error_msg)
          error_msg->clear();
        n = views.back()->tokens;
        last_boundary = i;
        break;
      }
      views.push_back(capture.get());
      captures.push_back(std::move(capture));
    }
    const auto chunk_rows = tokens.subspan(off, n);
    // The chunk this loop, or the following Sync, takes next.
    const auto rest = off + n < tokens.size() ? tokens.subspan(off + n) : after;
    const auto next = rest.first(std::min<std::size_t>(
        rest.size() <= exec.max_batch() ? exec.max_batch()
                                        : model_->PrefillCapacity(),
        rest.size()));
    // tobu (TOB-71): nur Stücke lesen, die noch ins Entwurfsfenster reichen.
    const bool taps = DflashOn() && tokens.size() - (off + n) < model_->dflash_->window();
    const TapScope tap_scope(exec, taps);
    if (!exec.Forward(*session_, chunk_rows, 1, logits_.data(), mode, error_msg,
                      views, next, screen_logits && !prefill)) {
      return false;
    }
    logits_deferred_ = false;
    if (taps) {
      const std::uint32_t read = exec.TapRows();
      DflashCommit(static_cast<std::uint32_t>(tokens_.size() + n) - read, read);
    }
    const auto kept = !views.empty() && views.back()->tokens < n
                          ? n - views.back()->tokens
                          : n;
    hidden_base_ = static_cast<std::uint32_t>(
        tokens_.size() + n -
        std::min<std::size_t>(kept, exec.max_speculative()));
    tokens_.insert(tokens_.end(), chunk_rows.begin(), chunk_rows.end());
    for (auto i = next_boundary; i < last_boundary; ++i) {
      const auto* capture = live ? nullptr : captures[i - next_boundary].get();
      const auto started = std::chrono::steady_clock::now();
      if (consume) {
        consume(i, capture);
      } else {
        auto& checkpoint = (*checkpoints)[i];
        checkpoint = SaveSnapshotImpl(
            capture ? *capture->state : *session_,
            std::span<const std::int32_t>(tokens_).first(boundaries[i]),
            capture ? std::span<const float>(capture->logits)
                    : std::span<const float>(logits_),
            capture ? capture->hidden_rows : KeptHiddenRows(), error_msg,
            SnapshotMode::kBorrowed);
        if (capture_ms)
          *capture_ms += std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - started)
                             .count();
        if (!checkpoint)
          return false;
      }
    }
    if (captures.size() > 1)
      exec.ReleasePassCheckpointStorage();
    next_boundary = last_boundary;
    off += n;
  }
  return true;
}

bool Session::Sync(std::span<const std::int32_t> prompt, std::string* error_msg,
                   std::span<const std::int32_t> next) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  return SyncImpl(prompt, error_msg, {}, nullptr, nullptr, next);
}

bool Session::ValidCheckpointBoundaries(
    std::span<const std::int32_t> prompt,
    std::span<const std::uint32_t> boundaries, std::string* error_msg) const {
  for (std::size_t i = 0; i < boundaries.size(); ++i)
    if (boundaries[i] <= tokens_.size() || boundaries[i] > prompt.size() ||
        (i != 0 && boundaries[i] <= boundaries[i - 1])) {
      AssignError(error_msg,
                  "checkpoints must ascend beyond the frontier in the prompt");
      return false;
    }
  return !boundaries.empty();
}

bool Session::SyncThrough(std::span<const std::int32_t> prompt,
                          std::uint32_t boundary,
                          std::unique_ptr<SessionSnapshot>* checkpoint,
                          std::string* error_msg, double* capture_ms) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!checkpoint) {
    AssignError(error_msg, "missing checkpoint destination");
    return false;
  }
  checkpoint->reset();
  std::vector<std::unique_ptr<SessionSnapshot>> checkpoints;
  const std::uint32_t boundaries[] = {boundary};
  if (!SyncThrough(prompt, boundaries, &checkpoints, error_msg, capture_ms))
    return false;
  *checkpoint = std::move(checkpoints.front());
  return true;
}

bool Session::SyncThrough(
    std::span<const std::int32_t> prompt,
    std::span<const std::uint32_t> boundaries,
    std::vector<std::unique_ptr<SessionSnapshot>>* checkpoints,
    std::string* error_msg, double* capture_ms) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!checkpoints ||
      !ValidCheckpointBoundaries(prompt, boundaries, error_msg)) {
    AssignError(error_msg,
                "checkpoints must ascend beyond the frontier in the prompt");
    return false;
  }
  checkpoints->clear();
  if (capture_ms)
    *capture_ms = 0;
  return SyncImpl(prompt, error_msg, boundaries, checkpoints, capture_ms);
}

bool Session::SyncThroughComponents(std::span<const std::int32_t> prompt,
                                    std::span<const std::uint32_t> boundaries,
                                    const PrefillCapture& capture,
                                    std::string* error_msg,
                                    std::span<const std::int32_t> next) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!capture || !ValidCheckpointBoundaries(prompt, boundaries, error_msg)) {
    AssignError(error_msg,
                "component checkpoints must ascend beyond the frontier in the "
                "prompt");
    return false;
  }
  return SyncImpl(prompt, error_msg, boundaries, nullptr, nullptr, next,
                  capture);
}

bool Session::SyncImpl(
    std::span<const std::int32_t> prompt, std::string* error_msg,
    std::span<const std::uint32_t> boundaries,
    std::vector<std::unique_ptr<SessionSnapshot>>* checkpoints,
    double* capture_ms, std::span<const std::int32_t> next,
    const PrefillCapture& capture) {
  if (prompt.empty()) {
    AssignError(error_msg, "prompt is empty");
    return false;
  }
  if (prompt.size() > ContextSize()) {
    AssignError(error_msg, "prompt exceeds the session context");
    return false;
  }
  lookup_.BeginRequest();
  corpus_resume_.Clear();
  dflash_auto_.Reset(model_->dflash_ && model_->dflash_->mtp_first(),
                     model_->dflash_ && model_->dflash_->plain_backoff());  // tobu (TOB-71): jede Anfrage wählt ihre Entwurfsquelle neu
  dflash_width_.Reset(model_->dflash_ && model_->dflash_->adaptive_width());
  dflash_carry_.Clear();
  dflash_run_ = 0;
  copy_rows_ = 0;
  copy_streak_ = 0;
  if (!valid_)
    Reset();
  // Recurrent state cannot be rewound, so any divergence restarts the
  // session; an extension only feeds the new tail.
  std::size_t common = 0;
  while (common < tokens_.size() && common < prompt.size() &&
         tokens_[common] == prompt[common]) {
    ++common;
  }
  if (common == prompt.size() && common == tokens_.size()) {
    return true;
  }
  if (common != tokens_.size()) {
    Reset();
    common = 0;
  }
  valid_ = false;
  const bool ok = Feed(prompt.subspan(common), error_msg, true, boundaries,
                       checkpoints, capture_ms, next, capture);
  valid_ = ok;
  return ok;
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg,
                       bool screen_logits) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!valid_) {
    AssignError(error_msg,
                "session needs a successful Sync after a failed operation");
    return false;
  }
  if (tokens_.size() >= ContextSize()) {
    AssignError(error_msg, "session context is full");
    return false;
  }
  valid_ = false;
  dflash_carry_.Clear();
  const bool ok = Feed(std::span<const std::int32_t>(&token, 1), error_msg,
                       false, {}, nullptr, nullptr, {}, {}, screen_logits);
  valid_ = ok;
  return ok;
}

struct Session::PendingDecode {
  std::vector<std::int32_t> chain;
  std::vector<MtpProposal> proposals;
  std::uint32_t base{0};
  bool speculative{false};
  bool sampled{false};
  bool gpu_greedy{false};
  bool gpu_verification{false};
  std::size_t width{0};
  /// The chain stops after a proposal below its gate (GateStops).
  bool gated{false};
  /// Greedy and decoding alone (upstream gufo #1459 / #1695).
  bool alone{false};
  /// Single-session step (not DecodeBatch, occupancy <= 1) — safe for deferred logits.
  bool single_session{false};
  bool is_qwen4{false};
  float draft_confidence{1.0F};
  std::optional<sampling::SamplerState> draft_sampler;
  std::uint64_t draft_rng{0};
  MtpCandidateLogits candidates;
  std::int32_t draft{0};
  bool draft_subset{false};  ///< this cycle drafts through the subset head
  bool draft_latin{false};   ///< this cycle drafts through the Tier-2 Latin/German head
  bool sampled_subset_cost{false};
  /// Trailing chain tokens copied by prompt lookup (after the MTP drafts).
  std::uint32_t lookup{0};
  bool dflash{false};  ///< tobu (TOB-71): Kette von DFlash2 statt vom MTP-Kopf
  bool dflash_carried{false};  ///< Pass-Carry Hit: Kette ohne zweiten DFlash2-Lauf uebernommen
  bool plain_backoff{false};   ///< Plain-Floor Back-off (AutoSource::Source::kPlain)
  bool auto_source{false};  ///< tobu (TOB-71): DFlash2 war möglich; die Runde wird für die Wahl der Quelle gemessen
  std::vector<std::int32_t> dflash_carry_leftover;  ///< Unverifizierte DFlash2-Resttokens fuer Pass-Carry
  /// Committed index the copied tokens were taken from.
  std::size_t lookup_start{0};
  /// Identical copy budget in isolated and batched execution; zero on the
  /// request's first speculative step.
  std::size_t lookup_cap{0};
  std::uint32_t policy_concurrency{0};
  /// A copy-only cycle here may verify more than max_speculative() rows.
  bool wide{false};
  /// tobu (E4): die kopierten Tokens stammen aus dem Fremdkorpus, nicht aus dem Verlauf.
  bool lookup_external{false};
  bool lookup_store{false};  // tobu (B): Kopie aus dem Antwort-Speicher (Korpus-Id >= kStoreBase)
  std::int32_t lookup_doc_id{-1};
  std::uint32_t lookup_doc_gen{0};
};

// tobu: Schwelle für greedy MTP-Entwürfe per TOBU_FNX_MTP_GATE (0..1; Standard Gufo 0,85 bzw. 0,75 allein #1459).
// Ändert nur, wie lang ein Entwurf wird – jedes Token wird geprüft, die Ausgabe bleibt gleich.
static float MtpGate(bool alone, bool is_qwen4) {
  static const float env_v = [] {
    const char* e = std::getenv("TOBU_FNX_MTP_GATE");
    const float g = e ? std::strtof(e, nullptr) : -1.0F;
    return (g >= 0.0F && g <= 1.0F) ? g : -1.0F;
  }();
  if (env_v >= 0.0F)
    return env_v;
  return (alone && is_qwen4) ? 0.75F : kMtpGateProbability;
}

static float MtpSampledGate() {
  static const float env_v = [] {
    const char* e = std::getenv("TOBU_FNX_MTP_SAMPLED_GATE");
    if (e == nullptr || *e == '\0')
      return -1.0F;
    char* end = nullptr;
    const float v = std::strtof(e, &end);
    return (end != e && v >= 0.0F && v <= 1.0F) ? v : -1.0F;
  }();
  return env_v >= 0.0F ? env_v : kMtpSampledGateProbability;
}

static bool MtpSampledGateUseMax() {
  static const bool use_max = [] {
    const char* e = std::getenv("TOBU_FNX_MTP_SAMPLED_GATE_MODE");
    return e != nullptr && std::strcmp(e, "max") == 0;
  }();
  return use_max;
}

static bool DeferLogitsEnabled() {
  static const bool on = [] {
    const char* e = std::getenv("TOBU_FNX_DEFER_LOGITS");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on;
}

bool Session::GateStops(const PendingDecode& pending) {
  if (!pending.gated)
    return false;
  if (pending.sampled) {
    const auto& pr = pending.proposals.back();
    float p = pr.probability;
    if (MtpSampledGateUseMax()) {
      p = 0.0F;
      for (std::size_t i = 0; i < pr.size; ++i)
        p = std::max(p, pr.probabilities[i]);
    }
    return p < MtpSampledGate();
  }
  return pending.draft_confidence < MtpGate(pending.alone, pending.is_qwen4);
}

void Session::AppendDraft(PendingDecode& pending) {
  if (pending.sampled) {
    pending.proposals.push_back(SampleMtpProposal(
        pending.candidates, *pending.draft_sampler, &pending.draft_rng));
    pending.draft = static_cast<std::int32_t>(pending.proposals.back().token);
    pending.draft_sampler->Accept(pending.proposals.back().token);
  }
  pending.chain.push_back(pending.draft);
}

// tobu: MoE-aware SuffixDecoding + Tool-Hint Modus (Standard 1 = aktiv, TOBU_FNX_SUFFIX=0 = klassisches PromptLookup).
static bool SuffixEnabled() {
  static const bool on = [] {
    const char* e = std::getenv("TOBU_FNX_SUFFIX");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on;
}

bool Session::AppendSuffix(PendingDecode& pending, bool stop_at_eos,
                           bool pre_mtp, float prefix_survival) {
  const auto cap = pending.lookup_cap;
  if (pending.chain.empty() || pending.chain.size() >= cap) return false;
  if (stop_at_eos && model_->IsStopToken(pending.chain.back())) return false;

  // Turn-Zustand (in_think / in_tool) günstig über Prompt-Ende + Tokens des laufenden Turns bestimmen.
  const std::size_t req_start = std::min(lookup_.RequestStart(), tokens_.size());
  bool in_think = false;
  if (think_start_id_ >= 0 && think_end_id_ >= 0) {
    const std::size_t scan_lo = req_start > 64 ? req_start - 64 : 0;
    for (std::size_t i = req_start; i > scan_lo; --i) {
      const auto tok = tokens_[i - 1];
      if (tok == think_end_id_) { in_think = false; break; }
      if (tok == think_start_id_) { in_think = true; break; }
    }
  }
  std::int64_t last_tool_rel = -1000;
  std::int64_t rel = 0;
  for (std::size_t i = req_start; i < tokens_.size(); ++i, ++rel) {
    if (tokens_[i] == think_start_id_) in_think = true;
    if (tokens_[i] == think_end_id_) in_think = false;
    if (tokens_[i] == tool_call_id_) last_tool_rel = rel;
  }
  for (const auto t : pending.chain) {
    if (t == think_start_id_) in_think = true;
    if (t == think_end_id_) in_think = false;
    if (t == tool_call_id_) last_tool_rel = rel;
    ++rel;
  }
  const bool in_tool = tool_call_id_ >= 0 && (rel - last_tool_rel) <= 64;

  const auto& exec = *model_->executor_;
  const std::size_t ordinary_cap =
      std::min<std::size_t>(cap, exec.max_speculative());
  const std::size_t max_room = cap - pending.chain.size();
  const float min_q0_base = pre_mtp ? 0.85F : 0.80F;
  constexpr float kMinPathP = 0.45F;

  std::array<std::int32_t, 64> draft_toks{};
  std::array<float, 64> draft_q{};
  std::uint32_t draft_count = 0;
  std::size_t match_len = 0;
  std::size_t src_start = 0;
  bool external = false, store = false;
  std::int32_t doc_id = -1;
  std::uint32_t doc_gen = 0;
  float alpha = 0.8F;
  float prior = 0.85F;

  auto accept_corpus = [&](const tobu::Corpus::SuffixMatch& m, float a, float pi, bool is_store) {
    if (m.count == 0) return false;
    draft_toks = m.tokens;
    draft_q = m.q;
    draft_count = m.count;
    match_len = m.length;
    src_start = m.pos;
    external = true;
    store = is_store;
    doc_id = m.id;
    doc_gen = m.gen;
    alpha = a;
    prior = pi;
    return true;
  };

  // Quelle 1: Qwen-XML Tool-Hint-Dokument (nur innerhalb <tool_call>, strikt auf aktiven Slot begrenzt)
  if (corpus_ != nullptr && !corpus_->empty() && in_tool && slot_id_ >= 0 && slot_id_ < tobu::Corpus::kMaxSlots) {
    const std::int32_t tool_id = tobu::Corpus::kToolBase + slot_id_;
    const auto m = corpus_->FindSuffix(tokens_, pending.chain, 3, max_room,
                                       min_q0_base, kMinPathP,
                                       tool_id, tool_id + 1);
    accept_corpus(m, 1.2F, 0.92F, false);
  }
  // Quelle 2: Predicted Outputs (strikt auf aktiven Slot begrenzt)
  if (draft_count == 0 && corpus_ != nullptr && !corpus_->empty() && slot_id_ >= 0 && slot_id_ < tobu::Corpus::kMaxSlots) {
    const std::int32_t pred_lo = tobu::Corpus::kPredBase + 2 * slot_id_;
    const auto m = corpus_->FindSuffix(tokens_, pending.chain, 5, max_room,
                                       0.80F, kMinPathP,
                                       pred_lo, pred_lo + 2,
                                       &corpus_resume_);
    accept_corpus(m, 1.2F, 0.92F, false);
  }
  // Quelle 3: Session (Prompt + eigener Turn-Verlauf)
  if (draft_count == 0) {
    const std::size_t min_sess = pre_mtp ? 6 : 5;
    auto m = lookup_.FindSuffix(tokens_, pending.chain, min_sess, max_room,
                                min_q0_base, kMinPathP, in_tool);
    bool blocked_think =
        in_think && m.self_only && (m.length < 8 || m.q[0] < 1.0F);
    if (blocked_think) {
      // Eigener <think>-Verlauf darf gültige Treffer im Prompt/Code nicht verdecken.
      m = lookup_.FindSuffix(tokens_, pending.chain, min_sess, max_room,
                             min_q0_base, kMinPathP, in_tool, /*prompt_only=*/true);
      blocked_think = false;
    }
    if (m.count > 0 && !blocked_think) {
      draft_toks = m.tokens;
      draft_q = m.q;
      draft_count = m.count;
      match_len = m.length;
      src_start = m.start;
      external = false;
      store = false;
      alpha = 0.8F;
      prior = m.length <= 5 ? 0.75F : (m.length <= 7 ? 0.83F : 0.90F);
    }
  }
  // Quelle 4: Workspace-Dateien
  if (draft_count == 0 && corpus_ != nullptr && !corpus_->empty()) {
    const auto m = corpus_->FindSuffix(tokens_, pending.chain, 6, max_room,
                                       0.85F, kMinPathP, 0,
                                       tobu::Corpus::kToolBase, &corpus_resume_);
    accept_corpus(m, 0.8F, m.length <= 7 ? 0.83F : 0.90F, false);
  }
  // Quelle 5: Response Store (strikt auf Scope/Mandant der Anfrage begrenzt)
  if (draft_count == 0 && corpus_ != nullptr && !corpus_->empty() && store_scope_ >= 0) {
    const std::size_t min_st = in_tool ? 5 : 8;
    const std::int32_t s_lo =
        tobu::Corpus::kStoreBase + store_scope_ * tobu::Corpus::kStoreBucketStride;
    const auto m = corpus_->FindSuffix(tokens_, pending.chain, min_st, max_room,
                                       0.85F, kMinPathP,
                                       s_lo,
                                       s_lo + tobu::Corpus::kStoreBucketStride,
                                       &corpus_resume_);
    accept_corpus(m, 0.8F, 0.85F, true);
  }
  if (draft_count == 0) return false;

  // ForwardWide (> 8 Zeilen) nur bei langem einstimmigem Treffer zulassen (sonst MoE-Verify-Explosion!).
  bool unanimous = true;
  for (std::uint32_t i = 0; i < draft_count; ++i)
    if (draft_q[i] < 1.0F) { unanimous = false; break; }
  const std::size_t eff_cap =
      (match_len >= 12 && unanimous) ? cap : ordinary_cap;
  if (pending.chain.size() >= eff_cap) return false;
  const std::size_t room = eff_cap - pending.chain.size();
  const std::size_t adapt_cap = std::min<std::size_t>(
      room, std::max<std::size_t>(
                1, static_cast<std::size_t>(
                       std::floor(alpha * static_cast<float>(match_len)))));
  const std::size_t max_add = std::min<std::size_t>(draft_count, adapt_cap);

  // Exaktes MoE-Grenzkosten-Gate (MtpCycleCosts für Qwen4-35B-A3B / Flash-Next)
  const auto costs = MtpCycleCosts(
      static_cast<std::uint32_t>(tokens_.size()), pending.policy_concurrency,
      false, model_->weights_->config.hidden_size == 2048);
  const std::size_t w0 = pending.chain.size();
  if (w0 == 0) return false;  // Defensiv-Guard: chain enthält stets mindestens den Anchor (w0 >= 1)
  float expected = pre_mtp ? 1.0F : (1.0F + static_cast<float>(w0 - 1) * 0.70F);
  float surv = prefix_survival;
  std::size_t keep = 0;
  for (std::size_t s = 0; s < max_add; ++s) {
    const std::size_t w_prev = w0 + s;
    const std::size_t w_next = w_prev + 1;
    const float c_prev = costs[std::min<std::size_t>(w_prev - 1, 7)];
    const float c_next = costs[std::min<std::size_t>(w_next - 1, 7)];
    const float marg = w_next <= 8 ? (c_next - c_prev) / c_prev
                                   : (costs[7] - costs[6]) / costs[7];
    surv *= prior * draft_q[s];
    if (surv <= expected * marg) break;
    expected += surv;
    ++keep;
  }
  if (pre_mtp && keep < 3) return false;
  if (keep == 0) return false;

  std::size_t count = 0;
  for (; count < keep; ++count) {
    const std::int32_t token = draft_toks[count];
    pending.chain.push_back(token);
    if (pending.sampled) {
      // Exakte Punktmasse (F_{t-1}-messbar): verlustfreie Rejection-Sampling-Verifikation!
      MtpProposal proposal;
      proposal.ids[0] = static_cast<sampling::TokenId>(token);
      proposal.probabilities[0] = 1.0F;
      proposal.size = 1;
      proposal.token = proposal.ids[0];
      proposal.probability = 1.0F;
      pending.proposals.push_back(proposal);
    }
    if (stop_at_eos && model_->IsStopToken(token)) {
      ++count;
      break;
    }
  }
  pending.lookup += static_cast<std::uint32_t>(count);
  pending.lookup_start = src_start;
  pending.lookup_external = external;
  pending.lookup_store = store;
  pending.lookup_doc_id = doc_id;
  pending.lookup_doc_gen = doc_gen;
  pending.width = pending.chain.size();
  return count != 0;
}

bool Session::AppendLookup(PendingDecode& pending, bool stop_at_eos,
                           std::size_t minimum, bool require_resume) {
  const auto cap = pending.lookup_cap;
  if (pending.chain.size() >= cap) {
    return false;
  }
  if (stop_at_eos && model_->IsStopToken(pending.chain.back())) {
    return false;
  }
  const std::size_t min_match = pending.sampled ? speculative::PromptLookup<>::kSampledMinMatch
                                                : speculative::PromptLookup<>::kMinMatch;
  const auto match = lookup_.Find(tokens_, pending.chain, min_match, require_resume);
  // tobu (E4): ohne Treffer im Verlauf aus dem Fremdkorpus (Arbeitsstand) kopieren, gleiche Mindestlänge.
  const std::int32_t* src = tokens_.data();
  std::size_t src_start = match.start, src_size = lookup_.IndexedTokens();
  bool external = false, store = false;
  std::int32_t doc_id = -1;
  std::uint32_t doc_gen = 0;
  if (match.length == 0) {
    if (corpus_ == nullptr || corpus_->empty())
      return false;
    const std::size_t corpus_min =
        (pending.sampled || corpus_min_ == 0) ? min_match : corpus_min_;
    const auto ext = corpus_->Find(tokens_, pending.chain, corpus_min,
                                   &corpus_resume_, require_resume,
                                   slot_id_, store_scope_);
    if (ext.length == 0)
      return false;
    src = ext.doc->data();
    src_start = ext.pos;
    src_size = ext.doc->size();
    external = true;
    store = ext.id >= tobu::Corpus::kStoreBase;
    doc_id = ext.id;
    doc_gen = ext.gen;
  }
  const std::size_t available = std::min(cap - pending.chain.size(), src_size - src_start);
  if (available < minimum)
    return false;
  std::size_t count = 0;
  for (; count < available; ++count) {
    const std::int32_t token = src[src_start + count];
    pending.chain.push_back(token);
    if (pending.sampled) {
      // A point-mass proposal: accepted with the target's p(token), and a
      // rejection resamples from the target with the token removed.
      MtpProposal proposal;
      proposal.ids[0] = static_cast<sampling::TokenId>(token);
      proposal.probabilities[0] = 1.0F;
      proposal.size = 1;
      proposal.token = proposal.ids[0];
      proposal.probability = 1.0F;
      pending.proposals.push_back(proposal);
    }
    if (stop_at_eos && model_->IsStopToken(token)) {
      ++count;
      break;
    }
  }
  pending.lookup = static_cast<std::uint32_t>(count);
  pending.lookup_start = src_start;
  pending.lookup_external = external;
  pending.lookup_store = store;
  pending.lookup_doc_id = doc_id;
  pending.lookup_doc_gen = doc_gen;
  pending.width = pending.chain.size();
  return count != 0;
}

bool Session::PrepareDecode(const DecodeRequest& request,
                            PendingDecode* pending, std::string* error_msg,
                            bool defer_head,
                            std::optional<std::uint32_t> batch_drafts,
                            std::uint32_t occupancy) {
  const auto max_tokens = request.max_tokens;
  auto& sampler = *request.sampler;
  auto* result = request.result;
  const bool stop_at_eos = request.stop_at_eos;
  if (result == nullptr || max_tokens == 0 || tokens_.empty()) {
    AssignError(
        error_msg,
        "decode needs an output, a positive budget and a synced prompt");
    return false;
  }
  *result = {};
  const auto is_stop = [&](std::int32_t token) {
    return stop_at_eos && model_->IsStopToken(token);
  };
  rocm::Executor& exec = *model_->executor_;
  const std::size_t room = ContextSize() - tokens_.size();
  const std::size_t cap =
      std::min<std::size_t>({max_tokens, room, exec.max_speculative()});
  if (exec.DynamicYarn() &&
      !exec.SetYarnFactor(
          *session_, exec.YarnLevelFor(tokens_.size() + cap + 1), error_msg)) {
    return false;
  }
  // Head eligibility is speculative_iq::DraftSubsetAllowed. Sampled cohorts are
  // never jointly planned (DecodeBatchImpl), so a sampled request decides the
  // same way alone and in any batch. A greedy request decoding alone has no
  // peers to delay, so it drafts as on one session. Every request keeps the
  // established length controller and AR backoff.
  const bool allow_subset = speculative_iq::DraftSubsetAllowed(
      sampler.config().uses_random_sampling(), model_->DecodeConcurrency(),
      occupancy, batch_drafts.has_value());
  pending->policy_concurrency = MtpPolicyConcurrency(
      sampler.config().uses_random_sampling(), sampler.config().seed >= 0,
      batch_drafts.has_value(), occupancy);
  // Every chain ends after its first proposal below the gate (greedy: the
  // head's confidence, read back with each draft token in every path;
  // sampled: host-side q). An unplanned cycle drafts to its budget; a jointly
  // planned greedy batch keeps the planned width as its cap. The controller
  // still backs off to AR.
  std::uint32_t drafts = 0;
  bool dflash = false;
  bool force_plain = false;
  if (MtpEnabled() && cap > 1) {
    drafts = batch_drafts ? std::min<std::uint32_t>(*batch_drafts, cap - 1)
                          : draft_length_.Choose(
                                static_cast<std::uint32_t>(cap - 1),
                                static_cast<std::uint32_t>(tokens_.size()),
                                pending->policy_concurrency);
    // tobu (TOB-71): nur greedy und allein laufende Anfragen; die Länge bestimmt das Vertrauen des Entwurfs, nicht der
    // MTP-Längenregler (der sonst bei schwachem MTP auf einzelne Tokens zurückfällt).
    // Phasengesteuert bei Grammatik (grammar_mode()==2): erlaubt DFlash2 im Denken/Freitext/Roh-Parametern und
    // übergibt bei strukturellen Grammatik-Tags (<tool_call>, JSON-Schlüssel, Enums) an MTP.
    // Nur wenn DFlash2 aktiv geladen ist (DflashOn() prueft dflash_ != nullptr; sonst SIGSEGV bei Grammatik/Tools ohne --dflash).
    if (DflashOn()) {
      const bool has_grammar = sampler.config().constraint != nullptr;
      const bool grammar_blocks =
          has_grammar && (model_->dflash_->grammar_mode() == 0 ||
                          (model_->dflash_->grammar_mode() == 2 &&
                           !sampler.ConstraintPermissive()));
      const bool temp_ok =
          (sampler.config().temperature == 0.0F && !sampler.config().uses_random_sampling()) ||
          (model_->dflash_->sampled_allowed() && sampler.config().uses_random_sampling());
      dflash = dflash::RequestEligible(
                   defer_head || batch_drafts.has_value(),
                   temp_ok,
                   grammar_blocks, model_->dflash_->grammar_allowed()) &&
               DflashReady();
      // Modus auto|mtp_first: die Runde zählt für die Wahl der Quelle; gewählt wird nach gemessenem Tempo (dflash_auto.hpp).
      if (dflash && model_->dflash_->auto_source()) {
        pending->auto_source = true;
        const auto src = dflash_auto_.source();
        dflash = src == dflash::AutoSource::Source::kDflash;
        force_plain = src == dflash::AutoSource::Source::kPlain;
      }
    }
    if (force_plain) {
      drafts = 0;
      pending->plain_backoff = true;
    } else if (dflash) {
      drafts = static_cast<std::uint32_t>(cap - 1);
    }
    if (!batch_drafts && drafts != 0)
      drafts = std::min<std::uint32_t>(static_cast<std::uint32_t>(cap - 1),
                                       model_->options_.max_draft_tokens);
  }
  const std::size_t width = MtpEnabled() && cap > 1 ? 1 + drafts : cap;
  if (width == 0) {
    result->stop = true;
    return true;
  }
  if (logits_deferred_) {
    if (!sampler.HasDeferredSample() || sampler.config().logprobs) {
      if (!MaterializeLogits(error_msg))
        return false;
    } else {
      logits_deferred_ = false;
    }
  }
  const auto anchor = static_cast<std::int32_t>(sampler.Sample(logits_));
  auto anchor_logprobs =
      sampling::CollectLogprobs(logits_, anchor, sampler.config().logprobs);
  if (is_stop(anchor)) {
    result->terminal_logprobs = std::move(anchor_logprobs);
    result->stop = true;
    return true;
  }
  if (anchor_logprobs)
    result->logprobs.push_back(std::move(*anchor_logprobs));
  if (!MtpEnabled() || width < 2) {
    if (MtpEnabled() && !defer_head &&
        !DraftCatchUp(anchor, false, error_msg)) {
      return false;
    }
    pending->chain = {anchor};
    pending->base = static_cast<std::uint32_t>(tokens_.size());
    return true;
  }

  const std::uint32_t base = static_cast<std::uint32_t>(tokens_.size());
  const bool sampled = sampler.config().uses_random_sampling();
  const bool gpu_greedy = sampler.config().temperature == 0.0F;
  const bool gpu_verification =
      gpu_greedy || rocm::Executor::CanCompactMtpVerification(sampler);
  // A cycle-local proposal stream needs no pending RNG state in snapshots.
  // Target verification keeps its own draws after this independent seed.
  pending->draft_rng =
      sampled ? sampling::NextRandom(sampler.mutable_rng_state()) : 0;
  pending->draft_sampler = sampler.WithoutConstraint();
  pending->draft_sampler->Accept(static_cast<sampling::TokenId>(anchor));
  pending->chain = {anchor};
  pending->draft = draft_token_;
  pending->width = width;
  pending->gated = true;
  pending->alone = !sampled && !batch_drafts && occupancy <= 1;
  pending->single_session = !batch_drafts && occupancy <= 1;
  pending->is_qwen4 = (model_->config().hidden_size == 2048);
  pending->base = base;
  pending->speculative = true;
  pending->sampled = sampled;
  pending->gpu_greedy = gpu_greedy;
  pending->gpu_verification = gpu_verification;
  if (!gpu_verification &&
      verify_logits_.size() < exec.max_speculative() * model_->VocabSize()) {
    verify_logits_.resize(exec.max_speculative() * model_->VocabSize());
  }
  // Both execution paths use the same request-local copy rule. Scheduling
  // a peer must not change a sampled request's proposals or RNG sequence.
  // A request's first speculative step copies nothing (see
  // speculative::PromptLookup<>).
  pending->lookup_cap = lookup_.Step(base) ? cap : 0;
  if (pending->lookup_cap != 0) {
    lookup_.Extend(tokens_, sampled && !SuffixEnabled());
  }
  // A session decoding alone may verify a copy wider than the MTP
  // chain (Executor::ForwardWide): the shared projections read their
  // weights once for every row. The width grows only while whole copies
  // are accepted, so a copy that diverges costs at most the last width.
  // Sampled requests qualify when nothing replays them (no seed) and their
  // rows verify compactly on the device.
  pending->wide = !defer_head && pending->lookup_cap != 0 &&
                  (gpu_greedy || (sampled && sampler.config().seed < 0 &&
                                  rocm::Executor::CanCompactWideVerification(
                                      sampler, exec.max_copy_rows())));
  const std::size_t wide_rows =
      pending->wide
          ? std::min<std::size_t>(
                {max_tokens, room, exec.max_copy_rows(),
                 std::max<std::size_t>(copy_rows_, exec.max_speculative())})
          : 0;
  if (wide_rows > pending->lookup_cap)
    pending->lookup_cap = wide_rows;
  // A sampled copy can skip the neural head only after an accepted copy
  // established its source and a full sampled match still holds. New or
  // short matches retain the neural proposal: replacing it based only on
  // shared syntax previously regressed an identical Pi code write by 9%.
  if (SuffixEnabled() ? AppendSuffix(*pending, stop_at_eos, true, 1.0F)
                      : AppendLookup(*pending, stop_at_eos, 3, sampled)) {
    dflash_carry_.Clear();
    return defer_head || DraftCatchUp(anchor, false, error_msg);
  }
  pending->lookup_cap = std::min(pending->lookup_cap, cap);
  if (allow_subset && !SyncDraftVocab(error_msg))
    return false;
  pending->draft_subset = allow_subset && model_->draft_subset_ &&
                          draft_vocab_.Fits(anchor, [&](std::int32_t token) {
                            return model_->InDraftSubset(token);
                          });
  pending->draft_latin =
      !pending->draft_subset && allow_subset && model_->draft_latin_ &&
      draft_latin_vocab_.Fits(anchor, [&](std::int32_t token) {
        return model_->InDraftLatin(token);
      });
  if (dflash) {
    const std::uint32_t max_drafts = static_cast<std::uint32_t>(width - 1);
    const std::uint32_t verify_drafts =
        (!pending->sampled && model_->dflash_->adaptive_width())
            ? dflash_width_.MaxVerifyDrafts(max_drafts)
            : max_drafts;
    // Pass-Carry: wenn vorher ein B4-Fenster voll akzeptiert wurde und der Bonus-Anker
    // zu leftover[0] passt, restliche Entwurfs-Tokens direkt pruefen ohne zweiten DFlash2-Lauf.
    if (!pending->sampled && model_->dflash_->pass_carry()) {
      std::vector<std::int32_t> carry_leftover;
      auto carried = dflash_carry_.TryConsume(base, anchor, verify_drafts, &carry_leftover);
      if (!carried.empty()) {
        auto& prof = model_->dflash_->prof();
        prof.Start();
        if (!model_->dflash_->skip_mtp_catchup() &&
            !DraftCatchUp(anchor, false, error_msg))
          return false;
        prof.Mark(rocm::DflashProf::kCatchUp, exec.stream());
        bool hit_stop = false;
        for (const auto token : carried) {
          pending->chain.push_back(token);
          if (is_stop(token)) {
            hit_stop = true;
            break;
          }
        }
        pending->width = pending->chain.size();
        pending->dflash = true;
        pending->dflash_carried = true;
        if (!hit_stop && carry_leftover.size() >= 2)
          pending->dflash_carry_leftover = std::move(carry_leftover);
        return true;
      }
    } else {
      dflash_carry_.Clear();
    }
    std::vector<std::int32_t> chain;
    std::string why;
    // Kleiner Kopf wie beim MTP-Entwurf (draft_vocab.hpp): nutzt direkt last_miss() statt rare().size()-Spruenge,
    // damit Prefill-Alt-Rares und DraftVocab::Seed keine falsche 64-Token-Sperre ausloesen.
    static const std::size_t quiet_rows = [] {
      const char* e = std::getenv("TOBU_FNX_DFLASH_QUIET_ROWS");
      return e != nullptr ? static_cast<std::size_t>(std::strtoul(e, nullptr, 10)) : kDflashQuietRows;
    }();
    const auto last_miss = draft_vocab_.last_miss();
    const bool dflash_quiet = !last_miss || tokens_.size() - *last_miss >= quiet_rows;
    rocm::Dflash::SmallHead small;
    if (pending->draft_subset && model_->dflash_->small_head() && dflash_quiet) {
      small.session = session_.get();
      const auto specials = model_->device_->draft_specials();
      small.ids.assign(specials.begin(), specials.end());
      small.ids.insert(small.ids.end(), draft_vocab_.rare().begin(), draft_vocab_.rare().end());
    } else if (pending->draft_latin && model_->dflash_->small_head()) {
      const auto latin_miss = draft_latin_vocab_.last_miss();
      const bool latin_quiet = !latin_miss || tokens_.size() - *latin_miss >= quiet_rows;
      if (latin_quiet)
        small.latin = true;
    }
    std::vector<MtpProposal> dflash_proposals;
    rocm::Dflash::SampledOpts sampled_opts;
    const rocm::Dflash::SampledOpts* sampled_ptr = nullptr;
    if (pending->sampled) {
      sampled_opts = {&*pending->draft_sampler, &pending->draft_rng, &dflash_proposals};
      sampled_ptr = &sampled_opts;
    }
    if (!model_->dflash_->Flush(*dflash_, &why) ||
        !model_->dflash_->Draft(*dflash_, anchor, max_drafts, small, &chain, &why,
                                sampled_ptr)) {
      DflashFail(why);
    } else if (!chain.empty()) {
      // Der MTP-Kopf bleibt immer auf Stand (nur K/V, ~0,25 ms/Runde), damit ein späterer MTP-Rückfall
      // nie auf ungeschriebene KV-Zeilen stößt.
      auto& prof = model_->dflash_->prof();
      prof.Start();
      if (!model_->dflash_->skip_mtp_catchup() &&
          !DraftCatchUp(anchor, false, error_msg))
        return false;
      prof.Mark(rocm::DflashProf::kCatchUp, exec.stream());
      const std::size_t take = std::min<std::size_t>(chain.size(), verify_drafts);
      bool hit_stop = false;
      for (std::size_t idx = 0; idx < take; ++idx) {
        const auto token = chain[idx];
        pending->chain.push_back(token);
        if (pending->sampled)
          pending->proposals.push_back(dflash_proposals[idx]);
        if (is_stop(token)) {
          hit_stop = true;
          break;
        }
      }
      pending->width = pending->chain.size();
      pending->dflash = true;
      // `chain` holds only drafted tokens at base+1..base+chain.size() (anchor is at base).
      // Verifying `take` drafts commits [anchor, chain[0..take-1]] (base..base+take), so the
      // next cycle's target bonus anchor is sampled for base+1+take -> chain[take] (NOT chain[take-1]).
      if (!pending->sampled && model_->dflash_->pass_carry() && !hit_stop &&
          chain.size() > take + 1) {
        pending->dflash_carry_leftover.assign(chain.begin() + take, chain.end());
      } else if (SuffixEnabled() && pending->chain.size() < pending->lookup_cap) {
        const auto conf = model_->dflash_->chain_confidence();
        if (!conf.empty() && conf.back() >= 0.45F)
          (void)AppendSuffix(*pending, stop_at_eos, false, conf.back());
      }
      return true;
    }
  } else {
    dflash_carry_.Clear();
  }
  // Wider verification slowed short resumed replies in matched controls.
  // Keep the established costs within two blocks of the remaining budget.
  // Full target rows (for example, active tool constraints) also keep their
  // original costs; the smaller-head curve does not price their transfers.
  // The confidence gate already sets the chain length, so the curve only
  // prices the controller's AR backoff (FinishDecode).
  pending->sampled_subset_cost =
      sampled && gpu_verification && (pending->draft_subset || pending->draft_latin) &&
      std::min(max_tokens, room) > 2 * exec.max_speculative();
  if (!defer_head && !DraftCatchUp(anchor, true, error_msg,
                                   sampled ? &pending->candidates : nullptr,
                                   pending->draft_subset,
                                   pending->draft_latin)) {
    return false;
  }
  pending->draft = draft_token_;
  pending->draft_confidence = draft_confidence_;
  if (!defer_head) {
    float mtp_surv = 1.0F;
    while (pending->chain.size() < pending->width) {
      AppendDraft(*pending);
      if (pending->sampled && !pending->proposals.empty()) {
        const auto& pr = pending->proposals.back();
        float mp = 0.0F;
        for (std::size_t pi = 0; pi < pr.size; ++pi)
          mp = std::max(mp, pr.probabilities[pi]);
        mtp_surv *= mp;
      } else {
        mtp_surv *= pending->draft_confidence;
      }
      if (stop_at_eos && model_->IsStopToken(pending->chain.back())) {
        pending->width = pending->chain.size();
        break;
      }
      if (SuffixEnabled()
              ? (mtp_surv >= 0.40F &&
                 AppendSuffix(*pending, stop_at_eos, false, mtp_surv))
              : AppendLookup(*pending, stop_at_eos)) {
        break;
      }
      if (GateStops(*pending)) {
        // Upstream gufo #1695 (ffccb9e3, MIT): on lone greedy decode, optionally
        // drop a very weak final proposal (< 0.3) when an earlier draft exists.
        static const int weak_drop_env = [] {
          const char* e = std::getenv("TOBU_FNX_MTP_WEAK_DROP");
          if (e == nullptr) return -1;
          return std::strcmp(e, "0") == 0 ? 0 : 1;
        }();
        const bool weak_drop = weak_drop_env >= 0
                                   ? (weak_drop_env != 0)
                                   : (model_->config().hidden_size == 2048);
        if (weak_drop && pending->alone && pending->chain.size() > 2 &&
            pending->draft_confidence < 0.3F) {
          pending->chain.pop_back();
        } else if (pending->sampled && pending->chain.size() > 2 &&
                   !pending->proposals.empty()) {
          // Lossless sampled tail-drop (TOBU_FNX_MTP_SAMPLED_WEAK_DROP):
          // On 35B-A3B MoE (+2.0 ms/verify row), drop a trailing sampled draft
          // whose F_{i-1}-measurable max_prob is below the break-even threshold.
          static const float sampled_weak_drop = [] {
            const char* e = std::getenv("TOBU_FNX_MTP_SAMPLED_WEAK_DROP");
            if (e == nullptr || *e == '\0')
              return 0.55F;
            char* end = nullptr;
            const float v = std::strtof(e, &end);
            return (end != e && v >= 0.0F && v <= 1.0F) ? v : 0.55F;
          }();
          if (sampled_weak_drop > 0.0F) {
            const auto& pr = pending->proposals.back();
            float mp = 0.0F;
            for (std::size_t pi = 0; pi < pr.size; ++pi)
              mp = std::max(mp, pr.probabilities[pi]);
            if (mp < sampled_weak_drop) {
              pending->chain.pop_back();
              pending->proposals.pop_back();
            }
          }
        }
        pending->width = pending->chain.size();
        break;
      }
      if (pending->chain.size() < pending->width &&
          !exec.MtpForward(
              *session_, std::span<const std::int32_t>(&pending->draft, 1), -1,
              {.token = sampled ? nullptr : &pending->draft,
               .confidence = &pending->draft_confidence,
               .candidates = sampled ? &pending->candidates : nullptr,
               .draft_subset = pending->draft_subset,
               .draft_latin = pending->draft_latin},
              error_msg)) {
        return false;
      }
    }
  }
  return true;
}

bool Session::FinishDecode(const DecodeRequest& request,
                           const PendingDecode& pending,
                           std::string* error_msg) {
  auto& sampler = *request.sampler;
  auto* result = request.result;
  auto& exec = *model_->executor_;
  const auto& chain = pending.chain;
  const auto& proposals = pending.proposals;
  const auto base = pending.base;
  const bool sampled = pending.sampled;
  const bool gpu_greedy = pending.gpu_greedy;
  const bool gpu_verification = pending.gpu_verification;
  const auto anchor = chain.front();
  const auto k = static_cast<std::uint32_t>(chain.size());
  const auto vocab = model_->VocabSize();
  const auto is_stop = [&](std::int32_t token) {
    return request.stop_at_eos && model_->IsStopToken(token);
  };
  if (!pending.speculative) {
    logits_deferred_ = false;
    dflash_carry_.Clear();
    draft_length_.ObserveArToken();
    hidden_base_ = base;
    tokens_.push_back(anchor);
    sampler.Accept(static_cast<sampling::TokenId>(anchor));
    result->tokens.push_back(anchor);
    return true;
  }
  sampler.Accept(static_cast<sampling::TokenId>(anchor));
  const bool want_bonus_gpu =
      DeferLogitsEnabled() && pending.single_session && !sampler.config().logprobs &&
      k <= exec.max_speculative() && request.max_tokens > 2;
  std::array<rocm::ArgmaxCandidate, rocm::Executor::kWideRows> greedy{};
  const std::uint32_t greedy_rows = want_bonus_gpu ? k : (k - 1);
  if (gpu_greedy &&
      !exec.GreedyMtpPredictions(std::span(greedy).first(greedy_rows), sampler,
                                 std::span(chain).subspan(1), error_msg)) {
    return false;
  }
  std::uint32_t keep = 1;
  std::optional<std::int32_t> correction;
  std::optional<std::int32_t> stop_token;
  bool cpu_rows = false;
  const auto download_remaining = [&](std::uint32_t first) {
    verify_logits_.resize(std::max<std::size_t>(exec.max_speculative(), k) *
                          vocab);
    auto rows =
        std::span(verify_logits_).subspan(first * vocab, (k - first) * vocab);
    if (!exec.ReadVerificationRows(first, rows, error_msg))
      return false;
    cpu_rows = true;
    return true;
  };
  std::array<std::span<const sampling::LogitCandidate>,
             rocm::Executor::kWideRows>
      candidates{};
  const std::uint32_t cand_rows = want_bonus_gpu ? k : (k - 1);
  if (gpu_verification && !gpu_greedy) {
    // Accepting the anchor may activate a tool grammar, reasoning budget,
    // or exceed the bounded penalty workspace. Keep the complete-row path.
    if (!rocm::Executor::CanCompactMtpVerification(sampler) ||
        (k > exec.max_speculative() &&
         !rocm::Executor::CanCompactWideVerification(sampler, k))) {
      if (!download_remaining(0))
        return false;
    } else if (!exec.SampledMtpCandidates(std::span(candidates).first(cand_rows),
                                          sampler, std::span(chain).subspan(1),
                                          error_msg)) {
      return false;
    }
  }
  while (keep < k) {
    if (gpu_greedy && !cpu_rows) {
      const auto& prediction = greedy[keep - 1];
      if (!std::isfinite(prediction.value)) {
        AssignError(error_msg, "logit distribution contains no finite values");
        return false;
      }
      if (!sampler.CanSelectArgmax(prediction.index,
                                   /*penalties_applied=*/true)) {
        // Most native tool tokens already obey the grammar. On the first
        // forbidden argmax, download the remaining rows once and use exact
        // masked selection. Avoid one synchronization per rejected candidate.
        // SelectBatchLogits has already installed this session's row offset.
        // tobu (TOB-71): nur diese Zeile laden und maskiert wählen; die nächste prüft wieder die Wahl der GPU.
        if (!sampler.config().logprobs) {
          row_logits_.resize(vocab);
          if (!exec.ReadVerificationRows(keep - 1, row_logits_, error_msg))
            return false;
          const auto decision =
              VerifyDraft(row_logits_, chain[keep], sampler, is_stop);
          if (decision == DraftDecision::kAccept) {
            ++keep;
            continue;
          }
          result->stop = decision == DraftDecision::kStop;
          break;
        }
        if (!download_remaining(keep - 1))
          return false;
        continue;
      }
      if (is_stop(prediction.index)) {
        stop_token = prediction.index;
        result->stop = true;
        break;
      }
      if (prediction.index != chain[keep]) {
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(prediction.index));
      ++keep;
      continue;
    }
    if (sampled) {
      // tobu: auch wenn die Schriften-Sperre zu wenige erlaubte kompakte
      // Kandidaten übrig lässt – dann exakt auf den ganzen Zeilen.
      if (gpu_verification && !cpu_rows &&
          (sampler.NeedsConstraintMask() ||
           !sampler.CompactCandidatesCover(candidates[keep - 1])) &&
          !download_remaining(keep - 1))
        return false;
      const auto verified =
          gpu_verification && !cpu_rows
              ? VerifyMtpProposal(candidates[keep - 1], vocab,
                                  proposals[keep - 1], sampler)
              : VerifyMtpProposal(std::span<const float>(verify_logits_)
                                      .subspan((keep - 1) * vocab, vocab),
                                  proposals[keep - 1], sampler);
      const auto token = static_cast<std::int32_t>(verified.token);
      const bool accepted = verified.accepted;
      if (is_stop(token)) {
        stop_token = token;
        result->stop = true;
        break;
      }
      if (!accepted) {
        correction = token;
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(token));
      ++keep;
      continue;
    }
    const auto decision = VerifyDraft(std::span<const float>(verify_logits_)
                                          .subspan((keep - 1) * vocab, vocab),
                                      chain[keep], sampler, is_stop);
    if (decision != DraftDecision::kAccept) {
      result->stop = decision == DraftDecision::kStop;
      if (result->stop && sampler.config().logprobs) {
        auto copy = sampler;
        stop_token = static_cast<std::int32_t>(
            copy.Sample(std::span<const float>(verify_logits_)
                            .subspan((keep - 1) * vocab, vocab)));
      }
      break;
    }
    ++keep;
  }
  if (sampler.config().logprobs) {
    const auto rows = keep - 1 + (stop_token ? 1 : 0);
    std::vector<float> raw(rows * vocab);
    if (rows && !exec.ReadVerificationRows(0, raw, error_msg))
      return false;
    for (std::uint32_t i = 1; i < keep; ++i)
      result->logprobs.push_back(*sampling::CollectLogprobs(
          std::span<const float>(raw).subspan((i - 1) * vocab, vocab), chain[i],
          sampler.config().logprobs));
    if (stop_token)
      result->terminal_logprobs = sampling::CollectLogprobs(
          std::span<const float>(raw).subspan((keep - 1) * vocab, vocab),
          *stop_token, sampler.config().logprobs);
  }
  if (DeferLogitsEnabled() && pending.single_session && !result->stop &&
      !sampler.config().logprobs && gpu_verification && !cpu_rows &&
      request.max_tokens > keep + 1) {
    if (gpu_greedy && !correction && keep - 1 < greedy_rows) {
      const auto& bonus = greedy[keep - 1];
      if (std::isfinite(bonus.value) &&
          sampler.CanSelectArgmax(bonus.index, /*penalties_applied=*/true)) {
        correction = bonus.index;
      }
    } else if (sampled && !correction && keep == k && k <= cand_rows &&
               !sampler.NeedsConstraintMask() &&
               sampler.CompactCandidatesCover(candidates[k - 1])) {
      const auto dist = sampler.DistributionFromCandidates(candidates[k - 1]);
      correction =
          static_cast<std::int32_t>(dist.Sample(sampler.mutable_rng_state()));
    }
  }
  const bool defer_logits = DeferLogitsEnabled() && pending.single_session &&
                            session_->has_deferred_logits() &&
                            correction.has_value() && !result->stop &&
                            !sampler.config().logprobs && gpu_verification &&
                            !cpu_rows && request.max_tokens > keep + 1;
  if (!exec.Rollback(
          *session_, keep, error_msg,
          gpu_verification && !cpu_rows && !defer_logits ? logits_.data()
                                                         : nullptr,
          defer_logits)) {
    return false;
  }
  if (defer_logits) {
    static const bool trace = [] {
      const char* e = std::getenv("TOBU_FNX_DEFER_LOGITS_TRACE");
      return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    if (trace)
      std::fprintf(stderr, "tobu-fnx: defer_logits=1 keep=%u k=%u\n", keep, k);
    logits_deferred_ = true;
  } else {
    logits_deferred_ = false;
    if (!gpu_verification || cpu_rows) {
      std::copy_n(verify_logits_.data() + (keep - 1) * vocab, vocab,
                  logits_.begin());
    }
  }
  hidden_base_ = base;
  tokens_.insert(tokens_.end(), chain.begin(), chain.begin() + keep);
  result->tokens.assign(chain.begin(), chain.begin() + keep);
  stats_.cycles += 1;
  stats_.drafted += k - 1;
  stats_.accepted += keep - 1;
  stats_.small_head_cycles += (pending.draft_subset || pending.draft_latin);
  // Copied proposals trail the MTP drafts. After a fully accepted MTP part,
  // the length controller also counts the accepted copied tokens as accepted
  // drafts: a copy that ended drafting early would otherwise make a perfect
  // chain look short, and the controller would probe shallower afterwards. A
  // rejected copy says nothing about the MTP head, so it is not a failure.
  const std::uint32_t mtp_drafts = k - 1 - pending.lookup;
  const std::uint32_t mtp_accepted = std::min(keep - 1, mtp_drafts);
  stats_.lookup += pending.lookup;
  stats_.lookup_accepted += keep - 1 - mtp_accepted;
  if (pending.lookup != 0) {              // tobu (B): Quellen getrennt zählen (Verlauf / Dateien / Antwort-Speicher)
    const std::uint64_t lkp_acc = keep - 1 - mtp_accepted;
    // Nur akzeptierte Kopie-Runden zählen: verhindert Metadaten-Seitenkanal über copy_cycles/history_cycles/store_cycles.
    if (lkp_acc > 0)
      stats_.lookup_cycles += 1;
    if (pending.lookup_external) {
      auto& n = pending.lookup_store ? stats_.store : stats_.corpus;
      auto& a = pending.lookup_store ? stats_.store_accepted : stats_.corpus_accepted;
      auto& c = pending.lookup_store ? stats_.store_cycles : stats_.corpus_cycles;
      n += pending.lookup;
      a += lkp_acc;
      if (lkp_acc > 0)
        c += 1;
    }
  }
  if (pending.lookup != 0) {
    const std::size_t copy_accepted = keep - 1 - mtp_accepted;
    // tobu (E4): Fremdkorpus-Kopien pflegen ihren eigenen Fortsetzungs-Cursor (corpus_resume_); Verlauf bleibt sauber.
    if (!pending.lookup_external) {
      lookup_.Observe(pending.lookup_start, pending.lookup, copy_accepted);
      corpus_resume_.Clear();
    } else if (2 * copy_accepted < pending.lookup) {
      corpus_resume_.Clear();
    } else {
      corpus_resume_ = {pending.lookup_doc_id, pending.lookup_doc_gen,
                        pending.lookup_start + copy_accepted};
    }
    // Only a copy-only cycle that may verify wide sets the width
    // (PrepareDecode): two whole copies in a row at the current width
    // double it, and any rejected copy returns it to the ordinary width.
    if (mtp_drafts == 0 && pending.wide) {
      const auto width = std::max(copy_rows_, exec.max_speculative());
      if (keep < k) {
        copy_rows_ = exec.max_speculative();
        copy_streak_ = 0;
      } else if (k >= width && ++copy_streak_ >= 2) {
        copy_rows_ = std::min(
            2 * width, std::max(exec.max_copy_rows(), exec.max_speculative()));
        copy_streak_ = 0;
      }
    }
  }
  const bool mtp_all = mtp_accepted == mtp_drafts;
  const std::uint32_t observed = mtp_all ? keep - 1 : mtp_accepted;
  // A target stop ends the request; it does not classify the remaining
  // proposals as failed predictions.
  if (pending.dflash) {  // sagt nichts über den MTP-Kopf; angehängte Suffix-Kopien nicht doppelt zählen
    const std::uint32_t df_drafted =
        (k - 1 > pending.lookup) ? (k - 1 - pending.lookup) : 0;
    const std::uint32_t df_accepted = std::min(keep - 1, df_drafted);
    stats_.dflash_cycles += 1;
    stats_.dflash_drafted += df_drafted;
    stats_.dflash_accepted += df_accepted;
    if (pending.dflash_carried)
      stats_.dflash_carry_hits += 1;
    if (!pending.sampled && model_->dflash_ && model_->dflash_->adaptive_width())
      dflash_width_.Observe(df_drafted, df_accepted);
    if (keep == k && !result->stop && !pending.sampled && pending.lookup == 0 &&
        !pending.dflash_carry_leftover.empty()) {
      dflash_carry_.Arm(static_cast<std::uint32_t>(tokens_.size()),
                        pending.dflash_carry_leftover);
    } else {
      dflash_carry_.Clear();
    }
  } else {
    dflash_carry_.Clear();
    draft_length_.Observe(
        observed, result->stop || mtp_all ? observed : mtp_drafts, base,
        pending.policy_concurrency, pending.sampled_subset_cost);
  }

  // The next call knows the next sampled anchor. Defer draft catch-up until
  // then, retaining this session's target hidden rows across interleaving.
  exec.MtpRewind(*session_, base);
  if (keep > exec.max_speculative()) {
    // Snapshots and batched cycles keep at most max_speculative() hidden
    // rows. Catch the draft block up to the last kept row now (K/V only,
    // as for prompt rows) and keep that row's hidden.
    const std::vector<std::int32_t> replay(tokens_.begin() + base + 1,
                                           tokens_.begin() + base + keep);
    if (!exec.MtpForward(*session_, replay, 0, {.kv_only = true}, error_msg) ||
        !exec.KeepHiddenRow(*session_, keep - 1, error_msg))
      return false;
    hidden_base_ = base + keep - 1;
  }
  if (correction) {
    // Evaluate the residual as the next cycle's anchor, avoiding a separate
    // target pass. Preserve the actual draw: resampling p would be biased.
    sampler.DeferSample(static_cast<sampling::TokenId>(*correction));
  }
  return true;
}

bool Session::DecodeStep(std::size_t max_tokens,
                         sampling::SamplerState& sampler, DecodeResult* result,
                         std::string* error_msg, bool stop_at_eos,
                         std::uint32_t occupancy) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!valid_) {
    AssignError(error_msg,
                "session needs a successful Sync after a failed operation");
    return false;
  }
  valid_ = false;
  const auto started = std::chrono::steady_clock::now();
  const DecodeRequest request{this, max_tokens, &sampler, result, stop_at_eos};
  PendingDecode pending;
  if (!PrepareDecode(request, &pending, error_msg, false, std::nullopt,
                     occupancy)) {
    return false;
  }
  if (pending.chain.empty()) {
    valid_ = true;
    return true;
  }
  if (pending.lookup != 0)
    model_->batch_policy_.SkipCycle();
  float* logits = !pending.speculative       ? logits_.data()
                  : pending.gpu_verification ? nullptr
                                             : verify_logits_.data();
  auto& exec = *model_->executor_;
  const auto base = static_cast<std::uint32_t>(tokens_.size());
  const TapScope tap_scope(exec, DflashOn());
  rocm::DflashProf* prof = pending.dflash ? &model_->dflash_->prof() : nullptr;
  if (prof != nullptr)
    prof->Start();
  if (pending.chain.size() > exec.max_speculative()) {
    // A wide copy (PrepareDecode).
    if (!pending.gpu_verification)
      verify_logits_.resize(std::max(
          verify_logits_.size(), pending.chain.size() * model_->VocabSize()));
    if (!exec.ForwardWide(*session_, pending.chain, error_msg) ||
        !exec.SelectBatchLogits(
            0, static_cast<std::uint32_t>(pending.chain.size()),
            pending.gpu_verification ? nullptr : verify_logits_.data(),
            error_msg))
      return false;
  } else if (!exec.Forward(
                 *session_, pending.chain, pending.chain.size(), logits,
                 pending.speculative ? rocm::Executor::ForwardMode::kVerify
                                     : rocm::Executor::ForwardMode::kDecode,
                 error_msg, {}, {},
                 request.sampler->config().can_use_unmodified_argmax() &&
                     !request.sampler->config().logprobs)) {
    return false;
  }
  if (prof != nullptr)
    prof->Mark(rocm::DflashProf::kVerify, exec.stream());
  const bool ok = FinishDecode(request, pending, error_msg);
  if (prof != nullptr) {
    prof->Mark(rocm::DflashProf::kFinish, exec.stream());
    if (ok) {
      const std::uint32_t total_acc = static_cast<std::uint32_t>(tokens_.size()) - base - 1;
      const std::uint32_t df_drafted =
          (pending.chain.size() - 1 > pending.lookup)
              ? static_cast<std::uint32_t>(pending.chain.size() - 1 - pending.lookup)
              : 0;
      prof->Calib(model_->dflash_->chain_confidence(), std::min(total_acc, df_drafted));
    }
  }
  // Nach einer Runde ohne DFlash2-Entwurf (MTP, Kopie, Sampling) eilt die Übernahme nicht: nur vormerken.
  // Bei Lücke (z. B. nach STEPB) sofort übernehmen, damit Hold die Taps nicht verwirft.
  if (ok && DflashOn())
    DflashCommit(base, static_cast<std::uint32_t>(tokens_.size()) - base,
                 !pending.dflash && dflash_->tip() == base);
  if (ok && pending.auto_source && (pending.dflash || pending.plain_backoff || pending.lookup == 0)) {
    using Source = dflash::AutoSource::Source;
    const std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - started;
    const Source before = dflash_auto_.source();
    const Source obs_src = pending.dflash ? Source::kDflash
                         : pending.plain_backoff ? Source::kPlain
                                                 : Source::kMtp;
    dflash_auto_.Observe(obs_src,
                         static_cast<std::uint32_t>(tokens_.size()) - base, ms.count());
    // Nach einer langen DFlash2- oder Plain-Strecke beginnt MTP frisch wie am Anfang der Anfrage: sein Längenregler hat diese
    // Runden nicht gesehen und kann noch im AR-Rückfall von davor stehen; die Stichprobe mäße sonst AR statt MTP.
    dflash_run_ = pending.dflash ? dflash_run_ + 1 : 0;
    if ((before == Source::kDflash || before == Source::kPlain) &&
        dflash_auto_.source() == Source::kMtp) {
      if (before == Source::kPlain || dflash_run_ > dflash::AutoSource::kTrial)
        draft_length_.Reset();
      dflash_run_ = 0;
    }
  }
  valid_ = ok;
  return ok;
}

template<class Request>
bool Session::RunIsolatedBatch(std::span<const Request> requests,
                               std::string* error_msg) {
  if (requests.empty() || requests.size() > 8) {
    AssignError(error_msg, "batch must contain 1..8 sessions");
    return false;
  }
  std::array<BatchOutcome, 8> outcomes{};
  std::array<std::uint64_t, 8> epochs{};
  std::array<sampling::SamplerState::DrawState, 8> draws{};
  std::array<speculative::PromptLookup<>::State, 8> lookup_states{};
  std::array<tobu::Corpus::Resume, 8> corpus_resumes{};
  std::vector<Request> active;
  active.reserve(requests.size());
  Model* model = nullptr;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto& outcome = outcomes[i];
    if (r.session)
      epochs[i] = r.session->session_->MutationEpoch();
    bool valid = r.session && r.session->valid_;
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      valid = valid && r.sampler && r.result && r.max_tokens > 0 &&
              !r.session->tokens_.empty();
    } else {
      valid = valid && r.token >= 0 &&
              static_cast<std::uint32_t>(r.token) <
                  r.session->model_->VocabSize() &&
              r.session->Position() < r.session->ContextSize();
    }
    for (std::size_t j = 0; j < requests.size(); ++j) {
      if (i == j)
        continue;
      valid = valid && r.session != requests[j].session;
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        valid = valid && r.sampler != requests[j].sampler &&
                r.result != requests[j].result;
    }
    if (valid && model && r.session->model_.get() != model)
      valid = false;
    if (!valid) {
      outcome.error = "invalid or non-independent batch request";
      continue;
    }
    try {
      if (r.session->continuation_hooks_)
        r.session->continuation_hooks_->BeforeExecution();
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
      continue;
    }
    if (!r.session->session_->CheckCancellation(&outcome.error))
      continue;
    model = r.session->model_.get();
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      draws[i] = r.sampler->SaveDrawState();
      lookup_states[i] = r.session->lookup_.Save();
      corpus_resumes[i] = r.session->corpus_resume_;
    }
    auto copy = r;
    copy.outcome = &outcome;
    active.push_back(copy);
  }
  std::string shared_error;
  try {
    if (!active.empty()) {
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        (void)DecodeBatchImpl(active, &shared_error);
      else
        (void)EvaluateBatchImpl(active, &shared_error);
    }
  } catch (const std::exception& exception) {
    shared_error = exception.what();
  }
  bool success = true;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto& outcome = outcomes[i];
    if (!outcome.completed && outcome.error.empty()) {
      auto& session = *r.session;
      if (session.session_->Cancelled()) {
        outcome.error = "generation cancelled";
      } else if (session.session_->MutationEpoch() == epochs[i]) {
        // A preparation/batch-allocation failure did not touch this peer.
        // Retry it independently, without changing its cached frontier.
        session.valid_ = true;
        if constexpr (std::is_same_v<Request, DecodeRequest>) {
          r.sampler->RestoreDrawState(draws[i]);
          session.lookup_.Restore(lookup_states[i]);
          session.corpus_resume_ = corpus_resumes[i];
        }
        try {
          if constexpr (std::is_same_v<Request, DecodeRequest>)
            outcome.completed =
                session.DecodeStep(r.max_tokens, *r.sampler, r.result,
                                   &outcome.error, r.stop_at_eos);
          else
            outcome.completed = session.Evaluate(r.token, &outcome.error);
        } catch (const std::exception& exception) {
          outcome.error = exception.what();
        }
      } else {
        outcome.error =
            shared_error.empty() ? "batch execution failed" : shared_error;
      }
    }
    if (!outcome.completed) {
      if (outcome.error.empty())
        outcome.error = "batch request failed";
      if (r.session && r.session->session_->MutationEpoch() != epochs[i])
        r.session->valid_ = false;
      if (success)
        AssignError(error_msg, outcome.error);
      success = false;
    } else {
      r.session->valid_ = true;
    }
    if (r.outcome)
      *r.outcome = std::move(outcome);
  }
  return success;
}

bool Session::DecodeBatch(std::span<const DecodeRequest> requests,
                          std::string* error_msg) {
  return RunIsolatedBatch(requests, error_msg);
}

bool Session::EvaluateBatch(std::span<const AdvanceRequest> requests,
                            std::string* error_msg) {
  return RunIsolatedBatch(requests, error_msg);
}

bool Session::DecodeBatchImpl(std::span<const DecodeRequest> requests,
                              std::string* error_msg) {
  // tobu (TOB-88): mit Looped Layers kennt der gebündelte Weg (ForwardBatch) den Plan nicht. Je Sitzung nacheinander
  // wie STEP (bitgleich zum Einzelweg) statt über den Fehler- und Wiederholungsweg von RunIsolatedBatch.
  if (requests.size() == 1 || requests.front().session->model_->executor_->LoopPlan().Active()) {
    bool all = true;
    for (const auto& r : requests) {
      r.outcome->completed = r.session->DecodeStep(
          r.max_tokens, *r.sampler, r.result, &r.outcome->error, r.stop_at_eos);
      all = all && r.outcome->completed;
    }
    return all;
  }
  auto& exec = *requests.front().session->model_->executor_;
  std::optional<std::uint32_t> batch_drafts;
  std::uint32_t batch_context = 0;
  auto& policy = requests.front().session->model_->batch_policy_;
  if (std::ranges::all_of(
          requests, [](const auto& r) { return r.session->MtpEnabled(); }) &&
      std::ranges::none_of(requests, [](const auto& request) {
        return request.sampler->config().uses_random_sampling();
      })) {
    std::array<MtpBatchController::Row, 8> rows{};
    for (std::size_t i = 0; i < requests.size(); ++i) {
      const auto& r = requests[i];
      const auto cap = std::min<std::size_t>(
          r.max_tokens, r.session->ContextSize() - r.session->Position());
      rows[i] = {&r.session->draft_length_,
                 static_cast<std::uint32_t>(
                     std::min<std::size_t>(cap, exec.max_speculative())) -
                     (cap != 0)};
      batch_context = std::max(batch_context, r.session->Position());
    }
    batch_drafts =
        policy.Choose(std::span(rows).first(requests.size()), batch_context);
  }
  const auto cycle_start = std::chrono::steady_clock::now();
  std::vector<PendingDecode> pending(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    try {
      if (!r.session->PrepareDecode(
              r, &pending[i], &r.outcome->error, true, batch_drafts,
              static_cast<std::uint32_t>(requests.size())))
        pending[i] = {};
    } catch (const std::exception& exception) {
      r.outcome->error = exception.what();
      pending[i] = {};
    }
  }
  std::vector<AdvanceRequest> catchup;
  std::vector<std::uint8_t> propose;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (!pending[i].chain.empty()) {
      catchup.push_back({requests[i].session, pending[i].chain.front()});
      propose.push_back(pending[i].speculative &&
                        pending[i].chain.size() < pending[i].width);
    }
  }
  if (!DraftCatchUpBatch(catchup, error_msg, propose))
    return false;
  // Each round shares predictor projections across ready sessions.
  // Attention state, proposal distributions and RNG streams stay private.
  for (;;) {
    std::vector<rocm::Executor::MtpHeadItem> heads;
    std::vector<rocm::Executor::MtpBatchItem> bodies;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (!requests[i].session->session_->Cancelled() && p.speculative &&
          p.chain.size() < p.width) {
        heads.push_back(
            {requests[i].session->session_.get(),
             {.token = p.sampled ? nullptr : &p.draft,
              .confidence = p.sampled ? nullptr : &p.draft_confidence,
              .candidates = p.sampled ? &p.candidates : nullptr,
              .draft_subset = p.draft_subset,
              .draft_latin = p.draft_latin}});
      }
    }
    if (heads.empty())
      break;
    if (!exec.MtpHeads(heads, error_msg))
      return false;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (requests[i].session->session_->Cancelled() || !p.speculative ||
          p.chain.size() >= p.width)
        continue;
      AppendDraft(p);
      auto& session = *requests[i].session;
      if (requests[i].stop_at_eos &&
          session.model_->IsStopToken(p.chain.back())) {
        p.width = p.chain.size();
        continue;
      }
      if (SuffixEnabled()
              ? session.AppendSuffix(p, requests[i].stop_at_eos, false, 0.70F)
              : session.AppendLookup(p, requests[i].stop_at_eos))
        continue;
      if (GateStops(p)) {
        if (batch_drafts && !p.sampled &&
            p.draft_confidence < kMtpBatchDropProbability) {
          // Without proposals left the anchor decodes as an ordinary step;
          // the catch-up already wrote its predictor row.
          p.chain.pop_back();
          p.speculative = p.chain.size() > 1;
        }
        p.width = p.chain.size();
        continue;
      }
      if (p.chain.size() < p.width)
        bodies.push_back({requests[i].session->session_.get(),
                          std::span<const std::int32_t>(&p.draft, 1), -1});
    }
    if (!bodies.empty() && !exec.MtpForwardBatch(bodies, error_msg))
      return false;
  }
  // In an all-greedy cohort, full copies can widen verification far beyond
  // the neural planner's chosen shape and delay peers producing new text.
  // Keep full width when every active row copies. In a mixed cohort, bound
  // copies to half the verifier, or the already planned width if larger.
  // Only copied suffixes are trimmed; sampled proposal/RNG streams are fixed.
  const bool mixed_lookup =
      batch_drafts && std::ranges::any_of(pending, [](const auto& p) {
        return !p.chain.empty() && p.lookup == 0;
      });
  if (mixed_lookup) {
    for (auto& p : pending) {
      if (p.lookup == 0)
        continue;
      const auto cap =
          std::max<std::size_t>(1 + *batch_drafts, (p.lookup_cap + 1) / 2);
      if (p.chain.size() > cap) {
        p.lookup -= static_cast<std::uint32_t>(p.chain.size() - cap);
        p.chain.resize(cap);
        p.width = cap;
      }
    }
  }
  std::vector<rocm::Executor::BatchItem> items;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    if (!r.session->session_->Cancelled() && !pending[i].chain.empty()) {
      items.push_back({r.session->session_.get(), pending[i].chain,
                       pending[i].speculative});
    }
  }
  if (!items.empty() && !exec.ForwardBatch(items, error_msg))
    return false;
  std::uint32_t offset = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& p = pending[i];
    const auto& r = requests[i];
    auto& session = *r.session;
    const bool included =
        std::any_of(items.begin(), items.end(), [&](const auto& item) {
          return item.session == session.session_.get();
        });
    const auto row_offset = offset;
    if (included)
      offset += p.chain.size();
    if (!r.outcome->error.empty())
      continue;
    if (session.session_->Cancelled()) {
      r.outcome->error = "generation cancelled";
      continue;
    }
    if (p.chain.empty()) {
      r.outcome->completed = true;
      continue;
    }
    float* logits = !p.speculative       ? session.logits_.data()
                    : p.gpu_verification ? nullptr
                                         : session.verify_logits_.data();
    try {
      r.outcome->completed =
          exec.SelectBatchLogits(row_offset, p.chain.size(), logits,
                                 &r.outcome->error) &&
          session.FinishDecode(r, p, &r.outcome->error);
    } catch (const std::exception& exception) {
      r.outcome->error = exception.what();
    }
  }
  const bool used_lookup =
      std::ranges::any_of(pending, [](const auto& p) { return p.lookup != 0; });
  if (used_lookup)
    policy.SkipCycle();
  if (!used_lookup && batch_drafts && items.size() == requests.size() &&
      std::ranges::all_of(requests,
                          [](const auto& r) { return r.outcome->completed; })) {
    const auto ms = std::chrono::duration<float, std::milli>(
                        std::chrono::steady_clock::now() - cycle_start)
                        .count();
    policy.Observe(requests.size(), batch_context, *batch_drafts, ms);
  }
  return true;
}

bool Session::EvaluateBatchImpl(std::span<const AdvanceRequest> requests,
                                std::string* error_msg) {
  // tobu (TOB-88): mit Looped Layers je Sitzung nacheinander (siehe DecodeBatchImpl).
  if (requests.size() == 1 || requests.front().session->model_->executor_->LoopPlan().Active()) {
    bool all = true;
    for (const auto& r : requests) {
      r.outcome->completed = r.session->Evaluate(r.token, &r.outcome->error);
      all = all && r.outcome->completed;
    }
    return all;
  }
  auto& exec = *requests.front().session->model_->executor_;
  if (!DraftCatchUpBatch(requests, error_msg))
    return false;
  std::vector<rocm::Executor::BatchItem> items;
  for (const auto& r : requests) {
    items.push_back({r.session->session_.get(), {&r.token, 1}, false});
  }
  if (!exec.ForwardBatch(items, error_msg)) {
    return false;
  }
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    auto& outcome = *requests[i].outcome;
    if (session.session_->Cancelled()) {
      outcome.error = "generation cancelled";
      continue;
    }
    try {
      if (!exec.SelectBatchLogits(i, 1, session.logits_.data(), &outcome.error))
        continue;
      session.logits_deferred_ = false;
      session.hidden_base_ = static_cast<std::uint32_t>(session.tokens_.size());
      session.tokens_.push_back(requests[i].token);
      outcome.completed = true;
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
    }
  }
  return true;
}

}  // namespace gufo::models::flash_next_iq
