// tobu-nemochonk: GGUF v3 mmap reader + NemoChonk metadata & tensor binder.
#include "gguf.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cstring>

namespace tobu::nemo {

namespace {

class Cursor {
 public:
  Cursor(const uint8_t* p, size_t n) : p_(p), n_(n) {}
  size_t pos() const { return pos_; }
  bool ok() const { return ok_; }

  template <typename T>
  T Read() {
    T v{};
    if (pos_ + sizeof(T) > n_) {
      ok_ = false;
      return v;
    }
    std::memcpy(&v, p_ + pos_, sizeof(T));
    pos_ += sizeof(T);
    return v;
  }

  std::string ReadStr() {
    uint64_t len = Read<uint64_t>();
    if (!ok_ || len > n_ - pos_) {
      ok_ = false;
      return {};
    }
    std::string s(reinterpret_cast<const char*>(p_ + pos_), static_cast<size_t>(len));
    pos_ += static_cast<size_t>(len);
    return s;
  }

  void Skip(size_t bytes) {
    if (bytes > n_ - pos_) {
      ok_ = false;
      return;
    }
    pos_ += bytes;
  }

  bool ReadStrSpan(const uint8_t*& out_ptr, size_t& out_len) {
    uint64_t len = Read<uint64_t>();
    if (!ok_ || len > n_ - pos_) {
      ok_ = false;
      out_ptr = nullptr;
      out_len = 0;
      return false;
    }
    out_ptr = p_ + pos_;
    out_len = static_cast<size_t>(len);
    pos_ += out_len;
    return true;
  }

 private:
  const uint8_t* p_;
  size_t n_;
  size_t pos_{0};
  bool ok_{true};
};

// GGUF value type IDs (spec v3)
constexpr uint32_t kGgufU8   = 0;
constexpr uint32_t kGgufI8   = 1;
constexpr uint32_t kGgufU16  = 2;
constexpr uint32_t kGgufI16  = 3;
constexpr uint32_t kGgufU32  = 4;
constexpr uint32_t kGgufI32  = 5;
constexpr uint32_t kGgufF32  = 6;
constexpr uint32_t kGgufBool = 7;
constexpr uint32_t kGgufStr  = 8;
constexpr uint32_t kGgufArr  = 9;
constexpr uint32_t kGgufU64  = 10;
constexpr uint32_t kGgufI64  = 11;
constexpr uint32_t kGgufF64  = 12;

size_t ScalarBytes(uint32_t vt) {
  switch (vt) {
    case kGgufU8: case kGgufI8: case kGgufBool: return 1;
    case kGgufU16: case kGgufI16: return 2;
    case kGgufU32: case kGgufI32: case kGgufF32: return 4;
    case kGgufU64: case kGgufI64: case kGgufF64: return 8;
    default: return 0;
  }
}

void SkipValue(Cursor& cur, uint32_t vt) {
  if (vt == kGgufStr) {
    (void)cur.ReadStr();
    return;
  }
  if (vt == kGgufArr) {
    uint32_t et = cur.Read<uint32_t>();
    uint64_t cnt = cur.Read<uint64_t>();
    size_t sb = ScalarBytes(et);
    if (sb > 0) {
      cur.Skip(static_cast<size_t>(cnt) * sb);
    } else {
      for (uint64_t i = 0; i < cnt && cur.ok(); ++i) SkipValue(cur, et);
    }
    return;
  }
  size_t sb = ScalarBytes(vt);
  if (sb == 0) {
    cur.Skip(SIZE_MAX);  // force error
  } else {
    cur.Skip(sb);
  }
}

// Reverse GPT-2 byte-level BPE unicode mapping (codepoint 0..323 -> raw byte 0..255, or -1).
const int16_t* Gpt2UnicodeToByte() {
  static const auto tbl = []() {
    std::array<int16_t, 384> t{};
    t.fill(-1);
    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
      bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      if (direct) t[b] = static_cast<int16_t>(b);
      else        t[next_cp++] = static_cast<int16_t>(b);
    }
    return t;
  }();
  return tbl.data();
}

bool IsLatinOrCommonToken(const uint8_t* p, size_t n) {
  // Decode GPT-2 byte-level GGUF token string back to raw UTF-8 bytes on stack.
  const int16_t* u2b = Gpt2UnicodeToByte();
  uint8_t raw[256];
  size_t raw_n = 0;
  size_t i = 0;
  while (i < n) {
    uint32_t cp = 0;
    uint8_t b0 = p[i];
    if (b0 < 0x80u) {
      cp = b0;
      ++i;
    } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < n && (p[i + 1] & 0xC0u) == 0x80u) {
      cp = ((b0 & 0x1Fu) << 6) | (p[i + 1] & 0x3Fu);
      i += 2;
    } else {
      // Non-GPT2 raw multi-byte character directly in GGUF string
      if (b0 == 0xE2u && i + 2 < n && p[i + 1] >= 0x80u && p[i + 1] <= 0x82u &&
          (p[i + 2] & 0xC0u) == 0x80u) {
        i += 3;
        continue;
      }
      return false;
    }
    int16_t rb = (cp < 384u) ? u2b[cp] : -1;
    if (rb < 0) return false;
    if (raw_n < sizeof(raw)) raw[raw_n++] = static_cast<uint8_t>(rb);
  }
  // Now inspect the decoded UTF-8 byte sequence: keep ASCII, Latin-1/Extended-A/B, and common punctuation.
  size_t j = 0;
  while (j < raw_n) {
    uint8_t b = raw[j];
    if (b < 0x80u) {
      ++j;
      continue;
    }
    // 2-byte UTF-8: Latin-1 Supplement + Latin Extended-A/B (U+0080..U+03FF -> lead 0xC2..0xCF)
    if (b >= 0xC2u && b <= 0xCFu && j + 1 < raw_n && (raw[j + 1] & 0xC0u) == 0x80u) {
      j += 2;
      continue;
    }
    // 3-byte UTF-8: General Punctuation / Currency (U+2000..U+20BF -> 0xE2 0x80..0x82 xx)
    if (b == 0xE2u && j + 2 < raw_n && raw[j + 1] >= 0x80u && raw[j + 1] <= 0x82u &&
        (raw[j + 2] & 0xC0u) == 0x80u) {
      j += 3;
      continue;
    }
    return false;
  }
  return true;
}

bool KeepKey(const std::string& k) {
  return k.rfind("nemochonk.", 0) == 0 ||
         k.rfind("clip.", 0) == 0 ||
         k.rfind("general.", 0) == 0 ||
         k == "tokenizer.ggml.bos_token_id" ||
         k == "tokenizer.ggml.eos_token_id";
}

GgufValue ReadValue(Cursor& cur, uint32_t vt) {
  GgufValue v;
  v.vtype = vt;
  switch (vt) {
    case kGgufU8:   v.u64 = cur.Read<uint8_t>(); break;
    case kGgufI8:   v.i64 = cur.Read<int8_t>(); break;
    case kGgufU16:  v.u64 = cur.Read<uint16_t>(); break;
    case kGgufI16:  v.i64 = cur.Read<int16_t>(); break;
    case kGgufU32:  v.u64 = cur.Read<uint32_t>(); break;
    case kGgufI32:  v.i64 = cur.Read<int32_t>(); break;
    case kGgufU64:  v.u64 = cur.Read<uint64_t>(); break;
    case kGgufI64:  v.i64 = cur.Read<int64_t>(); break;
    case kGgufF32:  v.f64 = cur.Read<float>(); break;
    case kGgufF64:  v.f64 = cur.Read<double>(); break;
    case kGgufBool: v.b   = cur.Read<uint8_t>() != 0; break;
    case kGgufStr:  v.str = cur.ReadStr(); break;
    case kGgufArr: {
      uint32_t et = cur.Read<uint32_t>();
      uint64_t cnt = cur.Read<uint64_t>();
      if (et == kGgufI32) {
        v.i64_arr.resize(cnt);
        for (uint64_t i = 0; i < cnt && cur.ok(); ++i) v.i64_arr[i] = cur.Read<int32_t>();
      } else if (et == kGgufU32) {
        v.u64_arr.resize(cnt);
        for (uint64_t i = 0; i < cnt && cur.ok(); ++i) v.u64_arr[i] = cur.Read<uint32_t>();
      } else if (et == kGgufF32) {
        v.f32_arr.resize(cnt);
        for (uint64_t i = 0; i < cnt && cur.ok(); ++i) v.f32_arr[i] = cur.Read<float>();
      } else {
        size_t sb = ScalarBytes(et);
        if (sb > 0) cur.Skip(static_cast<size_t>(cnt) * sb);
        else for (uint64_t i = 0; i < cnt && cur.ok(); ++i) SkipValue(cur, et);
      }
      break;
    }
    default:
      cur.Skip(SIZE_MAX);
      break;
  }
  return v;
}

}  // namespace

GgufFile::~GgufFile() { Close(); }

void GgufFile::Close() {
  if (base_ && base_ != MAP_FAILED) {
    munmap(base_, file_size_);
  }
  if (fd_ >= 0) {
    (void)posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
    close(fd_);
  }
  base_ = nullptr;
  fd_ = -1;
  file_size_ = 0;
  kv_.clear();
  tensors_.clear();
  tensor_idx_.clear();
  token_latin_.clear();
}

bool GgufFile::Open(const std::string& path, std::string* err) {
  Close();
  fd_ = open(path.c_str(), O_RDONLY);
  if (fd_ < 0) {
    if (err) *err = "failed to open GGUF: " + path;
    return false;
  }
  struct stat st{};
  if (fstat(fd_, &st) != 0 || st.st_size < 24) {
    if (err) *err = "invalid GGUF file size: " + path;
    Close();
    return false;
  }
  file_size_ = static_cast<size_t>(st.st_size);
  void* m = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (m == MAP_FAILED) {
    if (err) *err = "mmap failed: " + path;
    Close();
    return false;
  }
  base_ = static_cast<uint8_t*>(m);

  Cursor cur(base_, file_size_);
  uint32_t magic = cur.Read<uint32_t>();
  if (magic != 0x46554747u) {  // "GGUF"
    if (err) *err = "bad GGUF magic";
    Close();
    return false;
  }
  uint32_t version = cur.Read<uint32_t>();
  if (version < 2 || version > 3) {
    if (err) *err = "unsupported GGUF version: " + std::to_string(version);
    Close();
    return false;
  }
  uint64_t n_tensors = cur.Read<uint64_t>();
  uint64_t n_kv = cur.Read<uint64_t>();

  uint64_t alignment = 32;
  for (uint64_t i = 0; i < n_kv && cur.ok(); ++i) {
    std::string key = cur.ReadStr();
    uint32_t vt = cur.Read<uint32_t>();
    if (KeepKey(key)) {
      GgufValue val = ReadValue(cur, vt);
      if (key == "general.alignment" && val.u64 > 0) alignment = val.u64;
      kv_.emplace(std::move(key), std::move(val));
    } else if (key == "tokenizer.ggml.tokens" && vt == kGgufArr) {
      uint32_t et = cur.Read<uint32_t>();
      uint64_t cnt = cur.Read<uint64_t>();
      if (et == kGgufStr && cnt <= 2000000ULL) {
        token_latin_.resize(static_cast<size_t>(cnt), 0);
        for (uint64_t ti = 0; ti < cnt && cur.ok(); ++ti) {
          const uint8_t* sp = nullptr;
          size_t sl = 0;
          if (!cur.ReadStrSpan(sp, sl)) break;
          token_latin_[static_cast<size_t>(ti)] =
              (ti < 1000ULL || IsLatinOrCommonToken(sp, sl)) ? 1u : 0u;
        }
      } else {
        size_t sb = ScalarBytes(et);
        if (sb > 0) cur.Skip(static_cast<size_t>(cnt) * sb);
        else for (uint64_t ti = 0; ti < cnt && cur.ok(); ++ti) SkipValue(cur, et);
      }
    } else {
      SkipValue(cur, vt);
    }
  }
  if (!cur.ok()) {
    if (err) *err = "truncated GGUF KV section";
    Close();
    return false;
  }

  tensors_.reserve(n_tensors);
  for (uint64_t i = 0; i < n_tensors && cur.ok(); ++i) {
    TensorView tv;
    tv.name = cur.ReadStr();
    tv.n_dims = cur.Read<uint32_t>();
    if (tv.n_dims > 4) {
      if (err) *err = "tensor has >4 dims: " + tv.name;
      Close();
      return false;
    }
    for (uint32_t d = 0; d < tv.n_dims; ++d) tv.ne[d] = cur.Read<uint64_t>();
    tv.type = static_cast<GgmlType>(cur.Read<uint32_t>());
    tv.offset = cur.Read<uint64_t>();
    tensor_idx_[tv.name] = tensors_.size();
    tensors_.push_back(std::move(tv));
  }
  if (!cur.ok()) {
    if (err) *err = "truncated GGUF tensor directory";
    Close();
    return false;
  }

  data_offset_ = (cur.pos() + alignment - 1) & ~(alignment - 1);
  for (auto& tv : tensors_) {
    uint64_t abs_off = data_offset_ + tv.offset;
    if (abs_off + tv.nbytes() > file_size_) {
      if (err) *err = "tensor out of bounds: " + tv.name;
      Close();
      return false;
    }
    tv.data = base_ + abs_off;
  }
  return true;
}

const GgufValue* GgufFile::FindKv(const std::string& key) const {
  auto it = kv_.find(key);
  return it == kv_.end() ? nullptr : &it->second;
}

const TensorView* GgufFile::FindTensor(const std::string& name) const {
  auto it = tensor_idx_.find(name);
  return it == tensor_idx_.end() ? nullptr : &tensors_[it->second];
}

bool GgufFile::GetU32(const std::string& key, uint32_t& out) const {
  const auto* v = FindKv(key);
  if (!v) return false;
  if (v->vtype == kGgufU32 || v->vtype == kGgufU64 || v->vtype == kGgufU16 || v->vtype == kGgufU8) {
    out = static_cast<uint32_t>(v->u64);
    return true;
  }
  if (v->vtype == kGgufI32 || v->vtype == kGgufI64) {
    out = static_cast<uint32_t>(v->i64);
    return true;
  }
  return false;
}

bool GgufFile::GetF32(const std::string& key, float& out) const {
  const auto* v = FindKv(key);
  if (!v) return false;
  if (v->vtype == kGgufF32 || v->vtype == kGgufF64) {
    out = static_cast<float>(v->f64);
    return true;
  }
  return false;
}

bool GgufFile::GetBool(const std::string& key, bool& out) const {
  const auto* v = FindKv(key);
  if (!v || v->vtype != kGgufBool) return false;
  out = v->b;
  return true;
}

bool GgufFile::GetStr(const std::string& key, std::string& out) const {
  const auto* v = FindKv(key);
  if (!v || v->vtype != kGgufStr) return false;
  out = v->str;
  return true;
}

bool GgufFile::GetI32Array(const std::string& key, std::vector<int32_t>& out, uint32_t expected_len) const {
  const auto* v = FindKv(key);
  if (!v) return false;
  if (v->vtype == kGgufArr) {
    if (!v->i64_arr.empty()) {
      if (v->i64_arr.size() != expected_len) return false;
      out.resize(expected_len);
      for (uint32_t i = 0; i < expected_len; ++i) out[i] = static_cast<int32_t>(v->i64_arr[i]);
      return true;
    }
    if (!v->u64_arr.empty()) {
      if (v->u64_arr.size() != expected_len) return false;
      out.resize(expected_len);
      for (uint32_t i = 0; i < expected_len; ++i) out[i] = static_cast<int32_t>(v->u64_arr[i]);
      return true;
    }
    return false;
  }
  // Scalar fallback: replicate across all layers
  uint32_t val = 0;
  if (!GetU32(key, val)) return false;
  out.assign(expected_len, static_cast<int32_t>(val));
  return true;
}

bool GgufFile::GetF32Array(const std::string& key, std::vector<float>& out, uint32_t expected_len) const {
  const auto* v = FindKv(key);
  if (!v || v->vtype != kGgufArr || v->f32_arr.size() != expected_len) return false;
  out = v->f32_arr;
  return true;
}

std::optional<NemoConfig> NemoConfig::FromGguf(const GgufFile& f, std::string* err) {
  std::string arch;
  if (!f.GetStr("general.architecture", arch) || arch != "nemochonk") {
    if (err) *err = "expected general.architecture=nemochonk, got '" + arch + "'";
    return std::nullopt;
  }
  NemoConfig c;
  auto req_u32 = [&](const char* k, uint32_t& dst) {
    if (!f.GetU32(k, dst)) {
      if (err) *err = std::string("missing GGUF key: ") + k;
      return false;
    }
    return true;
  };
  auto req_f32 = [&](const char* k, float& dst) {
    if (!f.GetF32(k, dst)) {
      if (err) *err = std::string("missing GGUF key: ") + k;
      return false;
    }
    return true;
  };

  if (!req_u32("nemochonk.block_count", c.block_count) ||
      !req_u32("nemochonk.embedding_length", c.n_embd) ||
      !req_u32("nemochonk.context_length", c.context_length) ||
      !req_u32("nemochonk.attention.head_count", c.n_head) ||
      !req_u32("nemochonk.attention.key_length", c.head_dim) ||
      !req_f32("nemochonk.attention.layer_norm_rms_epsilon", c.rms_eps) ||
      !req_f32("nemochonk.attention.layer_norm_epsilon", c.ln_eps) ||
      !req_u32("nemochonk.attention.indexer.head_count", c.indexer_n_head) ||
      !req_u32("nemochonk.attention.indexer.key_length", c.indexer_head_dim) ||
      !req_u32("nemochonk.attention.indexer.top_k", c.indexer_top_k) ||
      !req_u32("nemochonk.ssm.conv_kernel", c.ssm_conv_kernel) ||
      !req_u32("nemochonk.ssm.group_count", c.ssm_n_group) ||
      !req_u32("nemochonk.ssm.state_size", c.ssm_state_size) ||
      !req_u32("nemochonk.ssm.inner_size", c.ssm_inner_size) ||
      !req_u32("nemochonk.hyper_connection.count", c.hc_mult) ||
      !req_u32("nemochonk.expert_count", c.n_expert) ||
      !req_u32("nemochonk.expert_used_count", c.n_expert_used) ||
      !req_u32("nemochonk.expert_shared_count", c.n_expert_shared) ||
      !req_u32("nemochonk.moe_latent_size", c.moe_latent_size) ||
      !req_f32("nemochonk.expert_weights_scale", c.expert_weights_scale)) {
    return std::nullopt;
  }

  f.GetU32("nemochonk.nextn_predict_layers", c.n_layer_nextn);
  f.GetU32("nemochonk.vocab_size", c.n_vocab);
  f.GetBool("nemochonk.expert_weights_norm", c.expert_weights_norm);
  f.GetF32("nemochonk.ssm.decay_min", c.ssm_decay_min);
  uint32_t bos = 1, eos = 2;
  if (f.GetU32("tokenizer.ggml.bos_token_id", bos)) c.bos_token_id = static_cast<int32_t>(bos);
  if (f.GetU32("tokenizer.ggml.eos_token_id", eos)) c.eos_token_id = static_cast<int32_t>(eos);

  std::string bias_space;
  if (!f.GetStr("nemochonk.router_bias_space", bias_space) ||
      (bias_space != "score" && bias_space != "logit")) {
    if (err) *err = "invalid nemochonk.router_bias_space: '" + bias_space + "'";
    return std::nullopt;
  }
  c.router_bias_on_logits = (bias_space == "logit");

  if (c.n_layer_nextn > 1 || c.block_count <= c.n_layer_nextn) {
    if (err) *err = "invalid block_count / nextn_predict_layers";
    return std::nullopt;
  }
  c.n_layer = c.block_count - c.n_layer_nextn;
  c.ssm_v_head_dim = c.ssm_inner_size / c.ssm_n_group;
  if (c.ssm_state_size != 128 || c.ssm_v_head_dim != 64 || c.ssm_conv_kernel != 4 || c.hc_mult != 3) {
    if (err) *err = "unexpected NemoChonk geometry (expected d=128, v=64, conv=4, hc=3)";
    return std::nullopt;
  }

  if (!f.GetI32Array("nemochonk.attention.head_count_kv", c.n_head_kv, c.block_count) ||
      !f.GetI32Array("nemochonk.feed_forward_length", c.n_ff, c.block_count) ||
      !f.GetI32Array("nemochonk.expert_feed_forward_length", c.n_ff_exp, c.block_count)) {
    if (err) *err = "missing per-layer NemoChonk shape arrays";
    return std::nullopt;
  }
  return c;
}

std::optional<NemoWeights> NemoWeights::Bind(const GgufFile& f, std::string* err) {
  auto cfg_opt = NemoConfig::FromGguf(f, err);
  if (!cfg_opt) return std::nullopt;

  NemoWeights w;
  w.cfg = std::move(*cfg_opt);
  const auto& c = w.cfg;

  auto bind_req = [&](const std::string& name, TensorView& dst, uint64_t ne0, uint64_t ne1 = 1, uint64_t ne2 = 1) {
    const auto* tv = f.FindTensor(name);
    if (!tv) {
      if (err) *err = "missing tensor: " + name;
      return false;
    }
    if (tv->ne[0] != ne0 || tv->rows() != ne1 || tv->experts() != ne2) {
      if (err) {
        *err = "shape mismatch for " + name + ": got [" +
               std::to_string(tv->ne[0]) + "," + std::to_string(tv->rows()) + "," + std::to_string(tv->experts()) +
               "] expected [" + std::to_string(ne0) + "," + std::to_string(ne1) + "," + std::to_string(ne2) + "]";
      }
      return false;
    }
    dst = *tv;
    return true;
  };
  auto bind_opt = [&](const std::string& name, TensorView& dst) {
    if (const auto* tv = f.FindTensor(name)) dst = *tv;
  };

  if (c.n_vocab == 0) {
    const auto* emb = f.FindTensor("token_embd.weight");
    if (!emb) {
      if (err) *err = "missing token_embd.weight";
      return std::nullopt;
    }
    w.cfg.n_vocab = static_cast<uint32_t>(emb->rows());
  }

  if (!bind_req("token_embd.weight", w.token_embd, c.n_embd, w.cfg.n_vocab) ||
      !bind_req("output.weight", w.output, c.n_embd, w.cfg.n_vocab) ||
      !bind_req("output_norm.weight", w.output_norm, c.n_embd) ||
      !bind_req("hc_head_read.weight", w.hc_head_read, c.hc_mult)) {
    return std::nullopt;
  }

  w.layers.resize(c.block_count);
  for (uint32_t i = 0; i < c.block_count; ++i) {
    auto& l = w.layers[i];
    const std::string p = "blk." + std::to_string(i) + ".";
    l.is_recr  = c.IsRecurrent(i);
    l.is_draft = (i >= c.n_layer);
    l.has_ffn  = c.HasFfn(i);
    l.has_moe  = c.HasMoe(i);

    if (!bind_req(p + "attn_norm.weight", l.attn_norm, c.n_embd)) return std::nullopt;
    if (l.is_draft) {
      if (!bind_req(p + "nextn.eh_proj.weight", l.nextn_eh_proj, 2 * c.n_embd, c.n_embd) ||
          !bind_req(p + "nextn.enorm.weight", l.nextn_enorm, c.n_embd) ||
          !bind_req(p + "nextn.hnorm.weight", l.nextn_hnorm, c.n_embd) ||
          !bind_req(p + "nextn.shared_head_norm.weight", l.nextn_shared_head_norm, c.n_embd)) {
        return std::nullopt;
      }
    } else {
      if (!bind_req(p + "hc_attn_read.weight", l.hc_attn_read, c.hc_mult) ||
          !bind_req(p + "hc_attn_write.weight", l.hc_attn_write, c.hc_mult) ||
          !bind_req(p + "hc_attn_mix.weight", l.hc_attn_mix, c.hc_mult, c.hc_mult)) {
        return std::nullopt;
      }
    }

    if (l.is_recr) {
      const uint64_t h = c.ssm_n_group;
      const uint64_t d = c.ssm_state_size * h;
      const uint64_t v = c.ssm_inner_size;
      const uint64_t r = c.ssm_householder;
      if (!bind_req(p + "attn_q.weight", l.wq, c.n_embd, d) ||
          !bind_req(p + "attn_k.weight", l.wk, c.n_embd, d * r) ||
          !bind_req(p + "attn_v.weight", l.wv, c.n_embd, v * r) ||
          !bind_req(p + "attn_output.weight", l.wo, v, c.n_embd) ||
          !bind_req(p + "attn_gate.weight", l.wg, c.n_embd, v) ||
          !bind_req(p + "ssm_conv1d.weight", l.ssm_conv1d, c.ssm_conv_kernel, c.GdpChannels()) ||
          !bind_req(p + "ssm_alpha.weight", l.ssm_alpha, c.n_embd, h) ||
          !bind_req(p + "ssm_beta.weight", l.ssm_beta, c.n_embd, h * r) ||
          !bind_req(p + "ssm_a.weight", l.ssm_a, h) ||
          !bind_req(p + "ssm_dt.bias", l.ssm_dt_b, h) ||
          !bind_req(p + "ssm_norm.weight", l.ssm_norm, v)) {
        return std::nullopt;
      }
    } else {
      const uint64_t ih = c.indexer_n_head;
      const uint64_t id = c.indexer_head_dim;
      if (!bind_req(p + "attn_q.weight", l.wq, c.n_embd, c.head_dim * c.n_head) ||
          !bind_req(p + "attn_k.weight", l.wk, c.n_embd, c.head_dim) ||
          !bind_req(p + "attn_v.weight", l.wv, c.n_embd, c.head_dim) ||
          !bind_req(p + "attn_output.weight", l.wo, c.head_dim * c.n_head, c.n_embd) ||
          !bind_req(p + "indexer.q_norm.weight", l.idx_q_norm, c.n_embd) ||
          !bind_req(p + "indexer.q_norm.bias", l.idx_q_norm_b, c.n_embd) ||
          !bind_req(p + "indexer.k_norm.weight", l.idx_k_norm, id) ||
          !bind_req(p + "indexer.k_norm.bias", l.idx_k_norm_b, id) ||
          !bind_req(p + "indexer.attn_q_b.weight", l.idx_attn_q_b, c.n_embd, id * ih) ||
          !bind_req(p + "indexer.attn_k.weight", l.idx_attn_k, c.n_embd, id) ||
          !bind_req(p + "indexer.proj.weight", l.idx_proj, c.n_embd, ih)) {
        return std::nullopt;
      }
    }

    if (!l.has_ffn) continue;
    if (!bind_req(p + "ffn_norm.weight", l.ffn_norm, c.n_embd)) return std::nullopt;
    if (!l.is_draft) {
      if (!bind_req(p + "hc_ffn_read.weight", l.hc_ffn_read, c.hc_mult) ||
          !bind_req(p + "hc_ffn_write.weight", l.hc_ffn_write, c.hc_mult) ||
          !bind_req(p + "hc_ffn_mix.weight", l.hc_ffn_mix, c.hc_mult, c.hc_mult)) {
        return std::nullopt;
      }
    }

    if (!l.has_moe) {
      const uint64_t ff = static_cast<uint64_t>(c.n_ff[i]);
      if (!bind_req(p + "ffn_up.weight", l.ffn_up, c.n_embd, ff) ||
          !bind_req(p + "ffn_down.weight", l.ffn_down, ff, c.n_embd)) {
        return std::nullopt;
      }
    } else {
      const uint64_t ld = c.moe_latent_size;
      const uint64_t ff = static_cast<uint64_t>(c.n_ff_exp[i]);
      if (!l.is_draft) {
        if (!bind_req(p + "hc_moe_read.weight", l.hc_moe_read, c.hc_mult) ||
            !bind_req(p + "ffn_pre_exp_norm.weight", l.ffn_pre_exp_norm, c.n_embd)) {
          return std::nullopt;
        }
      } else {
        bind_opt(p + "ffn_pre_exp_norm.weight", l.ffn_pre_exp_norm);
      }
      if (!bind_req(p + "ffn_gate_inp.weight", l.ffn_gate_inp, c.n_embd, c.n_expert) ||
          !bind_req(p + "exp_probs_b.bias", l.ffn_exp_probs_b, c.n_expert) ||
          !bind_req(p + "ffn_latent_down.weight", l.ffn_latent_down, c.n_embd, ld) ||
          !bind_req(p + "ffn_latent_up.weight", l.ffn_latent_up, ld, c.n_embd) ||
          !bind_req(p + "ffn_routed_norm.weight", l.ffn_routed_norm, ld) ||
          !bind_req(p + "ffn_up_exps.weight", l.ffn_up_exps, ld, ff, c.n_expert) ||
          !bind_req(p + "ffn_down_exps.weight", l.ffn_down_exps, ff, ld, c.n_expert) ||
          !bind_req(p + "ffn_up_shexp.weight", l.ffn_up_shexp, c.n_embd, ff) ||
          !bind_req(p + "ffn_down_shexp.weight", l.ffn_down_shexp, ff, c.n_embd)) {
        return std::nullopt;
      }
    }
  }
  return w;
}

}  // namespace tobu::nemo
