"""Host-independent pure-Python GGUF tekken-num3 BPE tokenizer & streaming detokenizer.

Zero external dependencies (Python stdlib only). Reads vocab, token types, merges,
and chat_template directly from the GGUF header and implements llama.cpp's exact
LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3 pre-tokenizer (ignore_merges=True, right-aligned
3-digit number splitting, GPT-2 byte-level BPE, control/special token partitioning).
"""
from __future__ import annotations

import re
import struct
import unicodedata
from functools import lru_cache
from pathlib import Path


def _bytes_to_unicode() -> tuple[dict[int, str], dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {v: k for k, v in b2u.items()}
    return b2u, u2b


_B2U, _U2B = _bytes_to_unicode()


# Unicode category helpers matching llama.cpp unicode.cpp (\p{L}, \p{N}, \p{M}, \p{Lu}/\p{Lt}/\p{Lm}/\p{Lo}, \p{Ll})
@lru_cache(maxsize=65536)
def _char_flags(ch: str) -> int:
    # bit 0: L (letter), bit 1: N (number), bit 2: M (mark),
    # bit 3: upper_ish (Lu, Lt, Lm, Lo, M), bit 4: lower_ish (Ll, Lm, Lo, M),
    # bit 5: whitespace (\s)
    cat = unicodedata.category(ch)
    c0 = cat[0]
    f = 0
    if c0 == "L":
        f |= 1
        if cat in ("Lu", "Lt", "Lm", "Lo"):
            f |= 8
        if cat in ("Ll", "Lm", "Lo"):
            f |= 16
    elif c0 == "N":
        f |= 2
    elif c0 == "M":
        f |= 4 | 8 | 16
    if ch.isspace():
        f |= 32
    return f


def _pretokenize_tekken_num3(text: str) -> list[str]:
    """Exact pure-Python scanner for llama.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3."""
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        fl = _char_flags(ch)

        # Alternative 1 & 2:
        #   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        # | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
        best_end = -1
        for has_prefix in (True, False):
            j = i
            if has_prefix:
                if ch in ("\r", "\n") or (fl & 3):  # \r, \n, \p{L}, \p{N}
                    continue
                j += 1
                if j >= n:
                    continue
            else:
                if not (fl & (1 | 4)):  # must start with L or M
                    continue

            # Greedily scan upper_ish* then lower_ish+ (Alt 1) or upper_ish+ then lower_ish* (Alt 2)
            # Note: Lm, Lo, M belong to BOTH upper_ish (8) and lower_ish (16), while Lu/Lt are only 8 and Ll is only 16!
            # Check Alt 1: max upper_ish* followed by >=1 lower_ish (backtracking only if the last upper_ish is also lower_ish)
            k = j
            while k < n and (_char_flags(text[k]) & 8):
                k += 1
            k_low = k
            while k_low < n and (_char_flags(text[k_low]) & 16):
                k_low += 1
            if k_low > k:
                # Matched Alt 1 (ends at k_low)
                if k_low > best_end:
                    best_end = k_low
            else:
                # Try backtracking inside [j..k) for a char with bit 16 (Lm/Lo/M) for Alt 1, OR Alt 2 (k > j)
                if k > j:
                    # Alt 2 matches [i..k)!
                    if k > best_end:
                        best_end = k
            if best_end > i:
                break

        if best_end > i:
            out.append(text[i:best_end])
            i = best_end
            continue

        # Alternative 3: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
        # Right-aligned groups of 3 digits!
        if fl & 2:
            j = i
            while j < n and (_char_flags(text[j]) & 2):
                j += 1
            run = j - i
            rem = run % 3
            step = rem if rem else 3
            out.append(text[i : i + step])
            i += step
            continue

        # Alternative 4: " ?[^\s\p{L}\p{N}]+[\r\n/]*"
        j = i
        if ch == " " and i + 1 < n:
            fl1 = _char_flags(text[i + 1])
            if not (fl1 & (32 | 1 | 2)):
                j = i + 1
        if j < n and not (_char_flags(text[j]) & (32 | 1 | 2)):
            k = j
            while k < n and not (_char_flags(text[k]) & (32 | 1 | 2)):
                k += 1
            while k < n and text[k] in ("\r", "\n", "/"):
                k += 1
            out.append(text[i:k])
            i = k
            continue

        # Alternative 5: \s*[\r\n]+
        if fl & 32:
            j = i
            last_nl = -1
            while j < n and (_char_flags(text[j]) & 32):
                if text[j] in ("\r", "\n"):
                    last_nl = j + 1
                j += 1
            if last_nl > i:
                out.append(text[i:last_nl])
                i = last_nl
                continue
            # Alternative 6: \s+(?!\S)  (all spaces up to last space before non-space, or all trailing spaces at EOF)
            if j < n and j - i > 1:
                out.append(text[i : j - 1])
                i = j - 1
                continue
            # Alternative 7: \s+
            out.append(text[i:j])
            i = j
            continue

        # Fallback single char (should never happen)
        out.append(ch)
        i += 1
    return out


class TekkenTokenizer:
    def __init__(
        self,
        tokens: list[str],
        token_types: list[int],
        merges: list[str],
        bos_id: int,
        eos_id: int,
        chat_template: str,
    ):
        self.tokens = tokens
        self.token_types = token_types
        self.vocab_size = len(tokens)
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.chat_template = chat_template

        # Map piece -> id (normal tokens vs special/control tokens)
        self.encoder: dict[str, int] = {}
        self.special_to_id: dict[str, int] = {}
        self.special_ids: set[int] = set()
        for tid, (tok, ttype) in enumerate(zip(tokens, token_types)):
            if ttype in (3, 4):  # CONTROL / USER_DEFINED
                self.special_to_id[tok] = tid
                self.special_ids.add(tid)
            else:
                self.encoder[tok] = tid

        # Longest-first regex for special token partitioning
        sp_sorted = sorted(self.special_to_id.keys(), key=len, reverse=True)
        self._special_re = re.compile("|".join(re.escape(s) for s in sp_sorted)) if sp_sorted else None

        # BPE merge rank table
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, m in enumerate(merges):
            a, b = m.split(" ", 1)
            self.bpe_ranks[(a, b)] = rank

        self._bpe_cache: dict[str, list[int]] = {}

        # Precompute raw byte sequence for every non-special token for fast streaming decode
        self._id_to_bytes: list[bytes | None] = [None] * self.vocab_size
        for tid, (tok, ttype) in enumerate(zip(tokens, token_types)):
            if ttype in (3, 4):
                self._id_to_bytes[tid] = None  # handled explicitly as special token
            else:
                try:
                    self._id_to_bytes[tid] = bytes(_U2B[c] for c in tok)
                except KeyError:
                    self._id_to_bytes[tid] = tok.encode("utf-8", errors="replace")

    @classmethod
    def from_gguf(cls, path: str | Path) -> "TekkenTokenizer":
        p = Path(path)
        with p.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"{p}: not a GGUF file")
            _ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

            scalar_fmt = {
                0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
                6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
            }
            scalar_sz = {k: struct.calcsize(v) for k, v in scalar_fmt.items()}

            def rd_str() -> str:
                (ln,) = struct.unpack("<Q", f.read(8))
                return f.read(ln).decode("utf-8", errors="replace")

            def skip_val(vt: int):
                if vt in scalar_sz:
                    f.seek(scalar_sz[vt], 1)
                elif vt == 8:
                    (ln,) = struct.unpack("<Q", f.read(8))
                    f.seek(ln, 1)
                elif vt == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et in scalar_sz:
                        f.seek(scalar_sz[et] * cnt, 1)
                    elif et == 8:
                        for _ in range(cnt):
                            (ln,) = struct.unpack("<Q", f.read(8))
                            f.seek(ln, 1)
                    else:
                        for _ in range(cnt):
                            skip_val(et)

            want_keys = {
                "tokenizer.ggml.tokens",
                "tokenizer.ggml.token_type",
                "tokenizer.ggml.merges",
                "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.eos_token_id",
                "tokenizer.chat_template",
            }
            meta: dict = {}
            for _ in range(n_kv):
                key = rd_str()
                (vt,) = struct.unpack("<I", f.read(4))
                if key not in want_keys:
                    skip_val(vt)
                    continue
                if vt in scalar_fmt:
                    meta[key] = struct.unpack(scalar_fmt[vt], f.read(scalar_sz[vt]))[0]
                elif vt == 8:
                    meta[key] = rd_str()
                elif vt == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et == 8:
                        meta[key] = [rd_str() for _ in range(cnt)]
                    elif et in scalar_fmt:
                        raw = f.read(scalar_sz[et] * cnt)
                        meta[key] = list(struct.unpack(f"<{cnt}{scalar_fmt[et][1]}", raw))
                    else:
                        skip_val(vt)

        return cls(
            tokens=meta["tokenizer.ggml.tokens"],
            token_types=meta["tokenizer.ggml.token_type"],
            merges=meta["tokenizer.ggml.merges"],
            bos_id=int(meta.get("tokenizer.ggml.bos_token_id", 1)),
            eos_id=int(meta.get("tokenizer.ggml.eos_token_id", 2)),
            chat_template=str(meta.get("tokenizer.chat_template", "")),
        )

    def _bpe_word(self, piece: str) -> list[int]:
        cached = self._bpe_cache.get(piece)
        if cached is not None:
            return cached
        enc = self.encoder
        # tekken-num3 has ignore_merges=True: direct vocab hit bypasses BPE merges!
        direct = enc.get(piece)
        if direct is not None:
            res = [direct]
            if len(self._bpe_cache) < 200000:
                self._bpe_cache[piece] = res
            return res

        word = list(piece)
        ranks = self.bpe_ranks
        if len(word) > 1:
            while True:
                best_rank = 10**12
                best_i = -1
                for idx in range(len(word) - 1):
                    r = ranks.get((word[idx], word[idx + 1]))
                    if r is not None and r < best_rank:
                        best_rank = r
                        best_i = idx
                if best_i < 0:
                    break
                a, b = word[best_i], word[best_i + 1]
                ab = a + b
                new_word: list[str] = []
                i = 0
                wl = len(word)
                while i < wl:
                    if i + 1 < wl and word[i] == a and word[i + 1] == b:
                        new_word.append(ab)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                word = new_word
                if len(word) == 1:
                    break

        res = [enc[w] for w in word if w in enc]
        if len(self._bpe_cache) < 200000:
            self._bpe_cache[piece] = res
        return res

    def encode(self, text: str, add_bos: bool = False, parse_special: bool = True) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        if not text:
            return ids

        def encode_plain(seg: str):
            if not seg:
                return
            for chunk in _pretokenize_tekken_num3(seg):
                raw = chunk.encode("utf-8")
                piece = "".join(_B2U[b] for b in raw)
                ids.extend(self._bpe_word(piece))

        if parse_special and self._special_re is not None:
            pos = 0
            for m in self._special_re.finditer(text):
                if m.start() > pos:
                    encode_plain(text[pos : m.start()])
                ids.append(self.special_to_id[m.group(0)])
                pos = m.end()
            if pos < len(text):
                encode_plain(text[pos:])
        else:
            encode_plain(text)
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        buf = bytearray()
        parts: list[str] = []
        for tid in ids:
            if tid < 0 or tid >= self.vocab_size:
                continue
            b = self._id_to_bytes[tid]
            if b is None:
                if not skip_special:
                    if buf:
                        parts.append(buf.decode("utf-8", errors="replace"))
                        buf.clear()
                    parts.append(self.tokens[tid])
            else:
                buf.extend(b)
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def token_bytes(self, tid: int) -> bytes:
        if 0 <= tid < self.vocab_size:
            b = self._id_to_bytes[tid]
            if b is not None:
                return b
        return b""


class Utf8StreamDecoder:
    """Holds incomplete trailing UTF-8 byte sequences cleanly across streaming token boundaries."""

    def __init__(self, tok: TekkenTokenizer):
        self.tok = tok
        self._buf = bytearray()

    def push(self, tid: int) -> str:
        b = self.tok.token_bytes(tid)
        if not b:
            return ""
        self._buf.extend(b)
        return self._drain(final=False)

    def flush(self) -> str:
        return self._drain(final=True)

    def _drain(self, final: bool) -> str:
        if not self._buf:
            return ""
        if final:
            s = self._buf.decode("utf-8", errors="replace")
            self._buf.clear()
            return s
        # Try decoding full buffer; if trailing bytes are incomplete UTF-8, keep up to 3 trailing bytes
        n = len(self._buf)
        for cut in range(n, max(0, n - 4), -1):
            try:
                s = bytes(self._buf[:cut]).decode("utf-8")
                del self._buf[:cut]
                return s
            except UnicodeDecodeError as e:
                if e.reason == "unexpected end of data":
                    continue
                # Truly invalid byte sequence: emit with replacement
                s = self._buf.decode("utf-8", errors="replace")
                self._buf.clear()
                return s
        return ""
