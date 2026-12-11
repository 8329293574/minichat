"""Byte-level BPE tokenizer, built from scratch. No external libs."""
import json, re
from collections import Counter

SPECIALS = ["<|pad|>", "<|user|>", "<|assistant|>", "<|end|>"]
PAD, USER, ASSISTANT, END = range(4)
N_SPECIAL = len(SPECIALS)
SPLIT = re.compile(r" ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]+|\s+")


class BPETokenizer:
    def __init__(self, merges=None):
        # ids: 0..3 specials, 4..259 raw bytes, 260.. merges
        self.merges = [tuple(m) for m in (merges or [])]
        self._build()

    def _build(self):
        self.ranks = {p: i for i, p in enumerate(self.merges)}
        self.vocab = {i: bytes([i - N_SPECIAL]) for i in range(N_SPECIAL, N_SPECIAL + 256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[N_SPECIAL + 256 + i] = self.vocab[a] + self.vocab[b]
        self.vocab_size = N_SPECIAL + 256 + len(self.merges)
        self._cache = {}

    # ---------- training ----------
    @classmethod
    def train(cls, text, vocab_size=2000, verbose=True):
        """Incremental BPE: only words that contain the best pair are touched each step."""
        from collections import defaultdict
        n_merges = max(0, vocab_size - N_SPECIAL - 256)
        words = Counter(SPLIT.findall(text))
        wl = list(words)
        freq = [words[w] for w in wl]
        seqs = [[b + N_SPECIAL for b in w.encode("utf-8")] for w in wl]
        cnt, where = Counter(), defaultdict(set)
        for i, sq in enumerate(seqs):
            for p in zip(sq, sq[1:]):
                cnt[p] += freq[i]; where[p].add(i)
        merges = []
        for step in range(n_merges):
            if not cnt:
                break
            best = max(cnt, key=cnt.get)
            if cnt[best] < 2:
                break
            new_id = N_SPECIAL + 256 + len(merges)
            merges.append(best)
            for i in list(where[best]):
                sq = seqs[i]
                out, j = [], 0
                while j < len(sq):
                    if j < len(sq) - 1 and (sq[j], sq[j + 1]) == best:
                        out.append(new_id); j += 2
                    else:
                        out.append(sq[j]); j += 1
                if out == sq:
                    continue
                for p in zip(sq, sq[1:]):
                    cnt[p] -= freq[i]
                    if cnt[p] <= 0: del cnt[p]
                for p in zip(out, out[1:]):
                    cnt[p] += freq[i]; where[p].add(i)
                seqs[i] = out
            cnt.pop(best, None); where.pop(best, None)
            if verbose and (step + 1) % 500 == 0:
                print(f"  bpe merge {step + 1}/{n_merges}", flush=True)
        return cls(merges)

    # ---------- encode / decode ----------
    def _encode_word(self, w):
        if w in self._cache:
            return self._cache[w]
        ids = [b + N_SPECIAL for b in w.encode("utf-8")]
        while len(ids) > 1:
            best, rank = None, None
            for p in zip(ids, ids[1:]):
                r = self.ranks.get(p)
                if r is not None and (rank is None or r < rank):
                    best, rank = p, r
            if best is None:
                break
            new_id = N_SPECIAL + 256 + rank
            out, i = [], 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == best:
                    out.append(new_id); i += 2
                else:
                    out.append(ids[i]); i += 1
            ids = out
        self._cache[w] = ids
        return ids

    def encode(self, text):
        out = []
        for w in SPLIT.findall(text):
            out.extend(self._encode_word(w))
        return out

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids if i >= N_SPECIAL).decode("utf-8", errors="replace")

    # ---------- io ----------
    def save(self, path):
        with open(path, "w") as f:
            json.dump({"merges": self.merges}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["merges"])
