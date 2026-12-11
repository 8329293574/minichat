"""Train a tiny GPT chatbot from scratch.
  python train.py --preset tiny --steps 3000
Data: data/chat.jsonl (chat pairs) and optional --corpus plain_text.txt (extra pretraining text).
"""
import argparse, json, math, os, time
import torch
from tokenizer import BPETokenizer, USER, ASSISTANT, END
from model import GPT, GPTConfig, PRESETS


def load_chats(path, lower=True):
    convs = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        turns = d["turns"] if "turns" in d else [[d["user"], d["assistant"]]]
        convs.append([[u.lower() if lower else u, b] for u, b in turns])  # lowercase questions: tiny models do not generalize across casing
    return convs


def encode_chat(tok, turns):
    ids, mask = [], []
    for u, a in turns:
        u_ids = [USER] + tok.encode(u.strip()) + [ASSISTANT]
        a_ids = tok.encode(a.strip()) + [END]
        ids += u_ids + a_ids
        mask += [0] * len(u_ids) + [1] * len(a_ids)  # loss only on bot replies
    return ids, mask


def build(tok, convs, corpus_ids):
    ids, mask = list(corpus_ids), [1] * len(corpus_ids)
    for t in convs:
        i, m = encode_chat(tok, t)
        ids += i; mask += m
    return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.long)


def build_convs(tok, convs):
    """One (ids, mask) pair per conversation, so every sample starts at position 0 like real chat."""
    out = []
    for t in convs:
        i, m = encode_chat(tok, t)
        out.append((torch.tensor(i), torch.tensor(m)))
    return out


def get_batch_conv(data, bs, T, device):
    pick = [data[j] for j in torch.randint(0, len(data), (bs,)).tolist()]
    L = min(T, max(len(i) for i, _ in pick) - 1)
    x = torch.zeros(bs, L, dtype=torch.long)          # 0 = <|pad|>
    y = torch.full((bs, L), -100, dtype=torch.long)
    for r, (i, m) in enumerate(pick):
        i, m = i[:L + 1], m[:L + 1]
        x[r, :len(i) - 1] = i[:-1]
        y[r, :len(i) - 1] = i[1:].masked_fill(m[1:] == 0, -100)
    return x.to(device), y.to(device)


def get_batch(ids, mask, bs, T, device):
    ix = torch.randint(0, len(ids) - T - 1, (bs,))
    x = torch.stack([ids[i:i + T] for i in ix])
    y = torch.stack([ids[i + 1:i + T + 1] for i in ix])
    m = torch.stack([mask[i + 1:i + T + 1] for i in ix])
    y = y.masked_fill(m == 0, -100)
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, ids, mask, bs, T, device, iters=20):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch_conv(ids, bs, T, device) if isinstance(ids, list) else get_batch(ids, mask, bs, T, device)
        if (y != -100).sum() == 0:
            continue
        losses.append(model(x, y)[1].item())
    model.train()
    return sum(losses) / max(1, len(losses))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", default=["data/custom.jsonl", "data/alpaca.jsonl"],
                   help="files, optional repeat as file:3 (repeats train part 3x)")
    p.add_argument("--corpus", default=None, help="optional raw text file for extra pretraining")
    p.add_argument("--out", default="out")
    p.add_argument("--preset", default="tiny", choices=list(PRESETS))
    p.add_argument("--vocab_size", type=int, default=1500)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--keep_case", action="store_true", help="do not lowercase user text")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu") \
        if a.device == "auto" else a.device
    os.makedirs(a.out, exist_ok=True)
    tok_path, ckpt_path = f"{a.out}/tokenizer.json", f"{a.out}/ckpt.pt"

    import random
    rng = random.Random(a.seed)
    tr_convs, va_convs = [], []
    for spec in a.data:
        path, _, rep = spec.partition(":")
        if not os.path.exists(path):
            print(f"skip missing {path}"); continue
        cs = load_chats(path, lower=not a.keep_case); rng.shuffle(cs)
        nv = max(10, int(len(cs) * 0.03))
        va_convs += cs[:nv]
        tr_convs += cs[nv:] * int(rep or 1)
        print(f"{path}: {len(cs)} chats (x{rep or 1})")
    if not tr_convs:
        raise SystemExit("no data. run: python make_data.py")
    corpus = open(a.corpus, encoding="utf-8").read() if a.corpus else ""
    if a.resume and os.path.exists(tok_path):
        tok = BPETokenizer.load(tok_path)
    else:
        uniq = {x for t in tr_convs for u, b in t for x in (u, b)}  # dedupe so repeats do not skew BPE
        text = corpus + "\n".join(uniq)
        print(f"training BPE tokenizer (vocab {a.vocab_size}) on {len(text):,} chars ...", flush=True)
        tok = BPETokenizer.train(text, a.vocab_size)
        tok.save(tok_path)
    corpus_ids = tok.encode(corpus) if corpus else []
    rng.shuffle(tr_convs)
    use_conv = not corpus_ids  # chat-only: whole conversations. With --corpus: packed random windows.
    if use_conv:
        tr_ids, va_ids = build_convs(tok, tr_convs), build_convs(tok, va_convs)
        tr_mask = va_mask = None
        print(f"vocab {tok.vocab_size} | train chats {len(tr_ids):,} | val chats {len(va_ids):,} | device {device}")
    else:
        tr_ids, tr_mask = build(tok, tr_convs, corpus_ids)
        va_ids, va_mask = build(tok, va_convs, [])
        print(f"vocab {tok.vocab_size} | train tokens {len(tr_ids):,} | val tokens {len(va_ids):,} | device {device}")

    cfg = GPTConfig(vocab_size=tok.vocab_size, dropout=a.dropout, **PRESETS[a.preset])
    T = cfg.block_size
    if not use_conv and len(va_ids) < T + 2:  # tiny val set: pad by repeating
        reps = (T + 2) // len(va_ids) + 1
        va_ids, va_mask = va_ids.repeat(reps), va_mask.repeat(reps)
    n_tr = len(tr_ids) if use_conv else len(tr_ids) / T
    print(f"~{n_tr / (a.batch_size * a.grad_accum):.0f} steps = 1 epoch")
    if not use_conv and len(tr_ids) < T + 2:
        raise SystemExit("not enough training data for this block_size; add more data or use a smaller preset")

    model = GPT(cfg).to(device)
    step, best = 0, float("inf")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    if a.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        if "opt" in ck: opt.load_state_dict(ck["opt"])  # slimmed checkpoints have no optimizer state
        step, best = ck["step"], ck["best"]
        print(f"resumed at step {step}")
    print(f"model: {a.preset} | {model.n_params() / 1e6:.2f}M params")
    run = torch.compile(model) if a.compile else model
    amp = torch.autocast(device_type=device if device != "mps" else "cpu",
                         dtype=torch.bfloat16, enabled=(device == "cuda"))

    def lr_at(s):
        if s < a.warmup: return a.lr * (s + 1) / a.warmup
        prog = (s - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "cfg": cfg.dict(), "lower_user": not a.keep_case,
                    "step": step, "best": best}, ckpt_path)

    model.train(); t0 = time.time()
    while step < a.steps:
        for g in opt.param_groups: g["lr"] = lr_at(step)
        tot = 0.0
        for _ in range(a.grad_accum):
            x, y = get_batch_conv(tr_ids, a.batch_size, T, device) if use_conv else get_batch(tr_ids, tr_mask, a.batch_size, T, device)
            with amp:
                loss = run(x, y)[1] / a.grad_accum
            loss.backward(); tot += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 25 == 0:
            print(f"step {step:5d} | loss {tot:.4f} | lr {lr_at(step):.2e} | {(time.time() - t0) / step * 1000:.0f} ms/step", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            v = evaluate(model, va_ids, va_mask, a.batch_size, T, device)
            print(f"  >> val loss {v:.4f}", flush=True)
            if v < best:
                best = v; save()
    if not os.path.exists(ckpt_path):
        save()
    print(f"done. best val loss {best:.4f}. chat with: python chat.py --out {a.out}")


if __name__ == "__main__":
    main()
