"""Chat with your trained model:  python chat.py"""
import argparse, torch
from tokenizer import BPETokenizer, USER, ASSISTANT, END
from model import GPT, GPTConfig

p = argparse.ArgumentParser()
p.add_argument("--out", default="out")
p.add_argument("--temperature", type=float, default=0.5)
p.add_argument("--top_k", type=int, default=40)
p.add_argument("--top_p", type=float, default=0.95)
p.add_argument("--rep", type=float, default=1.05, help="repetition penalty")
p.add_argument("--max_new", type=int, default=150)
p.add_argument("--no_memory", action="store_true", help="ignore earlier turns")
p.add_argument("--device", default="cpu")
a = p.parse_args()

tok = BPETokenizer.load(f"{a.out}/tokenizer.json")
ck = torch.load(f"{a.out}/ckpt.pt", map_location=a.device)
model = GPT(GPTConfig(**ck["cfg"])).to(a.device)
model.load_state_dict(ck["model"]); model.eval()
T = model.c.block_size
history = []  # list of token lists, one per turn
print(f"MiniChat ready ({model.n_params() / 1e6:.2f}M params, step {ck['step']}). Type 'quit' to exit, 'reset' to clear memory.\n")

while True:
    try:
        msg = input("you > ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if msg in ("quit", "exit"): break
    if msg == "reset": history.clear(); print("(memory cleared)"); continue
    if not msg: continue
    if ck.get("lower_user", False): msg = msg.lower()
    turn = [USER] + tok.encode(msg) + [ASSISTANT]
    if a.no_memory: history.clear()
    ctx = [t for h in history for t in h] + turn
    while len(ctx) > T - a.max_new and history:  # drop oldest turns to fit window
        history.pop(0); ctx = [t for h in history for t in h] + turn
    ctx = ctx[-(T - 1):]
    idx = torch.tensor([ctx], device=a.device)
    out, shown = [], 0
    print("bot > ", end="", flush=True)
    for t in model.generate(idx, a.max_new, a.temperature, a.top_k, a.top_p, a.rep, stop_id=END):
        if t == END: break
        out.append(t)
        text = tok.decode(out)  # decode whole reply so multi-byte chars print correctly
        if not text.endswith("\ufffd"):
            print(text[shown:], end="", flush=True); shown = len(text)
    print("\n")
    history.append(turn + out + [END])
