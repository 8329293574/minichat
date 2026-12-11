"""Downloads a public instruction dataset (Alpaca-cleaned, ~52k pairs) and converts it to data/alpaca.jsonl.
This is plain data (a file), not an API call. License of the dataset: CC BY-NC 4.0 (non-commercial).
   python get_data.py --max 20000
"""
import argparse, json, random, urllib.request
URL = "https://raw.githubusercontent.com/gururise/AlpacaDataCleaned/main/alpaca_data_cleaned.json"
p = argparse.ArgumentParser()
p.add_argument("--max", type=int, default=20000, help="max pairs to keep")
p.add_argument("--max_answer_chars", type=int, default=400, help="short answers are easier for tiny models")
a = p.parse_args()
print("downloading ...")
raw = json.load(urllib.request.urlopen(URL))
random.seed(0); random.shuffle(raw)
out = []
for r in raw:
    ins, inp, ans = r["instruction"].strip(), r["input"].strip(), r["output"].strip()
    if inp or not ins or not ans or len(ans) > a.max_answer_chars or len(ins) > 200:
        continue
    if not (ins + ans).isascii() or "language model" in ans or "As an AI" in ans or "I'm sorry" in ans:
        continue
    out.append({"user": ins, "assistant": ans})
    if len(out) >= a.max: break
with open("data/alpaca.jsonl", "w") as f:
    for d in out: f.write(json.dumps(d) + "\n")
print(f"kept {len(out)} pairs -> data/alpaca.jsonl")
