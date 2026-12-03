"""Extra statistics used in the final report (beyond summary_full.csv).

Usage:  python analysis/report_stats.py --results results/
Prints tables to stdout and writes results/report_stats.csv.
"""
import argparse, glob, json, os, re
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
args = ap.parse_args()

meta = json.load(open(os.path.join(args.results, "run_meta_full.json")))
ex = meta["exemplar_sets"]
# exemplar words visible in the prompt: base uses the first 6, low/high their 6
prompt_words = {
    "base": {w.lower() for s in ex["base"][:6] for w in re.findall(r"[A-Za-z']+", s)},
    "low": {w.lower() for s in ex["low"] for w in re.findall(r"[A-Za-z']+", s)},
    "high": {w.lower() for s in ex["high"] for w in re.findall(r"[A-Za-z']+", s)},
}

rows = []
for fn in sorted(glob.glob(os.path.join(args.results, "*__full.jsonl"))):
    recs = [json.loads(l) for l in open(fn)]
    m, c = recs[0]["model"], recs[0]["condition"]
    kind = recs[0]["prompt_kind"]
    pw = prompt_words["low" if "low" in kind else "high" if "high" in kind else "base"]
    words_all, init_bits, tot_bits, copy_frac, bpw = [], [], [], [], []
    for r in recs:
        if r["finish_reason"] != "eos":
            continue
        words = [w.lower() for w in re.findall(r"[A-Za-z']+", r["text"])]
        words_all += words
        if words:
            copy_frac.append(np.mean([w in pw for w in words]))
            bpw.append(r["bits"] / len(words))
        ib = 0.0
        for tid, piece, b in r["id_tok_bits"]:
            if piece.startswith(("▁", "Ġ")) or piece == r["id_tok_bits"][0][1]:
                ib += max(b, 0)
        init_bits.append(ib)
        tot_bits.append(max(r["bits"], 1e-9))
    rows.append(dict(
        model=m, condition=c,
        type_token_ratio=len(set(words_all)) / max(len(words_all), 1),
        exemplar_copy_rate=float(np.mean(copy_frac)),
        bits_per_word=float(np.median(bpw)),
        word_initial_bit_share=float(np.sum(init_bits) / np.sum(tot_bits)),
        tokens_per_word=float(np.mean([r["n_tokens"] / max(len(re.findall(r"[A-Za-z']+", r["text"])), 1)
                                       for r in recs if r["finish_reason"] == "eos"])),
    ))

df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
df.to_csv(os.path.join(args.results, "report_stats.csv"), index=False)
