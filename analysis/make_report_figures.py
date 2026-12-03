"""Regenerate every figure in the final report from the Kaggle outputs.

Usage:  python analysis/make_report_figures.py --results results/ --out report/figures/
Needs only pandas, numpy, matplotlib (no GPU).
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--out", default="report/figures")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.6, "grid.color": "#e3e3e3",
    "grid.linewidth": 0.5, "pdf.fonttype": 42,
})
TXT2 = "#666666"
# fixed categorical order (entity -> colour never changes between figures)
COL = {"mistral-7b": "#257de0", "llama3-8b": "#f47230", "llama3.2-3b": "#00b894",
       "llama3.2-1b": "#6a4ce2", "qwen2.5-3b": "#ec4647"}
MARK = {"mistral-7b": "o", "llama3-8b": "s", "llama3.2-3b": "^", "llama3.2-1b": "D", "qwen2.5-3b": "v"}
NAME = {"mistral-7b": "Mistral-7B", "llama3-8b": "Llama-3-8B", "llama3.2-3b": "Llama-3.2-3B",
        "llama3.2-1b": "Llama-3.2-1B", "qwen2.5-3b": "Qwen2.5-3B"}
ORDER = ["mistral-7b", "llama3-8b", "llama3.2-3b", "llama3.2-1b", "qwen2.5-3b"]

d = pd.read_csv(os.path.join(args.results, "generations_flat_full.csv"))
rng = np.random.default_rng(0)


def boot(x, f=np.mean, B=2000):
    x = np.asarray(x, float)
    s = [f(rng.choice(x, len(x))) for _ in range(B)]
    return f(x), np.percentile(s, 2.5), np.percentile(s, 97.5)


# ---------- Fig 1: R1/R2 prompting & exemplars ----------
conds = ["R1_direct", "R2_fewshot_low", "R1_fewshot_base", "R2_fewshot_high"]
labels = ["Direct\n(0 ex.)", "Low-ent.\nex.", "Base\nex.", "High-ent.\nex."]
paper = {"mistral-7b": [None, 25.8, 55.1, 53.3], "llama3-8b": [None, 22.4, 35.8, 35.0]}  # Li+25 Tab. 9
fig, ax = plt.subplots(figsize=(3.25, 2.15))
ax.axhspan(47, 49, color="#f2f2f2", zorder=0)
ax.axhline(49, color=TXT2, lw=0.6, ls="--", zorder=1)
ax.text(-0.35, 50.2, "49-bit filter", fontsize=6.3, color=TXT2, ha="left")
for k, m in enumerate(["mistral-7b", "llama3-8b"]):
    off = -0.12 if k == 0 else 0.12
    for i, c in enumerate(conds):
        mu, lo, hi = boot(d[(d.model == m) & (d.condition == c)].bits)
        ax.errorbar(i + off, mu, yerr=[[mu - lo], [hi - mu]], fmt=MARK[m], color=COL[m], ms=4.5,
                    lw=1, capsize=2, label=f"{NAME[m]} (ours)" if i == 0 else None, zorder=3)
        p = paper[m][i]
        if p is not None:
            ax.plot(i + off + 0.2 * (1 if k else -1) * 0.5, p, marker=MARK[m], mfc="white", mec=COL[m],
                    ms=4.5, mew=1, ls="none", label=f"{NAME[m]} (paper)" if i == 1 else None, zorder=3)
ax.set_xticks(range(4)); ax.set_xticklabels(labels)
ax.set_ylabel("Mean self-information (bits)"); ax.set_ylim(0, 60)
ax.grid(axis="y"); ax.legend(loc="lower right", frameon=False, ncol=1, handletextpad=0.3)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(args.out, "r1r2_bits.pdf")); plt.close(fig)

# ---------- Fig 2: acceptance vs q (reproduction, with paper) ----------
paper_acc = {"mistral-7b": [0.52, 0.66, 0.65], "llama3-8b": [0.38, 0.42, 0.52]}  # Li+25 App. Tab. 30-32, T=1.2, top-p=.95
qs = [0.0, 0.2, 0.35]
fig, ax = plt.subplots(figsize=(3.25, 2.45))
for m in ORDER:
    acc = [boot(d[(d.model == m) & (d.condition == f"R3_q{q:.2f}")].accepted.astype(float)) for q in qs]
    mu = np.array([a[0] for a in acc]); lo = np.array([a[1] for a in acc]); hi = np.array([a[2] for a in acc])
    big = m in paper_acc
    ax.fill_between(qs, lo, hi, color=COL[m], alpha=0.12 if big else 0.07, lw=0)
    ax.plot(qs, mu, marker=MARK[m], color=COL[m], lw=1.6 if big else 1.0, ms=4,
            ls="-" if big else (0, (3, 1.5)), label=NAME[m])
    if big:
        ax.plot(qs, paper_acc[m], marker=MARK[m], mfc="white", mec=COL[m], color=COL[m], lw=0.8,
                ls=":", ms=4)
ax.plot([], [], color="#888888", ls=":", marker="o", mfc="white", mec="#888888", ms=4, lw=0.8,
        label="paper (T=1.2, p=.95)")
ax.set_xticks(qs); ax.set_xlabel("top-$q$"); ax.set_ylabel("Acceptance rate")
ax.set_ylim(0, 1); ax.set_xlim(-0.02, 0.37); ax.grid(axis="y")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3, frameon=False, handlelength=1.8,
          columnspacing=0.8)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(args.out, "topq_acceptance.pdf")); plt.close(fig)

# ---------- Fig 3: bit distributions for all models and q ----------
fig, axes = plt.subplots(1, 5, figsize=(6.75, 1.95), sharey=True)
for ax, m in zip(axes, ORDER):
    data = [d[(d.model == m) & (d.condition == f"R3_q{q:.2f}")].bits.clip(upper=139).values for q in qs]
    ax.axhline(49, color=TXT2, lw=0.6, ls="--")
    ax.axhline(59.4, color="#999999", lw=0.6, ls=":")
    bp = ax.boxplot(data, positions=range(3), widths=0.55, patch_artist=True, showfliers=True,
                    medianprops=dict(color="black", lw=1),
                    flierprops=dict(marker=".", ms=2.5, mec=COL[m], mfc=COL[m], alpha=0.6),
                    whiskerprops=dict(color=TXT2, lw=0.7), capprops=dict(color=TXT2, lw=0.7))
    for b in bp["boxes"]:
        b.set(facecolor=COL[m], alpha=0.35, edgecolor=COL[m], lw=0.8)
    n_cut = [int((d[(d.model == m) & (d.condition == f"R3_q{q:.2f}")].bits > 139).sum()) for q in qs]
    for i, n in enumerate(n_cut):
        if n:
            ax.text(i, 141, f"+{n}", ha="center", va="bottom", fontsize=6, color=TXT2)
    ax.set_xticks(range(3)); ax.set_xticklabels(["0", ".20", ".35"])
    ax.set_title(NAME[m]); ax.set_xlabel("top-$q$"); ax.grid(axis="y")
axes[0].set_ylabel("Self-information (bits)"); axes[0].set_ylim(0, 150)
axes[4].text(1.0, 64, "uniform 4-word", fontsize=5.8, color="#888888", ha="center", va="bottom")
fig.tight_layout(pad=0.3, w_pad=0.4); fig.savefig(os.path.join(args.out, "topq_bits.pdf")); plt.close(fig)

# ---------- Fig 4: outcome breakdown at q=0.35 ----------
cats = [("accepted", "Accepted", "#257de0"), ("filter:low_bits", "Too few bits", "#bdbdbd"),
        ("filter:non_dictionary", "Non-dictionary", "#f2a600"), ("filter:too_many_words", ">8 words", "#ee7fac"),
        ("decode:", "Decode failure", "#ec4647")]
sub = d[d.condition == "R3_q0.35"]
fig, ax = plt.subplots(figsize=(3.25, 1.75))
for y, m in enumerate(ORDER[::-1]):
    s = sub[sub.model == m].outcome
    left = 0
    for key, lab, col in cats:
        v = (s.str.startswith(key)).mean() if key.endswith(":") else (s == key).mean()
        ax.barh(y, v, left=left, color=col, edgecolor="white", lw=1, height=0.62,
                label=lab if y == 0 else None)
        if v >= 0.07:
            ax.text(left + v / 2, y, f"{100*v:.0f}", ha="center", va="center", fontsize=6.2,
                    color="white" if key in ("accepted", "decode:") else "black")
        left += v
ax.set_yticks(range(5)); ax.set_yticklabels([NAME[m] for m in ORDER[::-1]])
ax.set_xlim(0, 1); ax.set_xlabel("Share of 128 outputs at $q$=0.35")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.42, 1.0), frameon=False, handlelength=1,
          columnspacing=0.8)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(args.out, "outcomes.pdf")); plt.close(fig)

# ---------- Fig 5: efficiency ----------
fig, ax = plt.subplots(figsize=(3.25, 1.9))
for m in ORDER:
    s = sub[sub.model == m]
    apm = 60 * s.accepted.sum() / s.cond_seconds.iloc[0]
    mem = s.peak_gpu_gib.max()
    ax.scatter(mem, apm, s=38, marker=MARK[m], color=COL[m], edgecolor="white", lw=0.8, zorder=3)
    dx, dy, ha = {"llama3.2-1b": (0.6, -40, "left"), "llama3.2-3b": (0.6, 15, "left"),
                  "mistral-7b": (-0.6, 45, "right"), "llama3-8b": (0.0, -55, "center"),
                  "qwen2.5-3b": (0.6, 0, "left")}[m]
    ax.annotate(f"{NAME[m]} ({100*s.accepted.mean():.0f}% acc.)", (mem, apm), xytext=(mem + dx, apm + dy),
                fontsize=6.3, va="center", ha=ha)
ax.set_xlabel("Peak GPU memory (GiB)")
ax.set_ylabel("Accepted phrases / min")
ax.set_xlim(0, 21); ax.set_ylim(0, 430); ax.grid(True)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(args.out, "efficiency.pdf")); plt.close(fig)
print("figures written to", args.out)


# ---------- Fig 6: where the bits are -- mean bits by word position ----------
import glob, json
def word_bits(rec):
    wb = []
    toks = rec["id_tok_bits"][:-1]  # last token is EOS / end token
    for k, (tid, piece, b) in enumerate(toks):
        if k == 0 or piece.startswith(("▁", "Ġ")) or not wb:
            wb.append(max(b, 0.0))
        else:
            wb[-1] += max(b, 0.0)
    return wb

fig, axes = plt.subplots(1, 2, figsize=(3.25, 1.9), sharey=True)
for ax, q in zip(axes, [0.0, 0.35]):
    ax.axhline(14.85, color="#999999", ls=":", lw=0.7)
    for m in ORDER:
        fn = os.path.join(args.results, f"{m}__R3_q{q:.2f}__full.jsonl")
        recs = [json.loads(l) for l in open(fn)]
        pos = [[] for _ in range(6)]
        for r in recs:
            if r["finish_reason"] != "eos":
                continue
            for i, b in enumerate(word_bits(r)[:6]):
                pos[i].append(b)
        ax.plot(range(1, 7), [np.mean(p) for p in pos], marker=MARK[m], color=COL[m], ms=3, lw=1.1,
                label=NAME[m])
    ax.set_title(f"$q$ = {q:g}"); ax.set_xticks(range(1, 7)); ax.set_xlabel("Word position")
    ax.grid(axis="y"); ax.set_ylim(0, 16.5)
axes[0].set_ylabel("Mean bits per word")
axes[1].text(6.2, 15.2, "uniform", fontsize=5.8, color="#888888", ha="right")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
           bbox_to_anchor=(0.5, -0.02), columnspacing=0.8, handlelength=1.5)
fig.tight_layout(pad=0.3, rect=(0, 0.17, 1, 1))
fig.savefig(os.path.join(args.out, "bits_by_position.pdf")); plt.close(fig)

# ---------- Fig 7: security after filtering ----------
fig, ax = plt.subplots(figsize=(3.25, 2.0))
ax.axhline(47, color=TXT2, lw=0.6, ls="--")
ax.text(0.30, 47.4, "47-bit target", fontsize=6, color=TXT2, ha="right", va="bottom")
for m in ORDER:
    xs, ys = [], []
    for q in qs:
        s = d[(d.model == m) & (d.condition == f"R3_q{q:.2f}")]
        a = s.accepted.mean()
        acc = s[s.accepted.astype(bool)]
        xs.append(a); ys.append(np.median(acc.bits - np.log2(1 / a)))
    ax.plot(xs, ys, marker=MARK[m], color=COL[m], ms=4, lw=1, label=NAME[m])
    ax.annotate("", xy=(xs[-1], ys[-1]), xytext=(xs[-2], ys[-2]),
                arrowprops=dict(arrowstyle="-|>", color=COL[m], lw=1, mutation_scale=7))
ax.set_xlabel("Acceptance rate $a$  (points: $q$ = 0, .20, .35)")
ax.set_ylabel("Median $I-\\log_2(1/a)$\nof accepted (bits)")
ax.set_xlim(0, 1); ax.set_ylim(42, 74); ax.grid(True)
ax.legend(loc="lower right", frameon=False, ncol=1, handlelength=1.5, fontsize=6.2, borderaxespad=0.2)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(args.out, "security_after_filter.pdf")); plt.close(fig)
print("extra figures written")
