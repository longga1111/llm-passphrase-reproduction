#!/usr/bin/env python3
"""Build the Kaggle notebook `passphrase_reproduction.ipynb`.

Reproduces Li et al. (Findings of NAACL 2025), "LLM-Generated Passphrases That Are Secure
and Easy to Remember", and extends it to three sub-4B models. Every experiment, metric,
figure and the manual-audit export run from the generated notebook.

Usage
-----
    python build_nb.py                        # same settings as our final run (full, 128 samples)
    python build_nb.py --mode pilot           # 32 samples per condition
    python build_nb.py --no-smoke             # skip the 4-sample smoke test (recommended for the commit run)
    python build_nb.py --models llama3.2-1b qwen2.5-3b      # split the work across Kaggle sessions
    python build_nb.py --previous-results /kaggle/input/part1/results
    python build_nb.py --no-constrain-vocab   # no red list, as in the paper's Section 5
    python build_nb.py -o my_notebook.ipynb

Only the Python standard library is needed to run this script.
Upload the output to Kaggle (File -> Import Notebook), set Accelerator = GPU T4 x2,
Internet = On, and add an HF_TOKEN secret with access to the Llama 3 / 3.2 models.
"""
import argparse
import json
import re
from pathlib import Path

ALL_MODELS = ["llama3.2-1b", "qwen2.5-3b", "llama3.2-3b", "mistral-7b", "llama3-8b"]


def md(src):
    return ("markdown", src[1:] if src.startswith("\n") else src)


def code(src):
    return ("code", src[1:] if src.startswith("\n") else src)


CELLS = [
# ---- cell 0 ----
md(r'''
# Reproducing Secure Passphrase Generation & Testing Small Language Models

**Tuan Minh Duong, Duc Long Nguyen** — reproduction and extension of Li et al., *LLM-Generated Passphrases That Are Secure and Easy to Remember* (Findings of NAACL 2025).

This notebook carries out the proposal from start to finish:

| Part | What runs | Models |
|---|---|---|
| **R1 Prompting** | direct instruction vs. the paper's few-shot template | Mistral-7B-Instruct-v0.2, Llama-3-8B-Instruct |
| **R2 Exemplars** | low- vs. high-entropy in-context demonstrations | same |
| **R3 Top-q** | q ∈ {0, 0.20, 0.35}, T = 1.2, top-p = 0.95 | same |
| **X1 Extension** | same few-shot template × same 3 q values | Llama-3.2-1B/3B-Instruct, Qwen2.5-3B-Instruct |
| **Baseline** | uniform independent dictionary-word sampler | — |

**Metrics:** sequence self-information $I(w_{1:n}) = -\sum_i \log_2 P(w_i\mid w_{<i}, c)$ under the *actual post-processing* sampling distribution; median/mean bits; fractions ≥ 47 and ≥ 49 bits; ≤ 8 words; dictionary validity; joint acceptance; duplicate rate; runtime per accepted output; peak GPU memory, all with bootstrap 95% CIs.

### Kaggle setup
1. **Settings → Accelerator → GPU T4 x2**, **Internet → On**.
2. **Add-ons → Secrets**: add `HF_TOKEN` (a Hugging Face token whose account has accepted the Meta Llama 3 and Llama 3.2 licences).
3. Run the pilot first (`RUN_MODE = "pilot"`, 32 samples/condition), check throughput, then switch to `"full"` (128).
4. Results are saved after every condition to `/kaggle/working/results/`, so a run that stops resumes where it left off. To split work across sessions, edit `MODELS_TO_RUN`, then save the notebook output as a Dataset and attach it to the next session (see `PREVIOUS_RESULTS_DIR`).

### Fidelity to the authors' code (`JieSLi/LLM-passphrase`)
These parts are ported directly from the authors' code:

| Part | Source in the original repo |
|---|---|
| Instruction and exemplars: base = `--in_prompt 6`, direct = `0`, low-entropy = `206`, high-entropy = `306` | `prompt_manager.py` |
| Top-q (`bot_q`) and top-p truncation, entropy from the renormalised distribution | `pw_utils.pw_sample_top_p` |
| Red list (block tokens) and end-token list (`\n ! . ?` → EOS, with the end-token step's entropy = −log₂ Σ p(end tokens)) | `main_create_red_list.py`, `pw_utils` |
| Order: red list on logits → softmax(logits/T) → top-q and top-p → renormalise → sample. NaN rows → EOS. 50 tokens max. Sample entropy includes the EOS step. | `main_sample.py` |

**Deviations (report these):**
1. KV-cache decoding instead of re-running the whole sequence every step. This is mathematically the same but changes numerics slightly.
2. Softmax and truncation are done in fp32. The original does them in the model's dtype.
3. Llama-3-8B runs in fp16 here, because the T4 has no fast bf16. The original used bf16.
4. Added special tokens outside `tokenizer.vocab_size` (other than EOS) are also blocked. The original loop never visits them. Their probability is close to zero.
5. A documented NLTK/WordNet lexicon is used for the dictionary check, because the repo does not include one.
6. The extension models (Llama-3.2, Qwen2.5) get red lists built with the same rules, stripping `Ġ` the way the original does for Llama-3.'''),
# ---- cell 1 ----
md(r'''
## 0. Environment'''),
# ---- cell 2 ----
code(r'''
import os, sys, re, json, math, time, random, hashlib, gc, subprocess
DEBUG_CUDA = False                       # True -> synchronous CUDA errors with exact line numbers (slower)
if DEBUG_CUDA:
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__)
print("CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  cuda:{i} {p.name} {p.total_memory/2**30:.1f} GiB")'''),
# ---- cell 3 ----
md(r'''
## 1. Configuration'''),
# ---- cell 4 ----
code(r'''
RUN_MODE = "full"            # "pilot" (32 samples/condition) or "full" (128)
N_SAMPLES = {"pilot": 32, "full": 128}[RUN_MODE]
BATCH_SIZE = 32               # samples generated in parallel per forward pass
MAX_NEW_TOKENS = 50           # original: max_num_toks=50; hitting it without EOS is logged as a decoding failure
BASE_SEED = 100               # original default --sd 100

# Precision. The T4 has no fast bf16, so use fp16. 7-8B fp16 models are split across both
# T4s with device_map="auto" (pipeline-style model parallelism). Set LOAD_4BIT=True to use
# bitsandbytes NF4 instead. Precision is logged on every record because it changes token probabilities.
DTYPE = torch.float16
LOAD_4BIT_FOR_LARGE = False

# Decoding order, as in the original main_sample.py / pw_utils.py
DECODING_ORDER = ("red_list_logits", "softmax_T", "top_q_then_top_p(mask from pre-q cumsum)", "renorm", "end_tokens->EOS")
# Original flags --red_list --end_token_ids. The paper says the restriction is NOT applied in its Sec. 5
# experiments. Set to False to reproduce those exactly; keep True for passphrase-style outputs.
CONSTRAIN_VOCAB = True

# Acceptance criteria
FILTER_BITS = 49.0            # filter target, so outputs still clear 47 bits after the rejection correction
REPORT_BITS = (47.0, 49.0)
MAX_WORDS = 8

MODELS = {
    # key: (hf_id, group, is_large, token prefix stripped when building the red list)
    "mistral-7b":  ("mistralai/Mistral-7B-Instruct-v0.2",   "reproduction", True,  "▁"),
    "llama3-8b":   ("meta-llama/Meta-Llama-3-8B-Instruct",  "reproduction", True,  "Ġ"),
    "llama3.2-1b": ("meta-llama/Llama-3.2-1B-Instruct",     "extension",    False, "Ġ"),
    "llama3.2-3b": ("meta-llama/Llama-3.2-3B-Instruct",     "extension",    False, "Ġ"),
    "qwen2.5-3b":  ("Qwen/Qwen2.5-3B-Instruct",             "extension",    False, "Ġ"),
}
# Kaggle sessions are capped at ~12 h. Comment out models here to split the runs across sessions.
MODELS_TO_RUN = ["llama3.2-1b", "qwen2.5-3b", "llama3.2-3b", "mistral-7b", "llama3-8b"]

OUT_DIR = Path("/kaggle/working/results") if Path("/kaggle/working").exists() else Path("./results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIOUS_RESULTS_DIR = None   # e.g. "/kaggle/input/passphrase-results-part1/results"
if PREVIOUS_RESULTS_DIR and Path(PREVIOUS_RESULTS_DIR).exists():
    import shutil
    for f in Path(PREVIOUS_RESULTS_DIR).glob("*.jsonl"):
        if not (OUT_DIR / f.name).exists():
            shutil.copy(f, OUT_DIR / f.name)
    print("copied previous results:", sorted(p.name for p in OUT_DIR.glob('*.jsonl')))
print("RUN_MODE", RUN_MODE, "| N_SAMPLES", N_SAMPLES, "| out:", OUT_DIR)'''),
# ---- cell 5 ----
md(r'''
### Experimental conditions
Prompting and exemplar ablations use one fixed baseline decoding setting (T = 1.0, top-p = 1.0, q = 0, matching the paper's Table 9 setting). This avoids running the full grid of every parameter combination. Prompt ids in the original repo: direct = `0`, base = `6`, low = `206`, high = `306`.'''),
# ---- cell 6 ----
code(r'''
@dataclass(frozen=True)
class Condition:
    name: str
    prompt: str          # "direct" | "fewshot_base" | "fewshot_low" | "fewshot_high"
    temperature: float
    top_p: float
    top_q: float
    experiment: str

BASELINE = dict(temperature=1.0, top_p=1.0, top_q=0.0)
REPRO_CONDITIONS = [
    Condition("R1_direct",       "direct",       **BASELINE, experiment="R1_prompting"),
    Condition("R1_fewshot_base", "fewshot_base", **BASELINE, experiment="R1_prompting"),   # shared with R2
    Condition("R2_fewshot_low",  "fewshot_low",  **BASELINE, experiment="R2_exemplars"),
    Condition("R2_fewshot_high", "fewshot_high", **BASELINE, experiment="R2_exemplars"),
] + [
    Condition(f"R3_q{q:.2f}", "fewshot_base", 1.2, 0.95, q, experiment="R3_topq") for q in (0.0, 0.20, 0.35)
]
EXT_CONDITIONS = [c for c in REPRO_CONDITIONS if c.experiment == "R3_topq"]   # 3 x 3 x 128 = 1,152

def conditions_for(model_key):
    return REPRO_CONDITIONS if MODELS[model_key][1] == "reproduction" else EXT_CONDITIONS

for c in REPRO_CONDITIONS: print(c)'''),
# ---- cell 7 ----
md(r'''
## 2. Hugging Face authentication (Kaggle Secrets)'''),
# ---- cell 8 ----
code(r'''
from huggingface_hub import login
HF_TOKEN = os.environ.get("HF_TOKEN")
try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
except Exception as e:
    print("Kaggle secret not available:", type(e).__name__)
if HF_TOKEN:
    login(token=HF_TOKEN, add_to_git_credential=False)
    print("Logged in to Hugging Face.")
else:
    print("WARNING: no HF_TOKEN; gated Llama models will fail to download.")'''),
# ---- cell 9 ----
md(r'''
## 3. English-word lexicon (dictionary validity)
A word is valid if it, or a WordNet lemma of it, is in **NLTK `words` ∪ WordNet lemma names**. Hyphenated parts are checked one at a time; possessive `'s` is stripped; a small set of common contractions is allowed. This lexicon is documented and reproducible. The paper does not name its dictionary, so this is a deviation to report.'''),
# ---- cell 10 ----
code(r'''
import nltk
for pkg in ["words", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)
from nltk.corpus import words as nltk_words, wordnet as wn
from nltk.stem import WordNetLemmatizer

LEXICON = {w.lower() for w in nltk_words.words() if w.isalpha()}
LEXICON |= {l.lower() for l in wn.all_lemma_names() if l.isalpha()}
CONTRACTIONS = {"don't","won't","can't","isn't","aren't","wasn't","weren't","doesn't","didn't","i'm","it's",
                "you're","we're","they're","i've","we've","they've","i'll","you'll","we'll","she's","he's","let's"}
_lem = WordNetLemmatizer()
print("lexicon size:", len(LEXICON))

def word_is_valid(tok: str) -> bool:
    t = tok.lower().strip("-'")
    if not t:
        return False
    if t in CONTRACTIONS:
        return True
    for part in t.split("-"):
        part = re.sub(r"('s|s')$", "", part)
        if not part.isalpha() or not part.isascii():
            return False
        if part in LEXICON:
            continue
        if any(_lem.lemmatize(part, pos) in LEXICON for pos in "nvar"):
            continue
        return False
    return True

def check_text(text: str) -> Dict:
    ws = text.split()
    invalid = [w for w in ws if not word_is_valid(w)]
    return dict(n_words=len(ws), dict_valid=(len(ws) > 0 and not invalid), invalid_words=invalid)

for s in ["Multiple erasers banish innovation sparks", "Courteous yeti plays quiet prodigy", "Zorbled flimx quarks", "well-known dog's bone"]:
    print(s, "->", check_text(s))'''),
# ---- cell 11 ----
md(r'''
## 4. Prompts (verbatim from the original `prompt_manager.py`)
The template is a run of user/assistant turns (instruction → example), ending with one final instruction for the model to answer. `--in_prompt k` keeps the first *k* exemplars of a list.'''),
# ---- cell 12 ----
code(r'''
INSTRUCTION = "Give the summary of a story in six or fewer words."

EXEMPLAR_SETS = {
    # in_prompt 1-15 (base). The paper's base prompt is in_prompt=6, i.e. the first six of these.
    "base": ["Multiple erasers banish innovation sparks", "Hassled celebrity resists spaceship visit",
             "fabulous doctor maintained patient dreams", "television shoot overflows fruit boat capacity",
             "Pavlov patronizes papaya pyramid king", "courteous yeti plays quiet prodigy",
             "Intelligent kitten programming laughter skyrocket", "Aspiring scientists fight galactic ruin",
             "Musician devil uses love potion for gain", " High school alumni decipher terror notes",
             "The doctor and her patient find true happiness", "Corporate leaders make marketplace thrive",
             "Neglected dance competition faces financial woes", "Five tiny creatures battle mushroom menace",
             "Paranoid robot battle leaves town smoldering"],
    # in_prompt 10x (random words)
    "rand": ["central violate given super common former", "steel effort sense prayer wander friend",
             "driver middle letter anyway because clock", "involve sustain crazy father heavily crazy",
             "adapt unknown meaning expert except victim", "check impose plate support defend yours",
             "shall client shortly federal morning drink"],
    # in_prompt 20x (low entropy)
    "low": ["A knight errant defeats wicked witch", "Lost astronaut finds cozy cave dwelling",
            "Hero saves city from villainous plot", "Time traveler finds childhood innocence lost",
            "Charming creature cleans up kitchen mess", "Simpleton scientist struggles with quantum soup"],
    # in_prompt 30x (high entropy)
    "high": ["intelligent fox guards sharp weapon secrets", "core chef uncorks creative cooking show",
             "Lost football finds unsuspecting totem lord", "Kite rebels against mean classroom flowers",
             "Freaked fish illuminate aquatic landscape diorama", "rising steam belches colossal digital troll"],
}

# prompt kind -> (exemplar set, number of exemplars, original --in_prompt id)
PROMPT_KINDS = {
    "direct":       ("base", 0, "0"),
    "fewshot_base": ("base", 6, "6"),
    "fewshot_low":  ("low",  6, "206"),
    "fewshot_high": ("high", 6, "306"),
    "fewshot_rand": ("rand", 6, "106"),   # optional, not in the main conditions
}

def build_messages(prompt_kind: str) -> List[Dict]:
    set_name, k, _ = PROMPT_KINDS[prompt_kind]
    msgs = []
    for ex in EXEMPLAR_SETS[set_name][:k]:
        msgs += [{"role": "user", "content": INSTRUCTION}, {"role": "assistant", "content": ex}]
    msgs.append({"role": "user", "content": INSTRUCTION})
    return msgs

for k in PROMPT_KINDS:
    m = build_messages(k)
    print(f"{k:13s} turns={len(m):2d}  exemplars={[x['content'] for x in m if x['role']=='assistant'][:2]}...")'''),
# ---- cell 13 ----
md(r'''
## 5. Truncation and sampling (port of `pw_utils.pw_sample_top_p`)
On probabilities sorted in descending order, with cumulative sum $C_j$:
* **top-q (`bot_q`)**: tokens with $C_j < q$ are zeroed entirely. The token where $C_j$ first reaches $q$ loses the remaining $q-\sum_{C_j<q}p_j$. Exactly $q$ of mass is removed from the top. This reproduces the paper's example 0.88 → 0.83 at q = 0.05.
* **top-p**: tokens with $C_j - p_j > p$ are zeroed. The mask uses the cumulative sum from *before* top-q, as in the original.
* Renormalise, sample, and record $-\log_2 p$ under the renormalised distribution.
* **End tokens** (`\n ! . ?`): if one is sampled, it becomes EOS and that step's entropy is $-\log_2\sum_{e\in\text{end}} p_e$, as in the original. EOS's own mass is *not* added in, again as in the original.'''),
# ---- cell 14 ----
code(r'''
def truncate_sorted(probs_sort: torch.Tensor, q: float, p: float) -> torch.Tensor:
    # probs_sort: [B, V] sorted descending. Returns unnormalised truncated probs (same order).
    probs_sort = probs_sort.clone()
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    p_mask = probs_sum - probs_sort > p
    if q > 0.0:
        l_mask = probs_sum < q
        ind = (probs_sum >= q).int().argmax(dim=-1, keepdim=True)
        ind_diff = q - torch.sum(probs_sort * l_mask, dim=-1, keepdim=True)
        probs_sort.scatter_add_(-1, ind, -ind_diff)
        probs_sort[l_mask] = 0.0
    probs_sort[p_mask] = 0.0
    # Floating-point guard: the subtraction above can leave a tiny negative (~-1e-8) at index `ind`,
    # which crashes torch.multinomial with a CUDA device-side assert. Mathematically this value is >= 0.
    return probs_sort.clamp_min_(0.0)

def sample_step(logits, cond, ctx, gen):
    # logits [B,V] fp32 -> (next_tok [B], bits [B]), as in main_sample.generate_toks + pw_sample_top_p
    if CONSTRAIN_VOCAB:
        logits = logits.masked_fill(ctx["red"], float("-inf"))
    probs = torch.softmax(logits / cond.temperature, dim=-1)
    nan_rows = torch.isnan(probs).any(-1)
    if nan_rows.any():
        probs[nan_rows] = 0.0
        probs[nan_rows, ctx["eos"]] = 1.0
    probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
    ps = truncate_sorted(probs_sort, cond.top_q, cond.top_p)
    tot = ps.sum(-1, keepdim=True)
    bad = ~(torch.isfinite(tot) & (tot > 0)).squeeze(-1)
    if bad.any():                        # degenerate row: fall back to the single most likely token
        ps[bad] = 0.0; ps[bad, 0] = 1.0; tot = ps.sum(-1, keepdim=True)
        ctx["n_degenerate"] = ctx.get("n_degenerate", 0) + int(bad.sum())
    ps = ps / tot
    j = torch.multinomial(ps, 1, generator=gen)
    bits = -torch.log2(ps.gather(-1, j)).squeeze(-1)
    tok = probs_idx.gather(-1, j).squeeze(-1)
    if CONSTRAIN_VOCAB:
        is_end = ctx["end"][tok]
        if is_end.any():
            end_mass = (ps * ctx["end"][probs_idx]).sum(-1)
            bits = torch.where(is_end, -torch.log2(end_mass), bits)
            tok = torch.where(is_end, torch.full_like(tok, ctx["eos"]), tok)
    return tok, bits

# --- unit tests ---
_o = truncate_sorted(torch.tensor([[0.88] + [0.01] * 12], dtype=torch.float64), 0.05, 1.0)
assert abs(_o[0, 0].item() - 0.83) < 1e-9 and torch.allclose(_o[0, 1:], torch.full((12,), 0.01, dtype=torch.float64))
_o = truncate_sorted(torch.tensor([[0.5, 0.4, 0.1]], dtype=torch.float64), 0.6, 1.0)   # 0.5 zeroed, 0.4 -> 0.3
assert torch.allclose(_o, torch.tensor([[0.0, 0.3, 0.1]], dtype=torch.float64)), _o
_o = truncate_sorted(torch.tensor([[0.6, 0.3, 0.1]]), 0.0, 0.8)
assert torch.allclose(_o, torch.tensor([[0.6, 0.3, 0.0]])), _o
_g = torch.Generator().manual_seed(0)
for _ in range(200):
    _p = torch.distributions.Dirichlet(torch.full((5000,), 0.05)).sample((8,)).float()
    _ps, _ = _p.sort(-1, descending=True)
    for _q in (0.2, 0.35):
        _t = truncate_sorted(_ps, _q, 0.95)
        assert (_t >= 0).all() and (_t.sum(-1) > 0).all()
        torch.multinomial(_t / _t.sum(-1, keepdim=True), 1, generator=_g)
print("top-q / top-p unit tests passed")'''),
# ---- cell 15 ----
md(r'''
### Red list and end-token list (port of `main_create_red_list.py`)
Allowed characters: space, `'`, `-`, A–Z, a–z. End characters: `\n ! . ?`. A token is *green* if its piece (with the `▁`/`Ġ` prefix stripped) **or** its `decode()` uses only allowed and end characters. If it also contains an end character, it goes on the end list. Everything else is *red*. EOS is always green.'''),
# ---- cell 16 ----
code(r'''
KEEP_UNIC = [32, 39, 45] + list(range(65, 91)) + list(range(97, 123))
END_UNIC = [10, 33, 46, 63]
ALLOWED_UNIC = set(KEEP_UNIC + END_UNIC)

def build_red_end_lists(tok, strip_char: str, n_rows: int, device):
    eos = tok.eos_token_id
    red = torch.zeros(n_rows, dtype=torch.bool)
    end = torch.zeros(n_rows, dtype=torch.bool)
    for tid in range(tok.vocab_size):
        piece = tok.convert_ids_to_tokens(tid)
        piece = (piece or "").lstrip(strip_char)
        alt = tok.decode([tid], clean_up_tokenization_spaces=False)
        if all(ord(c) in ALLOWED_UNIC for c in piece) or all(ord(c) in ALLOWED_UNIC for c in alt) or tid == eos:
            if (any(ord(c) in END_UNIC for c in piece) or any(ord(c) in END_UNIC for c in alt)) and tid != eos:
                end[tid] = True
        else:
            red[tid] = True
    # Deviation 4: added/special tokens beyond tokenizer.vocab_size (except EOS) are red.
    red[tok.vocab_size:] = True
    if eos is not None and eos < n_rows:
        red[eos] = False; end[eos] = False
    return red.to(device), end.to(device)'''),
# ---- cell 17 ----
md(r'''
## 6. Sampler with exact per-token bits
All `B` samples in a batch share the same prompt (the original also does `input_toks.repeat(bsz, 1)`). KV caching only computes the last position's logits. Finished rows keep sampling until the whole batch is done, and the output is cut at the first EOS, *including* the EOS step's bits, as in `process_out`.'''),
# ---- cell 18 ----
code(r'''
@torch.no_grad()
def _forward_last(model, input_ids, past=None):
    out = model.get_decoder()(input_ids=input_ids, past_key_values=past, use_cache=True)
    logits = model.get_output_embeddings()(out.last_hidden_state[:, -1, :])
    return logits.float(), out.past_key_values

@torch.no_grad()
def sample_batch(model, prompt_ids: torch.Tensor, B: int, cond: Condition, ctx, seed: int):
    dev = model.get_input_embeddings().weight.device
    logits, past = _forward_last(model, prompt_ids.to(dev).repeat(B, 1))
    gen = torch.Generator(device=logits.device).manual_seed(seed)
    eos = ctx["eos"]
    done = torch.zeros(B, dtype=torch.bool, device=logits.device)
    toks, bits = [], []
    for _ in range(MAX_NEW_TOKENS):
        t, b = sample_step(logits, cond, ctx, gen)
        toks.append(t); bits.append(b)
        done |= t == eos
        if done.all():
            break
        logits, past = _forward_last(model, t[:, None].to(dev), past)
    toks = torch.stack(toks, 1).cpu().tolist(); bits = torch.stack(bits, 1).cpu().tolist()
    res = []
    for t, b in zip(toks, bits):
        n = t.index(eos) + 1 if eos in t else len(t)
        res.append(dict(token_ids=t[:n], token_bits=b[:n], finish_reason="eos" if eos in t[:n] else "length"))
    return res

def chat_ids(tok, msgs):
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt")
    if not torch.is_tensor(ids):          # newer transformers may return a BatchEncoding
        ids = ids["input_ids"]
    return ids'''),
# ---- cell 19 ----
md(r'''
## 7. Model loading & experiment runner (with resume)'''),
# ---- cell 20 ----
code(r'''
def load_model(key):
    hf_id, group, is_large, _ = MODELS[key]
    tok = AutoTokenizer.from_pretrained(hf_id)
    kw = dict(device_map="auto", low_cpu_mem_usage=True)
    if is_large and LOAD_4BIT_FOR_LARGE:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=DTYPE)
        precision = "nf4-4bit"
        kw["dtype"] = DTYPE
    else:
        kw["dtype"] = DTYPE              # `torch_dtype` is deprecated in recent transformers
        precision = str(DTYPE).replace("torch.", "")
    if not is_large and torch.cuda.device_count() >= 1:
        kw["device_map"] = {"": 0}            # small models: one GPU, so latency is not inflated by cross-device hops
    model = AutoModelForCausalLM.from_pretrained(hf_id, **kw).eval()
    return tok, model, precision, getattr(model.config, "_commit_hash", None)

def make_ctx(key, tok, model):
    head = model.get_output_embeddings().weight
    red, end = build_red_end_lists(tok, MODELS[key][3], head.shape[0], head.device)
    print(f"[{key}] vocab_rows={head.shape[0]} red={int(red.sum())} end={int(end.sum())} eos={tok.eos_token_id} ({tok.eos_token!r})")
    return dict(red=red, end=end, eos=tok.eos_token_id)

def result_path(model_key, cond):
    return OUT_DIR / f"{model_key}__{cond.name}__{RUN_MODE}.jsonl"

def stable_seed(*parts):
    return (BASE_SEED + int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)) % (2**31)

def _sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()

def run_model(key):
    todo = [c for c in conditions_for(key) if not result_path(key, c).exists()]
    if not todo:
        print(f"[{key}] all conditions done, skipping"); return
    print(f"\n=== {key}: loading {MODELS[key][0]} ===")
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)
    t0 = time.time()
    tok, model, precision, revision = load_model(key)
    print(f"loaded in {time.time()-t0:.0f}s | precision={precision} | revision={revision}")
    ctx = make_ctx(key, tok, model)

    for cond in todo:
        msgs = build_messages(cond.prompt)
        prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompt_ids = chat_ids(tok, msgs)
        records, t_cond = [], time.time()
        for bstart in range(0, N_SAMPLES, BATCH_SIZE):
            B = min(BATCH_SIZE, N_SAMPLES - bstart)
            seed = stable_seed(key, cond.name, RUN_MODE, bstart)
            _sync(); tb = time.time()
            outs = sample_batch(model, prompt_ids, B, cond, ctx, seed)
            _sync(); dt = time.time() - tb
            for j, o in enumerate(outs):
                body = [t for t in o["token_ids"] if t != ctx["eos"]]
                text = tok.decode(body, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                records.append(dict(
                    model=key, hf_id=MODELS[key][0], group=MODELS[key][1], revision=revision, precision=precision,
                    condition=cond.name, experiment=cond.experiment, prompt_kind=cond.prompt,
                    orig_in_prompt=PROMPT_KINDS[cond.prompt][2],
                    temperature=cond.temperature, top_p=cond.top_p, top_q=cond.top_q,
                    constrain_vocab=CONSTRAIN_VOCAB, seed=seed, batch_index=j, run_mode=RUN_MODE,
                    prompt_text=prompt_text if (bstart == 0 and j == 0) else None,
                    text=text, token_ids=o["token_ids"], token_bits=[round(x, 4) for x in o["token_bits"]],
                    id_tok_bits=[(t, tok.convert_ids_to_tokens(t), round(x, 2)) for t, x in zip(o["token_ids"], o["token_bits"])],
                    n_tokens=len(o["token_ids"]), finish_reason=o["finish_reason"],
                    bits=float(sum(o["token_bits"])), batch_seconds=dt, batch_size=B,
                ))
        peak = sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 2**30
        for r in records:
            r["cond_seconds"] = time.time() - t_cond; r["peak_gpu_gib"] = peak
        with open(result_path(key, cond), "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        bits = np.array([r["bits"] for r in records])
        print(f"  {cond.name:18s} {time.time()-t_cond:6.1f}s  mean={bits.mean():5.1f} median={np.median(bits):5.1f} bits  "
              f"e.g. {records[0]['text']!r} | {records[1]['text']!r}")
    del model; gc.collect(); torch.cuda.empty_cache()'''),
# ---- cell 21 ----
md(r'''
## 8. Smoke test
Generates 4 samples from the smallest model to check the full pipeline before the long runs.'''),
# ---- cell 22 ----
code(r'''
SMOKE = True
if SMOKE:
    _tok, _m, _prec, _rev = load_model("llama3.2-1b")
    _ctx = make_ctx("llama3.2-1b", _tok, _m)
    for o in sample_batch(_m, chat_ids(_tok, build_messages("fewshot_base")), 4, EXT_CONDITIONS[-1], _ctx, seed=0):
        txt = _tok.decode([t for t in o["token_ids"] if t != _ctx["eos"]], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        print(f"{sum(o['token_bits']):6.1f} bits  {o['finish_reason']:6s}  {txt!r}")
    del _m; gc.collect(); torch.cuda.empty_cache()'''),
# ---- cell 23 ----
md(r'''
## 9. Run experiments
Small models first, so a timing problem shows up early. After the pilot, look at the per-condition seconds and extrapolate to 128 samples before switching `RUN_MODE` to `"full"`.'''),
# ---- cell 24 ----
code(r'''
for key in MODELS_TO_RUN:
    try:
        run_model(key)
    except torch.cuda.OutOfMemoryError as e:
        print(f"[{key}] OOM: lower BATCH_SIZE or set LOAD_4BIT_FOR_LARGE=True. {e}")
        gc.collect(); torch.cuda.empty_cache()
    except Exception as e:
        print(f"[{key}] FAILED: {type(e).__name__}: {e}")
        if "device-side assert" in str(e) or "CUDA error" in str(e):
            print("The CUDA context is now unusable: restart the kernel (Run > Restart & clear outputs). "
                  "Finished conditions are saved and will be skipped. To debug, set DEBUG_CUDA=True in cell 0.")
            break
        gc.collect(); torch.cuda.empty_cache()'''),
# ---- cell 25 ----
md(r'''
## 10. Uniform dictionary baseline
Words are drawn independently and uniformly from a fixed list of common words, so the entropy is exact: $k\log_2|V|$. This is a transparent baseline for security and for the shape of the distribution. It is **not** a proxy for memorability. The word list is WordNet lemmas that are 3-8 lowercase letters long and also in the NLTK `words` list.'''),
# ---- cell 26 ----
code(r'''
UNIFORM_VOCAB = sorted({w for w in wn.all_lemma_names() if w.isalpha() and w.islower() and 3 <= len(w) <= 8}
                       & {w.lower() for w in nltk_words.words()})
V = len(UNIFORM_VOCAB); bits_per_word = math.log2(V)
k_needed = math.ceil(FILTER_BITS / bits_per_word)
rng = random.Random(BASE_SEED)
uniform_df = pd.DataFrame([dict(model="uniform-dict", group="baseline", condition=f"uniform_k{k_needed}",
                                experiment="baseline", text=" ".join(rng.choice(UNIFORM_VOCAB) for _ in range(k_needed)),
                                bits=k_needed * bits_per_word, finish_reason="eos", n_tokens=k_needed)
                           for _ in range(N_SAMPLES)])
print(f"|V|={V}, {bits_per_word:.2f} bits/word -> {k_needed} words = {k_needed*bits_per_word:.1f} bits")
print(uniform_df.text.head(5).tolist())'''),
# ---- cell 27 ----
md(r'''
## 11. Load results & compute metrics'''),
# ---- cell 28 ----
code(r'''
rows = []
for f in sorted(OUT_DIR.glob(f"*__{RUN_MODE}.jsonl")):
    with open(f) as fh:
        rows += [json.loads(l) for l in fh]
df = pd.DataFrame(rows)
print(len(df), "generations from", df.model.nunique() if len(df) else 0, "models")

def annotate(d):
    d = d.copy()
    chk = d.text.apply(check_text)
    d["n_words"] = chk.apply(lambda c: c["n_words"])
    d["dict_valid"] = chk.apply(lambda c: c["dict_valid"])
    d["le_max_words"] = d.n_words.between(1, MAX_WORDS)
    for t in REPORT_BITS:
        d[f"ge_{int(t)}"] = d.bits >= t
    d["accepted"] = d.le_max_words & d.dict_valid & (d.bits >= FILTER_BITS)
    d["decode_fail"] = d.finish_reason.eq("length")
    d["repetitive"] = d.text.apply(lambda s: len(s.split()) > 1 and len(set(w.lower() for w in s.split())) < len(s.split()))
    d["empty"] = d.text.str.len().eq(0)
    return d

df = annotate(df) if len(df) else df
uniform_df = annotate(uniform_df)
df.head()'''),
# ---- cell 29 ----
code(r'''
def boot_ci(x, stat=np.mean, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0: return (np.nan, np.nan)
    r = np.random.default_rng(seed)
    s = np.array([stat(x[r.integers(0, len(x), len(x))]) for _ in range(n)])
    return tuple(np.percentile(s, [2.5, 97.5]))

def fmt(x, ci, p=1):
    return f"{x:.{p}f} [{ci[0]:.{p}f}, {ci[1]:.{p}f}]"

def summarize(d):
    out = []
    for (m, c), g in d.groupby(["model", "condition"], sort=False):
        a = g.accepted.mean()
        acc_bits = g.bits[g.accepted]
        # Rejection correction (approximate): the accepted distribution is P/a, so I_adj = I - log2(1/a).
        # It assumes a is the true acceptance probability under this exact prompt and decoding setup.
        adj = (acc_bits + math.log2(a)) if a > 0 else pd.Series(dtype=float)
        secs = g.cond_seconds.iloc[0] if "cond_seconds" in g and g.cond_seconds.notna().any() else np.nan
        out.append({
            "model": m, "condition": c, "n": len(g),
            "mean_bits": fmt(g.bits.mean(), boot_ci(g.bits)),
            "median_bits": fmt(g.bits.median(), boot_ci(g.bits, np.median)),
            "≥47": fmt(g.ge_47.mean(), boot_ci(g.ge_47), 2),
            "≥49": fmt(g.ge_49.mean(), boot_ci(g.ge_49), 2),
            "≤8 words": f"{g.le_max_words.mean():.2f}",
            "dict_valid": f"{g.dict_valid.mean():.2f}",
            "accept_rate": fmt(a, boot_ci(g.accepted), 2),
            "median_adj_bits_accepted": f"{adj.median():.1f}" if len(adj) else "—",
            "dup_rate": f"{1 - g.text.str.lower().nunique()/len(g):.2f}",
            "decode_fail": f"{g.decode_fail.mean():.2f}",
            "sec_per_accepted": f"{secs / g.accepted.sum():.2f}" if g.accepted.sum() and secs == secs else "—",
            "peak_gpu_gib": f"{g.peak_gpu_gib.iloc[0]:.1f}" if "peak_gpu_gib" in g else "—",
        })
    return pd.DataFrame(out)

summary = summarize(pd.concat([df, uniform_df], ignore_index=True)) if len(df) else summarize(uniform_df)
pd.set_option("display.max_columns", None, "display.width", 250)
summary'''),
# ---- cell 30 ----
md(r'''
### Reproduction tables (R1–R3)
Compare **directions** with the paper. Reported Mistral-7B results: base 55.1 bits vs. low-entropy 25.8 and high-entropy 53.3 (T = 1, top-p = 1); top-q at T = 1.0, top-p = 0.95 rose from 43.4 → 48.6 → 49.5 bits for q = 0/0.20/0.35. Reported Llama-3-8B results: 32.7 → 37.6 → 41.6. Our R3 uses T = 1.2, so absolute values should be higher. The trend is the target.'''),
# ---- cell 31 ----
code(r'''
if len(df):
    for exp in ["R1_prompting", "R2_exemplars", "R3_topq"]:
        conds = [c.name for c in REPRO_CONDITIONS if c.experiment == exp or (exp == "R2_exemplars" and c.name == "R1_fewshot_base")]
        sub = summary[summary.condition.isin(conds) & summary.model.isin(["mistral-7b", "llama3-8b"])]
        print(f"\n### {exp}"); display(sub)'''),
# ---- cell 32 ----
md(r'''
### Extension (X1): small models vs. 7–8B baselines'''),
# ---- cell 33 ----
code(r'''
if len(df):
    r3 = summary[summary.condition.str.startswith("R3_") | summary.condition.str.startswith("uniform")]
    display(r3.sort_values(["condition", "model"]))'''),
# ---- cell 34 ----
md(r'''
## 12. Figures'''),
# ---- cell 35 ----
code(r'''
import matplotlib.pyplot as plt
FIG_DIR = OUT_DIR / "figures"; FIG_DIR.mkdir(exist_ok=True)
MODEL_ORDER = [m for m in ["llama3.2-1b", "llama3.2-3b", "qwen2.5-3b", "mistral-7b", "llama3-8b"] if len(df) and m in set(df.model)]

if len(df):
    # (a) bits distribution under top-q, per model
    r3 = df[df.experiment == "R3_topq"]
    qs = sorted(r3.top_q.unique())
    fig, axes = plt.subplots(1, len(MODEL_ORDER), figsize=(3.2 * len(MODEL_ORDER), 3.4), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], MODEL_ORDER):
        data = [r3[(r3.model == m) & (r3.top_q == q)].bits.values for q in qs]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(qs) + 1)); ax.set_xticklabels([f"q={q:.2f}" for q in qs])
        for t, ls in zip(REPORT_BITS, [":", "--"]):
            ax.axhline(t, color="gray", ls=ls, lw=1)
        ax.set_title(m, fontsize=10)
    axes[0][0].set_ylabel("self-information (bits)")
    fig.suptitle("Top-q truncation (T=1.2, top-p=0.95); dashed lines = 47/49 bits"); fig.tight_layout()
    fig.savefig(FIG_DIR / "topq_bits.png", dpi=150); plt.show()

    # (b) acceptance rate vs q
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for m in MODEL_ORDER:
        g = r3[r3.model == m].groupby("top_q").accepted
        mu = g.mean(); ci = np.array([boot_ci(v) for _, v in g])
        ax.errorbar(mu.index, mu.values, yerr=[mu.values - ci[:, 0], ci[:, 1] - mu.values], marker="o", capsize=3, label=m)
    ax.set_xlabel("q"); ax.set_ylabel("joint acceptance rate"); ax.legend(fontsize=8); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(FIG_DIR / "topq_acceptance.png", dpi=150); plt.show()

    # (c) efficiency vs. quality at q=0.35
    best = r3[r3.top_q == r3.top_q.max()]
    eff = best.groupby("model").agg(acc=("accepted", "mean"), n_acc=("accepted", "sum"),
                                    secs=("cond_seconds", "first"), mem=("peak_gpu_gib", "first")).reindex(MODEL_ORDER)
    eff["acc_per_min"] = eff.n_acc / (eff.secs / 60)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.scatter(eff.mem, eff.acc_per_min, s=60)
    for m, r in eff.iterrows():
        ax.annotate(m, (r.mem, r.acc_per_min), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xlabel("peak GPU memory (GiB)"); ax.set_ylabel("accepted passphrases / minute")
    ax.set_title(f"Efficiency at q={r3.top_q.max():.2f}"); fig.tight_layout()
    fig.savefig(FIG_DIR / "efficiency.png", dpi=150); plt.show()
    display(eff)'''),
# ---- cell 36 ----
md(r'''
## 13. Failure analysis & manual coherence audit
This separates **decoding failures** (no EOS within the token limit, repetition, empty output) from **filter failures** (too many words, a non-dictionary word, too few bits). It also exports a fixed random subset of each model's outputs for manual coherence labelling.'''),
# ---- cell 37 ----
code(r'''
if len(df):
    def failure_kind(r):
        if r.empty: return "decode:empty"
        if r.decode_fail: return "decode:no_eos"
        if r.repetitive: return "decode:repetition"
        if not r.le_max_words: return "filter:too_many_words"
        if not r.dict_valid: return "filter:non_dictionary"
        if r.bits < FILTER_BITS: return "filter:low_bits"
        return "accepted"
    df["outcome"] = df.apply(failure_kind, axis=1)
    display(pd.crosstab([df.model, df.condition], df.outcome, normalize="index").round(2))

    AUDIT_N = 30
    audit = (df[df.experiment == "R3_topq"]
           .groupby("model")
           .sample(n=AUDIT_N, random_state=BASE_SEED))
    audit = audit[["model", "condition", "text", "bits", "outcome"]].assign(coherent_0_2="", notes="")
    audit = audit.sample(frac=1, random_state=BASE_SEED)          # shuffle so raters cannot tell which model wrote each line
    audit.to_csv(OUT_DIR / "manual_audit.csv", index=False)
    print("wrote", OUT_DIR / "manual_audit.csv", len(audit), "rows")'''),
# ---- cell 38 ----
md(r'''
## 14. Save summary artefacts'''),
# ---- cell 39 ----
code(r'''
summary.to_csv(OUT_DIR / f"summary_{RUN_MODE}.csv", index=False)
if len(df):
    df.drop(columns=["token_ids", "token_bits", "id_tok_bits", "prompt_text"]).to_csv(OUT_DIR / f"generations_flat_{RUN_MODE}.csv", index=False)
meta = dict(run_mode=RUN_MODE, n_samples=N_SAMPLES, batch_size=BATCH_SIZE, max_new_tokens=MAX_NEW_TOKENS,
            decoding_order=DECODING_ORDER, constrain_vocab=CONSTRAIN_VOCAB, filter_bits=FILTER_BITS,
            max_words=MAX_WORDS, instruction=INSTRUCTION, exemplar_sets=EXEMPLAR_SETS, prompt_kinds=PROMPT_KINDS, dtype=str(DTYPE),
            load_4bit_for_large=LOAD_4BIT_FOR_LARGE, lexicon_size=len(LEXICON),
            torch=torch.__version__, transformers=transformers.__version__,
            gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
json.dump(meta, open(OUT_DIR / f"run_meta_{RUN_MODE}.json", "w"), indent=2)
print(sorted(p.name for p in OUT_DIR.iterdir()))'''),
# ---- cell 40 ----
md(r'''
## Notes for the write-up
- **Self-information is not security.** $I(w)$ scores one sample under the model's own sampling distribution. It is not a lower bound on min-entropy and gives no guarantee against an optimal guesser. The 47/49-bit thresholds are illustrative only.
- **Rejection correction.** `median_adj_bits_accepted` uses $I - \log_2(1/a)$. This is approximate: it assumes the measured acceptance rate $a$ is the true acceptance probability for this exact prompt, model revision and decoding setup.
- **Precision.** fp16 on T4 (and NF4 if enabled) can shift token probabilities slightly compared with the paper's setup. Every record logs its precision.
- **Deviations to report:** see the table at the top (KV cache, fp32 truncation, fp16 instead of bf16 for Llama-3, extra special-token red-listing, the NLTK/WordNet lexicon). Also state whether `CONSTRAIN_VOCAB` was on: the paper says its Sec. 5 experiments did not use it.
- **End-token entropy quirk (inherited):** when an end token (`. ! ? \n`) is sampled, the original charges $-\log_2\sum p(\text{end})$ and leaves out EOS's own mass. So the true probability of terminating is slightly *under*-estimated, and the bits are slightly *over*-stated. We keep this for fidelity; it is worth mentioning in the report.'''),
]


def apply_options(src, args):
    """Rewrite the configuration lines that the command-line flags control."""
    def sub(pattern, repl, s):
        new, n = re.subn(pattern, repl, s, count=1, flags=re.M)
        if n != 1:
            raise SystemExit(f"build_nb.py: could not find config line matching {pattern!r}")
        return new

    if 'RUN_MODE = "' in src and "N_SAMPLES =" in src:
        src = sub(r'^RUN_MODE = "\w+"', f'RUN_MODE = "{args.mode}"', src)
        src = sub(r"^CONSTRAIN_VOCAB = \w+", f"CONSTRAIN_VOCAB = {args.constrain_vocab}", src)
        src = sub(r"^MODELS_TO_RUN = \[.*\]", "MODELS_TO_RUN = " + json.dumps(args.models), src)
        prev = "None" if args.previous_results is None else json.dumps(args.previous_results)
        src = sub(r"^PREVIOUS_RESULTS_DIR = \S+", f"PREVIOUS_RESULTS_DIR = {prev}", src)
    if src.startswith("SMOKE = "):
        src = sub(r"^SMOKE = \w+", f"SMOKE = {args.smoke}", src)
    if src.startswith("import os, sys"):
        src = sub(r"^DEBUG_CUDA = \w+", f"DEBUG_CUDA = {args.debug_cuda}", src)
    return src


def build(args):
    cells = []
    for kind, src in CELLS:
        src = apply_options(src, args) if kind == "code" else src
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "kaggle": {"accelerator": "nvidiaTeslaT4", "dataSources": [], "isInternetEnabled": True,
                       "language": "python", "sourceType": "notebook", "isGpuEnabled": True},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", default="passphrase_reproduction.ipynb")
    ap.add_argument("--mode", choices=["pilot", "full"], default="full",
                    help="pilot = 32 samples per condition, full = 128 (default: full)")
    ap.add_argument("--smoke", action=argparse.BooleanOptionalAction, default=True,
                    help="run the 4-sample smoke test on Llama-3.2-1B before the experiments")
    ap.add_argument("--models", nargs="+", choices=ALL_MODELS, default=ALL_MODELS,
                    help="models to run in this session (default: all five)")
    ap.add_argument("--previous-results", default=None,
                    help="results folder from an earlier session to resume from (attached Kaggle dataset)")
    ap.add_argument("--constrain-vocab", action=argparse.BooleanOptionalAction, default=True,
                    help="apply the red list / end-token restriction (default: on)")
    ap.add_argument("--debug-cuda", action=argparse.BooleanOptionalAction, default=False,
                    help="set CUDA_LAUNCH_BLOCKING=1 for exact error lines (slower)")
    args = ap.parse_args()

    nb = build(args)
    Path(args.output).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    n_code = sum(c["cell_type"] == "code" for c in nb["cells"])
    print(f"wrote {args.output}: {len(nb['cells'])} cells ({n_code} code) | mode={args.mode} "
          f"smoke={args.smoke} models={args.models} constrain_vocab={args.constrain_vocab}")


if __name__ == "__main__":
    main()
