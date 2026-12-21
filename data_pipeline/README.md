# Building SWE-PreTrain Datasets and the 21-Source Training Mix

This directory contains reproducible scripts that build:
1. The **public development dataset** (`train` and `dev`, from `nvidia/Open-SWE-Traces` v1.1 `DeepSeek-V4-Flash-0731`).
2. The **`final` evaluation dataset** (`train`, `dev`, and `heldout`, from `AweAI-Team/Scale-SWE-Distilled-DeepSeek-v4-Pro-High-41k` and `AweAI-Team/Scale-SWE`).
3. The **full 21-source training mix** (`1,756,559` sessions, `255.0 GB` UTF-8 text, `64,650,629,491` default BPE tokens), decontaminated against all three evaluation splits (`dev/dev`, `final/dev`, and `final/heldout`).

---

## 1. Public Development Dataset (`train` + `dev`)

```bash
pip install -e .

# 1. Fetch raw Open-SWE-Traces v1.1 Flash parquet files, tokenizer, and FA3 kernel cache
python data/download_dev.py \
    --raw-dir ./raw_data \
    --tokenizer-dir ./swe_pretrain_data/tokenizer

# 2. Normalize raw OpenHands parquet rows into structured JSONL records
python data/convert.py \
    --source flash \
    --raw-dir ./raw_data \
    --out-dir ./work

# 3. Partition by repository, render chat sessions, and tokenize
python data/build_splits_fast.py \
    --work-dir ./work \
    --tokenizer ./swe_pretrain_data/tokenizer/tokenizer.json \
    --out ./swe_pretrain_data \
    --workers 16
```

`build_splits.py` is the single-pass reference implementation; `build_splits_fast.py` is a multiprocessing drop-in replacement that emits identical records, token buffers, and cumulative offsets.

### Public Development Directory Layout

```text
swe_pretrain_data/
├── tokenizer/
│   ├── tokenizer.json          # 128,256-vocab BPE tokenizer (BOS 128000, EOS 128001)
│   ├── LICENSE                 # Meta Llama 3 Community License
│   └── NOTICE                  # Meta Llama 3 attribution notice
├── train/
│   ├── traces.jsonl.gz         # 48,035 normalized structured trajectories (3,447 repos)
│   ├── sessions.jsonl.gz       # {id, text, ...metadata} rendered in chat format
│   ├── tokens.bin              # uint32 token stream (2,067,548,737 tokens)
│   ├── offsets.npy             # int64 [48035, 2] [start, end) session spans in tokens.bin
│   └── stats.json              # Split summary statistics
├── dev/
│   ├── traces.jsonl.gz         # 495 resolved trajectories (66 disjoint repos, <= 1 per task)
│   ├── sessions.jsonl.gz       # Rendered text scored by swe_pretrain.score / swe_pretrain.judge
│   ├── tokens.bin              # uint32 token stream (16,191,950 tokens)
│   ├── offsets.npy             # int64 [495, 2] [start, end) session spans in tokens.bin
│   └── stats.json              # Split summary statistics
└── dropped.json                # Counts of dropped malformed trajectories
```

---

## 2. Full 21-Source Training Mix and `final` Split

### Overview

Main-line large-scale SWE-PreTrain runs train on a 21-source trajectory corpus (`1,756,559` sessions across `4,964` GitHub repositories plus `631,962` synthetic tool-use and knowledge-agent sessions, totaling `254,967,518,363` UTF-8 text bytes and `64,650,629,491` tokens under the default 128,256-vocab BPE tokenizer). Every source is listed in main-line concatenation order in [`mix_sources.json`](mix_sources.json):

| # | Source | Upstream Dataset (`revision`) | Harness | Model | License | Sessions | UTF-8 Bytes | Default BPE Tokens |
|---:|---|---|---|---|---|---:|---:|---:|
| 1 | `train` | `nvidia/Open-SWE-Traces` (`v1.1`) | `openhands` | `DeepSeek-V4-Flash-0731` | CC-BY-4.0 | 48,035 | 8,344,468,149 | 2,067,548,737 |
| 2 | `a` | `AweAI-Team/Scale-SWE-Distilled-DeepSeek-v4-Pro-High-41k` (`cf6eb618`) + `AweAI-Team/Scale-SWE` | `openhands` | `DeepSeek-V4-Pro-High` | CC-BY-4.0 | 34,803 | 4,881,260,777 | 1,260,739,623 |
| 3 | `b1` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `openhands` | `Qwen3.8-Flash-Next` | CC-BY-4.0 | 72,219 | 14,906,858,507 | 3,758,377,970 |
| 4 | `b2` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `openhands` | `Qwen3.5-122B` | CC-BY-4.0 | 38,841 | 9,447,110,792 | 2,455,561,958 |
| 5 | `b3` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `openhands` | `MiniMax-M2.5` | CC-BY-4.0 | 37,571 | 7,809,391,194 | 2,021,609,351 |
| 6 | `b4` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `openhands` | `Qwen3.8-27B` | CC-BY-4.0 | 24,042 | 7,687,380,989 | 1,969,369,701 |
| 7 | `b5` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `openhands` | `Qwen3.6-27B` | CC-BY-4.0 | 38,181 | 8,996,202,854 | 2,188,818,555 |
| 8 | `c1` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `claude-code` | `Qwen3.8-27B` | CC-BY-4.0 | 33,075 | 8,817,022,220 | 2,224,209,375 |
| 9 | `c2` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `claude-code` | `Qwen3.8-Flash-Next` | CC-BY-4.0 | 96,752 | 16,040,781,542 | 4,007,834,992 |
| 10 | `c3` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `mini-swe-agent` | `Qwen3.6-27B` | CC-BY-4.0 | 92,609 | 11,468,106,837 | 3,073,850,529 |
| 11 | `c4` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `mini-swe-agent` | `Qwen3.8-27B` | CC-BY-4.0 | 104,161 | 26,018,847,260 | 6,912,903,863 |
| 12 | `c5` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `mini-swe-agent` | `Qwen3.8-Flash-Next` | CC-BY-4.0 | 100,051 | 14,948,178,959 | 3,808,028,471 |
| 13 | `c6` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `opencode` | `Qwen3.8-27B` | CC-BY-4.0 | 34,353 | 9,640,126,110 | 2,462,487,605 |
| 14 | `c7` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `opencode` | `Qwen3.8-Flash-Next` | CC-BY-4.0 | 98,519 | 15,377,439,097 | 3,825,854,926 |
| 15 | `c8` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `swe-agent` | `MiniMax-M2.5` | CC-BY-4.0 | 44,362 | 10,602,397,400 | 2,688,175,088 |
| 16 | `c9` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `swe-agent` | `Qwen3.5-122B` | CC-BY-4.0 | 19,936 | 6,409,572,758 | 1,600,154,231 |
| 17 | `c10` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `swe-agent` | `Qwen3.6-27B` | CC-BY-4.0 | 74,727 | 18,773,127,424 | 4,754,353,287 |
| 18 | `c11` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `swe-agent` | `Qwen3.8-27B` | CC-BY-4.0 | 31,700 | 15,512,102,254 | 3,890,169,731 |
| 19 | `c12` | `nvidia/Open-SWE-Traces` (`4fa4c2ae`) | `swe-agent` | `Qwen3.8-Flash-Next` | CC-BY-4.0 | 100,660 | 20,884,376,924 | 5,249,493,704 |
| 20 | `d1` | `nvidia/Nemotron-SFT-Agentic-v4` (`18b60c5a`, `tool_calling`) | `synthetic-tool-calling` | `Qwen3.5-397B-A17B / GLM-5.2` | OpenMDW-1.1 | 547,005 | 10,457,167,605 | 2,810,045,214 |
| 21 | `d2` | `nvidia/Nemotron-SFT-Agentic-v4` (`18b60c5a`, `knowledge_agent`) | `synthetic-knowledge-agent` | `Qwen3.5-397B-A17B / GLM-5.2` | OpenMDW-1.1 | 84,957 | 7,945,598,711 | 1,621,042,580 |
| — | **Total** | **21 sources** | — | — | **CC-BY-4.0 + OpenMDW-1.1** | **1,756,559** | **254,967,518,363** | **64,650,629,491** |

`d1` and `d2` are governed by [`OpenMDW-1.1`](../LICENSES/OpenMDW-1.1.txt) (with persona grounding derived from `nvidia/Nemotron-Personas-USA` under CC BY 4.0); see [`../DATA_LICENSE.md`](../DATA_LICENSE.md) for full license notices.

### `final` Split Construction and Decontamination Rules

1. **`final` split (`train`, `dev`, `heldout`):**
   `convert.py --source both` normalizes `AweAI-Team/Scale-SWE-Distilled-DeepSeek-v4-Pro-High-41k` (`41,057` rows), resolving repository names from matching Flash tasks and `AweAI-Team/Scale-SWE` (`processed_to_upload.jsonl`). `build_splits_fast.py --preset final` drops malformed `<think>`/`DSML`/control rows (`1,642` dropped), excludes every `repo_key` appearing in `DeepSeek-V4-Flash-0731` from eligible evaluation repositories, shuffles the remaining `1,511` sorted `repo_key`s with `Random(0)`, assigns the first `9%` (`136` repos, `743` deduplicated resolved sessions) to `heldout`, the next `3%` (`45` repos, `253` deduplicated resolved sessions) to `dev`, and all remaining repositories (`2,377` repos, `37,612` sessions) to `final/train`.
2. **Evaluation sets decontaminated against:**
   Every extra source (`a`, `b1`–`b5`, `c1`–`c12`, `d1`–`d2`) is decontaminated against the union of all three evaluation splits:
   - `dev/dev` (`495` sessions, `66` repos)
   - `final/dev` (`253` sessions, `45` repos)
   - `final/heldout` (`743` sessions, `136` repos)
3. **Filtering pipeline (`build_extra.py`):**
   - **Repository and task exclusion:** Drops any trajectory whose `repo_key` or `instance_id` matches any of the three evaluation splits; `b1`–`b5` and `c1`–`c12` additionally drop forks or org renames sharing an evaluation repository's bare name.
   - **Malformed turn & chat-control check:** Drops trajectories with stray `<think>`/`</think>` tags, raw DSML markers, or literal chat-control tokens (`<|eot_id|>`, `<tool_call>`, etc.) in message payloads or rendered `<tools>` definitions (`c1`–`c12` and `d1`–`d2` append tool schemas to the system prompt inside `### Tools ... <tools>...</tools>`).
   - **Long-string hash filtering:** Indexes all `>= 64`-character tool-call argument string leaves (64-bit `blake2b`) and `128`-byte / `128`-code-point windows of evaluation assistant `content` and `thinking`. Candidate sessions are dropped on any non-boilerplate match:
     - Source `a`: drops on any exact `>= 64`-char eval argument match, any `128`-UTF-8-byte window shared with an eval tool argument, or any `128`-byte window shared with eval assistant text occurring in `< 5` candidate repositories.
     - Sources `b1`–`b5`: drops unless every matched `128`-code-point window (stride 64) and `>= 64`-char argument leaf appears across `>= 5` distinct candidate repositories in `b1`–`b5`. Unknown resolution codes (`resolved == -1` in `b2` and `b3`) are normalized to `null`.
     - Sources `c1`–`c12` and `d1`–`d2`: exempts hashes that already occur in the public Flash `train` split (`48,035` sessions) as harness/prompt boilerplate, and drops any candidate with a remaining `>= 64`-char argument or stride-1 `128`-code-point double-hash window match.
   - **Post-inspection upstream-overlap removal & metadata strip:** Removes `140` trajectories listed in [`upstream_overlap_drops.json`](upstream_overlap_drops.json) (`8` in `a`, `1` in `b1`, `131` across `c1`–`c12`) whose candidate repositories shared upstream code with an evaluation repository, and writes `{id: "x/" + sha1(old_id)[:16], repo_key, language, resolved, text}`.

### Step-by-Step Mix Build Commands

```bash
# 1. Download all 21 upstream sources (+ Scale-SWE metadata and tokenizer; resumable)
python data/download_mix.py \
    --raw-dir ./raw_data \
    --tokenizer-dir ./swe_pretrain_data/tokenizer

#    (Or download a subset of sources, e.g. --sources train,a,b1,d1)

# 2. Normalize Flash and Pro trajectories
python data/convert.py \
    --source both \
    --raw-dir ./raw_data \
    --out-dir ./work \
    --workers 16

# 3. Build public development splits (train, dev) and final splits (train, dev, heldout)
python data/build_splits_fast.py \
    --preset dev \
    --work-dir ./work \
    --tokenizer ./swe_pretrain_data/tokenizer/tokenizer.json \
    --out ./swe_pretrain_data \
    --workers 16

python data/build_splits_fast.py \
    --preset final \
    --work-dir ./work \
    --tokenizer ./swe_pretrain_data/tokenizer/tokenizer.json \
    --out ./final_data \
    --workers 16

# 4. Build all 20 decontaminated extra sources (a, b1..b5, c1..c12, d1, d2)
python data/build_extra.py \
    --sources extra \
    --raw-dir ./raw_data \
    --dev-dir ./swe_pretrain_data \
    --final-dir ./final_data \
    --out-dir ./extra_sources \
    --work-dir ./work_extra \
    --workers 28

# 5. Assemble the combined 21-source training split (+ manifest.json)
python data/build_mix.py \
    --train-dir ./swe_pretrain_data/train \
    --extra-dir ./extra_sources \
    --out ./swe_pretrain_mix/train \
    --workers 28

#    Pass --tokenize --tokenizer ./swe_pretrain_data/tokenizer/tokenizer.json to also write
#    tokens.bin (258.6 GB uint32) and offsets.npy (28.1 MB int64 [1756559, 2]).
```

### Disk Footprint and Build Time

| Stage | Disk Size | Wall Time | Basis |
|---|---:|---:|---|
| Raw upstream files (`download_mix.py --sources all`) | `124.2 GB` | Network-bound | Measured on local mirror |
| Step 2 (`convert.py --source both`) | `4.1 GB` (`work/`) | `49 s` | Measured (16 CPU workers) |
| Step 3a (`build_splits_fast.py --preset dev`, tokenized) | `12.8 GB` | `7.1 min` (`424 s`) | Measured (16 CPU workers) |
| Step 3b (`build_splits_fast.py --preset final`, tokenized) | `8.6 GB` | `5.2 min` (`310 s`) | Measured (16 CPU workers) |
| Step 4 (`build_extra.py --sources extra`, `sessions.jsonl.gz`) | `67.5 GB` (+ `~70 GB` scratch) | `20.3 min` (`1,217 s`) | Measured across all 20 extra sources (16–28 CPU workers) |
| Step 5 (`build_mix.py --sources all`, untokenized) | `69.7 GB` (`sessions.jsonl.gz`) | `6.0 min` (`357 s`) | Measured across all 21 sources (28 CPU workers) |
| Optional `--tokenize` on all 21 sources (`tokens.bin` + `offsets.npy`) | `258.6 GB` | `~2.9 h` (`~175 min`) | Extrapolated from measured `train,a` tokenization (`210 s` for `1.26B` newly tokenized tokens on 28 CPU workers) |

### Verification and Exactness

Every split and every one of the 21 sources (`dev/train`, `dev/dev`, `final/train`, `final/dev`, `final/heldout`, `a`, `b1`–`b5`, `c1`–`c12`, `d1`, and `d2`) has been rebuilt from raw upstream files and verified against the reference build: all `1,756,559` training sessions and `1,491` evaluation sessions match `100%` in session count, ordered session IDs, metadata fields (`repo_key`, `language`, `resolved`), and per-session UTF-8 `text` SHA-256 digests (`tokens.bin` and `offsets.npy` also verified byte-identical on `dev/train`, `dev/dev`, `final/train`, `final/dev`, and `train + a`).

See [`../docs/DATA_FORMAT.md`](../docs/DATA_FORMAT.md) for the exact record schema, chat template grammar, and `ARGS_RE` scored argument span definition, and [`../DATA_LICENSE.md`](../DATA_LICENSE.md) for upstream license terms.
