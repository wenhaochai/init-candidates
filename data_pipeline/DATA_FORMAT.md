# Data Format and Scored Span Specification

## 1. Split Views

Each split directory (`train/`, `dev/`) contains three aligned views over the same ordered sequence of sessions:

1. **`traces.jsonl.gz`** — One JSON object per trajectory:
   - `id`: Unique trajectory identifier (`"flash/<trajectory_id>"`).
   - `model`: Source agent model (`"DeepSeek-V4-Flash-0731"` on public dev).
   - `dataset`: Upstream HF dataset (`"nvidia/Open-SWE-Traces@v1.1"`).
   - `task_source`: Task benchmark (`"scale-swe"` or `"swe-rebench-v2"`).
   - `instance_id`: Task / pull-request identifier.
   - `repo`, `repo_key`: GitHub `"owner/repo"` and lowercased `"owner_repo"` split key.
   - `language`, `category`, `license`: Repository language, task category, and SPDX license (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`).
   - `resolved`: `1` if the trajectory resolved its issue, `0` otherwise (`dev` contains only `resolved == 1`, at most one trajectory per `(model, instance_id)`).
   - `system`: System prompt string.
   - `tools`: JSON-serialized list of OpenHands tool schemas (`execute_bash`, `str_replace_editor`, `think`, `finish`).
   - `messages`: List of turns `{role: "user" | "assistant" | "tool", content: str, thinking?: str, tool_calls?: [{name: str, arguments: str}]}`.

2. **`sessions.jsonl.gz`** — Metadata fields plus `text`: the complete chat-rendered trajectory string.

3. **`tokens.bin` (`uint32`) and `offsets.npy` (`int64 [N, 2]`)** — Concatenated token IDs under the default 128,256-vocab tokenizer (`BOS = 128000` `<|begin_of_text|>` through `EOS = 128001` `<|end_of_text|>`) and `[start, end)` token slice indices per session.

---

## 2. Chat Rendering Grammar

`data/build_splits.py:render(r)` formats each trajectory as:

```text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{system}<|eot_id|><|start_header_id|>user<|end_header_id|>
{user_content}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
<think>
{thinking}
</think>
{assistant_reply}
<tool_call>
{"name": "{tool_name}", "arguments": {json_arguments}}
</tool_call><|eot_id|><|start_header_id|>tool<|end_header_id|>
<tool_response>{tool_output}</tool_response><|eot_id|>...
```

- If `thinking` or `assistant_reply` is empty on a turn, that block (and its separator newline) is omitted.
- Multiple tool calls in one assistant turn are emitted as consecutive `<tool_call>\n...\n</tool_call>` blocks separated by `\n`.
- Trajectories whose payload text already contains literal control strings (`<|begin_of_text|>`, `<|eot_id|>`, `<tool_call>`, `<tool_response>`, etc.), stray `<think>`/`</think>` tags in assistant payloads, or raw DSML markers are dropped during `build_splits.py`.

---

## 3. Ranked Span Extraction (`AgenticBPB` = `bpb_tool_args`)

`swe_pretrain/score.py` extracts three nested sets of character spans `[start, end)` on each session `text`:

1. **`assistant_spans(text)`**: Matches `<|start_header_id|>assistant<|end_header_id|>\n?(.*?<|eot_id|>)` (`re.S`) and strips at most one leading `<think>.*?</think>\n?` block at the start of the turn. Literal `<think>` strings inside reply prose or tool arguments are **not** stripped.
2. **`tool_call_spans(text, spans)`**: Matches `<tool_call>.*?</tool_call>` (`re.S`) inside `assistant_spans`.
3. **`tool_args_spans(text, tool_spans)`** (**ranked**): Captures group 1 of:
   ```python
   ARGS_RE = re.compile(r'<tool_call>\n\{"name": "[^"]*", "arguments": (.*?)\}\n</tool_call>', re.S)
   ```
   The `<tool_call>` tags, `{"name": "...", "arguments": `, and the closing `}` of the outer call object belong to the call shell and are excluded.

### Token-to-Span Assignment

Given token character spans `offsets[i] = (c_start, c_end)` (from `M.token_offsets(text)` or incremental `decode_offsets`):
- Empty-span tokens (`c_end <= c_start`) are excluded.
- Otherwise, token `i` belongs to a span `[a, b)` iff `a <= c_end - 1 < b` (assigned by its **last character**).
- Multi-byte UTF-8 sequences split across multiple byte-level BPE tokens share the character span `(c_start, c_end)` of that Unicode code point, so all constituent tokens share `c_end - 1` and are included or excluded together.

### Corpus Summary (Public Dev Dataset)

| Metric | `train` | `dev` |
|---|---:|---:|
| Sessions | 48,035 | 495 |
| GitHub repositories | 3,447 | 66 |
| UTF-8 text bytes | 8,344,468,149 | 65,555,631 |
| Default BPE tokens | 2,067,548,737 | 16,191,950 |
| Scored `ARGS_RE` UTF-8 bytes | — | 6,968,299 |
