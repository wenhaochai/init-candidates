"""Is the overtrain token store complete and current? Exit 0 = every extra subset is tokenized from the CURRENT
sessions.jsonl.gz (size and mtime as recorded) and passes tokenize_extra.accept against the current stats.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tokenize_extra import SRC, OUT, accept
from train_ot import EXTRA

bad = []
tot = {"sessions": 0, "tokens": 0, "bytes": 0}
for s in EXTRA:
    mp = os.path.join(OUT, s, "meta.json")
    if not os.path.exists(mp):
        bad.append(f"{s}: not tokenized"); continue
    m = json.load(open(mp)); st = os.stat(os.path.join(SRC, s, "sessions.jsonl.gz"))
    stats = json.load(open(os.path.join(SRC, s, "stats.json")))
    if (st.st_size, st.st_mtime) != (m["source_size"], m["source_mtime"]):
        bad.append(f"{s}: source changed after tokenization"); continue
    chk = {"sessions": [m["sessions"], stats["sessions"]], "tokens": [m["tokens"], stats["tokens"]],
           "bytes": [m["bytes"], stats["bytes"]]}
    if not accept(chk, stats):
        bad.append(f"{s}: counts {chk} vs stats.json"); continue
    for k in tot: tot[k] += m[k]
    print(f"{s:4s} ok  sessions {m['sessions']:>9,}  tokens {m['tokens']:>15,}  (stats.json {stats['tokens']:,}, removed {stats.get('removed') or 0})")
print("extra total", {k: f"{v:,}" for k, v in tot.items()})
for b in bad: print("NOT READY", b)
sys.exit(1 if bad else 0)
