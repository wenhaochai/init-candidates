"""Check the built data against data_checksums.json (the files the cluster runs read).

    python scripts/verify_data.py dev|full [--slice] [--no-hash]

dev:  DATA_DIR/dev/{train,dev}: stats.json counts, tokens.bin size and SHA-256, offsets.npy SHA-256; tokenizer.json SHA-256.
full: dev, plus DATA_DIR/store/<subset> for the 20 extra subsets: meta.json counts, tokens.bin size, offsets.npy SHA-256.
--slice: a LIMIT test build; print the differences, exit 0. --no-hash: skip the SHA-256 of tokens.bin (8.3 GB for train).
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DATA_DIR", "./data")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("dev", "full"):
        sys.exit(__doc__)
    slice_, nohash = "--slice" in sys.argv, "--no-hash" in sys.argv
    exp = json.load(open(os.path.join(HERE, "..", "data_checksums.json")))
    bad, n = [], 0

    def check(name, got, want):
        nonlocal n
        n += 1
        if got != want:
            bad.append(f"{name}: got {got}, expected {want}")

    for sp in ("train", "dev"):
        d, e = os.path.join(DATA, "dev", sp), exp["dev"][sp]
        st = json.load(open(os.path.join(d, "stats.json")))
        for k, v in e["stats"].items():
            check(f"dev/{sp} stats {k}", st.get(k), v)
        check(f"dev/{sp} tokens.bin bytes", os.path.getsize(os.path.join(d, "tokens.bin")), e["tokens_bin_bytes"])
        check(f"dev/{sp} offsets.npy sha256", sha(os.path.join(d, "offsets.npy")), e["offsets_sha256"])
        if not nohash:
            check(f"dev/{sp} tokens.bin sha256", sha(os.path.join(d, "tokens.bin")), e["tokens_bin_sha256"])
    check("dev/tokenizer/tokenizer.json sha256", sha(os.path.join(DATA, "dev", "tokenizer", "tokenizer.json")),
          exp["dev"]["tokenizer_sha256"])
    if mode == "full":
        for s, e in exp["extra"].items():
            d = os.path.join(DATA, "store", s)
            if not os.path.exists(os.path.join(d, "meta.json")):
                bad.append(f"store/{s}: missing")
                continue
            m = json.load(open(os.path.join(d, "meta.json")))
            for k in ("sessions", "tokens", "bytes"):
                check(f"store/{s} {k}", m[k], e[k])
            check(f"store/{s} tokens.bin bytes", os.path.getsize(os.path.join(d, "tokens.bin")), e["tokens_bin_bytes"])
            check(f"store/{s} offsets.npy sha256", sha(os.path.join(d, "offsets.npy")), e["offsets_sha256"])
    for b in bad:
        print("MISMATCH", b)
    print(f"{n - len(bad)} of {n} checks match" + (" (test slice: mismatches expected)" if slice_ else ""))
    sys.exit(0 if slice_ or not bad else 1)


if __name__ == "__main__":
    main()
