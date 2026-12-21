"""Check every vendored code file against MANIFEST.tsv (its SHA-256 must equal the recorded one; for status `identical`
that is also the SHA-256 of the file that ran on the cluster), and every family's SHA256SUMS (sha256sum -c).

    python scripts/check_manifest.py
"""
import hashlib
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    os.chdir(ROOT)
    bad, n = [], 0
    for line in open("MANIFEST.tsv"):
        if line.startswith("#") or line.startswith("path\t"):
            continue
        path, want, status, _src, src_sha, _git = line.rstrip("\n").split("\t")
        n += 1
        if not os.path.isfile(path):
            bad.append(f"{path}: missing")
            continue
        got = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if got != want:
            bad.append(f"{path}: sha256 {got[:12]} != MANIFEST {want[:12]}")
        if status == "identical" and want != src_sha:
            bad.append(f"{path}: marked identical but differs from its source")
    for fam in ("gain", "resdesign", "rules", "ladder"):
        r = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=fam, capture_output=True, text=True)
        if r.returncode != 0:
            bad.append(f"{fam}/SHA256SUMS: {r.stdout.strip()} {r.stderr.strip()}")
    for b in bad:
        print("FAIL", b)
    print(f"MANIFEST: {n - sum(1 for b in bad if not b.endswith('SHA256SUMS'))} of {n} files match; "
          f"SHA256SUMS of gain, resdesign, rules, ladder: {'OK' if not any('SHA256SUMS' in b for b in bad) else 'FAIL'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
