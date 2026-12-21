"""Generate the 40 arms <arch>_ls<g>/ from src/: model.py differs from src/model.py only in CONFIG depth_arch and
LS_ATTN (and attnres_blocks=4 in the attnres_block arms); train.py and nanotb_common.py are byte copies of src/ (the judge runs the arm directory, so every arm carries
all three files; copies, not links: the judge refuses hard links). Then the 5 gate arms (GATE_ARMS, TASK_gate.md): model.py
differs from src/model.py in CONFIG depth_arch, CONFIG attn_gate, LS_ATTN and POST_ATTN_INIT. Then write SHA256SUMS
(every arm file and src/*.py).

  python make_arms.py
"""
import hashlib, os, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHS = ("preln", "lns", "deepnorm", "keel", "hc", "mhc", "attnres", "attnres_block")
GAINS = (2.0, 1.0, 0.5, 0.25, 0.125)
A_LINE = '    depth_arch="sandwich",\n'
G_LINE = 'LS_ATTN = 1.0   #'
B_LINE = '    attnres_blocks=8,'
# 12-19 host: at 6 layers 8 blocks give 1 sublayer per block, the same function as attnres (PORT_REPORT 9.1);
# attnres_block arms use 4 blocks of 3 sublayers.
BLOCKS = 4
T_LINE = '    attn_gate="none",'
P_LINE = 'POST_ATTN_INIT = 1.0   #'
# gate arms (name, depth_arch, attn_gate, LS_ATTN, POST_ATTN_INIT); comparison arms: preln_ls1.0, preln_ls0.5 (and
# preln_ls0.25), the qwen3_gain sandwich arms pa1.0 / pa0.25
GATE_ARMS = (("preln_g1_ls1.0", "preln", "g1", 1.0, 1.0),
             ("preln_const_ls1.0", "preln", "const", 1.0, 1.0),
             ("preln_g1_ls0.25", "preln", "g1", 0.25, 1.0),
             ("sandwich_g1_pa1.0", "sandwich", "g1", 1.0, 1.0),
             ("sandwich_g1_pa0.25", "sandwich", "g1", 1.0, 0.25))


def arm_name(arch, g):
    return f"{arch}_ls{g}"


def main():
    src = open(os.path.join(HERE, "src", "model.py")).read()
    assert all(src.count(x) == 1 for x in (A_LINE, G_LINE, B_LINE, T_LINE, P_LINE))
    arms = []
    for arch in ARCHS:
        for g in GAINS:
            name = arm_name(arch, g)
            d = os.path.join(HERE, name)
            os.makedirs(d, exist_ok=True)
            txt = src.replace(A_LINE, f'    depth_arch="{arch}",   # qwen3_resdesign arm {name}\n').replace(G_LINE, f"LS_ATTN = {g}   #")
            if arch == "attnres_block":
                txt = txt.replace(B_LINE, f"    attnres_blocks={BLOCKS},")
            open(os.path.join(d, "model.py"), "w").write(txt)
            for f in ("train.py", "nanotb_common.py"):
                shutil.copyfile(os.path.join(HERE, "src", f), os.path.join(d, f))
            arms.append(name)
    for name, arch, gate, g, pa in GATE_ARMS:
        d = os.path.join(HERE, name)
        os.makedirs(d, exist_ok=True)
        txt = (src.replace(A_LINE, f'    depth_arch="{arch}",   # qwen3_resdesign arm {name}\n')
               .replace(G_LINE, f"LS_ATTN = {g}   #").replace(T_LINE, f'    attn_gate="{gate}",')
               .replace(P_LINE, f"POST_ATTN_INIT = {pa}   #"))
        open(os.path.join(d, "model.py"), "w").write(txt)
        for f in ("train.py", "nanotb_common.py"):
            shutil.copyfile(os.path.join(HERE, "src", f), os.path.join(d, f))
        arms.append(name)
    lines = []
    for name in arms + ["src"]:
        for f in sorted(os.listdir(os.path.join(HERE, name))):
            if f.endswith(".py"):
                p = os.path.join(name, f)
                lines.append(f"{hashlib.sha256(open(os.path.join(HERE, p), 'rb').read()).hexdigest()}  {p}")
    open(os.path.join(HERE, "SHA256SUMS"), "w").write("\n".join(lines) + "\n")
    print(len(arms), "arms,", len(lines), "files in SHA256SUMS")


if __name__ == "__main__":
    main()
