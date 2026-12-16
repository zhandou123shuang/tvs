"""Wrap captions containing math or text macros in \texorpdfstring to avoid hyperref warnings."""
import io
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")
FILES = [os.path.join(ROOT, "ijf-latex", "main.tex")]
FILES += [os.path.join(ROOT, "ijf-latex", "tables", f) for f in os.listdir(os.path.join(ROOT, "ijf-latex", "tables")) if f.endswith(".tex")]

REPS = [
    (r"$\log_{10}(\hat q_\mu/\hat q_s)$", "log10(q_mu/q_s)"),
    (r"$r=1$", "r=1"),
    (r"$r$", "r"),
    (r"$\pm$", "plus or minus"),
    (r"$K$", "K"),
    (r"$h=1$--$24$", "h = 1 to 24"),
    (r"$h=1,\dots,24$", "h = 1 to 24"),
    (r"$h$", "h"),
    (r"$T=8760$", "T = 8760"),
    (r"$y_{802:T}$", "y from 802 to T"),
    (r"$\times$", "times"),
    (r"90\%", "90 percent"),
    (r"\%", " percent"),
]


def plain_from(cap):
    p = cap
    for a, b in REPS:
        p = p.replace(a, b)
    # Fallback: remove remaining math delimiters and simple math macros.
    def fallback(m):
        x = m.group(0)[1:-1]
        x = re.sub(r"\\[A-Za-z]+", "", x)
        x = x.replace("{", "").replace("}", "").replace("_", " ").replace("^", " ")
        return x
    p = re.sub(r"\$[^$]*\$", fallback, p)
    return p


changed = 0
for path in FILES:
    s = io.open(path, encoding="utf-8").read()
    lines = s.splitlines()
    out = []
    for line in lines:
        if line.startswith("\\caption{") and line.endswith("}") and (
            "$" in line or "\\%" in line
        ):
            if "\\texorpdfstring" in line:
                out.append(line)
                continue
            cap = line[len("\\caption{"):-1]
            plain = plain_from(cap)
            if "$" in plain:
                print("WARNING remaining math in", path, plain[:160])
            out.append("\\caption{\\texorpdfstring{" + cap + "}{" + plain + "}}")
            changed += 1
        else:
            out.append(line)
    io.open(path, "w", encoding="utf-8").write("\n".join(out) + ("\n" if s.endswith("\n") else ""))

print("wrapped captions:", changed)
