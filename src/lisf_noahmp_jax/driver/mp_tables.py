"""Reader for the Noah-MP 5.0 parameter table (NoahmpTable.TBL, Fortran namelist groups)."""
import re
import numpy as np

f32 = np.float32


def _tok(v):
    v = v.strip()
    if not v:
        return None
    if v[0] in "\"'":
        return v.strip("\"'")
    low = v.lower()
    if low in (".true.", ".t.", "t"):
        return True
    if low in (".false.", ".f.", "f"):
        return False
    v = v.replace("d", "e").replace("D", "e")
    try:
        return int(v)
    except ValueError:
        return float(v)


def read_namelists(path):
    """{group: {KEY: [values]}} for a file of Fortran namelist groups."""
    out, cur, name = {}, None, None
    for raw in open(path):
        line = raw.split("!")[0].strip()
        if not line:
            continue
        if line.startswith("&"):
            name = line[1:].split()[0].lower()
            out[name] = {}
            cur = name
            line = line[len(name) + 1:].strip()
            if not line:
                continue
        if line == "/":
            cur = None
            continue
        if cur is None:
            continue
        end = line.endswith("/")
        line = line.rstrip("/").strip()
        out[cur].setdefault("__text__", "")
        out[cur]["__text__"] += " " + line
        if end:
            cur = None
    for g in out.values():
        text = g.pop("__text__", "")
        parts = re.split(r"(\b[A-Za-z_][A-Za-z0-9_]*)\s*=", text)
        # parts: [pre, key, val, key, val, ...]
        for i in range(1, len(parts) - 1, 2):
            key, val = parts[i].upper(), parts[i + 1]
            vals = []
            for t in re.findall(r"\"[^\"]*\"|'[^']*'|[^\s,]+", val.strip()):
                m = re.match(r"^(\d+)\*(.+)$", t)
                if m:
                    vals += [_tok(m.group(2))] * int(m.group(1))
                else:
                    vals.append(_tok(t))
            g[key] = vals
    return out
