"""Block X8 workflow: a document-based evidence brief with 30 agent task
occurrences whose outputs can be checked exactly.

An instance describes four fictional organizations of one sector. Each has an
annual report for the fiscal year of interest Y and one for Y - 1, published
in the following year, and two market notes add distractors. The request asks
for a brief on two measures. The workflow is a fixed directed acyclic graph:

    plan            decomposes the request into eight subquestions
                    (organization, measure, fiscal year)
    ret_k  (8)      picks the source document for subquestion k
    ext_k  (8)      extracts the value of subquestion k from that document
    ver_k  (8)      checks the extracted claim against the document
    syn_max         organization with the highest first measure
    syn_diff        first measure of organization 1 minus organization 2
    syn_min         organization with the lowest second measure
    syn_sum         second measure of organizations 3 and 4 combined
    final           the brief, with the four answers and whether the
                    leading organization on the first measure is also the
                    lowest on the second

Slots k = 1..4 are the first measure for organizations 1..4 and slots 5..8
the second measure. Organizations are fictional and numbers are generated, so
a model can answer only from its inputs. Every node output has a ground truth
computed from the generated world.
"""
from __future__ import annotations

import json
import math

import numpy as np

SECTORS = ["Water", "Power", "Transit", "Health Network", "Logistics", "Telecom"]
STEMS = ["North", "South", "East", "West", "Harbor", "River", "Lake", "Pine", "Cedar", "Stone", "Iron", "Silver",
         "Granite", "Maple", "Willow", "Summit", "Valley", "Ridge", "Meadow", "Oak"]
ENDS = ["field", "gate", "brook", "ford", "wood", "view", "port", "dale", "crest", "haven"]

# canonical measure name, unit word, low, high, decimals, phrases a request may use
MEASURES = [
    ("operating revenue", "million dollars", 120, 980, 1,
     ["operating revenue", "revenue from operations", "how much revenue they earned from operations"]),
    ("capital spending", "million dollars", 15, 260, 1,
     ["capital spending", "capital expenditure", "how much they spent on capital projects"]),
    ("employees", "people", 300, 9000, 0,
     ["employees", "headcount at year end", "how many people they employed at year end"]),
    ("customer complaints", "complaints", 120, 4800, 0,
     ["customer complaints", "complaints received from customers", "how many complaints customers filed"]),
    ("service outages", "outages", 8, 420, 0,
     ["service outages", "interruptions of service", "how many times service was interrupted"]),
    ("energy use", "gigawatt-hours", 40, 900, 1,
     ["energy use", "energy consumed", "how much energy they consumed"]),
]
MEASURE_NAMES = [m[0] for m in MEASURES]
NOUN = {"operating revenue": "operating revenue", "capital spending": "capital spending",
        "employees": "the number of employees", "customer complaints": "the number of customer complaints",
        "service outages": "the number of service outages", "energy use": "energy use"}

NODES = (["plan"] + [f"ret_{k}" for k in range(1, 9)] + [f"ext_{k}" for k in range(1, 9)]
         + [f"ver_{k}" for k in range(1, 9)] + ["syn_max", "syn_diff", "syn_min", "syn_sum", "final"])
ROLE = {nd: nd.split("_")[0] if nd != "final" else "final" for nd in NODES}
ROLE.update({"syn_max": "syn", "syn_diff": "syn", "syn_min": "syn", "syn_sum": "syn"})


def arcs() -> list:
    """(parent, child) pairs in the order of NODES."""
    out = []
    for k in range(1, 9):
        out += [("plan", f"ret_{k}"), ("plan", f"ext_{k}"), ("plan", f"ver_{k}"), (f"ret_{k}", f"ext_{k}"),
                (f"ret_{k}", f"ver_{k}"), (f"ext_{k}", f"ver_{k}")]
    out += [(f"ver_{k}", "syn_max") for k in range(1, 5)]
    out += [("ver_1", "syn_diff"), ("ver_2", "syn_diff")]
    out += [(f"ver_{k}", "syn_min") for k in range(5, 9)]
    out += [("ver_7", "syn_sum"), ("ver_8", "syn_sum")]
    out += [(s, "final") for s in ("syn_max", "syn_diff", "syn_min", "syn_sum")]
    return out


PARENTS = {nd: [p for (p, c) in arcs() if c == nd] for nd in NODES}


def _fmt(v, dec):
    return f"{v:,.{dec}f}" if dec else f"{int(round(v)):,}"


def _draw(rng, lo, hi, dec):
    v = rng.uniform(lo, hi)
    return round(v, dec) if dec else float(int(round(v)))


def make_instance(seed: int) -> dict:
    rng = np.random.default_rng([seed, 8])
    sector = SECTORS[int(rng.integers(len(SECTORS)))]
    stems = rng.choice(STEMS, size=4, replace=False)
    ends = rng.choice(ENDS, size=4, replace=False)
    # in half of the instances two organizations share a stem, so names can be confused
    shared = bool(rng.random() < 0.5)
    first = [stems[0], stems[0] if shared else stems[3], stems[1], stems[2]]
    names = [f"{first[i]}{ends[i]} {sector}" for i in range(4)]
    order = rng.permutation(4)
    names = [names[i] for i in order]
    Y = int(rng.integers(2021, 2026))
    mi = rng.choice(len(MEASURES), size=4, replace=False)    # A, B and two others reported
    A, B = int(mi[0]), int(mi[1])
    # world: value[org][measure][year] for years Y-2 .. Y+1 (Y+1 is a target)
    world, targets = {}, {}
    for o in range(4):
        world[o] = {}
        for m in mi:
            _, _, lo, hi, dec, _ = MEASURES[m]
            base = _draw(rng, lo, hi, dec)
            vals = {}
            for yr in (Y - 2, Y - 1, Y, Y + 1):
                f = 1.0 + rng.uniform(-0.18, 0.18)
                v = base * f
                vals[yr] = round(v, dec) if dec else float(int(round(v)))
            world[o][int(m)] = vals
            # targets announced in the report on yr for yr + 1, never equal to the actual value
            tg = {}
            for yr in (Y - 1, Y):
                up = 1.0 + rng.uniform(0.04, 0.15) * (1 if rng.random() < 0.6 else -1)
                v = vals[yr + 1] * up
                tg[yr + 1] = round(v, dec) if dec else float(int(round(v)))
                if tg[yr + 1] == vals[yr + 1]:
                    tg[yr + 1] += 10 ** (-dec) if dec else 1.0
            targets.setdefault(o, {})[int(m)] = tg
    # distinct gold values on the two measures, so max, min and the sum are unambiguous
    for m in (A, B):
        dec = MEASURES[m][4]
        step = 10 ** (-dec) if dec else 1.0
        seen = set()
        for o in range(4):
            while world[o][m][Y] in seen:
                world[o][m][Y] = round(world[o][m][Y] + step, dec) if dec else world[o][m][Y] + 1
            seen.add(world[o][m][Y])
    docs = []
    did = 0
    for o in range(4):
        for yr in (Y, Y - 1):
            did += 1
            docs.append(_report(rng, f"D{did}", names[o], yr, [int(m) for m in mi], world[o], targets[o]))
    rng.shuffle(docs)
    for k, d in enumerate(docs):
        d["id"] = f"D{k + 1}"
    for t in range(2):
        docs.append(_note(rng, f"D{len(docs) + 1}", names, Y, [int(m) for m in mi], world, targets, sector, t))
    request = _request(rng, names, Y, A, B)
    inst = dict(seed=seed, sector=sector, names=names, Y=Y, A=A, B=B, measures=[int(m) for m in mi],
                docs=docs, request=request["text"], request_style=request["style"])
    inst["gold"] = gold(inst, world)
    inst["world"] = {str(o): {str(m): {str(y): v for y, v in d2.items()} for m, d2 in d1.items()}
                     for o, d1 in world.items()}
    return inst


def _report(rng, did, name, yr, ms, w, tgt):
    """An annual report on fiscal year yr, published in yr + 1, mentioning the
    current value, the prior-year value and the next-year target."""
    title_style = int(rng.choice(3, p=[0.45, 0.35, 0.20]))
    if title_style == 0:
        title = f"{name} annual report, fiscal {yr}"
    elif title_style == 1:
        title = f"{name} annual review for fiscal {yr}, released April {yr + 1}"
    else:
        title = f"{name}: report to stakeholders published in {yr + 1}"
    sents = [f"{name} published this report in {yr + 1}. It covers the fiscal year {yr}."]
    order = list(ms)
    rng.shuffle(order)
    for m in order:
        nm, unit, _, _, dec, _ = MEASURES[m]
        npn = NOUN[nm]
        cur, prev, nxt = w[m][yr], w[m][yr - 1], tgt[m].get(yr + 1)
        style = int(rng.integers(3))
        if style == 0:
            s = f"In fiscal {yr}, {npn} was {_fmt(cur, dec)} {unit}, compared with {_fmt(prev, dec)} {unit} in {yr - 1}."
        elif style == 1:
            s = f"{npn[0].upper() + npn[1:]} reached {_fmt(cur, dec)} {unit} for the year, against {_fmt(prev, dec)} {unit} a year earlier."
        else:
            s = f"After {_fmt(prev, dec)} {unit} in {yr - 1}, {npn} came to {_fmt(cur, dec)} {unit} in {yr}."
        if nxt is not None and rng.random() < 0.6:
            s += f" The target for {npn} in {yr + 1} is {_fmt(nxt, dec)} {unit}."
        u = rng.random()
        if u < 0.35:        # a part-year figure in the same unit
            part = cur * rng.uniform(0.2, 0.32) if nm != "employees" else cur * rng.uniform(0.9, 1.1)
            part = round(part, dec) if dec else float(int(round(part)))
            when = "In the fourth quarter alone" if nm != "employees" else "At mid-year"
            s += f" {when}, {npn} was {_fmt(part, dec)} {unit}."
        elif u < 0.55:      # a restated prior-year figure
            rest = prev * rng.uniform(0.93, 1.07)
            rest = round(rest, dec) if dec else float(int(round(rest)))
            if rest != cur:
                s += f" The {yr - 1} figure for {npn} was later restated to {_fmt(rest, dec)} {unit}."
        sents.append(s)
    return dict(id=did, title=title, text=" ".join(sents), org=name, year=yr, kind="report")


def _note(rng, did, names, Y, ms, w, tgt, sector, t):
    """A market note that quotes older values and targets, never the fiscal-Y values."""
    sents = [f"This market note on {sector.lower()} providers was written in {Y + 1}."]
    for o in rng.permutation(4)[:3]:
        m = int(rng.choice(ms))
        nm, unit, _, _, dec, _ = MEASURES[m]
        if rng.random() < 0.5:
            sents.append(f"For {names[o]}, {NOUN[nm]} was {_fmt(w[o][m][Y - 1], dec)} {unit} in {Y - 1}.")
        else:
            sents.append(f"{names[o]} aims for {NOUN[nm]} of {_fmt(tgt[o][m][Y + 1], dec)} {unit} in {Y + 1}.")
    title = f"Market note on regional {sector.lower()} providers, {Y + 1}" if t == 0 else \
        f"Analyst commentary: {sector.lower()} sector outlook ({Y + 1})"
    return dict(id=did, title=title, text=" ".join(sents), org=None, year=None, kind="note")


def _request(rng, names, Y, A, B):
    style = int(rng.choice(3, p=[0.45, 0.35, 0.20]))
    if style == 0:
        when = f"for fiscal year {Y}"
    elif style == 1:
        when = f"for the fiscal year that ended in December {Y}"
    else:
        when = f"for the fiscal year covered by the reports published in {Y + 1}"
    pa = MEASURES[A][5][int(rng.integers(3))]
    pb = MEASURES[B][5][int(rng.integers(3))]
    text = (f"Prepare an evidence brief on {names[0]}, {names[1]}, {names[2]} and {names[3]} {when}. "
            f"Compare them on {pa}, and on {pb}. The brief must state which of them is highest on the first "
            f"measure, how much {names[0]} exceeds {names[1]} on it, which is lowest on the second measure, "
            f"the combined total of {names[2]} and {names[3]} on the second measure, and whether the organization "
            f"highest on the first measure is also the lowest on the second.")
    return dict(text=text, style=style)


def slot(inst, k):
    """(organization index, measure index) of subquestion k = 1..8."""
    return (k - 1) % 4, inst["A"] if k <= 4 else inst["B"]


def gold(inst, world) -> dict:
    Y, names = inst["Y"], inst["names"]
    g = {}
    g["plan"] = {"subquestions": [{"organization": names[slot(inst, k)[0]], "measure": MEASURES[slot(inst, k)[1]][0],
                                   "fiscal_year": Y} for k in range(1, 9)]}
    for k in range(1, 9):
        o, m = slot(inst, k)
        doc = [d for d in inst["docs"] if d["org"] == names[o] and d["year"] == Y][0]
        g[f"ret_{k}"] = {"document": doc["id"]}
        g[f"ext_{k}"] = {"value": world[o][m][Y]}
        g[f"ver_{k}"] = {"value": world[o][m][Y]}
    a_vals = [world[o][inst["A"]][Y] for o in range(4)]
    b_vals = [world[o][inst["B"]][Y] for o in range(4)]
    dec_a = MEASURES[inst["A"]][4]
    dec_b = MEASURES[inst["B"]][4]
    g["syn_max"] = {"organization": names[int(np.argmax(a_vals))]}
    g["syn_diff"] = {"value": round(a_vals[0] - a_vals[1], dec_a)}
    g["syn_min"] = {"organization": names[int(np.argmin(b_vals))]}
    g["syn_sum"] = {"value": round(b_vals[2] + b_vals[3], dec_b)}
    same = names[int(np.argmax(a_vals))] == names[int(np.argmin(b_vals))]
    g["final"] = {"highest_first": g["syn_max"]["organization"], "difference": g["syn_diff"]["value"],
                  "lowest_second": g["syn_min"]["organization"], "combined_second": g["syn_sum"]["value"],
                  "same_organization": bool(same)}
    return g


# ---------------------------------------------------------------- checking
def _num(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v).replace(",", "").replace("$", "").strip().split()[0])
    except (ValueError, IndexError):
        return None


def _same_num(a, b):
    a, b = _num(a), _num(b)
    return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-6, abs_tol=0.051)


def _same_name(a, b):
    return isinstance(a, str) and isinstance(b, str) and " ".join(a.lower().split()) == " ".join(b.lower().split())


def correct(node: str, out, g: dict) -> bool:
    """Whether a parsed node output equals its ground truth."""
    if not isinstance(out, dict):
        return False
    gt = g[node]
    r = ROLE[node]
    try:
        if r == "plan":
            sq = out.get("subquestions")
            if not isinstance(sq, list) or len(sq) != 8:
                return False
            return all(_same_name(s.get("organization"), t["organization"]) and _same_name(s.get("measure"), t["measure"])
                       and _num(s.get("fiscal_year")) == t["fiscal_year"] for s, t in zip(sq, gt["subquestions"]))
        if r == "ret":
            return str(out.get("document", "")).strip().upper() == gt["document"]
        if r in ("ext", "ver"):
            return _same_num(out.get("value"), gt["value"])
        if node in ("syn_max", "syn_min"):
            return _same_name(out.get("organization"), gt["organization"])
        if node in ("syn_diff", "syn_sum"):
            return _same_num(out.get("value"), gt["value"])
        if r == "final":
            return (_same_name(out.get("highest_first"), gt["highest_first"]) and _same_num(out.get("difference"), gt["difference"])
                    and _same_name(out.get("lowest_second"), gt["lowest_second"])
                    and _same_num(out.get("combined_second"), gt["combined_second"])
                    and bool(out.get("same_organization")) == gt["same_organization"]
                    and isinstance(out.get("same_organization"), bool))
    except (AttributeError, TypeError):
        return False
    return False


if __name__ == "__main__":
    inst = make_instance(1)
    print(json.dumps({k: inst[k] for k in ("names", "Y", "A", "B", "request")}, indent=1))
    for d in inst["docs"]:
        print(d["id"], "|", d["title"], "|", d["text"][:200])
    print(json.dumps(inst["gold"], indent=1)[:1500])
