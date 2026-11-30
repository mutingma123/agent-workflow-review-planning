"""Agents of block X8: one prompt per role, JSON-schema-constrained replies
from local models served by Ollama, and a call cache.

A call is identified by the model, the node and the exact prompt, so the same
task occurrence with the same inputs is answered once and reused, whether it
arises in a gold-input run, a counterfactual run or a live plan execution.
Decoding is greedy (temperature 0) with a fixed seed. Each reply is parsed;
an unparseable reply is kept as text and counts as wrong. The Ollama server
is read from OLLAMA_HOST, as by Ollama's own client (default 127.0.0.1:11434).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
import urllib.request

import x8_tasks as xt

_HOST = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
OLLAMA = _HOST if _HOST.startswith("http") else "http://" + _HOST
SYSTEM = ("You are one agent in a document-analysis workflow run by an organization's analysts. "
          "Use only the information given to you. Reply with JSON only.")
OPTIONS = dict(temperature=0.0, seed=7, num_ctx=4096, top_k=1)
NUM_PREDICT = {"plan": 600, "final": 160}


UNIT = {m[0]: m[1] for m in xt.MEASURES}


def _subq(sq):
    if not isinstance(sq, dict):
        return "(no subquestion was received)"
    unit = UNIT.get(sq.get("measure"), "the unit of the document")
    return (f"What was {sq.get('organization', '?')}'s {sq.get('measure', '?')} (in {unit}) in fiscal year "
            f"{sq.get('fiscal_year', '?')}?")


def _plan_item(plan_out, k):
    try:
        return plan_out["subquestions"][k - 1]
    except (KeyError, IndexError, TypeError):
        return None


def _doc(inst, doc_out):
    did = str((doc_out or {}).get("document", "")).strip().upper() if isinstance(doc_out, dict) else ""
    for d in inst["docs"]:
        if d["id"] == did:
            return f"Source document {d['id']} ({d['title']}): {d['text']}"
    return "Source document: (the requested document was not found)"


def _val(out):
    if isinstance(out, dict) and "value" in out:
        return out["value"]
    return "(no value was received)"


def _name(out):
    if isinstance(out, dict) and "organization" in out:
        return out["organization"]
    return "(no organization was received)"


def prompt(node: str, inst: dict, inputs: dict) -> tuple:
    """(user prompt, JSON schema) of a node, given its parents' outputs."""
    r = xt.ROLE[node]
    names = inst["names"]
    if r == "plan":
        p = (f"Request: {inst['request']}\n"
             f"Measures that the source documents report: {', '.join(xt.MEASURE_NAMES)}.\n"
             "Reports are published in the year after the fiscal year they cover.\n"
             "Task: decompose the request into eight subquestions, one for each organization and measure. "
             "List the four organizations in the order the request names them for the first measure, then the "
             "same four organizations for the second measure. For each subquestion give the organization, the "
             "measure (one of the listed names) and the fiscal year.")
        item = {"type": "object", "properties": {"organization": {"type": "string"},
                                                 "measure": {"type": "string", "enum": xt.MEASURE_NAMES},
                                                 "fiscal_year": {"type": "integer"}},
                "required": ["organization", "measure", "fiscal_year"]}
        schema = {"type": "object", "properties": {"subquestions": {"type": "array", "items": item,
                                                                    "minItems": 8, "maxItems": 8}},
                  "required": ["subquestions"]}
        return p, schema
    if r in ("ret", "ext", "ver"):
        k = int(node.split("_")[1])
        sq = _plan_item(inputs.get("plan"), k)
        if r == "ret":
            titles = "\n".join(f"{d['id']}: {d['title']}" for d in inst["docs"])
            p = (f"Subquestion: {_subq(sq)}\n"
                 "Documents available (reports are published in the year after the fiscal year they cover):\n"
                 f"{titles}\n"
                 "Task: choose the one document that reports the value asked for.")
            schema = {"type": "object", "properties": {"document": {"type": "string",
                                                                    "enum": [d["id"] for d in inst["docs"]]}},
                      "required": ["document"]}
            return p, schema
        doc = _doc(inst, inputs.get(f"ret_{k}"))
        if r == "ext":
            p = (f"Subquestion: {_subq(sq)}\n{doc}\n"
                 "Task: extract the value that answers the subquestion, as a number in the unit the subquestion names.")
        else:
            p = (f"Subquestion: {_subq(sq)}\nClaimed answer: {_val(inputs.get(f'ext_{k}'))}\n{doc}\n"
                 "Task: check the claimed answer against the source document. Return the value the document "
                 "supports for this subquestion: the claimed value if it is correct, otherwise the corrected value.")
        schema = {"type": "object", "properties": {"value": {"type": "number"}}, "required": ["value"]}
        return p, schema
    if node in ("syn_max", "syn_min"):
        ks = range(1, 5) if node == "syn_max" else range(5, 9)
        m = inst["A"] if node == "syn_max" else inst["B"]
        lines = "\n".join(f"{names[(k - 1) % 4]}: {_val(inputs.get(f'ver_{k}'))}" for k in ks)
        which = "highest" if node == "syn_max" else "lowest"
        p = (f"Verified values of {xt.MEASURES[m][0]} ({xt.MEASURES[m][1]}) for fiscal year {inst['Y']}:\n{lines}\n"
             f"Task: name the organization with the {which} value.")
        schema = {"type": "object", "properties": {"organization": {"type": "string", "enum": names}},
                  "required": ["organization"]}
        return p, schema
    if node in ("syn_diff", "syn_sum"):
        if node == "syn_diff":
            m, (k1, k2) = inst["A"], (1, 2)
            task = f"compute the value of {names[0]} minus the value of {names[1]}."
        else:
            m, (k1, k2) = inst["B"], (7, 8)
            task = f"compute the sum of the values of {names[2]} and {names[3]}."
        p = (f"Verified values of {xt.MEASURES[m][0]} ({xt.MEASURES[m][1]}) for fiscal year {inst['Y']}:\n"
             f"{names[(k1 - 1) % 4]}: {_val(inputs.get(f'ver_{k1}'))}\n{names[(k2 - 1) % 4]}: {_val(inputs.get(f'ver_{k2}'))}\n"
             f"Task: {task}")
        schema = {"type": "object", "properties": {"value": {"type": "number"}}, "required": ["value"]}
        return p, schema
    if r == "final":
        p = (f"Request: {inst['request']}\n"
             f"Findings from the analysts:\n"
             f"Highest on the first measure: {_name(inputs.get('syn_max'))}\n"
             f"Amount by which {names[0]} exceeds {names[1]} on the first measure: {_val(inputs.get('syn_diff'))}\n"
             f"Lowest on the second measure: {_name(inputs.get('syn_min'))}\n"
             f"Combined total of {names[2]} and {names[3]} on the second measure: {_val(inputs.get('syn_sum'))}\n"
             "Task: write the brief as JSON with highest_first, difference, lowest_second, combined_second, and "
             "same_organization (true when the organization highest on the first measure is also the lowest on "
             "the second measure, otherwise false).")
        schema = {"type": "object", "properties": {"highest_first": {"type": "string"}, "difference": {"type": "number"},
                                                   "lowest_second": {"type": "string"},
                                                   "combined_second": {"type": "number"},
                                                   "same_organization": {"type": "boolean"}},
                  "required": ["highest_first", "difference", "lowest_second", "combined_second", "same_organization"]}
        return p, schema
    raise ValueError(node)


# ------------------------------------------------------------------ cache
class Cache:
    def __init__(self, path):
        self.path = str(path)
        self.local = threading.local()
        con = self._con()
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("""CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, model TEXT, node TEXT, prompt TEXT,
                       reply TEXT, parsed TEXT, prompt_tokens INT, output_tokens INT, prompt_s REAL, output_s REAL,
                       total_s REAL, wall_s REAL, created TEXT)""")
        con.commit()

    def _con(self):
        if not hasattr(self.local, "con"):
            self.local.con = sqlite3.connect(self.path, timeout=60)
        return self.local.con

    def get(self, key):
        row = self._con().execute("SELECT reply, parsed, prompt_tokens, output_tokens, prompt_s, output_s, total_s, "
                                  "wall_s FROM calls WHERE key=?", (key,)).fetchone()
        if not row:
            return None
        return dict(reply=row[0], parsed=json.loads(row[1]) if row[1] else None, prompt_tokens=row[2],
                    output_tokens=row[3], prompt_s=row[4], output_s=row[5], total_s=row[6], wall_s=row[7], cached=True)

    def put(self, key, model, node, prompt_text, rec):
        con = self._con()
        con.execute("INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (key, model, node, prompt_text, rec["reply"], json.dumps(rec["parsed"]) if rec["parsed"] is not None
                     else None, rec["prompt_tokens"], rec["output_tokens"], rec["prompt_s"], rec["output_s"],
                     rec["total_s"], rec["wall_s"], time.strftime("%Y-%m-%dT%H:%M:%S")))
        con.commit()


def call_key(model, node, prompt_text):
    return hashlib.sha256(json.dumps([model, xt.ROLE[node], SYSTEM, prompt_text, OPTIONS], sort_keys=True)
                          .encode()).hexdigest()


def run(cache: Cache, model: str, node: str, inst: dict, inputs: dict, retries: int = 3) -> dict:
    """Output of one task occurrence on one model, from the cache or Ollama."""
    p, schema = prompt(node, inst, inputs)
    key = call_key(model, node, p)
    hit = cache.get(key)
    if hit is not None:
        return hit
    body = dict(model=model, stream=False, format=schema, keep_alive=-1,
                options=dict(OPTIONS, num_predict=NUM_PREDICT.get(xt.ROLE[node], 96)),
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}])
    data = json.dumps(body).encode()
    last = None
    for attempt in range(retries):
        try:
            t0 = time.time()
            req = urllib.request.Request(f"{OLLAMA}/api/chat", data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as resp:
                out = json.loads(resp.read())
            wall = time.time() - t0
            text = out.get("message", {}).get("content", "")
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = None
            rec = dict(reply=text, parsed=parsed, prompt_tokens=out.get("prompt_eval_count"),
                       output_tokens=out.get("eval_count"), prompt_s=(out.get("prompt_eval_duration") or 0) / 1e9,
                       output_s=(out.get("eval_duration") or 0) / 1e9, total_s=(out.get("total_duration") or 0) / 1e9,
                       wall_s=wall, cached=False)
            cache.put(key, model, node, p, rec)
            return rec
        except Exception as ex:          # server busy or restarting: retry
            last = ex
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Ollama call failed for {model} {node}: {last!r}")
