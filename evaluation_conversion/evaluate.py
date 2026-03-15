# evaluation_method_c.py
# ------------------------------------------------------------
# Reads already-parsed prediction CSVs (your “evaluation_method_c” format):
#   id,nl,raw,method,path,query,json,fullpath,full_endpoint
#
# Compares them to GOLD (json2_shifted.csv) using your evaluation logic
# + adds partial correctness (query/json partial) and tables.
#
# CHANGES ADDED (as requested, matching method_d / method_e style):
# 1) "shifted" support:
#    - BASE_DIR points to module_c_fine_grained/
#    - for each filename, if it doesn't end with "_shifted.csv", we auto-try "<name>_shifted.csv"
# 2) Robust query canonicalization (order-invariant):
#    - uses parse_qsl + sorts by (key,value)
# 3) Composite accuracies:
#    - method_path_ok     = method_ok & path_ok
#    - query_json_ok      = query_ok & json_ok
#    - full_individual_ok = method_ok & path_ok & query_ok & json_ok
# 4) By-difficulty CSV includes per-model "overall" row
# 5) full_endpoint_json_ok:
#    - full_endpoint_ok (normalized requestline compare) AND json_ok
# ------------------------------------------------------------

import pandas as pd
import numpy as np
import ast
import math
import json
import re
from pathlib import Path
from itertools import combinations
from urllib.parse import parse_qsl

# ==========================
# Paths / IO
# ==========================
BASE_DIR = Path("model_c_fine_grained")  # <- requested

# ============================================================
# 0) Normalization helpers
# ============================================================

METHOD_RE = re.compile(r"^\s*(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\b", flags=re.I)

def norm_method(x):
    return (str(x).strip().upper() if pd.notna(x) else "")

def norm_path(x):
    return (str(x).strip() if pd.notna(x) else "")

def normalize_full_endpoint_space_to_slash(s: str) -> str:
    """
    Converts "GET /stations?x=1" -> "GET/stations?x=1"
    """
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = str(s).strip()
    return re.sub(r"^([A-Z]+)\s+/", r"\1/", s)

# -----------------------------
# Robust query canonicalizer
# -----------------------------
def canonical_query(q) -> str:
    """
    Canonical query string:
      - parse_qsl (keeps blank values)
      - drop empty-ish values (none/null/undefined)
      - sort by (k,v)
      - re-serialize as k=v&k2=v2
    """
    if q is None or (isinstance(q, float) and pd.isna(q)):
        return ""

    s = str(q).strip()
    if s.lower() in {"", "nan", "none", "null"}:
        return ""

    s = s.lstrip("?")
    s = re.sub(r"\s+HTTP/\d(?:\.\d)?\s*$", "", s.strip())

    pairs = parse_qsl(s, keep_blank_values=True, strict_parsing=False)
    pairs = [(k, v) for (k, v) in pairs if str(v).strip().lower() not in {"none", "null", "undefined"}]
    pairs.sort(key=lambda kv: (kv[0], kv[1]))
    return "&".join(f"{k}={v}" for k, v in pairs)

def pred_query_to_str(q):
    """
    pred query may be dict, dict-string, or already a query string.
    Convert to canonical query string (order-invariant).
    """
    if q is None or (isinstance(q, float) and pd.isna(q)):
        return ""

    if isinstance(q, dict):
        items = [
            (str(k), "" if v is None else str(v))
            for k, v in q.items()
            if v is not None and str(v).strip().lower() not in {"none", "null", "undefined", ""}
        ]
        items.sort(key=lambda kv: (kv[0], kv[1]))
        return "&".join(f"{k}={v}" for k, v in items)

    if isinstance(q, str):
        s = q.strip()
        if s.lower() in {"", "{}", "nan", "none", "null"}:
            return ""
        # try dict-like string "{'offset': '10'}"
        try:
            maybe = ast.literal_eval(s)
            if isinstance(maybe, dict):
                return pred_query_to_str(maybe)
        except Exception:
            pass
        return canonical_query(s)

    return canonical_query(q)

def gold_query_norm(q):
    return canonical_query(q)

def build_fullpath_from_parts(path, query_str):
    path = norm_path(path)
    qs = (query_str or "").strip()
    return f"{path}?{qs}" if qs else path

def normalize_requestline_like(x: str) -> str:
    """
    Normalize requestline-like strings:
      - "GET /stations?b=2&a=1 HTTP/1.1" -> "GET/stations?a=1&b=2"
      - "GET/stations?b=2&a=1" -> "GET/stations?a=1&b=2"
    """
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""

    s = str(x).strip()
    s = normalize_full_endpoint_space_to_slash(s)
    s = re.sub(r"\s+HTTP/\d(?:\.\d)?\s*$", "", s.strip())

    # Expect "GET/..." or "GET /..." already fixed to GET/...
    m = METHOD_RE.match(s)
    method = ""
    rest = s
    if m:
        method = norm_method(m.group(1))
        rest = s[m.end():].strip()

    # rest might start with "/..."
    if rest.startswith("/"):
        # keep as-is
        pass

    if "?" in rest:
        p, q = rest.split("?", 1)
        qn = canonical_query(q)
        rest_n = f"{p.strip()}?{qn}" if qn else p.strip()
    else:
        rest_n = rest.strip()

    # If method missing, return rest only; else return "METHOD/rest"
    return f"{method}{rest_n}" if method else rest_n

def path_complexity(path):
    s = norm_path(path)

    # keep only the path part (remove query/fragment if they somehow appear)
    s = s.split("?", 1)[0].split("#", 1)[0].strip()

    # normalize multiple slashes and trailing slash
    s = re.sub(r"/+", "/", s)
    if len(s) > 1 and s.endswith("/"):
        s = s[:-1]

    # count segments
    segs = [seg for seg in s.split("/") if seg]   # drops leading empty from "/..."
    return len(segs)


def query_complexity(qs):
    qs = (qs or "").strip()
    if not qs:
        return 0
    qs = qs.lstrip("?")
    qs = re.sub(r"\s+HTTP/\d(?:\.\d)?\s*$", "", qs.strip())

    pairs = parse_qsl(qs, keep_blank_values=True, strict_parsing=False)

    # match your "drop none/null/undefined" behavior
    pairs = [(k, v) for (k, v) in pairs if str(v).strip().lower() not in {"none", "null", "undefined"}]

    return len(pairs)


def id_bucket(id_val):
    try:
        i = int(str(id_val).strip().replace(".0", ""))
    except Exception:
        return "unknown"
    if 1 <= i <= 50:
        return "low"
    if 51 <= i <= 150:
        return "med"
    if 151 <= i <= 300:
        return "high"
    return "other"

def bucketize_path_complexity(n):
    return "1" if n == 1 else ("2" if n == 2 else "3+")

def bucketize_query_complexity(n):
    return "0" if n == 0 else ("1" if n == 1 else ("2" if n == 2 else "3+"))

# ============================================================
# 0b) Query partial scoring (duplicate-safe)
# ============================================================

def query_to_multidict(qs: str) -> dict:
    """
    Keep duplicates: key -> sorted list of values
    """
    qs = (qs or "").strip().lstrip("?")
    if not qs:
        return {}
    out = {}
    for k, v in parse_qsl(qs, keep_blank_values=True, strict_parsing=False):
        out.setdefault(k, []).append(v)
    for k in out:
        out[k].sort()
    return out

def query_partial_score(pred_q: str, gold_q: str) -> float:
    """
    Fraction of GOLD keys that match exactly in pred.
    Duplicate keys: require the multiset of values to match for that key.
    """
    p = query_to_multidict(pred_q)
    g = query_to_multidict(gold_q)

    if not g:
        return 1.0
    if not p:
        return 0.0

    keys = list(g.keys())
    correct = sum(1 for k in keys if (k in p and p[k] == g[k]))
    return correct / len(keys) if keys else 1.0

# ============================================================
# 0c) JSON canonicalization + superset check + partial score
# ============================================================

def _is_empty(v):
    if v is None:
        return True
    if isinstance(v, float) and pd.isna(v):
        return True
    if isinstance(v, str) and v.strip().lower() in {"", "null", "none", "nan", "undefined"}:
        return True
    if isinstance(v, dict) and len(v) == 0:
        return True
    return False

def _norm_email(s: str) -> str:
    s = str(s).strip().lower()
    if s.startswith("to."):
        s = s[3:]
    return s

def _canon_json(obj):
    if isinstance(obj, dict):
        if "metric" in obj and "metrics" not in obj:
            m = obj.get("metric")
            if isinstance(m, str) and "," in m:
                obj = dict(obj)
                obj["metrics"] = [x.strip() for x in m.split(",") if x.strip()]
                del obj["metric"]

        out = {}
        for k, v in obj.items():
            if _is_empty(v):
                continue
            if isinstance(v, str) and k.lower() in {"email", "mail"}:
                v = _norm_email(v)
            out[k] = _canon_json(v)

        if "metrics" in out and isinstance(out["metrics"], list) and all(isinstance(x, str) for x in out["metrics"]):
            out["metrics"] = sorted([x.strip() for x in out["metrics"]])

        return {k: out[k] for k in sorted(out.keys())}

    if isinstance(obj, list):
        items = [_canon_json(x) for x in obj if not _is_empty(x)]
        if all(isinstance(x, str) for x in items):
            return sorted([x.strip() for x in items])
        return items

    if isinstance(obj, str):
        s = obj.strip()
        if s.lower() in {"null", "none", "nan", "undefined"}:
            return ""
        return s

    return obj

def json_to_obj(x):
    if _is_empty(x):
        return {}
    if isinstance(x, (dict, list)):
        return x

    s = str(x).strip()
    s = s.replace('""', '"')
    try:
        return json.loads(s)
    except Exception:
        try:
            maybe = ast.literal_eval(s)
            if isinstance(maybe, (dict, list)):
                return maybe
        except Exception:
            pass
    return {}

def json_to_canon_str(x) -> str:
    obj = json_to_obj(x)
    canon = _canon_json(obj)
    return json.dumps(canon, ensure_ascii=False, sort_keys=True)

def json_superset_ok(pred_raw, gold_raw) -> bool:
    pred = _canon_json(json_to_obj(pred_raw))
    gold = _canon_json(json_to_obj(gold_raw))

    if gold in ({}, [], ""):
        return True

    def is_subset(g, p):
        if isinstance(g, dict) and isinstance(p, dict):
            for k, gv in g.items():
                if k not in p:
                    return False
                if not is_subset(gv, p[k]):
                    return False
            return True

        if isinstance(g, list) and isinstance(p, list):
            if all(isinstance(x, str) for x in g) and all(isinstance(x, str) for x in p):
                return set(g).issubset(set(p))
            return all(any(is_subset(gx, px) for px in p) for gx in g)

        return g == p

    return is_subset(gold, pred)

def json_partial_score(pred_raw, gold_raw) -> float:
    pred = _canon_json(json_to_obj(pred_raw))
    gold = _canon_json(json_to_obj(gold_raw))

    if gold in ({}, [], ""):
        return 1.0

    if not isinstance(gold, dict) or not isinstance(pred, dict):
        return 1.0 if json_superset_ok(pred_raw, gold_raw) else 0.0

    keys = list(gold.keys())
    if not keys:
        return 1.0

    matched = 0
    for k in keys:
        if k not in pred:
            continue
        if json_superset_ok({k: pred[k]}, {k: gold[k]}):
            matched += 1

    return matched / len(keys)

# ============================================================
# GOLD normalization
# ============================================================

def normalize_gold_columns(gold: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure gold has:
      id, nl, method_gold, path_gold, query_gold, json_gold, fullpath (optional)
    """
    gold = gold.copy()
    gold.columns = [c.strip() for c in gold.columns]

    if "ID" in gold.columns and "id" not in gold.columns:
        gold = gold.rename(columns={"ID": "id"})
    if "NL" in gold.columns and "nl" not in gold.columns:
        gold = gold.rename(columns={"NL": "nl"})

    candidates = {
        "method_gold": ["method_gold", "method", "http_method", "verb"],
        "path_gold":   ["path_gold", "path", "endpoint_path", "route"],
        "query_gold":  ["query_gold", "query", "qs", "querystring"],
        "json_gold":   ["json_gold", "json", "body", "payload"],
        "fullpath":    ["fullpath", "full_endpoint", "fullEndpoint", "endpoint", "gold_fullpath"],
    }

    for target, opts in candidates.items():
        if target in gold.columns:
            continue
        for o in opts:
            if o in gold.columns:
                gold = gold.rename(columns={o: target})
                break

    for col in ["method_gold", "path_gold", "query_gold", "json_gold"]:
        if col not in gold.columns:
            gold[col] = ""

    if "id" not in gold.columns:
        raise ValueError("Gold file must contain an 'id' column (or 'ID').")

    # Normalize gold fullpath if present (spacing)
    if "fullpath" in gold.columns:
        gold["fullpath"] = gold["fullpath"].fillna("").astype(str).apply(normalize_full_endpoint_space_to_slash)

    return gold

# ============================================================
# 1) Core evaluation
# ============================================================

def evaluate(pred_df: pd.DataFrame, gold_df: pd.DataFrame,
             query_partial_threshold: float = 0.5,
             json_partial_threshold: float = 0.5) -> pd.DataFrame:
    pred_df = pred_df.copy()
    gold_df = gold_df.copy()

    pred_df["id"] = pred_df["id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    gold_df["id"] = gold_df["id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()

    merged = pred_df.merge(gold_df, on="id", how="inner", suffixes=("_pred", "_gold"))

    merged["method_pred_n"] = merged["method_pred"].apply(norm_method)
    merged["method_gold_n"] = merged["method_gold"].apply(norm_method)

    merged["path_pred_n"] = merged["path_pred"].apply(norm_path)
    merged["path_gold_n"] = merged["path_gold"].apply(norm_path)

    # Robust canonical query
    merged["query_pred_s"] = merged["query_pred"].apply(pred_query_to_str)
    merged["query_gold_s"] = merged["query_gold"].apply(gold_query_norm)

    # Strict component correctness
    merged["method_ok"] = merged["method_pred_n"] == merged["method_gold_n"]
    merged["path_ok"] = merged["path_pred_n"] == merged["path_gold_n"]
    merged["query_ok"] = merged["query_pred_s"] == merged["query_gold_s"]

    # Partial query correctness
    merged["query_partial_score"] = merged.apply(
        lambda r: query_partial_score(r["query_pred_s"], r["query_gold_s"]),
        axis=1
    )
    merged["query_partial_ok"] = merged["query_partial_score"] >= query_partial_threshold

    # JSON correctness (superset) + strict + partial
    merged["json_ok"] = merged.apply(lambda r: json_superset_ok(r["json_pred"], r["json_gold"]), axis=1)

    merged["json_canon_pred"] = merged["json_pred"].apply(json_to_canon_str)
    merged["json_canon_gold"] = merged["json_gold"].apply(json_to_canon_str)
    merged["json_ok_strict"] = merged["json_canon_pred"] == merged["json_canon_gold"]

    merged["json_partial_score"] = merged.apply(
        lambda r: json_partial_score(r["json_pred"], r["json_gold"]),
        axis=1
    )
    merged["json_partial_ok"] = merged["json_partial_score"] >= json_partial_threshold

    # Pred fullpath calculated (METHOD + /path?query)
    merged["fullpath_pred_calc"] = merged.apply(
        lambda r: r["method_pred_n"] + build_fullpath_from_parts(r["path_pred_n"], r["query_pred_s"]),
        axis=1,
    )

    # Gold fullpath preferred if provided (else reconstruct)
    if "fullpath" in merged.columns:
        merged["fullpath_gold_n"] = merged["fullpath"].fillna("").astype(str).str.strip()
        merged["fullpath_gold_n"] = merged["fullpath_gold_n"].apply(normalize_full_endpoint_space_to_slash)

        # Canonicalize query part inside gold fullpath too (so it matches canonical_query)
        merged["fullpath_gold_n"] = merged["fullpath_gold_n"].apply(normalize_requestline_like)
    else:
        merged["fullpath_gold_n"] = merged.apply(
            lambda r: r["method_gold_n"] + build_fullpath_from_parts(r["path_gold_n"], r["query_gold_s"]),
            axis=1,
        )
        merged["fullpath_gold_n"] = merged["fullpath_gold_n"].apply(normalize_requestline_like)

    merged["fullpath_pred_norm"] = merged["fullpath_pred_calc"].apply(normalize_requestline_like)

    merged["full_path_ok"] = merged["fullpath_pred_norm"] == merged["fullpath_gold_n"]
    merged["full_path_json_ok"] = merged["full_path_ok"] & merged["json_ok"]

    # ---- NEW: full_endpoint_ok + full_endpoint_json_ok
    # normalize requestline-like and compare to gold fullpath
    if "full_endpoint" in merged.columns:
        merged["full_endpoint_pred_norm"] = merged["full_endpoint"].apply(normalize_requestline_like)
    else:
        merged["full_endpoint_pred_norm"] = ""

    merged["full_endpoint_ok"] = merged["full_endpoint_pred_norm"] == merged["fullpath_gold_n"]
    merged["full_endpoint_json_ok"] = merged["full_endpoint_ok"] & merged["json_ok"]

    # ---- NEW composite metrics (matching d/e)
    merged["method_path_ok"] = merged["method_ok"] & merged["path_ok"]
    merged["query_json_ok"] = merged["query_ok"] & merged["json_ok"]
    merged["full_individual_ok"] = merged["method_ok"] & merged["path_ok"] & merged["query_ok"] & merged["json_ok"]

    # Complexity + difficulty
    merged["id_bucket"] = merged["id"].apply(id_bucket)

    # --- GOLD-based complexity ---
    merged["path_complexity_gold"] = merged["path_gold_n"].apply(path_complexity)
    merged["path_complexity_bucket"] = merged["path_complexity_gold"].apply(bucketize_path_complexity)

    merged["query_complexity_gold"] = merged["query_gold_s"].apply(query_complexity)
    merged["query_complexity_bucket"] = merged["query_complexity_gold"].apply(bucketize_query_complexity)

    return merged

# ============================================================
# 2) Bootstrap + McNemar exact
# ============================================================

def bootstrap_ci_diff(a: np.ndarray, b: np.ndarray, n_boot=20000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    diffs.sort()
    diff_mean = float(a.mean() - b.mean())
    lo = float(np.quantile(diffs, 0.025))
    hi = float(np.quantile(diffs, 0.975))
    return diff_mean, lo, hi

def binom_cdf(k, n, p=0.5):
    s = 0.0
    for i in range(0, k + 1):
        s += math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
    return s

def mcnemar_exact(a: np.ndarray, b: np.ndarray):
    a = a.astype(int)
    b = b.astype(int)
    b01 = int(((a == 0) & (b == 1)).sum())
    b10 = int(((a == 1) & (b == 0)).sum())
    n = b01 + b10
    if n == 0:
        return {"b01": b01, "b10": b10, "p_value": 1.0}

    k = min(b01, b10)
    p = 2.0 * binom_cdf(k, n, 0.5)
    p = min(1.0, p)
    return {"b01": b01, "b10": b10, "p_value": float(p)}

# ============================================================
# 3) Run evaluation for N files + aggregation
# ============================================================

METRICS = [
    # components + partial
    "method_ok", "path_ok",
    "query_ok", "query_partial_ok",
    "json_ok", "json_ok_strict", "json_partial_ok",

    # full variants
    "full_path_ok", "full_path_json_ok",
    "full_endpoint_ok", "full_endpoint_json_ok",

    # composites
    "method_path_ok", "query_json_ok", "full_individual_ok",
]
SCORES = ["query_partial_score", "json_partial_score"]

def _with_shifted_suffix(fname: str) -> str:
    """
    If fname doesn't already end with '_shifted.csv', return a version that does.
    Example: model_cg1.csv -> model_cg1_shifted.csv
    """
    name = Path(fname).name
    if name.endswith("_shifted.csv"):
        return name
    if name.lower().endswith(".csv"):
        stem = name[:-4]
        return f"{stem}_shifted.csv"
    return f"{name}_shifted.csv"

def evaluate_9_files(gold_file: str, groups: dict):
    gold = pd.read_csv(gold_file)
    gold = normalize_gold_columns(gold)

    all_rows = []
    per_file = []

    for model, files in groups.items():
        for fname in files:
            # try as given
            fpath = (BASE_DIR / fname) if not Path(fname).exists() else Path(fname)

            # if missing, try shifted variant inside BASE_DIR
            if not fpath.exists():
                shifted = _with_shifted_suffix(fname)
                fpath2 = BASE_DIR / shifted
                if fpath2.exists():
                    fpath = fpath2

            if not fpath.exists():
                print(f"⚠️ Missing pred file: {fpath}")
                continue

            pred = pd.read_csv(fpath)
            pred.columns = [c.strip() for c in pred.columns]

            # prediction format: method/path/query/json already exist
            pred = pred.rename(columns={
                "method": "method_pred",
                "path": "path_pred",
                "query": "query_pred",
                "json": "json_pred",
            })

            # ensure cols exist
            for c in ["id", "method_pred", "path_pred", "query_pred", "json_pred"]:
                if c not in pred.columns:
                    pred[c] = ""

            # normalize any full_endpoint spacing if present (scoring uses normalize_requestline_like anyway)
            if "full_endpoint" in pred.columns:
                pred["full_endpoint"] = pred["full_endpoint"].apply(normalize_full_endpoint_space_to_slash)

            merged = evaluate(pred, gold)
            merged["model"] = model
            merged["run"] = str(fpath)
            all_rows.append(merged)

            per_file.append({
                "model": model,
                "file": str(fpath),
                "n": int(len(merged)),
                **{m.replace("_ok", "_accuracy"): float(merged[m].mean()) for m in METRICS},
                **{s: float(merged[s].mean()) for s in SCORES},
            })

    if not all_rows:
        raise RuntimeError("No prediction files were loaded. Check BASE_DIR and filenames.")

    all_data = pd.concat(all_rows, ignore_index=True)
    per_file_df = pd.DataFrame(per_file)
    return all_data, per_file_df

def mean_table(all_data: pd.DataFrame):
    cols = METRICS + SCORES
    out = all_data.groupby("model")[cols].mean().reset_index()
    out = out.rename(columns={m: m.replace("_ok", "_accuracy") for m in out.columns if m.endswith("_ok")})
    return out

def breakdown_table(all_data: pd.DataFrame, by_cols: list):
    cols = METRICS + SCORES
    out = all_data.groupby(["model"] + by_cols)[cols].mean().reset_index()
    out = out.rename(columns={m: m.replace("_ok", "_accuracy") for m in out.columns if m.endswith("_ok")})
    return out

def breakdown_table_with_overall(all_data: pd.DataFrame, by_cols: list):
    """
    Adds per-model "overall" row (so eval_by_difficulty includes overall metrics too).
    """
    detail = breakdown_table(all_data, by_cols)

    cols = METRICS + SCORES
    overall = (
        all_data
        .groupby("model")[cols]
        .mean()
        .reset_index()
    )
    overall = overall.rename(columns={m: m.replace("_ok", "_accuracy") for m in overall.columns if m.endswith("_ok")})
    for c in by_cols:
        overall[c] = "overall"

    overall = overall[detail.columns]
    return pd.concat([overall, detail], ignore_index=True)

# ============================================================
# 4) Significance
# ============================================================

def majority_vote_per_item(all_data: pd.DataFrame, metric: str) -> pd.DataFrame:
    item = (
        all_data
        .groupby(["model", "id"])[metric]
        .mean()
        .reset_index()
    )
    item[metric + "_vote"] = (item[metric] >= 0.5).astype(int)
    return item[["model", "id", metric + "_vote"]]

def significance_table(all_data: pd.DataFrame, metric: str, n_boot=20000, seed=42) -> pd.DataFrame:
    item_votes = majority_vote_per_item(all_data, metric=metric)
    models = sorted(item_votes["model"].unique())
    pivot = item_votes.pivot(index="id", columns="model", values=metric + "_vote").dropna()

    rows = []
    for a_name, b_name in combinations(models, 2):
        a = pivot[a_name].to_numpy()
        b = pivot[b_name].to_numpy()

        acc_a = float(a.mean())
        acc_b = float(b.mean())

        mcn = mcnemar_exact(a, b)
        diff_mean, lo, hi = bootstrap_ci_diff(a, b, n_boot=n_boot, seed=seed)

        rows.append({
            "metric": metric,
            "model_A": a_name,
            "model_B": b_name,
            "n_items": int(len(pivot)),
            "acc_A": acc_a,
            "acc_B": acc_b,
            "delta_acc_A_minus_B": diff_mean,
            "delta_ci95_lo": lo,
            "delta_ci95_hi": hi,
            "mcnemar_b01_A0_B1": mcn["b01"],
            "mcnemar_b10_A1_B0": mcn["b10"],
            "mcnemar_p_value": mcn["p_value"],
        })

    return pd.DataFrame(rows)

# ============================================================
# 4b) Extra evaluation: partial counts
# ============================================================

def partial_counts_table(all_data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, df in all_data.groupby("model"):
        n = len(df)

        q_part = int(df["query_partial_ok"].sum())
        q_full = int(df["query_ok"].sum())
        q_part_only = int(((df["query_partial_ok"]) & (~df["query_ok"])).sum())

        j_part = int(df["json_partial_ok"].sum())
        j_full = int(df["json_ok"].sum())
        j_part_only = int(((df["json_partial_ok"]) & (~df["json_ok"])).sum())

        rows.append({
            "model": model,
            "n": int(n),

            "query_partial_true_count": q_part,
            "query_partial_true_rate": (q_part / n) if n else 0.0,
            "query_full_true_count": q_full,
            "query_partial_only_count": q_part_only,

            "json_partial_true_count": j_part,
            "json_partial_true_rate": (j_part / n) if n else 0.0,
            "json_full_true_count": j_full,
            "json_partial_only_count": j_part_only,
        })

    return pd.DataFrame(rows)

# ============================================================
# 5) MAIN
# ============================================================

if __name__ == "__main__":
    GOLD_FILE = "json2_shifted.csv"

    # Files live in module_c_fine_grained/*
    # If you pass non-shifted names, we will auto-try *_shifted.csv
    GROUPS = {
        "gemma":   ["model_cg1_shifted.csv", "model_cg2_shifted.csv", "model_cg3_shifted.csv"],
        "mistral": ["model_cm1_shifted.csv", "model_cm2_shifted.csv", "model_cm3_shifted.csv"],
        "qwen":    ["model_cq1_shifted.csv", "model_cq2_shifted.csv", "model_cq3_shifted.csv"],
    }

    all_data, per_file_df = evaluate_9_files(GOLD_FILE, GROUPS)

    model_avg      = mean_table(all_data)
    partial_counts = partial_counts_table(all_data)

    # CHANGED: by_difficulty includes "overall" row per model
    by_difficulty = breakdown_table_with_overall(all_data, ["id_bucket"])

    by_path_cx    = breakdown_table(all_data, ["path_complexity_bucket"])
    by_query_cx   = breakdown_table(all_data, ["query_complexity_bucket"])

    per_file_df.to_csv("evalc_per_file.csv", index=False)
    model_avg.to_csv("evalc_model_avg.csv", index=False)
    partial_counts.to_csv("evalc_partial_counts.csv", index=False)
    all_data.to_csv("evalc_all_rows.csv", index=False)

    by_difficulty.to_csv("evalc_by_difficulty.csv", index=False)
    by_path_cx.to_csv("evalc_by_path_complexity.csv", index=False)
    by_query_cx.to_csv("evalc_by_query_complexity.csv", index=False)

    # significance (headline + composites)
    sig_overall_fullpath = significance_table(all_data, metric="full_path_ok", n_boot=20000, seed=42)
    sig_overall_fullpath.to_csv("significancec_overall_full_path_ok.csv", index=False)

    sig_overall_full_endpoint = significance_table(all_data, metric="full_endpoint_ok", n_boot=20000, seed=42)
    sig_overall_full_endpoint.to_csv("significancec_overall_full_endpoint_ok.csv", index=False)

    sig_overall_full_endpoint_json = significance_table(all_data, metric="full_endpoint_json_ok", n_boot=20000, seed=42)
    sig_overall_full_endpoint_json.to_csv("significancec_overall_full_endpoint_json_ok.csv", index=False)

    sig_overall_full_individual = significance_table(all_data, metric="full_individual_ok", n_boot=20000, seed=42)
    sig_overall_full_individual.to_csv("significancec_overall_full_individual_ok.csv", index=False)

    sig_overall_method_path = significance_table(all_data, metric="method_path_ok", n_boot=20000, seed=42)
    sig_overall_method_path.to_csv("significancec_overall_method_path_ok.csv", index=False)

    sig_overall_query_json = significance_table(all_data, metric="query_json_ok", n_boot=20000, seed=42)
    sig_overall_query_json.to_csv("significancec_overall_query_json_ok.csv", index=False)

    # partial significance
    sig_overall_query_partial = significance_table(all_data, metric="query_partial_ok", n_boot=20000, seed=42)
    sig_overall_query_partial.to_csv("significancec_overall_query_partial_ok.csv", index=False)

    sig_overall_json = significance_table(all_data, metric="json_ok", n_boot=20000, seed=42)
    sig_overall_json.to_csv("significancec_overall_json_ok.csv", index=False)

    sig_overall_json_partial = significance_table(all_data, metric="json_partial_ok", n_boot=20000, seed=42)
    sig_overall_json_partial.to_csv("significancec_overall_json_partial_ok.csv", index=False)

    print("Saved:")
    print("- evalc_per_file.csv")
    print("- evalc_model_avg.csv")
    print("- evalc_partial_counts.csv")
    print("- evalc_by_difficulty.csv  (includes overall rows)")
    print("- evalc_by_path_complexity.csv")
    print("- evalc_by_query_complexity.csv")
    print("- significancec_overall_full_path_ok.csv")
    print("- significancec_overall_full_endpoint_ok.csv")
    print("- significancec_overall_full_endpoint_json_ok.csv")
    print("- significancec_overall_full_individual_ok.csv")
    print("- significancec_overall_method_path_ok.csv")
    print("- significancec_overall_query_json_ok.csv")
    print("- significancec_overall_query_partial_ok.csv")
    print("- significancec_overall_json_ok.csv")
    print("- significancec_overall_json_partial_ok.csv")