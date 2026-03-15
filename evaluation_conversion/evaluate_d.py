# evaluation_method_d_converted.py
# ------------------------------------------------------------
# Evaluates converted routed CSVs against GOLD
# Expected prediction columns:
#   ID;NL;method;path;query;error;json;tool_name;method+path+query;api_line;arguments
#
# Changes vs old script:
# - NO requestline
# - uses "method+path+query" as main endpoint string
# - adds error taxonomy tables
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
BASE_DIR = Path("module_d_fine_grained")

# ============================================================
# 0) Normalization helpers
# ============================================================

METHOD_RE = re.compile(r"^\s*(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\b", flags=re.I)

def norm_method(x):
    return (str(x).strip().upper() if pd.notna(x) else "")

def norm_path(x):
    s = (str(x).strip() if pd.notna(x) else "")
    s = re.sub(r"\s+HTTP/\d(?:\.\d)?\s*$", "", s.strip())
    return s

def normalize_full_endpoint_space_to_slash(s: str) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = str(s).strip()
    return re.sub(r"^([A-Z]+)\s+/", r"\1/", s)

def canonical_query(q) -> str:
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

def build_method_path_query(method, path, query_str):
    m = norm_method(method)
    p = norm_path(path)
    q = (query_str or "").strip()
    if not m and not p:
        return ""
    if q:
        return f"{m}{p}?{q}"
    return f"{m}{p}"

def normalize_fullpath_like(x: str) -> str:
    """
    Normalize strings like:
      - "/stations/1?x=1"
      - "GET/stations/1?x=1"
      - "GET /stations/1?x=1"
    to a comparable form:
      - "/stations/1?x=1"
    """
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    s = str(x).strip()
    s = normalize_full_endpoint_space_to_slash(s)
    s = re.sub(r"\s+HTTP/\d(?:\.\d)?\s*$", "", s.strip())

    m = METHOD_RE.match(s)
    if m:
        s = s[m.end():].strip()

    if not s:
        return ""

    if s.startswith("/"):
        pass
    elif s and not s.startswith("/"):
        # if something like stations/1
        if "/" in s:
            s = "/" + s.lstrip("/")

    if "?" in s:
        p, q = s.split("?", 1)
        qn = gold_query_norm(q)
        return f"{p.strip()}?{qn}" if qn else p.strip()

    return s.strip()

def path_complexity(path):
    segs = [s for s in norm_path(path).split("/") if s]
    return len(segs)

def query_complexity(qs):
    qs = (qs or "").strip()
    if not qs:
        return 0
    return len([p for p in qs.split("&") if p])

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
# 0b) Query partial scoring
# ============================================================

def query_to_multidict(qs: str) -> dict:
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
    p = query_to_multidict(pred_q)
    g = query_to_multidict(gold_q)
    if not p and not g:
        return 1.0
    if not g:
        return 1.0
    if not p:
        return 0.0
    keys = list(g.keys())
    correct = sum(1 for k in keys if (k in p and p[k] == g[k]))
    return correct / len(keys) if keys else 1.0

# ============================================================
# 0c) JSON canonicalization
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

def _canon_json(obj):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if _is_empty(v):
                continue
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
# 0d) Gold normalization
# ============================================================

def normalize_gold_columns(gold: pd.DataFrame) -> pd.DataFrame:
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

    return gold

# ============================================================
# Error taxonomy
# ============================================================

def normalize_error_value(x) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "no_error"
    s = str(x).strip()
    if s == "":
        return "no_error"
    return s

def coarse_error_type(err: str) -> str:
    e = normalize_error_value(err).lower()

    if e == "no_error":
        return "no_error"
    if "parse_error" in e or "failed to parse" in e:
        return "parse_error"
    if "invalid_router_output" in e or "invalid tool" in e:
        return "invalid_router_output"
    if "missing_required_path_params" in e:
        return "missing_required_path_params"
    if "unfilled_path_template" in e:
        return "unfilled_path_template"
    if "model_error" in e:
        return "model_error"
    if "warning" in e or "missing required args" in e or "dropped unknown args" in e:
        return "warning"
    return "other_error"

def error_taxonomy_tables(all_data: pd.DataFrame):
    df = all_data.copy()
    df["error_norm"] = df["error"].apply(normalize_error_value)
    df["error_type"] = df["error_norm"].apply(coarse_error_type)

    overall = (
        df.groupby("error_type")
        .size()
        .reset_index(name="count")
        .sort_values(["count", "error_type"], ascending=[False, True])
    )
    overall["rate"] = overall["count"] / len(df) if len(df) else 0.0

    per_model = (
        df.groupby(["model", "error_type"])
        .size()
        .reset_index(name="count")
        .sort_values(["model", "count", "error_type"], ascending=[True, False, True])
    )
    totals = df.groupby("model").size().rename("n_total").reset_index()
    per_model = per_model.merge(totals, on="model", how="left")
    per_model["rate"] = per_model["count"] / per_model["n_total"]

    detailed = (
        df.groupby(["model", "error_norm"])
        .size()
        .reset_index(name="count")
        .sort_values(["model", "count", "error_norm"], ascending=[True, False, True])
    )
    detailed = detailed.merge(totals, on="model", how="left")
    detailed["rate"] = detailed["count"] / detailed["n_total"]

    return overall, per_model, detailed

# ============================================================
# 1) Core evaluation
# ============================================================

METRICS = [
    "method_ok",
    "path_ok",
    "query_ok",
    "query_partial_ok",
    "json_ok",
    "json_partial_ok",
    "full_endpoint_ok",
    "method_path_ok",
    "query_json_ok",
    "full_individual_ok",
    "full_endpoint_json_ok",
]

SCORES = ["query_partial_score", "json_partial_score"]

def evaluate(pred_df: pd.DataFrame, gold_df: pd.DataFrame,
             query_partial_threshold: float = 0.5,
             json_partial_threshold: float = 0.5) -> pd.DataFrame:
    pred_df = pred_df.copy()
    gold_df = gold_df.copy()

    pred_df.columns = [c.strip() for c in pred_df.columns]
    gold_df.columns = [c.strip() for c in gold_df.columns]

    # Normalize converted schema names
    if "ID" in pred_df.columns and "id" not in pred_df.columns:
        pred_df = pred_df.rename(columns={"ID": "id"})
    if "NL" in pred_df.columns and "nl" not in pred_df.columns:
        pred_df = pred_df.rename(columns={"NL": "nl"})
    if "method+path+query" in pred_df.columns and "full_endpoint" not in pred_df.columns:
        pred_df = pred_df.rename(columns={"method+path+query": "full_endpoint"})

    pred_df["id"] = pred_df["id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    gold_df["id"] = gold_df["id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()

    merged = pred_df.merge(gold_df, on="id", how="inner", suffixes=("_pred", "_gold"))

    def pick(col_base):
        if col_base + "_pred" in merged.columns:
            return col_base + "_pred"
        if col_base in merged.columns:
            return col_base
        return None

    pred_method_col = pick("method")
    pred_path_col = pick("path")
    pred_query_col = pick("query")
    pred_json_col = pick("json")
    pred_full_endpoint_col = pick("full_endpoint")
    pred_error_col = pick("error")

    method_gold_col = "method_gold"
    path_gold_col = "path_gold"
    query_gold_col = "query_gold"
    json_gold_col = "json_gold"
    fullpath_gold_col = "fullpath" if "fullpath" in merged.columns else None

    merged["method_pred_n"] = merged[pred_method_col].apply(norm_method) if pred_method_col else ""
    merged["method_gold_n"] = merged[method_gold_col].apply(norm_method)

    merged["path_pred_n"] = merged[pred_path_col].apply(norm_path) if pred_path_col else ""
    merged["path_gold_n"] = merged[path_gold_col].apply(norm_path)

    merged["query_pred_s"] = merged[pred_query_col].apply(pred_query_to_str) if pred_query_col else ""
    merged["query_gold_s"] = merged[query_gold_col].apply(gold_query_norm)

    merged["method_ok"] = merged["method_pred_n"] == merged["method_gold_n"]
    merged["path_ok"] = merged["path_pred_n"] == merged["path_gold_n"]
    merged["query_ok"] = merged["query_pred_s"] == merged["query_gold_s"]

    merged["query_partial_score"] = merged.apply(
        lambda r: query_partial_score(r["query_pred_s"], r["query_gold_s"]), axis=1
    )
    merged["query_partial_ok"] = merged["query_partial_score"] >= query_partial_threshold

    merged["json_ok"] = merged.apply(
        lambda r: json_superset_ok(r[pred_json_col] if pred_json_col else "", r[json_gold_col]),
        axis=1
    )
    merged["json_partial_score"] = merged.apply(
        lambda r: json_partial_score(r[pred_json_col] if pred_json_col else "", r[json_gold_col]),
        axis=1
    )
    merged["json_partial_ok"] = merged["json_partial_score"] >= json_partial_threshold

    merged["method_path_ok"] = merged["method_ok"] & merged["path_ok"]
    merged["query_json_ok"] = merged["query_ok"] & merged["json_ok"]
    merged["full_individual_ok"] = merged["method_ok"] & merged["path_ok"] & merged["query_ok"] & merged["json_ok"]

    if fullpath_gold_col:
        merged["fullpath_gold_norm"] = merged[fullpath_gold_col].apply(normalize_fullpath_like)
    else:
        merged["fullpath_gold_norm"] = merged.apply(
            lambda r: normalize_fullpath_like(build_fullpath_from_parts(r["path_gold_n"], r["query_gold_s"])),
            axis=1
        )

    # Normalize predicted full endpoint from converted field
    if pred_full_endpoint_col:
        merged["full_endpoint_pred_norm"] = merged[pred_full_endpoint_col].apply(normalize_fullpath_like)
    else:
        merged["full_endpoint_pred_norm"] = merged.apply(
            lambda r: normalize_fullpath_like(build_fullpath_from_parts(r["path_pred_n"], r["query_pred_s"])),
            axis=1
        )

    merged["full_endpoint_ok"] = merged["full_endpoint_pred_norm"] == merged["fullpath_gold_norm"]
    merged["full_endpoint_json_ok"] = merged["full_endpoint_ok"] & merged["json_ok"]

    merged["id_bucket"] = merged["id"].apply(id_bucket)
    merged["path_complexity"] = merged["path_gold_n"].apply(path_complexity)
    merged["path_complexity_bucket"] = merged["path_complexity"].apply(bucketize_path_complexity)
    merged["query_complexity"] = merged["query_gold_s"].apply(query_complexity)
    merged["query_complexity_bucket"] = merged["query_complexity"].apply(bucketize_query_complexity)

    if pred_error_col:
        merged["error"] = merged[pred_error_col].apply(normalize_error_value)
    else:
        merged["error"] = "no_error"

    return merged

# ============================================================
# 2) Bootstrap + McNemar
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
# 3) Evaluate files + aggregation
# ============================================================

def _with_shifted_suffix(fname: str) -> str:
    name = Path(fname).name
    if name.endswith("_shifted.csv"):
        return name
    if name.lower().endswith(".csv"):
        stem = name[:-4]
        return f"{stem}_shifted.csv"
    return f"{name}_shifted.csv"

def _resolve_pred_path(fname: str) -> Path:
    p = Path(fname)
    if p.exists():
        return p

    p2 = BASE_DIR / fname
    if p2.exists():
        return p2

    p3 = BASE_DIR / _with_shifted_suffix(fname)
    return p3

def evaluate_files(gold_file: str, groups: dict):
    gold = pd.read_csv(gold_file)
    gold = normalize_gold_columns(gold)

    all_rows = []
    per_file = []

    for model, files in groups.items():
        for f in files:
            fpath = _resolve_pred_path(f)
            if not fpath.exists():
                print(f"⚠️ Missing pred file: {fpath}")
                continue

            pred = pd.read_csv(fpath, sep=";")
            merged = evaluate(pred, gold)
            merged["model"] = model
            merged["run"] = str(fpath)
            all_rows.append(merged)

            per_file.append({
                "model": model,
                "file": str(fpath),
                "n": len(merged),
                **{m.replace("_ok", "_accuracy"): float(merged[m].mean()) for m in METRICS}
            })

    if not all_rows:
        raise RuntimeError("No prediction files were loaded. Check BASE_DIR and filenames.")

    all_data = pd.concat(all_rows, ignore_index=True)
    per_file_df = pd.DataFrame(per_file)
    return all_data, per_file_df

def mean_table(all_data: pd.DataFrame):
    cols = METRICS + SCORES
    return (
        all_data
        .groupby("model")[cols]
        .mean()
        .rename(columns={m: m.replace("_ok", "_accuracy") for m in cols if m.endswith("_ok")})
        .reset_index()
    )

def breakdown_table(all_data: pd.DataFrame, by_cols: list):
    cols = METRICS + SCORES
    return (
        all_data
        .groupby(["model"] + by_cols)[cols]
        .mean()
        .rename(columns={m: m.replace("_ok", "_accuracy") for m in cols if m.endswith("_ok")})
        .reset_index()
    )

def breakdown_table_with_overall(all_data: pd.DataFrame, by_cols: list) -> pd.DataFrame:
    detail = breakdown_table(all_data, by_cols=by_cols)

    cols = METRICS + SCORES
    overall = (
        all_data
        .groupby("model")[cols]
        .mean()
        .rename(columns={m: m.replace("_ok", "_accuracy") for m in cols if m.endswith("_ok")})
        .reset_index()
    )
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
# 4b) Partial counts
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
            "n": n,
            "query_partial_true_count": q_part,
            "query_partial_true_rate": q_part / n if n else 0.0,
            "query_full_true_count": q_full,
            "query_partial_only_count": q_part_only,
            "json_partial_true_count": j_part,
            "json_partial_true_rate": j_part / n if n else 0.0,
            "json_full_true_count": j_full,
            "json_partial_only_count": j_part_only,
        })

    return pd.DataFrame(rows)

# ============================================================
# 5) MAIN
# ============================================================

if __name__ == "__main__":
    GOLD_FILE = "json2_shifted.csv"

    GROUPS = {
        "mistral_new": [
            "mistralrouted_decoded_converted.csv",
            "mistral1routed_decoded_converted.csv",
            "mistral2routed_decoded_converted.csv",
        ],
        "qwen_new": [
            "qwenrouted_decoded_converted.csv",
            "qwen1routed_decoded_converted.csv",
            "qwen2routed_decoded_converted.csv",
        ],
        "gemma_new": [
            "gemmarouted_decoded_converted.csv",
            "gemma1routed_decoded_converted.csv",
            "gemma2routed_decoded_converted.csv",
        ],
    }

    all_data, per_file_df = evaluate_files(GOLD_FILE, GROUPS)

    model_avg = mean_table(all_data)
    partial_counts = partial_counts_table(all_data)
    by_difficulty = breakdown_table_with_overall(all_data, ["id_bucket"])
    by_path_cx = breakdown_table(all_data, ["path_complexity_bucket"])
    by_query_cx = breakdown_table(all_data, ["query_complexity_bucket"])

    # NEW: error taxonomy
    err_overall, err_per_model_type, err_per_model_detail = error_taxonomy_tables(all_data)

    # Save core tables
    per_file_df.to_csv("evald_per_file.csv", index=False)
    model_avg.to_csv("evald_model_avg.csv", index=False)
    partial_counts.to_csv("evald_partial_counts.csv", index=False)
    by_difficulty.to_csv("evald_by_difficulty.csv", index=False)
    by_path_cx.to_csv("evald_by_path_complexity.csv", index=False)
    by_query_cx.to_csv("evald_by_query_complexity.csv", index=False)
    all_data.to_csv("evalD_all_rows.csv", index=False)

    # Save error taxonomy
    err_overall.to_csv("evald_error_taxonomy_overall.csv", index=False)
    err_per_model_type.to_csv("evald_error_taxonomy_by_model_type.csv", index=False)
    err_per_model_detail.to_csv("evald_error_taxonomy_by_model_detail.csv", index=False)

    # Significance
    sig_full_endpoint = significance_table(all_data, metric="full_endpoint_ok", n_boot=20000, seed=42)
    sig_full_endpoint.to_csv("significanced_overall_full_endpoint_ok.csv", index=False)

    sig_full_endpoint_json = significance_table(all_data, metric="full_endpoint_json_ok", n_boot=20000, seed=42)
    sig_full_endpoint_json.to_csv("significanced_overall_full_endpoint_json_ok.csv", index=False)

    sig_full_individual = significance_table(all_data, metric="full_individual_ok", n_boot=20000, seed=42)
    sig_full_individual.to_csv("significanced_overall_full_individual_ok.csv", index=False)

    sig_method_path = significance_table(all_data, metric="method_path_ok", n_boot=20000, seed=42)
    sig_method_path.to_csv("significanced_overall_method_path_ok.csv", index=False)

    sig_query_json = significance_table(all_data, metric="query_json_ok", n_boot=20000, seed=42)
    sig_query_json.to_csv("significanced_overall_query_json_ok.csv", index=False)

    sig_query_partial = significance_table(all_data, metric="query_partial_ok", n_boot=20000, seed=42)
    sig_query_partial.to_csv("significanced_overall_query_partial_ok.csv", index=False)

    sig_json_partial = significance_table(all_data, metric="json_partial_ok", n_boot=20000, seed=42)
    sig_json_partial.to_csv("significanced_overall_json_partial_ok.csv", index=False)

    print("Saved:")
    print("- evald_per_file.csv")
    print("- evald_model_avg.csv")
    print("- evald_partial_counts.csv")
    print("- evald_by_difficulty.csv")
    print("- evald_by_path_complexity.csv")
    print("- evald_by_query_complexity.csv")
    print("- evald_error_taxonomy_overall.csv")
    print("- evald_error_taxonomy_by_model_type.csv")
    print("- evald_error_taxonomy_by_model_detail.csv")
    print("- significanced_overall_full_endpoint_ok.csv")
    print("- significanced_overall_full_endpoint_json_ok.csv")
    print("- significanced_overall_full_individual_ok.csv")
    print("- significanced_overall_method_path_ok.csv")
    print("- significanced_overall_query_json_ok.csv")
    print("- significanced_overall_query_partial_ok.csv")
    print("- significanced_overall_json_partial_ok.csv")