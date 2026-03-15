# evaluate_method_A.py
# ------------------------------------------------------------
# PRED schema:
#   id,nl,raw,method,path,query,json
#
# RAW examples:
#   "GET /stations?offset=10 {json: None}"
#   "GET /locations/10/temperature/rollup?start=...&end=... {json: None}"
#   "POST /people {json: {""name"": ""Emilia"", ""email"": ""totestuser9...""}}"
#
# GOLD: json2.csv (schema auto-normalized)
#
# Outputs:
# - evalma_per_file.csv
# - evalma_model_avg.csv
# - evalma_partial_counts.csv
# - evalma_by_*.csv
# - asignificance_overall_*.csv
# ------------------------------------------------------------

import ast
import json
import math
import re
from itertools import combinations
from pathlib import Path
from urllib.parse import parse_qsl

import numpy as np
import pandas as pd

# ============================================================
# 0) RAW parsing (method/path/query/json from raw)
# ============================================================

RAW_RE = re.compile(
    r"""^\s*
    (?P<method>GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+
    (?P<endpoint>/\S+?)                               # /path or /path?qs
    (?:\s*\{json:\s*(?P<json>.+?)\s*\}\s*)?          # {json: ...}
    \s*$""",
    re.IGNORECASE | re.VERBOSE,
)

METHOD_RE = re.compile(r"^\s*(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\b", flags=re.I)


def parse_raw_into_parts(raw: str):
    """
    Returns (method, path, query, json_str)
    json_str returned as a JSON string or "".
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return "", "", "", ""

    s = str(raw).strip()
    if not s:
        return "", "", "", ""

    # fix doubled quotes in raw sometimes
    s2 = s.replace('""', '"')

    m = RAW_RE.match(s2)
    if not m:
        return "", "", "", ""

    method = (m.group("method") or "").strip().upper()
    endpoint = (m.group("endpoint") or "").strip()

    if "?" in endpoint:
        path, query = endpoint.split("?", 1)
    else:
        path, query = endpoint, ""

    j = (m.group("json") or "").strip()
    if j.lower() in {"none", "null", ""}:
        j = ""

    return method, path, query, j


# ============================================================
# 1) Normalization helpers
# ============================================================

def norm_method(x):
    return str(x).strip().upper() if pd.notna(x) else ""


def norm_path(x):
    s = str(x).strip() if pd.notna(x) else ""
    s = re.sub(r"\s+HTTP/\d(?:\.\d)?\s*$", "", s.strip())
    return s


def pred_query_to_str(q):
    if q is None or (isinstance(q, float) and pd.isna(q)):
        return ""

    if isinstance(q, dict):
        items = [(k, v) for k, v in q.items() if v is not None and str(v).strip() != ""]
        items.sort(key=lambda kv: kv[0])
        return "&".join(f"{k}={v}" for k, v in items)

    s = str(q).strip()
    if s.lower() in {"", "{}", "nan", "none", "null"}:
        return ""

    try:
        maybe = ast.literal_eval(s)
        if isinstance(maybe, dict):
            return pred_query_to_str(maybe)
    except Exception:
        pass

    s = s.lstrip("?")
    s = re.sub(r"\s+HTTP/\d(?:\.\d)?\s*$", "", s.strip())
    return s


def canonical_query(q) -> str:
    if q is None or (isinstance(q, float) and pd.isna(q)):
        return ""

    s = str(q).strip()
    if s.lower() in {"", "nan", "none", "null"}:
        return ""

    s = s.lstrip("?")
    s = re.sub(r"\s+HTTP/\d(?:\.\d)?\s*$", "", s.strip())

    pairs = parse_qsl(s, keep_blank_values=True, strict_parsing=False)
    pairs = [
        (k, v)
        for (k, v) in pairs
        if str(v).strip().lower() not in {"none", "null", "undefined"}
    ]
    pairs.sort(key=lambda kv: (kv[0], kv[1]))
    return "&".join(f"{k}={v}" for k, v in pairs)


def gold_query_norm(q):
    return canonical_query(q)


def normalize_full_endpoint_space_to_slash(s: str) -> str:
    """
    "GET /stations?x=1" -> "GET/stations?x=1"
    """
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = str(s).strip()
    return re.sub(r"^([A-Z]+)\s+/", r"\1/", s)


def normalize_fullpath_like(x: str) -> str:
    """
    Normalize:
      - "/stations/1?x=1"
      - "GET /stations/1?x=1"
      - "GET /stations/1?x=1 HTTP/1.1"
    to:
      - "/stations/1?x=1" with normalized query ordering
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

    if "?" in s:
        p, q = s.split("?", 1)
        qn = gold_query_norm(q)
        return f"{p.strip()}?{qn}" if qn else p.strip()

    return s.strip()


def build_fullpath_from_parts(path, query_str):
    path = norm_path(path)
    qs = (query_str or "").strip()
    return f"{path}?{qs}" if qs else path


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
        i = int(id_val)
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
# 2) Query partial scoring
# ============================================================

def query_to_dict(qs: str) -> dict:
    qs = (qs or "").strip().lstrip("?")
    if not qs:
        return {}
    return {k: v for k, v in parse_qsl(qs, keep_blank_values=True)}


def query_partial_score(pred_q: str, gold_q: str) -> float:
    """
    Fraction of GOLD keys that match in pred (key+value).
    """
    p = query_to_dict(pred_q)
    g = query_to_dict(gold_q)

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
# 3) JSON helpers: canonicalization + strict + partial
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
    if s.startswith("totestuser"):
        s = "testuser" + s[len("totestuser"):]
    return s


def json_to_obj(x):
    """
    Convert weird JSON cell formats into Python object.

    Accepts:
      - dict/list already
      - JSON string with doubled quotes {""a"":1}
      - python dict string "{'a': 1}"
      - raw fragment like '"start":"...","end":"..."' (wrapped into dict)

    Returns:
      - dict / list when parse succeeds
      - {} for empty/unparseable content
    """
    if _is_empty(x):
        return {}

    if isinstance(x, (dict, list)):
        return x

    s = str(x).strip()
    s = s.replace('""', '"')

    if s.lower() in {"none", "null"}:
        return {}

    try:
        return json.loads(s)
    except Exception:
        pass

    try:
        maybe = ast.literal_eval(s)
        if isinstance(maybe, (dict, list)):
            return maybe
    except Exception:
        pass

    frag = s.strip().strip(",")
    if ":" in frag and not frag.startswith("{"):
        try:
            return json.loads("{" + frag + "}")
        except Exception:
            return {}

    return {}


def _canon_json(obj):
    """
    Canonicalize JSON:
    - key order irrelevant
    - drop null/empty
    - normalize email "to." / "totestuser" prefix
    - metrics list order irrelevant
    - accept "metric" -> "metrics" if comma-separated
    """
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

        if (
            "metrics" in out
            and isinstance(out["metrics"], list)
            and all(isinstance(x, str) for x in out["metrics"])
        ):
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


def json_strict_equal(pred_raw, gold_raw) -> bool:
    """
    Strict parsed JSON equality:
    - parses both sides into Python objects
    - compares them directly
    - no canonicalization, no dropping nulls, no email fixes, no sorting
    """
    pred = json_to_obj(pred_raw)
    gold = json_to_obj(gold_raw)
    return pred == gold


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
# 4) Gold schema normalization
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
        "path_gold": ["path_gold", "path", "endpoint_path", "route"],
        "query_gold": ["query_gold", "query", "qs", "querystring"],
        "json_gold": ["json_gold", "json", "body", "payload"],
        "fullpath": ["fullpath", "full_endpoint", "endpoint", "gold_fullpath"],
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
# 5) Core evaluation
# ============================================================

METRICS = [
    "method_ok",
    "path_ok",
    "query_ok",
    "query_partial_ok",
    "json_ok",
    "json_strict_ok",
    "json_partial_ok",
    "full_path_ok",
    "full_path_json_ok",
]

SCORES = ["query_partial_score", "json_partial_score"]


def fill_from_raw(df: pd.DataFrame) -> pd.DataFrame:
    """
    If method/path/query/json are missing or empty, try to parse them from raw.
    """
    df = df.copy()

    for col in ["method", "path", "query", "json", "raw"]:
        if col not in df.columns:
            df[col] = ""

    parsed = df["raw"].apply(parse_raw_into_parts)
    df["raw_method"] = parsed.apply(lambda t: t[0])
    df["raw_path"] = parsed.apply(lambda t: t[1])
    df["raw_query"] = parsed.apply(lambda t: t[2])
    df["raw_json"] = parsed.apply(lambda t: t[3])

    def choose(a, b):
        a = "" if (a is None or (isinstance(a, float) and pd.isna(a))) else str(a).strip()
        b = "" if (b is None or (isinstance(b, float) and pd.isna(b))) else str(b).strip()
        return a if a != "" else b

    df["method"] = [choose(a, b) for a, b in zip(df["method"], df["raw_method"])]
    df["path"] = [choose(a, b) for a, b in zip(df["path"], df["raw_path"])]
    df["query"] = [choose(a, b) for a, b in zip(df["query"], df["raw_query"])]
    df["json"] = [choose(a, b) for a, b in zip(df["json"], df["raw_json"])]

    df = df.drop(columns=["raw_method", "raw_path", "raw_query", "raw_json"])
    return df


def evaluate(
    pred_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    query_partial_threshold: float = 0.5,
    json_partial_threshold: float = 0.5,
) -> pd.DataFrame:
    pred_df = pred_df.copy()
    gold_df = gold_df.copy()

    pred_df.columns = [c.strip() for c in pred_df.columns]
    gold_df.columns = [c.strip() for c in gold_df.columns]

    pred_df = fill_from_raw(pred_df)

    pred_df["id"] = pred_df["id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    gold_df["id"] = gold_df["id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()

    merged = pred_df.merge(gold_df, on="id", how="inner", suffixes=("_pred", "_gold"))

    # normalize
    merged["method_pred_n"] = merged["method"].apply(norm_method)
    merged["method_gold_n"] = merged["method_gold"].apply(norm_method)

    merged["path_pred_n"] = merged["path"].apply(norm_path)
    merged["path_gold_n"] = merged["path_gold"].apply(norm_path)

    merged["query_pred_s"] = merged["query"].apply(pred_query_to_str).apply(gold_query_norm)
    merged["query_gold_s"] = merged["query_gold"].apply(gold_query_norm)

    # strict endpoint correctness
    merged["method_ok"] = merged["method_pred_n"] == merged["method_gold_n"]
    merged["path_ok"] = merged["path_pred_n"] == merged["path_gold_n"]
    merged["query_ok"] = merged["query_pred_s"] == merged["query_gold_s"]
    

    # query partial
    merged["query_partial_score"] = merged.apply(
        lambda r: query_partial_score(r["query_pred_s"], r["query_gold_s"]),
        axis=1,
    )
    merged["query_partial_ok"] = merged["query_partial_score"] >= query_partial_threshold

    # json strict (parsed, no normalization)
    merged["json_strict_ok"] = merged.apply(
        lambda r: json_strict_equal(r.get("json", ""), r["json_gold"]),
        axis=1,
    )

    # json normalized equality
    merged["json_ok"] = merged.apply(
        lambda r: _canon_json(json_to_obj(r.get("json", "")))
        == _canon_json(json_to_obj(r["json_gold"])),
        axis=1,
    )

    # json partial
    merged["json_partial_score"] = merged.apply(
        lambda r: json_partial_score(r.get("json", ""), r["json_gold"]),
        axis=1,
    )
    merged["json_partial_ok"] = merged["json_partial_score"] >= json_partial_threshold

    # full path correctness
    merged["fullpath_pred_calc"] = merged.apply(
        lambda r: r["method_pred_n"] + build_fullpath_from_parts(r["path_pred_n"], r["query_pred_s"]),
        axis=1,
    )
    merged["fullpath_pred_calc"] = merged["fullpath_pred_calc"].apply(
        normalize_full_endpoint_space_to_slash
    )

    if "fullpath" in merged.columns:
        merged["fullpath_gold_n"] = merged["fullpath"].fillna("").astype(str).str.strip()
        merged["fullpath_gold_n"] = merged["fullpath_gold_n"].apply(
            normalize_full_endpoint_space_to_slash
        )
    else:
        merged["fullpath_gold_n"] = merged.apply(
            lambda r: normalize_full_endpoint_space_to_slash(
                r["method_gold_n"] + build_fullpath_from_parts(r["path_gold_n"], r["query_gold_s"])
            ),
            axis=1,
        )
    

    merged["full_path_ok"] = merged["fullpath_pred_calc"] == merged["fullpath_gold_n"]
    merged["full_path_json_ok"] = merged["full_path_ok"] & merged["json_ok"]
    merged["full_endpoint_ok"] = merged["full_path_ok"]
    merged["full_endpoint_json_ok"] = merged["full_path_json_ok"]

    # complexity + buckets
    merged["id_bucket"] = merged["id"].apply(id_bucket)

    # bucket by GOLD, not prediction
    merged["path_complexity"] = merged["path_gold_n"].apply(path_complexity)
    merged["path_complexity_bucket"] = merged["path_complexity"].apply(bucketize_path_complexity)

    merged["query_complexity"] = merged["query_gold_s"].apply(query_complexity)
    merged["query_complexity_bucket"] = merged["query_complexity"].apply(
        bucketize_query_complexity
    )

    return merged


# ============================================================
# 6) Significance + aggregation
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
        s += math.comb(n, i) * (p**i) * ((1 - p) ** (n - i))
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


def majority_vote_per_item(all_data: pd.DataFrame, metric: str) -> pd.DataFrame:
    item = all_data.groupby(["model", "id"])[metric].mean().reset_index()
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

        mcn = mcnemar_exact(a, b)
        diff_mean, lo, hi = bootstrap_ci_diff(a, b, n_boot=n_boot, seed=seed)

        rows.append(
            {
                "metric": metric,
                "model_A": a_name,
                "model_B": b_name,
                "n_items": int(len(pivot)),
                "acc_A": float(a.mean()),
                "acc_B": float(b.mean()),
                "delta_acc_A_minus_B": diff_mean,
                "delta_ci95_lo": lo,
                "delta_ci95_hi": hi,
                "mcnemar_b01_A0_B1": mcn["b01"],
                "mcnemar_b10_A1_B0": mcn["b10"],
                "mcnemar_p_value": mcn["p_value"],
            }
        )

    return pd.DataFrame(rows)


def evaluate_files(gold_file: str, groups: dict):
    gold = pd.read_csv(gold_file)
    gold = normalize_gold_columns(gold)

    all_rows = []
    per_file = []

    for model, files in groups.items():
        for f in files:
            pred = pd.read_csv(f)
            merged = evaluate(pred, gold)
            merged["model"] = model
            merged["run"] = f
            all_rows.append(merged)

            per_file.append(
                {
                    "model": model,
                    "file": f,
                    "n": len(merged),
                    **{m.replace("_ok", "_accuracy"): float(merged[m].mean()) for m in METRICS},
                }
            )

    all_data = pd.concat(all_rows, ignore_index=True)
    per_file_df = pd.DataFrame(per_file)
    return all_data, per_file_df


def mean_table(all_data: pd.DataFrame):
    cols = METRICS + SCORES
    return (
        all_data.groupby("model")[cols]
        .mean()
        .rename(columns={m: m.replace("_ok", "_accuracy") for m in cols if m.endswith("_ok")})
        .reset_index()
    )


def breakdown_table(all_data: pd.DataFrame, by_cols: list):
    cols = METRICS + SCORES
    return (
        all_data.groupby(["model"] + by_cols)[cols]
        .mean()
        .rename(columns={m: m.replace("_ok", "_accuracy") for m in cols if m.endswith("_ok")})
        .reset_index()
    )


def partial_counts_table(all_data: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for model, df in all_data.groupby("model"):
        n = len(df)

        q_part = int(df["query_partial_ok"].sum())
        q_full = int(df["query_ok"].sum())
        q_part_only = int(((df["query_partial_ok"]) & (~df["query_ok"])).sum())

        j_part = int(df["json_partial_ok"].sum())
        j_full = int(df["json_ok"].sum())
        j_strict = int(df["json_strict_ok"].sum())
        j_part_only = int(((df["json_partial_ok"]) & (~df["json_ok"])).sum())

        rows.append(
            {
                "model": model,
                "n": n,
                "query_partial_true_count": q_part,
                "query_partial_true_rate": q_part / n if n else 0.0,
                "query_full_true_count": q_full,
                "query_partial_only_count": q_part_only,
                "json_partial_true_count": j_part,
                "json_partial_true_rate": j_part / n if n else 0.0,
                "json_full_true_count": j_full,
                "json_strict_true_count": j_strict,
                "json_partial_only_count": j_part_only,
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# 7) MAIN
# ============================================================

if __name__ == "__main__":
    GOLD_FILE = "json2_shifted.csv"
    BASE_DIR = Path("model_a_fine_grained")

    GROUPS = {
        "gemma": [
            str(BASE_DIR / "outputgemma_shifted.csv"),
            str(BASE_DIR / "outputgemma1_shifted.csv"),
            str(BASE_DIR / "outputgemma2_shifted.csv"),
        ],
        "mistral": [
            str(BASE_DIR / "outputmistral_shifted.csv"),
            str(BASE_DIR / "outputmistral1_shifted.csv"),
            str(BASE_DIR / "outputmistral2_shifted.csv"),
        ],
        "qwen": [
            str(BASE_DIR / "outputqwen_shifted.csv"),
            str(BASE_DIR / "outputqwen1_shifted.csv"),
            str(BASE_DIR / "outputqwen2_shifted.csv"),
        ],
    }

    all_data, per_file_df = evaluate_files(GOLD_FILE, GROUPS)

    model_avg = mean_table(all_data)
    partial_counts = partial_counts_table(all_data)

    by_difficulty = breakdown_table(all_data, ["id_bucket"])
    by_path_cx = breakdown_table(all_data, ["path_complexity_bucket"])
    by_query_cx = breakdown_table(all_data, ["query_complexity_bucket"])

    per_file_df.to_csv("evalma_per_file.csv", index=False)
    model_avg.to_csv("evalma_model_avg.csv", index=False)
    partial_counts.to_csv("evalma_partial_counts.csv", index=False)
    by_difficulty.to_csv("evalma_by_difficulty.csv", index=False)
    by_path_cx.to_csv("evalma_by_path_complexity.csv", index=False)
    by_query_cx.to_csv("evalma_by_query_complexity.csv", index=False)
    all_data.to_csv("evalA_all_rows.csv", index=False)

    sig_fullpath = significance_table(all_data, metric="full_path_ok", n_boot=20000, seed=42)
    sig_fullpath.to_csv("asignificance_overall_full_path_ok.csv", index=False)

    sig_query_partial = significance_table(
        all_data, metric="query_partial_ok", n_boot=20000, seed=42
    )
    sig_query_partial.to_csv("asignificance_overall_query_partial_ok.csv", index=False)

    sig_json_partial = significance_table(
        all_data, metric="json_partial_ok", n_boot=20000, seed=42
    )
    sig_json_partial.to_csv("asignificance_overall_json_partial_ok.csv", index=False)

    sig_json_strict = significance_table(
        all_data, metric="json_strict_ok", n_boot=20000, seed=42
    )
    sig_json_strict.to_csv("asignificance_overall_json_strict_ok.csv", index=False)

    print("Saved:")
    print("- evalma_per_file.csv")
    print("- evalma_model_avg.csv")
    print("- evalma_partial_counts.csv")
    print("- evalma_by_difficulty.csv")
    print("- evalma_by_path_complexity.csv")
    print("- evalma_by_query_complexity.csv")
    print("- asignificance_overall_full_path_ok.csv")
    print("- asignificance_overall_query_partial_ok.csv")
    print("- asignificance_overall_json_partial_ok.csv")
    print("- asignificance_overall_json_strict_ok.csv")