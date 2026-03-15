# evaluation_ed.py (or put into a helper module and import it)
from evaluate import plotgraph, exact_method, exact_path, exact_method_path, exact_query_path,exact_method_path_json
import evaluate

import re
import json
import pandas as pd
from urllib.parse import parse_qsl
from typing import Any, Tuple


# -------------------------
# Helpers: request/payload split
# -------------------------

def add_request_payload(df: pd.DataFrame) -> pd.DataFrame:
    """
    Splits df['raw'] like:
      'GET /stations?limit=60 {header: None, json: {...}}'
    into:
      df['request'] = 'GET /stations?limit=60'
      df['payload'] = '{header: None, json: {...}}'
    """
    df = df.copy()
    parts = df["raw"].astype(str).str.partition("{")  # col0 left, col1 sep, col2 right
    df["request"] = parts[0].str.strip()
    df["payload"] = ("{" + parts[2]).where(parts[1] != "", "").str.strip()
    return df


# -------------------------
# Helpers: normalize request/fullpath for exact match
# -------------------------

def _normalize_fullpath(series: pd.Series) -> pd.Series:
    """
    Canonicalize strings so these become identical:
      - 'GET /stations?limit=60'
      - 'get   /stations ? limit=60'
      - 'GET/stations?limit=60'
    -> 'GET/stations?limit=60'
    """
    s = series.fillna("").astype(str).str.strip()

    # collapse whitespace
    s = s.str.replace(r"\s+", " ", regex=True)

    # uppercase the method token at start (if present)
    s = s.str.replace(r"^([A-Za-z]+)", lambda m: m.group(1).upper(), regex=True)

    # ensure exactly one "/" after method, remove spaces and extra slashes
    # "GET /x" or "GET//x" or "GET   /x" -> "GET/x"
    s = s.str.replace(r"^([A-Z]+)\s*/+\s*", r"\1/", regex=True)
    s = s.str.replace(r"^([A-Z]+)\s+/*", r"\1/", regex=True)

    # remove accidental double slashes after METHOD/
    s = s.str.replace(r"^([A-Z]+)/{2,}", r"\1/", regex=True)

    # normalize spaces around query punctuation
    s = s.str.replace(r"\s*\?\s*", "?", regex=True)
    s = s.str.replace(r"\s*&\s*", "&", regex=True)
    s = s.str.replace(r"\s*=\s*", "=", regex=True)

    # collapse multiple '?' to one
    s = s.str.replace(r"\?{2,}", "?", regex=True)

    return s


# -------------------------
# Helpers: JSON normalization + extraction
# -------------------------

_json_obj_re = re.compile(r"\{.*\}", re.DOTALL)
_json_field_re = re.compile(r"json\s*:\s*(\{.*\})", re.DOTALL)

def _canonical(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _canonical(obj[k]) for k in sorted(obj.keys())}
    if isinstance(obj, list):
        return [_canonical(x) for x in obj]
    return obj

def extract_json_from_payload(payload: Any) -> str:
    if pd.isna(payload):
        return ""
    t = str(payload).strip()
    t = t.replace('""', '"')

    m = _json_field_re.search(t)
    if m:
        return m.group(1)

    m2 = _json_obj_re.search(t)
    return m2.group(0) if m2 else ""

def normalize_json_str(s: Any) -> str:
    if pd.isna(s):
        return ""

    t = str(s).strip()
    if not t:
        return ""

    t = t.replace('""', '"')

    m = _json_obj_re.search(t)
    if not m:
        return ""
    t = m.group(0)

    t = t.rstrip().rstrip(")")
    t = re.sub(r",\s*}", "}", t)
    t = re.sub(r",\s*]", "]", t)

    try:
        obj = json.loads(t)
    except Exception:
        return ""

    canon = _canonical(obj)
    return json.dumps(canon, separators=(",", ":"), ensure_ascii=False)


# -------------------------
# Helpers: Query normalization (order-insensitive)
# -------------------------

def normalize_query(q: Any) -> Tuple[Tuple[str, str], ...]:
    if pd.isna(q):
        return tuple()

    s = str(q).strip()
    if not s:
        return tuple()

    if s.startswith("?"):
        s = s[1:]

    pairs = parse_qsl(s, keep_blank_values=True)
    return tuple(sorted((k.strip(), v.strip()) for k, v in pairs))


# -------------------------
# Metrics: path/query bucketing
# -------------------------

def count_parameter_exact(df_gold: pd.DataFrame, df_pred: pd.DataFrame):
    df_pred = df_pred.copy()

    one   = df_pred[df_pred["path"].fillna("").str.count("/") == 1].copy()
    two   = df_pred[df_pred["path"].fillna("").str.count("/") == 2].copy()
    three = df_pred[df_pred["path"].fillna("").str.count("/") >  2].copy()

    def pct_same(m: pd.DataFrame) -> float:
        if len(m) == 0:
            return 0.0
        a = m["path_df"].astype(str).str.strip()
        b = m["path_df1"].astype(str).str.strip()
        return a.eq(b).mean() * 100

    m_all = df_pred.merge(df_gold[["id", "path"]], on="id", how="left", suffixes=("_df", "_df1"))
    m1 = one.merge(df_gold[["id", "path"]], on="id", how="left", suffixes=("_df", "_df1"))
    m2 = two.merge(df_gold[["id", "path"]], on="id", how="left", suffixes=("_df", "_df1"))
    m3 = three.merge(df_gold[["id", "path"]], on="id", how="left", suffixes=("_df", "_df1"))

    return [pct_same(m_all), pct_same(m1), pct_same(m2), pct_same(m3)]


def count_query_exact(df_gold: pd.DataFrame, df_pred: pd.DataFrame):
    df_pred = df_pred.copy()
    df_gold = df_gold.copy()

    df_pred["query_norm"] = df_pred["query"].apply(normalize_query)
    df_pred["q_n"] = df_pred["query_norm"].apply(len)

    df_gold["query_norm"] = df_gold["query"].apply(normalize_query)

    m_all = df_pred.merge(df_gold[["id", "query_norm"]], on="id", how="left", suffixes=("_pred", "_gold"))
    m_all["same_query"] = m_all["query_norm_pred"].eq(m_all["query_norm_gold"])

    m1 = m_all[m_all["q_n"] == 1]
    m2 = m_all[m_all["q_n"] == 2]
    m3 = m_all[m_all["q_n"] >= 3]

    def pct(m: pd.DataFrame) -> float:
        return (m["same_query"].mean() * 100) if len(m) else 0.0

    return [pct(m_all), pct(m1), pct(m2), pct(m3)]


# -------------------------
# JSON-only metric
# -------------------------

def json_exact_all(df_pred: pd.DataFrame, df_gold: pd.DataFrame):
    df_pred = add_request_payload(df_pred)

    pred_json_raw  = df_pred["payload"].apply(extract_json_from_payload)
    pred_json_norm = pred_json_raw.apply(normalize_json_str)
    gold_json_norm = df_gold["json"].apply(normalize_json_str)

    exact = pred_json_norm.eq(gold_json_norm)

    percent_equal  = exact.to_numpy().mean() * 100
    percent_low    = exact.iloc[:50].to_numpy().mean() * 100
    percent_medium = exact.iloc[50:150].to_numpy().mean() * 100
    percent_high   = exact.iloc[150:200].to_numpy().mean() * 100
    return [percent_equal, percent_low, percent_medium, percent_high]


# -------------------------
# DIRECT metrics (fixed)
# -------------------------

def direct_method(df_pred: pd.DataFrame, df_gold: pd.DataFrame):
    """
    FIXED: normalizes both pred request and gold fullpath before comparing.
    """
    df_pred = add_request_payload(df_pred)

    req_pred = _normalize_fullpath(df_pred["request"])
    req_gold = _normalize_fullpath(df_gold["fullpath"])

    exact = evaluate._eq_series(req_pred, req_gold)

    percent_equal  = exact.to_numpy().mean() * 100
    percent_low    = exact.iloc[:50].to_numpy().mean() * 100
    percent_medium = exact.iloc[50:150].to_numpy().mean() * 100
    percent_high   = exact.iloc[150:200].to_numpy().mean() * 100
    return [percent_equal, percent_low, percent_medium, percent_high]


def direct_method_json(df_pred: pd.DataFrame, df_gold: pd.DataFrame):
    """
    FIXED: normalizes request/fullpath + semantic JSON equality.
    Returns one list so mean_std() works.
    """
    df_pred = add_request_payload(df_pred)

    req_pred = _normalize_fullpath(df_pred["request"])
    req_gold = _normalize_fullpath(df_gold["fullpath"])
    eq_req = evaluate._eq_series(req_pred, req_gold)

    pred_json_raw  = df_pred["payload"].apply(extract_json_from_payload)
    pred_json_norm = pred_json_raw.apply(normalize_json_str)
    gold_json_norm = df_gold["json"].apply(normalize_json_str)
    eq_json = pred_json_norm.eq(gold_json_norm)

    exact = eq_req & eq_json

    percent_equal  = exact.to_numpy().mean() * 100
    percent_low    = exact.iloc[:50].to_numpy().mean() * 100
    percent_medium = exact.iloc[50:150].to_numpy().mean() * 100
    percent_high   = exact.iloc[150:200].to_numpy().mean() * 100
    return [percent_equal, percent_low, percent_medium, percent_high]


# -------------------------
# Quick sanity check
# -------------------------

def quick_sanity_check(df_pred: pd.DataFrame, df_gold: pd.DataFrame, n: int = 5):
    """
    Prints a few raw pairs and shows how many match before/after normalization.
    """
    tmp = add_request_payload(df_pred)
    req_raw = tmp["request"].astype(str)
    gold_raw = df_gold["fullpath"].astype(str)

    print("\n--- QUICK SANITY CHECK (first rows) ---")
    for i in range(min(n, len(tmp))):
        print(f"[{i}] pred request: {req_raw.iloc[i]}")
        print(f"    gold fullpath: {gold_raw.iloc[i]}")
        print(f"    pred norm:     {_normalize_fullpath(req_raw.iloc[i:i+1]).iloc[0]}")
        print(f"    gold norm:     {_normalize_fullpath(gold_raw.iloc[i:i+1]).iloc[0]}")
        print()

    before = req_raw.str.strip().eq(gold_raw.str.strip())
    after  = _normalize_fullpath(req_raw).eq(_normalize_fullpath(gold_raw))

    print("matches BEFORE normalization:", int(before.sum()), "/", len(before))
    print("matches AFTER  normalization:", int(after.sum()),  "/", len(after))
    print(after.value_counts(dropna=False))


# -------------------------
# Main
# -------------------------

def main():
    
    file="json2.csv"
    file1=r"outputcgemma.csv"
    file2=r"outputcgemma1.csv"
    file3=r"outputcgemma2.csv"
    file4=r"outputcmistral.csv"
    file5=r"outputcmistral1.csv"
    file6=r"outputcmistral2.csv"
    file7=r"outputcqwen.csv"
    file8=r"outputcqwen1.csv"
    file9=r"outputcqwen2.csv"

    jsonfile = pd.read_csv(file)

    df_gemma  = pd.read_csv(file1)
    df_gemma1 = pd.read_csv(file2)
    df_gemma2 = pd.read_csv(file3)

    df_mistral  = pd.read_csv(file4)
    df_mistral1 = pd.read_csv(file5)
    df_mistral2 = pd.read_csv(file6)

    df_qwen  = pd.read_csv(file7)
    df_qwen1 = pd.read_csv(file8)
    df_qwen2 = pd.read_csv(file9)

    # sanity check: IDs
    evaluate.check_ids(jsonfile, "gold")
    evaluate.check_ids(df_gemma, "gemma1")
    evaluate.check_ids(df_gemma1, "gemma2")
    evaluate.check_ids(df_gemma2, "gemma3")
    evaluate.check_ids(df_mistral, "mistral1")
    evaluate.check_ids(df_mistral1, "mistral2")
    evaluate.check_ids(df_mistral2, "mistral3")
    evaluate.check_ids(df_qwen, "qwen1")
    evaluate.check_ids(df_qwen1, "qwen2")
    evaluate.check_ids(df_qwen2, "qwen3")

    print("same IDs in same order?", evaluate._ensure_id(df_qwen)["ID"].equals(evaluate._ensure_id(jsonfile)["ID"]))
    print("same set of IDs?", set(evaluate._ensure_id(df_qwen)["ID"].dropna().tolist()) == set(evaluate._ensure_id(jsonfile)["ID"].dropna().tolist()))

    # ---- QUICK SANITY CHECK (run once; pick any model) ----
    quick_sanity_check(df_gemma, jsonfile, n=5)

    # ---------------- METHOD ----------------
    correct_method_gemma = [
        exact_method(df_gemma,  jsonfile),
        exact_method(df_gemma1, jsonfile),
        exact_method(df_gemma2, jsonfile),
    ]
    correct_method_mistral = [
        exact_method(df_mistral,  jsonfile),
        exact_method(df_mistral1, jsonfile),
        exact_method(df_mistral2, jsonfile),
    ]
    correct_method_qwen = [
        exact_method(df_qwen,  jsonfile),
        exact_method(df_qwen1, jsonfile),
        exact_method(df_qwen2, jsonfile),
    ]

    gemma_mean, gemma_std = evaluate.mean_std(correct_method_gemma)
    mistral_mean, mistral_std = evaluate.mean_std(correct_method_mistral)
    qwen_mean, qwen_std = evaluate.mean_std(correct_method_qwen)

    plotgraph("method", gemma_mean, mistral_mean, qwen_mean,
              gemma_std, mistral_std, qwen_std,
              ylim=(0, 105),
              savepath="models_by_method.png")

    # ---------------- PATH ----------------
    correct_path_gemma = [
        exact_path(df_gemma,  jsonfile),
        exact_path(df_gemma1, jsonfile),
        exact_path(df_gemma2, jsonfile),
    ]
    correct_path_mistral = [
        exact_path(df_mistral,  jsonfile),
        exact_path(df_mistral1, jsonfile),
        exact_path(df_mistral2, jsonfile),
    ]
    correct_path_qwen = [
        exact_path(df_qwen,  jsonfile),
        exact_path(df_qwen1, jsonfile),
        exact_path(df_qwen2, jsonfile),
    ]

    gemma_mean_p, gemma_std_p = evaluate.mean_std(correct_path_gemma)
    mistral_mean_p, mistral_std_p = evaluate.mean_std(correct_path_mistral)
    qwen_mean_p, qwen_std_p = evaluate.mean_std(correct_path_qwen)

    plotgraph("path", gemma_mean_p, mistral_mean_p, qwen_mean_p,
              gemma_std_p, mistral_std_p, qwen_std_p,
              ylim=(0, 105),
              savepath="models_by_path.png")

    # ---------------- PATH (query) ----------------
    correct_path_query_gemma = [
        exact_query_path(df_gemma,  jsonfile),
        exact_query_path(df_gemma1, jsonfile),
        exact_query_path(df_gemma2, jsonfile),
    ]
    correct_query_path_mistral = [
        exact_query_path(df_mistral,  jsonfile),
        exact_query_path(df_mistral1, jsonfile),
        exact_query_path(df_mistral2, jsonfile),
    ]
    correct_query_path_qwen = [
        exact_query_path(df_qwen,  jsonfile),
        exact_query_path(df_qwen1, jsonfile),
        exact_query_path(df_qwen2, jsonfile),
    ]

    gemma_mean_qp, gemma_std_qp = evaluate.mean_std(correct_path_query_gemma)
    mistral_mean_qp, mistral_std_qp = evaluate.mean_std(correct_query_path_mistral)
    qwen_mean_qp, qwen_std_qp = evaluate.mean_std(correct_query_path_qwen)

    plotgraph("Query", gemma_mean_qp, mistral_mean_qp, qwen_mean_qp,
              gemma_std_qp, mistral_std_qp, qwen_std_qp,
              ylim=(0, 105),
              savepath="models_by_path_query.png")

    # ---------------- PATH PARAM BUCKET ----------------
    correct_path_param_gemma = [
        count_parameter_exact(df_gemma,  jsonfile),
        count_parameter_exact(df_gemma1, jsonfile),
        count_parameter_exact(df_gemma2, jsonfile),
    ]
    correct_path_param_mistral = [
        count_parameter_exact(df_mistral,  jsonfile),
        count_parameter_exact(df_mistral1, jsonfile),
        count_parameter_exact(df_mistral2, jsonfile),
    ]
    correct_path_param_qwen = [
        count_parameter_exact(df_qwen,  jsonfile),
        count_parameter_exact(df_qwen1, jsonfile),
        count_parameter_exact(df_qwen2, jsonfile),
    ]

    gemma_mean_pp, gemma_std_pp = evaluate.mean_std(correct_path_param_gemma)
    mistral_mean_pp, mistral_std_pp = evaluate.mean_std(correct_path_param_mistral)
    qwen_mean_pp, qwen_std_pp = evaluate.mean_std(correct_path_param_qwen)

    plotgraph("path_param_bucket(1/2/3+)", gemma_mean_pp, mistral_mean_pp, qwen_mean_pp,
              gemma_std_pp, mistral_std_pp, qwen_std_pp,
              ylim=(0, 105),
              savepath="models_by_path_param_bucket.png")
    # ---------------- METHOD ----------------
    correct_method_gemma = [
        exact_method_path_json(df_gemma,  jsonfile),
        exact_method_path_json(df_gemma1, jsonfile),
        exact_method_path_json(df_gemma2, jsonfile),
    ]
    correct_method_mistral = [
        exact_method_path_json(df_mistral,  jsonfile),
        exact_method_path_json(df_mistral1, jsonfile),
        exact_method_path_json(df_mistral2, jsonfile),
    ]
    correct_method_qwen = [
        exact_method_path_json(df_qwen,  jsonfile),
        exact_method_path_json(df_qwen1, jsonfile),
        exact_method_path_json(df_qwen2, jsonfile),
    ]

    gemma_mean, gemma_std = evaluate.mean_std(correct_method_gemma)
    mistral_mean, mistral_std = evaluate.mean_std(correct_method_mistral)
    qwen_mean, qwen_std = evaluate.mean_std(correct_method_qwen)

    plotgraph("method+path+json", gemma_mean, mistral_mean, qwen_mean,
              gemma_std, mistral_std, qwen_std,
              ylim=(0, 105),
              savepath="models_by_methodpathjson.png")

    # ---------------- QUERY PARAM BUCKET ----------------
    correct_query_param_gemma = [
        count_query_exact(df_gemma,  jsonfile),
        count_query_exact(df_gemma1, jsonfile),
        count_query_exact(df_gemma2, jsonfile),
    ]
    correct_query_param_mistral = [
        count_query_exact(df_mistral,  jsonfile),
        count_query_exact(df_mistral1, jsonfile),
        count_query_exact(df_mistral2, jsonfile),
    ]
    correct_query_param_qwen = [
        count_query_exact(df_qwen,  jsonfile),
        count_query_exact(df_qwen1, jsonfile),
        count_query_exact(df_qwen2, jsonfile),
    ]

    gemma_mean_qb, gemma_std_qb = evaluate.mean_std(correct_query_param_gemma)
    mistral_mean_qb, mistral_std_qb = evaluate.mean_std(correct_query_param_mistral)
    qwen_mean_qb, qwen_std_qb = evaluate.mean_std(correct_query_param_qwen)

    plotgraph("path_query_bucket(1/2/3+)", gemma_mean_qb, mistral_mean_qb, qwen_mean_qb,
              gemma_std_qb, mistral_std_qb, qwen_std_qb,
              ylim=(0, 105),
              savepath="models_by_query_param_bucket.png")

    # ---------------- METHOD+PATH ----------------
    correct_methodpath_gemma = [
        exact_method_path(df_gemma,  jsonfile),
        exact_method_path(df_gemma1, jsonfile),
        exact_method_path(df_gemma2, jsonfile),
    ]
    correct_methodpath_mistral = [
        exact_method_path(df_mistral,  jsonfile),
        exact_method_path(df_mistral1, jsonfile),
        exact_method_path(df_mistral2, jsonfile),
    ]
    correct_methodpath_qwen = [
        exact_method_path(df_qwen,  jsonfile),
        exact_method_path(df_qwen1, jsonfile),
        exact_method_path(df_qwen2, jsonfile),
    ]

    gemma_mean_mp, gemma_std_mp = evaluate.mean_std(correct_methodpath_gemma)
    mistral_mean_mp, mistral_std_mp = evaluate.mean_std(correct_methodpath_mistral)
    qwen_mean_mp, qwen_std_mp = evaluate.mean_std(correct_methodpath_qwen)

    plotgraph("method+path", gemma_mean_mp, mistral_mean_mp, qwen_mean_mp,
              gemma_std_mp, mistral_std_mp, qwen_std_mp,
              ylim=(0, 105),
              savepath="models_by_method_path.png")

    # ---------------- DIRECT METHOD+PATH (fixed) ----------------
    correct_methodpathjson_gemma = [
        direct_method(df_gemma,  jsonfile),
        direct_method(df_gemma1, jsonfile),
        direct_method(df_gemma2, jsonfile),
    ]
    correct_methodpathjson_mistral = [
        direct_method(df_mistral,  jsonfile),
        direct_method(df_mistral1, jsonfile),
        direct_method(df_mistral2, jsonfile),
    ]
    correct_methodpathjson_qwen = [
        direct_method(df_qwen,  jsonfile),
        direct_method(df_qwen1, jsonfile),
        direct_method(df_qwen2, jsonfile),
    ]

    gemma_mean_dm, gemma_std_dm = evaluate.mean_std(correct_methodpathjson_gemma)
    mistral_mean_dm, mistral_std_dm = evaluate.mean_std(correct_methodpathjson_mistral)
    qwen_mean_dm, qwen_std_dm = evaluate.mean_std(correct_methodpathjson_qwen)

    plotgraph("direct method+path (normalized)", gemma_mean_dm, mistral_mean_dm, qwen_mean_dm,
              gemma_std_dm, mistral_std_dm, qwen_std_dm,
              ylim=(0, 105),
              savepath="direct_models_by_method_path.png")

    # ---------------- DIRECT METHOD+PATH+JSON (fixed) ----------------
    correct_methodpathheaderjson_gemma = [
        direct_method_json(df_gemma,  jsonfile),
        direct_method_json(df_gemma1, jsonfile),
        direct_method_json(df_gemma2, jsonfile),
    ]
    correct_methodpathheaderjson_mistral = [
        direct_method_json(df_mistral,  jsonfile),
        direct_method_json(df_mistral1, jsonfile),
        direct_method_json(df_mistral2, jsonfile),
    ]
    correct_methodpathheaderjson_qwen = [
        direct_method_json(df_qwen,  jsonfile),
        direct_method_json(df_qwen1, jsonfile),
        direct_method_json(df_qwen2, jsonfile),
    ]

    gemma_mean_dmj, gemma_std_dmj = evaluate.mean_std(correct_methodpathheaderjson_gemma)
    mistral_mean_dmj, mistral_std_dmj = evaluate.mean_std(correct_methodpathheaderjson_mistral)
    qwen_mean_dmj, qwen_std_dmj = evaluate.mean_std(correct_methodpathheaderjson_qwen)

    plotgraph("direct method+path+json", gemma_mean_dmj, mistral_mean_dmj, qwen_mean_dmj,
              gemma_std_dmj, mistral_std_dmj, qwen_std_dmj,
              ylim=(0, 105),
              savepath="direct_models_by_method_path_jsondirect_.png")

    # ---------------- JSON ONLY ----------------
    correct_json_gemma = [
        json_exact_all(df_gemma,  jsonfile),
        json_exact_all(df_gemma1, jsonfile),
        json_exact_all(df_gemma2, jsonfile),
    ]
    correct_json_mistral = [
        json_exact_all(df_mistral,  jsonfile),
        json_exact_all(df_mistral1, jsonfile),
        json_exact_all(df_mistral2, jsonfile),
    ]
    correct_json_qwen = [
        json_exact_all(df_qwen,  jsonfile),
        json_exact_all(df_qwen1, jsonfile),
        json_exact_all(df_qwen2, jsonfile),
    ]

    gemma_mean_json, gemma_std_json = evaluate.mean_std(correct_json_gemma)
    mistral_mean_json, mistral_std_json = evaluate.mean_std(correct_json_mistral)
    qwen_mean_json, qwen_std_json = evaluate.mean_std(correct_json_qwen)

    plotgraph("json", gemma_mean_json, mistral_mean_json, qwen_mean_json,
              gemma_std_json, mistral_std_json, qwen_std_json,
              ylim=(0, 105),
              savepath="models_json_.png")


if __name__ == "__main__":
    main()
