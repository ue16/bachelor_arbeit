import pandas as pd
import json
import math
from urllib.parse import unquote

COLUMNS_OUT = [
    "ID",
    "NL",
    "method",
    "path",
    "query",
    "error",
    "json",
    "tool_name",
    "method+path+query",
    "api_line",
    "arguments",
]

# -------------------------------------------------
# Helpers
# -------------------------------------------------
def is_nan(x) -> bool:
    return isinstance(x, float) and math.isnan(x)

def to_str(x) -> str:
    if x is None or is_nan(x):
        return ""
    return str(x)

def clean_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    return s.strip()

def maybe_json_loads(text):
    if text is None or is_nan(text):
        return None
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return None

    s = text.strip()
    if not s:
        return None

    try:
        return json.loads(s)
    except Exception:
        pass

    # Try to extract first balanced JSON object
    start = s.find("{")
    if start == -1:
        return None

    depth = 0
    end = None
    for i in range(start, len(s)):
        ch = s[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break

    if end is None:
        # common repair: missing final brace
        try:
            return json.loads(s + "}")
        except Exception:
            return None

    chunk = s[start:end]
    try:
        return json.loads(chunk)
    except Exception:
        # one more repair attempt
        try:
            return json.loads(chunk + "}")
        except Exception:
            return None

def normalize_query(q):
    if q is None or is_nan(q):
        return ""

    if isinstance(q, str):
        s = unquote(q).strip().lstrip("?")
        if s.lower() in {"", "nan", "none", "null", "{}", "undefined"}:
            return ""
        return s

    if isinstance(q, dict):
        items = []
        for k, v in q.items():
            if v is None or is_nan(v):
                continue
            if isinstance(v, list):
                # preserve repeated values as comma-joined
                items.append((str(k), ",".join(str(x) for x in v)))
            else:
                vs = str(v).strip()
                if vs.lower() in {"", "none", "null", "undefined"}:
                    continue
                items.append((str(k), vs))
        items.sort(key=lambda kv: kv[0])
        return "&".join(f"{k}={v}" for k, v in items)

    return str(q)

def normalize_json_body(j):
    if j is None or is_nan(j):
        return ""
    if isinstance(j, dict) or isinstance(j, list):
        return json.dumps(j, ensure_ascii=False)
    s = str(j).strip()
    if s.lower() in {"", "nan", "none", "null"}:
        return ""
    return s

def build_method_path_query(method, path, query):
    m = to_str(method).strip().upper()
    p = to_str(path).strip()
    q = to_str(query).strip().lstrip("?")

    if not m and not p:
        return ""
    if q:
        return f"{m}{p}?{q}"
    return f"{m}{p}"

def parse_configured_request(val):
    obj = maybe_json_loads(val)
    if not isinstance(obj, dict):
        return {
            "method": "",
            "path": "",
            "query": "",
            "json": "",
        }

    return {
        "method": to_str(obj.get("method")).upper(),
        "path": to_str(obj.get("path")),
        "query": normalize_query(obj.get("query")),
        "json": normalize_json_body(obj.get("json")),
    }

def parse_raw_router(val):
    obj = maybe_json_loads(val)
    if not isinstance(obj, dict):
        return {
            "tool_name": "",
            "arguments": "",
        }

    tool_name = to_str(obj.get("tool"))
    arguments = obj.get("arguments")
    if isinstance(arguments, (dict, list)):
        arguments = json.dumps(arguments, ensure_ascii=False)
    else:
        arguments = to_str(arguments)

    return {
        "tool_name": tool_name,
        "arguments": arguments,
    }

# -------------------------------------------------
# Main converter
# -------------------------------------------------
def convert_routed_file(pred_in: str, pred_out: str, start_id: int = 1):
    df = pd.read_csv(pred_in)

    out = pd.DataFrame(columns=COLUMNS_OUT)

    # ID: 1..N
    out["ID"] = range(start_id, start_id + len(df))

    # NL
    out["NL"] = df["nl"] if "nl" in df.columns else ""

    # error
    out["error"] = df["error"] if "error" in df.columns else ""

    # api_line unchanged
    out["api_line"] = df["api_line"] if "api_line" in df.columns else ""

    # configured_request -> method/path/query/json
    parsed_cfg = df["configured_request"].apply(parse_configured_request) if "configured_request" in df.columns else pd.Series([{}] * len(df))

    out["method"] = parsed_cfg.apply(lambda x: x.get("method", ""))
    out["path"] = parsed_cfg.apply(lambda x: x.get("path", ""))
    out["query"] = parsed_cfg.apply(lambda x: x.get("query", ""))
    out["json"] = parsed_cfg.apply(lambda x: x.get("json", ""))

    # raw_model_response -> tool_name / arguments
    parsed_raw = df["raw_model_response"].apply(parse_raw_router) if "raw_model_response" in df.columns else pd.Series([{}] * len(df))

    out["tool_name"] = parsed_raw.apply(lambda x: x.get("tool_name", ""))
    out["arguments"] = parsed_raw.apply(lambda x: x.get("arguments", ""))

    # If configured_request is empty but api_line exists, recover method/path/query from api_line
    def recover_from_api_line(row):
        if row["method"] and row["path"]:
            return row["method"], row["path"], row["query"]

        api = to_str(row["api_line"]).strip()
        if not api:
            return row["method"], row["path"], row["query"]

        # Example:
        # GET /weather/by-place?country=IT&town=Rome { json: null }
        # POST /weather/query { json: {...} }
        try:
            left = api.split(" { json:", 1)[0].strip()
            parts = left.split(" ", 1)
            if len(parts) != 2:
                return row["method"], row["path"], row["query"]

            method = parts[0].strip().upper()
            rest = parts[1].strip()

            if "?" in rest:
                path, query = rest.split("?", 1)
            else:
                path, query = rest, ""

            return method, path, query
        except Exception:
            return row["method"], row["path"], row["query"]

    recovered = out.apply(recover_from_api_line, axis=1, result_type="expand")
    out["method"] = recovered[0]
    out["path"] = recovered[1]
    out["query"] = recovered[2]

    # If json is empty, recover it from api_line
    def recover_json_from_api_line(row):
        if to_str(row["json"]).strip():
            return row["json"]

        api = to_str(row["api_line"]).strip()
        if " { json:" not in api:
            return row["json"]

        try:
            json_part = api.split(" { json:", 1)[1].rsplit("}", 1)[0].strip()
            if json_part == "null":
                return ""
            return json_part
        except Exception:
            return row["json"]

    out["json"] = out.apply(recover_json_from_api_line, axis=1)

    out["method+path+query"] = out.apply(
        lambda r: build_method_path_query(r["method"], r["path"], r["query"]),
        axis=1
    )

    # final cleanup
    for col in COLUMNS_OUT:
        out[col] = out[col].apply(lambda x: "" if x is None or is_nan(x) else x)

    out.to_csv(pred_out, index=False, sep=";")
    print(f"Saved: {pred_out}")

# -------------------------------------------------
# Run on your files
# -------------------------------------------------
files = [
    "qwenrouted_decoded.csv",
    "qwen1routed_decoded.csv",
    "qwen2routed_decoded.csv",
    "gemmarouted_decoded.csv",
    "gemma1routed_decoded.csv",
    "gemma2routed_decoded.csv",
    "mistralrouted_decoded.csv",
    "mistral1routed_decoded.csv",
    "mistral2routed_decoded.csv",
]

for f in files:
    out_file = f.replace(".csv", "_converted.csv")
    convert_routed_file(f, out_file, start_id=1)