import re
import json
import ast
import pandas as pd

# ----------------------------
# Query normalization
# ----------------------------
def query_to_qs(q: str) -> str:
    if q is None:
        return ""
    q = str(q).strip()
    if not q:
        return ""
    if q.startswith("?"):
        q = q[1:]
    q = q.replace("%26", "&")
    q = re.sub(r"\s+", "", q)
    return q


# ----------------------------
# Body parsing helpers
# ----------------------------
def _strip_wrapping_braces(s: str) -> str:
    s = s.strip()
    if s.startswith("{") and s.endswith("}"):
        return s[1:-1].strip()
    return s

def _quote_unquoted_keys(s: str) -> str:
    return re.sub(r'([{,\s])([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', s)

def _jsish_to_jsonish(s: str) -> str:
    s = s.strip()
    s = re.sub(r"'", r'"', s)
    s = s.replace("None", "null").replace("True", "true").replace("False", "false")
    return s

def _parse_body_to_obj(body: str):
    if body is None:
        return ""
    body = str(body).strip()
    if not body:
        return ""

    # 1) valid JSON already?
    try:
        obj = json.loads(body)
        if isinstance(obj, dict) and "json" in obj and len(obj) == 1:
            return obj["json"]
        return obj
    except Exception:
        pass

    # 2) JS-ish wrapper "{ json: ... }"
    inner = _strip_wrapping_braces(body)

    m = re.search(r'\bjson\s*:\s*(.*)$', inner, flags=re.DOTALL)
    if m:
        inner = m.group(1).strip()

    try:
        return json.loads(inner)
    except Exception:
        pass

    candidate = _quote_unquoted_keys(inner)
    candidate = _jsish_to_jsonish(candidate)

    try:
        return json.loads(candidate)
    except Exception:
        pass

    try:
        return ast.literal_eval(inner)
    except Exception:
        return inner


# ----------------------------
# Raw parser
# ----------------------------
# Accept BOTH:
#   "GET /stations?x=1"
#   "GET/stations?x=1"
RAW_RE = re.compile(
    r'^\s*(?P<method>GET|POST|PUT|DELETE)\s*(?P<rest>/.*)\s*$',
    flags=re.IGNORECASE | re.DOTALL
)

def _split_endpoint_and_body(rest: str):
    """
    IMPORTANT FIX:
    Only split into body when '{' is preceded by whitespace, i.e. ' {' or '\\n{'.
    This avoids breaking paths like /stations/{stationId}/weather/latest
    """
    rest = rest.strip()

    m = re.search(r"\s\{", rest)  # whitespace + '{' indicates body start
    if m:
        idx = m.start()           # points to whitespace before '{'
        endpoint_part = rest[:idx].strip()
        body_part = rest[idx:].strip()  # starts with '{'
    else:
        endpoint_part = rest
        body_part = ""

    return endpoint_part, body_part

def _split_path_and_query(endpoint_part: str):
    endpoint_part = endpoint_part.strip()
    if "?" in endpoint_part:
        path, query = endpoint_part.split("?", 1)
        return path.strip(), query.strip()
    return endpoint_part, ""

def parse_raw(raw: str) -> dict:
    raw_s = "" if raw is None else str(raw).strip()

    out = {
        "method": "",
        "path": "",
        "query": "",
        "json": "",
        "fullpath": "",
        "full_endpoint": "",
    }
    if not raw_s:
        return out

    m = RAW_RE.match(raw_s)
    if not m:
        return out

    method = m.group("method").upper()
    rest = m.group("rest").strip()

    endpoint_part, body_part = _split_endpoint_and_body(rest)
    path, query = _split_path_and_query(endpoint_part)

    if path and not path.startswith("/"):
        path = "/" + path

    query = query_to_qs(query)

    json_obj = _parse_body_to_obj(body_part) if body_part else ""
    if json_obj == "" or json_obj is None:
        json_str = ""
    else:
        try:
            json_str = json.dumps(json_obj, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            json_str = str(json_obj)

    fullpath = f"{path}?{query}" if query else path
    full_endpoint = f"{method} {fullpath}".strip()

    out.update({
        "method": method,
        "path": path,
        "query": query,
        "json": json_str,
        "fullpath": fullpath,
        "full_endpoint": full_endpoint,
    })
    return out


def enrich_df(df: pd.DataFrame) -> pd.DataFrame:
    parsed = df["raw"].apply(parse_raw).apply(pd.Series)
    parsed["query"] = parsed["query"].apply(query_to_qs)

    out = pd.concat(
        [
            df[["id", "nl", "raw"]].copy(),
            parsed[["method", "path", "query", "json", "fullpath", "full_endpoint"]],
        ],
        axis=1,
    )
    return out


# ----------------------------
# Main: pair input->output with zip
# ----------------------------
def main():
    # outputs
    file1=r"model_cm1.csv"
    file2=r"model_cm2.csv"
    file3=r"model_cm3.csv"
    file4=r"model_cq1.csv"
    file5=r"model_cq2.csv"
    file6=r"model_cq3.csv"

    # inputs
    file10=r"module_c_summary\model_c_mistralNEW.csv"
    file11=r"module_c_summary\model_c_mistralNEW1.csv"
    file12=r"module_c_summary\model_c_mistralNEW2.csv"
    file13=r"module_c_summary\model_c_qwenNEW.csv"
    file14=r"module_c_summary\model_c_qwenNEW1.csv"
    file15=r"module_c_summary\model_c_qwenNEW2.csv"

    files_out = [file1, file2, file3, file4, file5, file6]
    files_in  = [file10, file11, file12, file13, file14, file15]

    assert len(files_in) == len(files_out), "Input/output file lists must be the same length"

    for fout in files_out:
        df = pd.read_csv(fout, engine="python", dtype=str, keep_default_na=False, on_bad_lines="warn")
        #df2 = enrich_df(df)
        df["json"] = df["json"].str.replace("\\\\", "", regex=True)
        df.to_csv(fout, index=False)

if __name__ == "__main__":
    main()