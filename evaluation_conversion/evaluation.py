import csv
import json
import ast
import re
from typing import Tuple, Optional, Any

ALLOWED_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}

_JSON_FIELD_RE   = re.compile(r"\bjson\b\s*[:=]\s*", re.IGNORECASE)   # json: / json =
_HEADER_FIELD_RE = re.compile(r"\bheader\b\s*[:=]\s*", re.IGNORECASE)
_THEN_JSON_RE    = re.compile(r"\bthen\s+json\b\s*[:=]\s*", re.IGNORECASE)

# For dict-like payloads: { lat: 52.52, lon: 13.405 }
_BARE_KEY_RE = re.compile(r'(?<!")\b([A-Za-z_][A-Za-z0-9_]*\??)\b\s*:')


def _clean_jsonish_text(s: str) -> str:
    s = (s or "").strip()
    s = s.replace('""', '"')          # CSV doubled quotes
    s = s.rstrip().rstrip(")")        # trailing junk like ')'
    s = re.sub(r",\s*}", "}", s)      # trailing commas
    s = re.sub(r",\s*]", "]", s)
    return s


def _quote_bare_keys(s: str) -> str:
    return _BARE_KEY_RE.sub(r'"\1":', s)


def _normalize_literals(s: str) -> str:
    s = re.sub(r"\bNone\b", "null", s)
    s = re.sub(r"\bTrue\b", "true", s)
    s = re.sub(r"\bFalse\b", "false", s)
    return s


def _parse_json_maybe(s: Optional[str]) -> Optional[Any]:
    """
    Parse JSON-ish into Python object.
    Handles:
      - None/null
      - strict JSON
      - dict-like with bare keys (lat: ...)
      - python literal dict/list (single quotes, True/False/None)
    """
    if s is None:
        return None

    t = _clean_jsonish_text(str(s))
    if not t:
        return None

    if t.lower() in ("none", "null"):
        return None

    # unwrap quoted blob '"{...}"'
    if len(t) >= 2 and t[0] == t[-1] and t[0] in ("'", '"'):
        inner = t[1:-1].strip()
        if inner.startswith("{") or inner.startswith("["):
            t = inner

    # 1) strict JSON
    try:
        return json.loads(t)
    except Exception:
        pass

    # 2) jsonify bare keys + literals
    t2 = _normalize_literals(_quote_bare_keys(t))
    try:
        return json.loads(t2)
    except Exception:
        pass

    # 3) python literal
    try:
        return ast.literal_eval(t)
    except Exception:
        return t  # keep raw string if nothing works


def _extract_balanced(text: str, start: int) -> str:
    """Extract balanced {...} or [...] starting at text[start]."""
    opener = text[start]
    closer = "}" if opener == "{" else "]"
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text[start:]


def _extract_json_from_first_brace_block(rest: str) -> Optional[str]:
    """
    Your rule:
      - take first {...} block
      - if it contains header:, ignore header and extract json: value
      - else: the whole {...} block is json
    """
    if not rest:
        return None

    brace_start = rest.find("{")
    if brace_start == -1:
        return None

    block = _extract_balanced(rest, brace_start).strip()

    if _HEADER_FIELD_RE.search(block):
        m = _JSON_FIELD_RE.search(block)
        if not m:
            return None
        after = block[m.end():].lstrip()

        if after.lower().startswith(("none", "null")):
            return "null"

        if after.startswith("{") or after.startswith("["):
            return _extract_balanced(after, 0).strip()

        return after.split(",", 1)[0].strip()

    return block


def _extract_json_part(rest: str) -> Optional[str]:
    """
    Order:
      1) then json = ...
      2) json: / json= ...
      3) first brace block (your header rule)
    """
    if not rest:
        return None

    m_then = _THEN_JSON_RE.search(rest)
    if m_then:
        after = rest[m_then.end():].lstrip()
        if after.lower().startswith(("none", "null")):
            return "null"
        if after.startswith("{") or after.startswith("["):
            return _extract_balanced(after, 0)
        return after.split(",", 1)[0].strip()

    m = _JSON_FIELD_RE.search(rest)
    if m:
        after = rest[m.end():].lstrip()
        if after.lower().startswith(("none", "null")):
            return "null"
        if after.startswith("{") or after.startswith("["):
            return _extract_balanced(after, 0)
        if after.startswith('"') or after.startswith("'"):
            q = after[0]
            j = 1
            while j < len(after):
                if after[j] == q and after[j - 1] != "\\":
                    return after[:j + 1]
                j += 1
            return after
        return after.split(",", 1)[0].strip()

    brace_json = _extract_json_from_first_brace_block(rest)
    if brace_json is not None:
        return brace_json

    return None


def parse_raw(raw: str) -> Tuple[str, str, str, Optional[Any]]:
    """
    Parses raw strings like:
      - 'GET /x { lat: 52.52, lon: 13.405 }'
      - 'GET /x {header: {...}, json: {...}}'  (ignore header)
      - 'POST /stations -- comment\\n{...}'     (multiline JSON body)
      - 'GET /stations'
    Returns: (method, path, query, json_obj_or_None)
    """
    raw = (raw or "").strip()
    if not raw:
        raise ValueError("Empty raw field")

    raw = raw.replace("\\", "/")

    # multiline support
    lines = raw.splitlines()
    first_line = lines[0].strip()
    remainder = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""

    m = re.match(r"^\s*([A-Za-z]+)\s*(.*)$", first_line)
    if not m:
        raise ValueError(f"Bad raw format: {raw!r}")

    method = m.group(1).upper()
    rest = (m.group(2) or "").strip()

    if method not in ALLOWED_METHODS:
        method2 = re.sub(r"[^A-Za-z]", "", method).upper()
        if method2 in ALLOWED_METHODS:
            method = method2
        else:
            raise ValueError(f"Unknown method {method!r} in raw={raw!r}")

    if not rest:
        raise ValueError(f"Bad raw format (missing URL): {raw!r}")

    # strip inline comments after URL ( -- ... )
    if " -- " in rest:
        rest = rest.split(" -- ", 1)[0].strip()

    # split URL from inline tail on same line
    cut_points = []
    for pat in (r"\s+\{", r"\bjson\b\s*[:=]", r"\bthen\s+json\b\s*[:=]"):
        mm = re.search(pat, rest, flags=re.IGNORECASE)
        if mm:
            cut_points.append(mm.start())
    cut = min(cut_points) if cut_points else None

    url_part = rest if cut is None else rest[:cut].strip()
    tail_same_line = "" if cut is None else rest[cut:].strip()

    if url_part and not url_part.startswith("/"):
        url_part = "/" + url_part.lstrip("/")

    if "?" in url_part:
        path, query = url_part.split("?", 1)
    else:
        path, query = url_part, ""

    path = path.strip()
    query = query.strip().lstrip("?")

    # combine inline tail + multiline body
    tail = tail_same_line
    if remainder:
        tail = (tail + "\n" + remainder).strip() if tail else remainder

    json_part = _extract_json_part(tail)
    json_obj = _parse_json_maybe(json_part) if json_part is not None else None

    return method, path, query, json_obj


def transform_csv(input_csv_path: str, output_csv_path: str) -> None:
    """
    Input CSV must contain columns: id,nl,raw  (case-insensitive accepted)
    Output CSV columns: id,nl,raw,method,path,query,json
    """
    with open(input_csv_path, "r", encoding="utf-8", newline="") as fin, \
         open(output_csv_path, "w", encoding="utf-8", newline="") as fout:

        reader = csv.DictReader(fin)
        field_map = {name.lower().strip(): name for name in (reader.fieldnames or [])}

        def get_any(row, keys):
            for k in keys:
                real = field_map.get(k.lower())
                if real and row.get(real, "") != "":
                    return row.get(real, "")
            return ""

        writer = csv.DictWriter(
            fout,
            fieldnames=["id", "nl", "raw", "method", "path", "query", "json"]
        )
        writer.writeheader()

        for i, row in enumerate(reader, start=2):
            rid = str(get_any(row, ["id", "ID", "Id", "index", "idx"])).strip()
            nl  = str(get_any(row, ["nl", "NL"])).strip()
            raw = str(get_any(row, ["raw", "RAW"])).strip()

            try:
                method, path, query, json_obj = parse_raw(raw)
            except Exception as e:
                method, path, query, json_obj = "", "", "", None
                print(f"[WARN] Line {i} (id={rid}) parse failed: {e}. Raw={raw!r}")

            # canonical JSON string for stable comparisons
            if json_obj is None or json_obj == "":
                json_out = ""
            elif isinstance(json_obj, str):
                json_out = json_obj
            else:
                try:
                    json_out = json.dumps(json_obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                except Exception:
                    json_out = str(json_obj)

            writer.writerow({
                "id": rid,
                "nl": nl,
                "raw": raw,
                "method": method,
                "path": path,
                "query": query,
                "json": json_out
            })


if __name__ == "__main__":
    transform_csv(r"module_c_summary\model_c_mistralNEW.csv",  "outputcmistral.csv")
    transform_csv(r"module_c_summary\model_c_mistralNEW1.csv", "outputcmistral1.csv")
    transform_csv(r"module_c_summary\model_c_mistralNEW2.csv", "outputcmistral2.csv")

    transform_csv(r"module_c_summary\model_c_qwenNEW.csv",  "outputcqwen.csv")
    transform_csv(r"module_c_summary\model_c_qwenNEW1.csv", "outputcqwen1.csv")
    transform_csv(r"module_c_summary\model_c_qwenNEW2.csv", "outputcqwen2.csv")

    transform_csv(r"module_c_summary\model_c_gemmaNEW.csv",  "outputcgemma.csv")
    transform_csv(r"module_c_summary\model_c_gemmaNEW1.csv", "outputcgemma1.csv")
    transform_csv(r"module_c_summary\model_c_gemmaNEW2.csv", "outputcgemma2.csv")
