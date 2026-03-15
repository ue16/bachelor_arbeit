#!/usr/bin/env python3
"""
Module D: Tool-based NL -> API routing with schema-enforced output.

What this version fixes
-----------------------
- The model NEVER generates method/path/query/body directly.
- The model ONLY outputs:
    {"tool":"<valid tool name>","arguments":{...}}
- Python resolves tool -> method/path from the OpenAPI spec.
- Python splits arguments into path/query/header/json.
- Python validates required parameters.
- Python builds the final configured request and API_line.
- Nonexistent endpoints from model hallucination are prevented because the path
  always comes from the OpenAPI-derived tool table.

Final configured output shape
-----------------------------
{
  "method": "...",
  "path": "...",
  "query": {...}|null,
  "header": {...}|null,
  "json": {...}|null
}

Also stores:
- raw_model_response
- api_line:
    METHOD /concrete/path?query { json: <object|null> }

Optional dataset mode
---------------------
If you pass --input-csv and specify the NL column, this script will route each row
and write a result CSV.

Expected columns in output CSV:
- nl
- configured_request
- raw_model_response
- api_line
- status
- error

Dependencies
------------
- httpx
- pandas
- common.py providing:
    Config
    load_openapi_spec
    list_operations
"""

import argparse
import asyncio
import csv
import json
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import httpx
import pandas as pd

from common import (
    Config,
    load_openapi_spec,
    list_operations,
)

# ============================================================
# Globals
# ============================================================

_client: Optional[httpx.AsyncClient] = None


# ============================================================
# Schema builders
# ============================================================

def op_to_tool_name(method: str, path: str) -> str:
    """
    /weather/compare -> weather_compare_get
    /stations/{stationId}/weather/latest -> stations_stationId_weather_latest_get
    """
    clean = path.strip("/").replace("/", "_").replace("{", "").replace("}", "")
    if not clean:
        clean = "root"
    return f"{clean}_{method.lower()}"


def normalize_schema_type(schema: Dict[str, Any]) -> str:
    """
    Map OpenAPI-ish schema types to JSON-schema-friendly basic types.
    Default to string.
    """
    t = schema.get("type", "string")
    if t in {"string", "integer", "number", "boolean", "object", "array"}:
        return t
    return "string"


def build_tool_schemas(ops: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Build a tool catalog from OpenAPI operations.

    Each tool contains:
    - name
    - method
    - path
    - description
    - param_in: mapping name -> location ("path", "query", "header", ...)
    - required_params: list[str]
    - argument_schema: lightweight schema for the tool's arguments
    """
    tools: List[Dict[str, Any]] = []

    for op in ops:
        method = op["method"].upper()
        path = op["path"]
        tool_name = op_to_tool_name(method, path)

        description_parts: List[str] = []
        if op.get("summary"):
            description_parts.append(str(op["summary"]))
        if op.get("description"):
            description_parts.append(str(op["description"]))

        props: Dict[str, Any] = {}
        required: List[str] = []
        param_in: Dict[str, str] = {}

        for p in op.get("parameters", []) or []:
            if not isinstance(p, dict):
                continue

            name = p.get("name")
            where = p.get("in")
            schema = p.get("schema", {}) if isinstance(p.get("schema"), dict) else {}

            if not name or not where:
                continue

            param_in[name] = where

            prop: Dict[str, Any] = {
                "type": normalize_schema_type(schema),
                "description": f"{where} parameter",
            }

            if "enum" in schema and isinstance(schema["enum"], list):
                prop["enum"] = schema["enum"]

            if "description" in p and isinstance(p["description"], str):
                prop["description"] = p["description"]

            props[name] = prop

            if p.get("required") is True:
                required.append(name)

        # Request body support
        request_body = op.get("requestBody")
        if isinstance(request_body, dict):
            props["body"] = {
                "type": "object",
                "description": "JSON request body"
            }
            if request_body.get("required") is True:
                required.append("body")

        tool = {
            "name": tool_name,
            "method": method,
            "path": path,
            "description": " | ".join(description_parts).strip(),
            "param_in": param_in,
            "required_params": required,
            "argument_schema": {
                "type": "object",
                "properties": props,
                "required": required,
                "additionalProperties": False,
            },
        }
        tools.append(tool)

    return tools


def build_router_schema(tools: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Build a top-level schema that forces:
      - exactly one valid tool name
      - arguments as an object

    Note:
    This keeps top-level routing strict. Many model servers do best with this simpler
    format. We do full validation in Python after generation.
    """
    tool_names = [t["name"] for t in tools]
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "tool": {
                "type": "string",
                "enum": tool_names,
            },
            "arguments": {
                "type": "object"
            }
        },
        "required": ["tool", "arguments"]
    }


# ============================================================
# Prompt
# ============================================================

def tool_signature_text(tool: Dict[str, Any]) -> str:
    """
    Human-readable compact tool description for the prompt.
    """
    lines: List[str] = []
    lines.append(f'- {tool["name"]}: {tool["method"]} {tool["path"]}')
    if tool.get("description"):
        lines.append(f'  description: {tool["description"]}')

    arg_schema = tool.get("argument_schema", {})
    props = arg_schema.get("properties", {})
    req = set(arg_schema.get("required", []))

    if props:
        parts = []
        for name, meta in props.items():
            where = "body" if name == "body" else tool.get("param_in", {}).get(name, "unknown")
            t = meta.get("type", "string")
            required_mark = "required" if name in req else "optional"
            enum_part = ""
            if "enum" in meta:
                enum_part = f", enum={meta['enum']}"
            parts.append(f"{name} ({where}, {t}, {required_mark}{enum_part})")
        lines.append("  arguments: " + "; ".join(parts))
    else:
        lines.append("  arguments: none")

    return "\n".join(lines)


def system_prompt_tools(tools: List[Dict[str, Any]]) -> str:
    """
    Strict tool-routing prompt.

    Important:
    - The model must ONLY choose a tool and arguments.
    - The model must NOT generate method/path/query/body/request_line.
    """
    lines: List[str] = []
    lines.append("You are an API tool router.")
    lines.append("Your task is to map the user's natural-language request to EXACTLY ONE tool from the list.")
    lines.append("")
    lines.append("Output rules:")
    lines.append("1) Output STRICT JSON ONLY.")
    lines.append('2) Output must match exactly this shape: {"tool":"<tool_name>","arguments":{...}}')
    lines.append("3) Do NOT output method, path, query, header, body wrapper, request_line, prose, markdown, or explanations.")
    lines.append("4) Choose EXACTLY ONE tool from the provided list.")
    lines.append("5) Only include arguments that belong to the chosen tool.")
    lines.append("6) Use values from the user request when explicitly given or strongly implied.")
    lines.append("7) Do NOT invent endpoints.")
    lines.append("8) Do NOT invent IDs, secrets, tokens, or opaque identifiers.")
    lines.append('9) If a required argument is missing and cannot be inferred, still choose the closest tool and use an empty string "" for that argument.')
    lines.append("10) For tools without a request body, do not include body.")
    lines.append("11) For GET and DELETE tools, include body only if the tool definition explicitly supports it.")
    lines.append("")
    lines.append("Tool selection preference:")
    lines.append("- Prefer the most specific matching tool.")
    lines.append("- If multiple fit, prefer fewer missing required fields.")
    lines.append("- If still tied, prefer read-only methods.")
    lines.append("")
    lines.append("Available tools:")
    for tool in tools:
        lines.append(tool_signature_text(tool))
    return "\n".join(lines)


# ============================================================
# Model call
# ============================================================

async def get_http_client(cfg: Config) -> httpx.AsyncClient:
    global _client
    if _client is None:
        timeout = httpx.Timeout(
            connect=10.0,
            read=cfg.timeout_s,
            write=60.0,
            pool=60.0,
        )
        _client = httpx.AsyncClient(timeout=timeout)
    return _client


async def ollama_chat(cfg: Config, system_prompt: str, user_prompt: str, fmt: Dict[str, Any]) -> str:
    """
    Calls Ollama OpenAI-compatible endpoint /v1/chat/completions
    using structured output via 'format'.
    """
    client = await get_http_client(cfg)

    response = await client.post(
        f"{cfg.ollama_base_url}/v1/chat/completions",
        json={
            "model": cfg.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "format": fmt,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "stream": False,
            "max_tokens": 1024,
        },
    )
    response.raise_for_status()

    data = response.json()
    return data["choices"][0]["message"]["content"].strip()


# ============================================================
# Parsing and validation
# ============================================================

def parse_tool_json(text: str) -> Optional[Dict[str, Any]]:
    """
    Robust JSON parse.
    """
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                return None
    return None


def validate_router_output(obj: Any, tool_map: Dict[str, Dict[str, Any]]) -> Tuple[bool, str]:
    """
    Validate top-level router output.
    """
    if not isinstance(obj, dict):
        return False, "router output is not a JSON object"

    if set(obj.keys()) != {"tool", "arguments"}:
        return False, "router output must contain exactly: tool, arguments"

    tool_name = obj.get("tool")
    arguments = obj.get("arguments")

    if tool_name not in tool_map:
        return False, f"invalid tool: {tool_name}"

    if not isinstance(arguments, dict):
        return False, "arguments must be an object"

    return True, ""


def coerce_basic_type(value: Any, expected_type: str) -> Any:
    """
    Best-effort coercion to basic types.
    Keeps routing resilient while preserving meaning.
    """
    if value is None:
        return value

    try:
        if expected_type == "string":
            return str(value)
        if expected_type == "integer":
            if isinstance(value, bool):
                return int(value)
            return int(value)
        if expected_type == "number":
            if isinstance(value, bool):
                return float(int(value))
            return float(value)
        if expected_type == "boolean":
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                s = value.strip().lower()
                if s in {"true", "1", "yes"}:
                    return True
                if s in {"false", "0", "no"}:
                    return False
            return bool(value)
        if expected_type == "object":
            return value if isinstance(value, dict) else value
        if expected_type == "array":
            return value if isinstance(value, list) else [value]
    except Exception:
        return value

    return value


def clean_and_validate_arguments(chosen_tool: Dict[str, Any], args: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """
    Returns:
      - cleaned args
      - missing required params
      - unknown params

    Rules:
    - Drops unknown params
    - Coerces basic scalar types where possible
    - Tracks required missing params
    """
    schema = chosen_tool.get("argument_schema", {})
    props = schema.get("properties", {}) or {}
    required = schema.get("required", []) or []

    cleaned: Dict[str, Any] = {}
    unknown: List[str] = []

    for k, v in args.items():
        if k not in props:
            unknown.append(k)
            continue
        expected_type = props[k].get("type", "string")
        cleaned[k] = coerce_basic_type(v, expected_type)

    missing = [name for name in required if name not in cleaned]

    return cleaned, missing, unknown


# ============================================================
# Request building
# ============================================================

def split_args_by_location(
    args: Dict[str, Any],
    chosen_tool: Dict[str, Any]
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Split arguments into:
      (path_params, query_params, header_params, json_body)
    """
    param_in = chosen_tool.get("param_in", {}) or {}

    path_params: Dict[str, Any] = {}
    query_params: Dict[str, Any] = {}
    header_params: Dict[str, Any] = {}

    for k, v in args.items():
        if k == "body":
            continue

        where = param_in.get(k)
        if where == "path":
            path_params[k] = v
        elif where == "query":
            query_params[k] = v
        elif where == "header":
            header_params[k] = v

    json_body = args.get("body") if isinstance(args.get("body"), dict) else None

    return (
        path_params if path_params else None,
        query_params if query_params else None,
        header_params if header_params else None,
        json_body
    )


def fill_path_template(path_template: str, path_params: Optional[Dict[str, Any]]) -> str:
    """
    Replace /stations/{stationId} with /stations/9 using path_params.
    Missing params leave placeholders unchanged; validation should catch that.
    """
    if not path_params:
        return path_template

    out = path_template
    for k, v in path_params.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def has_unfilled_path_params(path: str) -> bool:
    """
    Detect unresolved {...} segments.
    """
    return "{" in path or "}" in path


def normalize_query_dict(query: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Remove None values.
    """
    if not query:
        return None
    out = {k: v for k, v in query.items() if v is not None}
    return out if out else None


def normalize_header_dict(header: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Remove None values.
    """
    if not header:
        return None
    out = {k: v for k, v in header.items() if v is not None}
    return out if out else None


def build_request_line(method: str, concrete_path: str, query: Optional[Dict[str, Any]]) -> str:
    """
    METHOD /path?sorted=qs
    """
    if query:
        query_items = [(k, query[k]) for k in sorted(query.keys())]
        qs = urlencode(query_items, doseq=True)
        return f"{method} {concrete_path}?{qs}"
    return f"{method} {concrete_path}"


def build_api_line(method: str, concrete_path: str, query: Optional[Dict[str, Any]], json_body: Optional[Dict[str, Any]]) -> str:
    """
    API_line format:
      METHOD /path?query { json: <obj|null> }
    """
    request_line = build_request_line(method, concrete_path, query)
    json_part = json.dumps(json_body, ensure_ascii=False) if json_body is not None else "null"
    return f"{request_line} {{ json: {json_part} }}"


# ============================================================
# Prediction
# ============================================================

async def predict(
    cfg: Config,
    nl: str,
    tools: List[Dict[str, Any]],
    fmt: Dict[str, Any],
    sys_prompt: str
) -> Dict[str, Any]:
    """
    Predict one routed request from NL.

    Returns dict with:
    - configured_request (JSON string or empty)
    - raw_model_response
    - api_line
    - status
    - error
    """
    tool_map = {t["name"]: t for t in tools}

    try:
        raw = await ollama_chat(cfg, sys_prompt, nl, fmt)
        print(raw)
    except Exception as e:
        return {
            "configured_request": "",
            "raw_model_response": "",
            "api_line": "",
            "status": "model_error",
            "error": str(e),
        }

    obj = parse_tool_json(raw)
    if obj is None:
        return {
            "configured_request": "",
            "raw_model_response": raw,
            "api_line": "",
            "status": "parse_error",
            "error": "failed to parse JSON from model response",
        }

    ok, err = validate_router_output(obj, tool_map)
    if not ok:
        return {
            "configured_request": "",
            "raw_model_response": raw,
            "api_line": "",
            "status": "invalid_router_output",
            "error": err,
        }

    tool_name = obj["tool"]
    raw_args = obj["arguments"]
    chosen = tool_map[tool_name]

    cleaned_args, missing_required, unknown_params = clean_and_validate_arguments(chosen, raw_args)

    path_params, query_params, header_params, json_body = split_args_by_location(cleaned_args, chosen)

    # Enforce GET/DELETE no body unless requestBody exists in schema
    method = chosen["method"].upper()
    tool_has_body = "body" in (chosen.get("argument_schema", {}).get("properties", {}) or {})
    if method in {"GET", "DELETE"} and not tool_has_body:
        json_body = None

    concrete_path = fill_path_template(chosen["path"], path_params)

    # Distinguish missing required path params vs other missing required args
    required_path_params = [
        p for p in missing_required
        if chosen.get("param_in", {}).get(p) == "path"
    ]

    if required_path_params:
        return {
            "configured_request": "",
            "raw_model_response": raw,
            "api_line": "",
            "status": "missing_required_path_params",
            "error": f"missing required path params: {required_path_params}",
        }

    if has_unfilled_path_params(concrete_path):
        return {
            "configured_request": "",
            "raw_model_response": raw,
            "api_line": "",
            "status": "unfilled_path_template",
            "error": f"unfilled path template: {concrete_path}",
        }

    query_params = normalize_query_dict(query_params)
    header_params = normalize_header_dict(header_params)

    configured_obj = {
        "method": method,
        "path": concrete_path,
        "query": query_params,
        "header": header_params,
        "json": json_body,
    }

    api_line = build_api_line(method, concrete_path, query_params, json_body)

    warnings: List[str] = []
    if missing_required:
        warnings.append(f"missing required args: {missing_required}")
    if unknown_params:
        warnings.append(f"dropped unknown args: {unknown_params}")

    status = "ok_with_warnings" if warnings else "ok"
    error_text = " | ".join(warnings)

    return {
        "configured_request": json.dumps(configured_obj, ensure_ascii=False),
        "raw_model_response": raw,
        "api_line": api_line,
        "status": status,
        "error": error_text,
    }


# ============================================================
# Batch routing
# ============================================================

async def route_dataframe(
    df: pd.DataFrame,
    nl_column: str,
    cfg: Config,
    tools: List[Dict[str, Any]],
    fmt: Dict[str, Any],
    sys_prompt: str
) -> pd.DataFrame:
    """
    Route each NL row sequentially.
    """
    rows: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        nl = str(row[nl_column])
        result = await predict(cfg, nl, tools, fmt, sys_prompt)
        print(result)
        rows.append({
            "nl": nl,
            "configured_request": result["configured_request"],
            "raw_model_response": result["raw_model_response"],
            "api_line": result["api_line"],
            "status": result["status"],
            "error": result["error"],
        })

    return pd.DataFrame(rows)


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="module_d_tool_router.py")

    parser.add_argument(
        "--model",
        dest="model",
        default="gemma:instruct",
        help="Ollama model name"
    )
    parser.add_argument(
        "--out",
        dest="out_path",
        default="model_d_results.csv",
        help="Output CSV file"
    )
    parser.add_argument(
        "--input-csv",
        dest="input_csv",
        default="",
        help="Optional input CSV containing NL requests"
    )
    parser.add_argument(
        "--nl-column",
        dest="nl_column",
        default="nl",
        help="Column name in input CSV containing natural language requests"
    )
    parser.add_argument(
        "--nl",
        dest="single_nl",
        default="",
        help="Single NL request to route"
    )
    parser.add_argument(
        "--print-tools",
        dest="print_tools",
        action="store_true",
        help="Print derived tools and exit"
    )

    return parser.parse_args()


# ============================================================
# Main
# ============================================================

async def main_async() -> None:
    args = parse_args()

    cfg = Config()
    cfg.model = args.model

    # Load OpenAPI and derive tools
    spec = load_openapi_spec(cfg.openapi_path)
    ops = list_operations(spec)
    tools = build_tool_schemas(ops)

    if args.print_tools:
        print(json.dumps(tools, indent=2, ensure_ascii=False))
        return

    if not tools:
        raise RuntimeError("No tools derived from OpenAPI spec")

    fmt = build_router_schema(tools)
    sys_prompt = system_prompt_tools(tools)

    # Single-request mode
    if args.single_nl:
        result = await predict(
            cfg=cfg,
            nl=args.single_nl,
            tools=tools,
            fmt=fmt,
            sys_prompt=sys_prompt,
        )

        print("\n=== NL ===")
        print(args.single_nl)

        print("\n=== configured_request ===")
        print(result["configured_request"])

        print("\n=== raw_model_response ===")
        print(result["raw_model_response"])

        print("\n=== api_line ===")
        print(result["api_line"])

        print("\n=== status ===")
        print(result["status"])

        print("\n=== error ===")
        print(result["error"])
        return

    # CSV batch mode
    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        if args.nl_column not in df.columns:
            raise ValueError(f"Column '{args.nl_column}' not found in {args.input_csv}")

        out_df = await route_dataframe(
            df=df,
            nl_column=args.nl_column,
            cfg=cfg,
            tools=tools,
            fmt=fmt,
            sys_prompt=sys_prompt,
        )

        out_df.to_csv(args.out_path, index=False, quoting=csv.QUOTE_MINIMAL)
        print(f"Wrote {len(out_df)} rows to {args.out_path}")
        return

    # No input provided
    print("No input provided.")
    print("Use either:")
    print('  --nl "your natural language request"')
    print("or")
    print("  --input-csv your_file.csv --nl-column nl")


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()