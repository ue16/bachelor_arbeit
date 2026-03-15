# mcp_b_fast.py
# Faster constrained NL->API mapping using Ollama /api/generate + JSON Schema "format"
# IMPORTANT: full OpenAPI spec is still injected on EVERY request.

from __future__ import annotations

import argparse
import asyncio
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, List, Tuple

import httpx
import pandas as pd


# ----------------------------
# Config
# ----------------------------
@dataclass
class Config:
    ollama_base_url: str = "http://localhost:11434"
    model: str = "gemma:instruct"
    openapi_path: Path = Path("openapi_fastapi.yaml")
    dataset_path: Path = Path("json2_shifted.csv")

    # HTTP timeouts
    connect_timeout_s: float = 10.0
    read_timeout_s: float = 3600.0
    write_timeout_s: float = 120.0
    pool_timeout_s: float = 120.0

    # Generation
    temperature: float = 0.0
    top_p: float = 0.0
    seed: int = 0
    num_predict: int = 64
    keep_alive: str = "30m"

    # Robustness / speed
    per_row_timeout_s: float = 300.0
    max_attempts: int = 2
    retry_backoff_s: float = 0.5
    concurrency: int = 1


# ----------------------------
# Prompt
# ----------------------------
def build_prompt(openapi_text: str, nl: str) -> str:
    # Full OpenAPI spec is injected here EVERY request.
    return (
        "Convert the user request into exactly one REST API call from the OpenAPI spec.\n\n"
        "Return ONLY a JSON object with exactly these keys:\n"
        '{"method":"","path":"","header":null,"json":null}\n\n'
        "Rules:\n"
        "- Valid JSON only\n"
        "- No markdown\n"
        "- No extra text\n"
        "- Do not invent fields\n"
        "- Use header=null if no headers\n"
        "- Use json=null if no JSON body\n"
        "- If no operation matches, return:\n"
        '{"method":"NONE","path":"","header":null,"json":null}\n\n'
        f"OpenAPI spec:\n{openapi_text}\n\n"
        f"User request:\n{nl}\n"
    )


def build_repair_prompt(openapi_text: str, nl: str, bad_output: str) -> str:
    # Still injects full OpenAPI spec again on repair.
    return (
        "The previous output was invalid.\n"
        "Return ONLY a valid JSON object with exactly these keys:\n"
        '{"method":"","path":"","header":null,"json":null}\n\n'
        "Rules:\n"
        "- Valid JSON only\n"
        "- No markdown\n"
        "- No extra text\n"
        "- Do not invent fields\n"
        "- GET and DELETE must have json=null\n"
        "- If no operation matches, return NONE object\n\n"
        f"OpenAPI spec:\n{openapi_text}\n\n"
        f"User request:\n{nl}\n\n"
        f"Bad output:\n{bad_output}\n"
    )


# ----------------------------
# JSON Schema constraint
# ----------------------------
API_CALL_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "method": {
            "type": "string",
            "enum": ["GET", "POST", "PUT", "PATCH", "DELETE", "NONE"],
        },
        "path": {"type": "string"},
        "header": {"type": ["object", "null"]},
        "json": {"type": ["object", "null"]},
    },
    "required": ["method", "path", "header", "json"],
}


# ----------------------------
# HTTP client / cache
# ----------------------------
_client: Optional[httpx.AsyncClient] = None
_openapi_cache: Optional[str] = None


def load_openapi_text(cfg: Config) -> str:
    global _openapi_cache
    if _openapi_cache is None:
        _openapi_cache = cfg.openapi_path.read_text(encoding="utf-8").strip()
    return _openapi_cache


def none_obj(raw: str = "") -> Dict[str, Any]:
    return {
        "method": "NONE",
        "path": "",
        "header": None,
        "json": None,
        "raw": raw,
        "metrics": {},
    }


def _validate_api_call_obj(
    obj: Any,
    raw: str,
    metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        return none_obj(raw)

    required = ("method", "path", "header", "json")
    if any(k not in obj for k in required):
        return none_obj(raw)

    if obj.get("method") not in {"GET", "POST", "PUT", "PATCH", "DELETE", "NONE"}:
        return none_obj(raw)

    if not isinstance(obj.get("path"), str):
        return none_obj(raw)

    if obj["header"] is not None and not isinstance(obj["header"], dict):
        return none_obj(raw)

    if obj["json"] is not None and not isinstance(obj["json"], dict):
        return none_obj(raw)

    # Normalize GET/DELETE
    if obj["method"] in {"GET", "DELETE"}:
        obj["json"] = None

    # Normalize NONE
    if obj["method"] == "NONE":
        obj["path"] = ""
        obj["header"] = None
        obj["json"] = None

    obj["raw"] = raw
    obj["metrics"] = metrics or {}
    return obj


def parse_api_call(raw: str, metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    try:
        obj = json.loads(raw)
        return _validate_api_call_obj(obj, raw, metrics)
    except Exception:
        return none_obj(raw)


async def _ensure_client(cfg: Config) -> httpx.AsyncClient:
    global _client
    if _client is not None:
        return _client

    timeout = httpx.Timeout(
        connect=cfg.connect_timeout_s,
        read=cfg.read_timeout_s,
        write=cfg.write_timeout_s,
        pool=cfg.pool_timeout_s,
    )

    limits = httpx.Limits(
        max_connections=max(20, cfg.concurrency * 4),
        max_keepalive_connections=max(10, cfg.concurrency * 2),
        keepalive_expiry=120.0,
    )

    _client = httpx.AsyncClient(timeout=timeout, limits=limits)
    return _client


async def preload_model(cfg: Config) -> None:
    """
    Best-effort preload so the model stays warm before processing the dataset.
    """
    client = await _ensure_client(cfg)
    payload = {
        "model": cfg.model,
        "keep_alive": cfg.keep_alive,
        "prompt": "",
        "stream": False,
    }

    try:
        resp = await client.post(f"{cfg.ollama_base_url}/api/generate", json=payload)
        resp.raise_for_status()
    except Exception:
        # Preload failure is non-fatal.
        pass


async def _ollama_generate(cfg: Config, prompt: str) -> Tuple[str, Dict[str, Any]]:
    """
    Streaming generate call to avoid large blocking waits and reduce ReadTimeout risk.
    """
    client = await _ensure_client(cfg)

    payload = {
        "model": cfg.model,
        "prompt": prompt,
        "stream": True,
        "raw": True,
        "format": API_CALL_SCHEMA,
        "keep_alive": cfg.keep_alive,
        "options": {
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "seed": cfg.seed,
            "num_predict": cfg.num_predict,
        },
    }

    url = f"{cfg.ollama_base_url}/api/generate"

    parts: List[str] = []
    final_chunk: Dict[str, Any] = {}

    async with client.stream("POST", url, json=payload) as resp:
        resp.raise_for_status()

        async for line in resp.aiter_lines():
            if not line:
                continue

            try:
                chunk = json.loads(line)
            except Exception:
                continue

            text = chunk.get("response")
            if isinstance(text, str) and text:
                parts.append(text)

            if chunk.get("done") is True:
                final_chunk = chunk
                break

    raw = "".join(parts).strip()
    metrics = {
        "total_duration": final_chunk.get("total_duration"),
        "load_duration": final_chunk.get("load_duration"),
        "prompt_eval_count": final_chunk.get("prompt_eval_count"),
        "prompt_eval_duration": final_chunk.get("prompt_eval_duration"),
        "eval_count": final_chunk.get("eval_count"),
        "eval_duration": final_chunk.get("eval_duration"),
    }
    return raw, metrics


# ----------------------------
# Prediction
# ----------------------------
async def predict(cfg: Config, nl: str) -> Dict[str, Any]:
    openapi_text = load_openapi_text(cfg)

    last_raw = ""
    last_metrics: Dict[str, Any] = {}

    for attempt in range(1, cfg.max_attempts + 1):
        try:
            if attempt == 1:
                prompt = build_prompt(openapi_text, nl)
            else:
                prompt = build_repair_prompt(openapi_text, nl, last_raw)

            raw, metrics = await _ollama_generate(cfg, prompt)
            last_raw = raw
            last_metrics = metrics

            pred = parse_api_call(raw, metrics)

            # If parsing succeeded, pred["raw"] will equal raw.
            if pred["raw"] == raw:
                return pred

        except (httpx.TimeoutException, httpx.HTTPError, asyncio.CancelledError) as e:
            last_raw = f"__exception__: {type(e).__name__}: {e}"

        if attempt < cfg.max_attempts:
            await asyncio.sleep(cfg.retry_backoff_s * attempt)

    fallback = none_obj(last_raw)
    fallback["metrics"] = last_metrics
    return fallback


# ----------------------------
# CSV handling
# ----------------------------
def read_dataset_rows(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)

        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;|\t")
        except csv.Error:
            dialect = csv.excel

        reader = csv.DictReader(f, dialect=dialect)

        if not reader.fieldnames:
            raise ValueError("CSV has no header row.")

        reader.fieldnames = [name.strip() if name else "" for name in reader.fieldnames]
        print("Detected columns:", reader.fieldnames)

        rows: List[Dict[str, Any]] = []
        for row in reader:
            clean_row: Dict[str, Any] = {}
            for k, v in row.items():
                key = k.strip() if isinstance(k, str) else k
                val = v.strip() if isinstance(v, str) else v
                clean_row[key] = val
            rows.append(clean_row)

        return rows


# ----------------------------
# Row processing
# ----------------------------
async def process_one(
    idx: int,
    row: Dict[str, Any],
    cfg: Config,
    sem: asyncio.Semaphore,
) -> Tuple[int, Optional[Dict[str, Any]]]:
    nl = (
        row.get("NL")
        or row.get("nl")
        or row.get("query")
        or row.get("text")
        or ""
    ).strip()

    if not nl:
        return idx, None

    async with sem:
        try:
            pred = await asyncio.wait_for(predict(cfg, nl), timeout=cfg.per_row_timeout_s)
            print(pred.get("raw"))
        except asyncio.TimeoutError:
            pred = none_obj("__row_timeout__")
            print(pred)

    out = {
        "id": row.get("id") or row.get("ID"),
        "nl": nl,
        "method": pred.get("method"),
        "path": pred.get("path"),
        "header": json.dumps(pred.get("header"), ensure_ascii=False) if pred.get("header") is not None else None,
        "json": json.dumps(pred.get("json"), ensure_ascii=False) if pred.get("json") is not None else None,
        "raw": pred.get("raw"),
        "total_duration": pred.get("metrics", {}).get("total_duration"),
        "load_duration": pred.get("metrics", {}).get("load_duration"),
        "prompt_eval_count": pred.get("metrics", {}).get("prompt_eval_count"),
        "prompt_eval_duration": pred.get("metrics", {}).get("prompt_eval_duration"),
        "eval_count": pred.get("metrics", {}).get("eval_count"),
        "eval_duration": pred.get("metrics", {}).get("eval_duration"),
    }
    return idx, out


# ----------------------------
# Main
# ----------------------------
async def main_async() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemma:instruct")
    parser.add_argument("--openapi", default="openapi_fastapi.yaml")
    parser.add_argument("--dataset", default="json2_shifted.csv")
    parser.add_argument("--out", default="mb_gemma_fast.csv")

    parser.add_argument("--per_row_timeout_s", type=float, default=300.0)
    parser.add_argument("--read_timeout_s", type=float, default=3600.0)
    parser.add_argument("--num_predict", type=int, default=64)
    parser.add_argument("--max_attempts", type=int, default=2)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--keep_alive", default="30m")

    args = parser.parse_args()

    cfg = Config()
    cfg.model = args.model
    cfg.openapi_path = Path(args.openapi)
    cfg.dataset_path = Path(args.dataset)
    cfg.per_row_timeout_s = args.per_row_timeout_s
    cfg.read_timeout_s = args.read_timeout_s
    cfg.num_predict = args.num_predict
    cfg.max_attempts = args.max_attempts
    cfg.concurrency = args.concurrency
    cfg.keep_alive = args.keep_alive

    input_rows = read_dataset_rows(cfg.dataset_path)

    if input_rows:
        sample_keys = list(input_rows[0].keys())
        has_nl = any(k in sample_keys for k in ["NL", "nl", "query", "text"])
        if not has_nl:
            raise ValueError(f"Could not find NL column. Found columns: {sample_keys}")

    await preload_model(cfg)

    sem = asyncio.Semaphore(cfg.concurrency)
    tasks = [
        asyncio.create_task(process_one(i, row, cfg, sem))
        for i, row in enumerate(input_rows)
    ]

    results: List[Optional[Dict[str, Any]]] = [None] * len(tasks)
    done_count = 0

    for fut in asyncio.as_completed(tasks):
        idx, result = await fut
        results[idx] = result
        done_count += 1

        if done_count % 25 == 0 or done_count == len(tasks):
            print(f"completed {done_count}/{len(tasks)}")

    rows = [r for r in results if r is not None]

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"wrote {len(df)} rows to {args.out}")

    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()