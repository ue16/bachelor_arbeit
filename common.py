import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import yaml

pattern = re.compile(r"^(GET|POST|PUT|PATCH|DELETE)\s+(/[^\s]+)\s+\{.*\}$", re.IGNORECASE)


@dataclass
class Config:
    ollama_base_url: str = "http://localhost:11434"
    model: str = "mistral:7b-instruct"
    openapi_path: Path = Path("openapi_fastapi.yaml")
    dataset_path: Path = Path("to_be_reevaluated.csv")
    temperature: float = 0.0
    top_p: float = 0.1
    timeout_s: int = 600


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def gold_to_endpoint(gold_api: Dict[str, Any]) -> str:
    return f"{gold_api['method'].upper()} {gold_api['path']}"


def extract_first_endpoint(text: str) -> Dict[str, Any]:
    # Match lines like: POST /stations {header: ..., json: ...}
    pattern = re.compile(r"^(GET|POST|PUT|DELETE)\s+(/[^\s]+)\s+\{.*\}$", re.IGNORECASE)
    match = pattern.search(text.strip())
    if not match:
        return {
            "method": None,
            "path": None,
            "header": None,
            "json": None,
            "raw": text.strip()
        }

    try:
        method, path = match.group(1).upper(), match.group(2).strip()
        json_block = re.search(r"\{.*\}", text.strip()).group(0)
        parsed = json.loads(json_block.replace("None", "null"))  # fix None → null

        return {
            "method": method,
            "path": path,
            "header": parsed.get("header"),
            "json": parsed.get("json"),
        }

    except Exception as e:
        return {
            "method": None,
            "path": None,
            "header": None,
            "json": None,
            "error": str(e),
            "raw": text.strip()
        }


def load_openapi_spec(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def list_operations(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    ops: List[Dict[str, Any]] = []
    for p, methods in spec.get("paths", {}).items():
        if not isinstance(methods, dict):
            continue
        for m, op in methods.items():
            M = str(m).upper()
            if M not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
                continue
            if not isinstance(op, dict):
                continue
            ops.append({
                "method": M,
                "path": p,
                "summary": op.get("summary", ""),
                "parameters": op.get("parameters", []) or [],
                "requestBody": op.get("requestBody"),
            })
    return ops


_client: Optional[httpx.AsyncClient] = None

async def ollama_chat(cfg: Config, system_prompt: str, user_prompt: str) -> str:
    global _client
    if _client is None:
        timeout = httpx.Timeout(connect=10.0, read=cfg.timeout_s, write=60.0, pool=60.0)
        _client = httpx.AsyncClient(timeout=timeout)

    r = await _client.post(
        f"{cfg.ollama_base_url}/v1/chat/completions",
        json={
            "model": cfg.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "stream": False,
            "max_tokens": 60000,
        },
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def build_extracted_summary(ops: List[Dict[str, Any]]) -> str:
    lines = []
    lines.append("Available APIs:")
    for op in ops:
        params = []
        for p in op.get("parameters", []):
            if isinstance(p, dict) and "name" in p and "in" in p:
                params.append(f"{p['name']} ({p['in']})")
        param_str = ", ".join(params) if params else "no params"
        rb = op.get("requestBody")
        if rb:
            param_str += " + body"
        summary = op.get("summary", "")
        lines.append(f"- {op['method']} {op['path']}  | {param_str}  | {summary}")
    return "\n".join(lines)
