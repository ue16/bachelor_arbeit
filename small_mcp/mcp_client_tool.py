#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
from typing import Dict, Any, Optional, Tuple
from fastmcp.exceptions import ToolError
from fastmcp import Client

DEFAULT_MCP_URL = "http://localhost:8000/mcp"


def sniff_dialect(sample: str) -> csv.Dialect:
    try:
        return csv.Sniffer().sniff(sample, delimiters=";,\t|")
    except Exception:
        return csv.excel


def normalize_api_field(tool_result: Any) -> str:
    try:
        return json.dumps(tool_result, ensure_ascii=False)
    except Exception:
        return str(tool_result)


def extract_fields(
    row: Dict[str, str],
    id_col: str,
    nl_col: str,
    row_index: int,
) -> Tuple[str, str]:
    raw_id = (row.get(id_col) or "").strip()
    if not raw_id:
        raw_id = str(row_index)

    nl = (row.get(nl_col) or "").strip()
    return raw_id, nl


async def process_file(
    mcp_url: str,
    infile: str,
    outfile: str,
    id_col: str,
    nl_col: str,
    has_header: Optional[bool],
    skip_empty_nl: bool,
) -> None:
    with open(infile, "r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        dialect = sniff_dialect(sample)

        if has_header is None:
            try:
                has_header = csv.Sniffer().has_header(sample)
            except Exception:
                has_header = True

        if has_header:
            reader = csv.DictReader(f, dialect=dialect)
            fieldnames = reader.fieldnames or []
            if nl_col not in fieldnames:
                lower_map = {name.lower(): name for name in fieldnames}
                if nl_col.lower() in lower_map:
                    nl_col = lower_map[nl_col.lower()]
                elif "nl" in lower_map:
                    nl_col = lower_map["nl"]
                else:
                    reader = None
        else:
            reader = None

        async with Client(mcp_url) as mcp:
            with open(outfile, "w", encoding="utf-8", newline="") as out:
                out.write("ID;NL;API\n")

                # Positional fallback
                if reader is None:
                    f.seek(0)
                    rows = list(csv.reader(f, dialect=dialect))
                    if has_header and rows:
                        rows = rows[1:]

                    for idx, cols in enumerate(rows, start=1):
                        rid = (cols[0].strip() if len(cols) > 0 else str(idx)) or str(idx)
                        nl = cols[1].strip() if len(cols) > 1 else ""
                        if skip_empty_nl and not nl:
                            continue

                        try:
                            tool_result = await mcp.call_tool("nl_to_tool_call", {"nl": nl})
                        except ToolError as e:
                            tool_result = {"error": "ToolError", "exception": str(e), "nl": nl}
                        api_str = normalize_api_field(tool_result)

                        safe_nl = nl.replace(";", " ")
                        out.write(f"{rid};{safe_nl};{api_str}\n")
                    return

                # DictReader path
                for idx, row in enumerate(reader, start=1):
                    rid, nl = extract_fields(row, id_col=id_col, nl_col=nl_col, row_index=idx)
                    if skip_empty_nl and not nl:
                        continue

                    tool_result = await mcp.call_tool("nl_to_tool_call", {"nl": nl})
                    api_str = normalize_api_field(tool_result)

                    safe_nl = nl.replace(";", " ")
                    out.write(f"{rid};{safe_nl};{api_str}\n")


def main():
    p = argparse.ArgumentParser(description="Batch NL->API using one MCP server. Writes ID;NL;API")
    p.add_argument("--infile", help="Input CSV file path",default="../to_be_reevaluated.csv")
    p.add_argument("--outfile", default="q2.csv", help="Output CSV file path (default: qwenmcp.csv)")
    p.add_argument("--mcp-url", default=DEFAULT_MCP_URL, help="MCP server URL (default: %(default)s)")
    p.add_argument("--id-col", default="ID", help="Header name for ID column (default: %(default)s)")
    p.add_argument("--nl-col", default="NL", help="Header name for NL column (default: %(default)s)")
    p.add_argument("--has-header", choices=["true", "false", "auto"], default="auto")
    p.add_argument("--keep-empty", action="store_true", help="Keep rows even when NL is empty")

    args = p.parse_args()
    has_header = None if args.has_header == "auto" else (args.has_header == "true")
    skip_empty_nl = not args.keep_empty

    if not os.path.exists(args.infile):
        raise SystemExit(f"Input file not found: {args.infile}")

    asyncio.run(
        process_file(
            mcp_url=args.mcp_url,
            infile=args.infile,
            outfile=args.outfile,
            id_col=args.id_col,
            nl_col=args.nl_col,
            has_header=has_header,
            skip_empty_nl=skip_empty_nl,
        )
    )


if __name__ == "__main__":
    main()