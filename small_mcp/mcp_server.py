from __future__ import annotations

import json
from typing import Optional, List, Dict, Any, Union, Literal, TypedDict
from urllib.parse import quote_plus
import os
import httpx

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("weather")

import inspect
# -------------------------------------------------------------------
# Helper: keep your "METHOD /path?query" + payload style
# -------------------------------------------------------------------
def _filter_args_for_tool(tool: str, args: Dict[str, Any]) -> Dict[str, Any]:
    fn = TOOL_FUNCS[tool]
    sig = inspect.signature(fn)
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in args.items() if k in allowed and v is not None}
def _req(method: str, path_and_query: str, body: Any = None):
    return [f"{method.upper()} {path_and_query}", body]


# -------------------------------------------------------------------
# Stations
# -------------------------------------------------------------------
@mcp.tool()
async def list_stations(limit: Optional[int] = None, offset: Optional[int] = None):
    # OpenAPI: GET /stations?limit=&offset=
    qs = []
    if limit is not None:
        qs.append(f"limit={int(limit)}")
    if offset is not None:
        qs.append(f"offset={int(offset)}")
    q = ("?" + "&".join(qs)) if qs else ""
    return _req("GET", f"/stations{q}")


@mcp.tool()
async def create_station(
    stationName: str,
    locationId: int,
    personId: int,
    api_key: str = "demo-key-123",
):
    # OpenAPI: POST /stations (ApiKeyAuth), JSON body
    body = {"stationName": stationName, "locationId": int(locationId), "personId": int(personId)}
    return _req("POST", "/stations", {"headers": {"X-API-Key": api_key}, "json": body})


@mcp.tool()
async def get_station(stationId: int):
    # OpenAPI: GET /stations/{stationId}
    return _req("GET", f"/stations/{int(stationId)}")


@mcp.tool()
async def update_station(
    stationId: int,
    stationName: Optional[str] = None,
    locationId: Optional[int] = None,
    personId: Optional[int] = None,
    api_key: str = "demo-key-123",
):
    # OpenAPI: PUT /stations/{stationId} (ApiKeyAuth), JSON body StationUpdate (all optional)
    body: Dict[str, Any] = {}
    if stationName is not None:
        body["stationName"] = stationName
    if locationId is not None:
        body["locationId"] = int(locationId)
    if personId is not None:
        body["personId"] = int(personId)

    return _req("PUT", f"/stations/{int(stationId)}", {"headers": {"X-API-Key": api_key}, "json": body})


@mcp.tool()
async def delete_station(stationId: int, api_key: str = "demo-key-123"):
    # OpenAPI: DELETE /stations/{stationId} (ApiKeyAuth)
    return _req("DELETE", f"/stations/{int(stationId)}", {"headers": {"X-API-Key": api_key}})


# Your OpenAPI note: DELETE /stations with required requestBody is unusual,
# but we'll include the endpoint exactly as you had it.
@mcp.tool()
async def delete_stations(api_key: str = "demo-key-123", body: Optional[dict] = None):
    # OpenAPI: DELETE /stations (ApiKeyAuth) (unusual body requirement)
    return _req("DELETE", "/stations", {"headers": {"X-API-Key": api_key}, "json": (body or {})})


# -------------------------------------------------------------------
# Weather (station scoped)
# -------------------------------------------------------------------
@mcp.tool()
async def get_latest_weather_for_station(stationId: int, units: Optional[str] = None):
    # OpenAPI: GET /stations/{stationId}/weather/latest, optional header X-Units in [metric, imperial]
    headers: Dict[str, str] = {}
    if units is not None:
        headers["X-Units"] = units

    payload = {"headers": headers} if headers else None
    return _req("GET", f"/stations/{int(stationId)}/weather/latest", payload)


@mcp.tool()
async def list_station_weather(
    stationId: int,
    start: str,
    to: str,
    limit: Optional[int] = None,
    sort_asc: Optional[bool] = None,
):
    # OpenAPI: GET /stations/{stationId}/weather?from=&to=&limit=&sort=
    qs = [f"from={quote_plus(start)}", f"to={quote_plus(to)}"]
    if limit is not None:
        qs.append(f"limit={int(limit)}")
    if sort_asc is not None:
        qs.append("sort=observedAt_asc" if sort_asc else "sort=observedAt_desc")

    return _req("GET", f"/stations/{int(stationId)}/weather?{'&'.join(qs)}")


@mcp.tool()
async def batch_station_weather(
    stationId: int,
    observations: List[Dict[str, Union[str, float]]],
    api_key: str = "demo-key-123",
):
    # OpenAPI: POST /stations/{stationId}/weather/batch (ApiKeyAuth)
    # observations: [{ observedAt, humidity, temperature, windSpeed }, ...]
    # (We assume your API accepts the array directly.)
    return _req(
        "POST",
        f"/stations/{int(stationId)}/weather/batch",
        {"headers": {"X-API-Key": api_key}, "json": observations},
    )


# -------------------------------------------------------------------
# Weather (global)
# -------------------------------------------------------------------
@mcp.tool()
async def get_weather_record(weatherId: int):
    # OpenAPI: GET /weather/{weatherId}
    return _req("GET", f"/weather/{int(weatherId)}")


@mcp.tool()
async def weather_by_coordinates(lat: float, lon: float, radiusKm: Optional[float] = None):
    # OpenAPI: GET /weather/by-coordinates?lat=&lon=&radiusKm=
    qs = [f"lat={float(lat)}", f"lon={float(lon)}"]
    if radiusKm is not None:
        qs.append(f"radiusKm={float(radiusKm)}")
    return _req("GET", f"/weather/by-coordinates?{'&'.join(qs)}")


@mcp.tool()
async def weather_by_place(country: str, town: str):
    # OpenAPI: GET /weather/by-place?country=&town=
    # Encode to avoid spaces/special chars breaking the query string
    return _req(
        "GET",
        f"/weather/by-place?country={quote_plus(country)}&town={quote_plus(town)}",
    )


@mcp.tool()
async def weather_alerts(stationId: int, maxTemp: Optional[float] = None, minTemp: Optional[float] = None):
    # OpenAPI: GET /weather/alerts?stationId=&maxTemp=&minTemp=
    qs = [f"stationId={int(stationId)}"]
    if maxTemp is not None:
        qs.append(f"maxTemp={float(maxTemp)}")
    if minTemp is not None:
        qs.append(f"minTemp={float(minTemp)}")
    return _req("GET", f"/weather/alerts?{'&'.join(qs)}")


@mcp.tool()
async def compare_weather(
    stationIds: Union[str, List[int]],
    start: str,
    to: str,
    metric: Optional[str] = None,
):
    # OpenAPI: GET /weather/compare?stationIds=10,11&from=&to=&metric=
    if isinstance(stationIds, list):
        stationIds_str = ",".join(str(int(x)) for x in stationIds)
    else:
        stationIds_str = stationIds.strip()

    qs = [f"stationIds={quote_plus(stationIds_str)}", f"from={quote_plus(start)}", f"to={quote_plus(to)}"]
    if metric is not None:
        qs.append(f"metric={quote_plus(metric)}")

    return _req("GET", f"/weather/compare?{'&'.join(qs)}")


@mcp.tool()
async def query_weather(query: Dict[str, Any], api_key: str = "demo-key-123"):
    # OpenAPI: POST /weather/query (ApiKeyAuth)
    return _req("POST", "/weather/query", {"headers": {"X-API-Key": api_key}, "json": query})


# -------------------------------------------------------------------
# Locations
# -------------------------------------------------------------------
@mcp.tool()
async def create_location(name: str, country: str, lat: float, lon: float, api_key: str = "demo-key-123"):
    # OpenAPI: POST /locations (ApiKeyAuth)
    body = {"name": name, "country": country, "lat": float(lat), "lon": float(lon)}
    return _req("POST", "/locations", {"headers": {"X-API-Key": api_key}, "json": body})


@mcp.tool()
async def stations_in_location(locationId: int):
    # OpenAPI: GET /locations/{locationId}/stations
    return _req("GET", f"/locations/{int(locationId)}/stations")


@mcp.tool()
async def aggregated_weather_loc(
    locationId: int,
    start: str,
    to: str,
    metric: Optional[str] = None,
    agg: Optional[str] = None,
):
    # OpenAPI: GET /locations/{locationId}/weather/summary?from=&to=&metric=&agg=
    qs = [f"from={quote_plus(start)}", f"to={quote_plus(to)}"]
    if metric is not None:
        qs.append(f"metric={quote_plus(metric)}")
    if agg is not None:
        qs.append(f"agg={quote_plus(agg)}")

    return _req("GET", f"/locations/{int(locationId)}/weather/summary?{'&'.join(qs)}")


# -------------------------------------------------------------------
# People
# -------------------------------------------------------------------
@mcp.tool()
async def create_people(name: str, email: str, api_key: str = "demo-key-123"):
    # OpenAPI: POST /people (ApiKeyAuth)
    body = {"name": name, "email": email}
    return _req("POST", "/people", {"headers": {"X-API-Key": api_key}, "json": body})


@mcp.tool()
async def get_people(personId: int):
    # OpenAPI: GET /people/{personId}
    return _req("GET", f"/people/{int(personId)}")


@mcp.tool()
async def update_people(
    personId: int,
    name: Optional[str] = None,
    email: Optional[str] = None,
    api_key: str = "demo-key-123",
):
    # OpenAPI: PUT /people/{personId} (ApiKeyAuth)
    body: Dict[str, Any] = {}
    if name is not None:
        body["name"] = name
    if email is not None:
        body["email"] = email

    return _req("PUT", f"/people/{int(personId)}", {"headers": {"X-API-Key": api_key}, "json": body})


@mcp.tool()
async def delete_people(personId: int, api_key: str = "demo-key-123"):
    # OpenAPI: DELETE /people/{personId} (ApiKeyAuth)
    return _req("DELETE", f"/people/{int(personId)}", {"headers": {"X-API-Key": api_key}})


# ===================================================================
# NL -> Tool router
# ===================================================================

# 1) Enumerate tool names (only allow these)
ToolName = Literal[
    "list_stations",
    "create_station",
    "get_station",
    "update_station",
    "delete_station",
    "delete_stations",
    "get_latest_weather_for_station",
    "list_station_weather",
    "batch_station_weather",
    "get_weather_record",
    "weather_by_coordinates",
    "weather_by_place",
    "weather_alerts",
    "compare_weather",
    "query_weather",
    "create_location",
    "stations_in_location",
    "aggregated_weather_loc",
    "create_people",
    "get_people",
    "update_people",
    "delete_people",
]


class ToolCall(TypedDict):
    tool: ToolName
    arguments: Dict[str, Any]


# 2) A minimal spec dictionary for prompting (optional but helpful)
TOOL_SPECS: Dict[str, Dict[str, Any]] = {
    "list_stations": {
        "desc": "List stations",
        "args": {"limit": "int optional", "offset": "int optional"},
    },
    "create_station": {
        "desc": "Create station (requires stationName, locationId, personId)",
        "args": {"stationName": "str", "locationId": "int", "personId": "int"},
    },
    "get_station": {"desc": "Get station by id", "args": {"stationId": "int"}},
    "update_station": {
        "desc": "Update station fields",
        "args": {"stationId": "int", "stationName": "str optional", "locationId": "int optional", "personId": "int optional"},
    },
    "delete_station": {"desc": "Delete station by id", "args": {"stationId": "int"}},
    "delete_stations": {"desc": "Delete stations (API may require body)", "args": {"body": "object optional"}},
    "get_latest_weather_for_station": {
        "desc": "Get latest weather for a station (optional units metric|imperial)",
        "args": {"stationId": "int", "units": "str optional (metric|imperial)"},
    },
    "list_station_weather": {
        "desc": "List station weather in time window",
        "args": {"stationId": "int", "start": "ISO datetime", "to": "ISO datetime", "limit": "int optional", "sort_asc": "bool optional"},
    },
    "batch_station_weather": {
        "desc": "Batch insert weather observations for a station",
        "args": {
            "stationId": "int",
            "observations": "array<object{observedAt: string(date-time), humidity: number, temperature: number, windSpeed: number}>",
        },
    },
    "get_weather_record": {"desc": "Get weather record by id", "args": {"weatherId": "int"}},
    "weather_by_coordinates": {
        "desc": "Get latest weather near coordinates",
        "args": {"lat": "float", "lon": "float", "radiusKm": "float optional"},
    },
    "weather_by_place": {"desc": "Get latest weather by country+town", "args": {"country": "str", "town": "str"}},
    "weather_alerts": {"desc": "Alerts by thresholds", "args": {"stationId": "int", "maxTemp": "float optional", "minTemp": "float optional"}},
    "compare_weather": {
        "desc": "Compare a metric across stations",
        "args": {"stationIds": "comma-separated str OR list<int>", "start": "ISO datetime", "to": "ISO datetime", "metric": "str optional"},
    },
    "query_weather": {
        "desc": "Advanced POST weather query",
        "args": {"query": "object"},
    },
    "create_location": {"desc": "Create location", "args": {"name": "str", "country": "str", "lat": "float", "lon": "float"}},
    "stations_in_location": {"desc": "Stations for location", "args": {"locationId": "int"}},
    "aggregated_weather_loc": {
        "desc": "Aggregated location weather summary",
        "args": {"locationId": "int", "start": "ISO datetime", "to": "ISO datetime", "metric": "str optional", "aggregation": "str optional"},
    },
    "create_people": {"desc": "Create person", "args": {"name": "str", "email": "str"}},
    "get_people": {"desc": "Get person", "args": {"personId": "int"}},
    "update_people": {"desc": "Update person", "args": {"personId": "int", "name": "str optional", "email": "str optional"}},
    "delete_people": {"desc": "Delete person", "args": {"personId": "int"}},
}

SYSTEM_PROMPT = f"""
You are an NL→MCP tool router.
You MUST output ONLY valid JSON matching:
{{"tool": "<one of allowed tools>", "arguments": {{...}}}}

Rules:
- Choose exactly ONE tool from this list: {list(TOOL_SPECS.keys())}
- Extract as many arguments as possible from the user request.
- Do NOT invent ids. If stationId/locationId/personId/weatherId is unknown, set it to null.
- ONLY use argument names listed for that tool in TOOL_SPECS. Do not add extra arguments.
- For dates/times: output ISO 8601 (e.g. "2026-02-26T10:00:00Z"). If you only know a date, use "T00:00:00Z".
- If the user asks for "latest", prefer get_latest_weather_for_station / weather_by_place / weather_by_coordinates.
- If the request needs multiple actions, pick the BEST single tool and ignore the rest.
- Allowed metric values: temperature, humidity, windSpeed
- Allowed aggregation values: none, hourly_avg, daily_min, daily_max, daily_avg
- For sort in list_station_weather: use sort_asc true for ascending (observedAt_asc), false for descending.

Tool descriptions:
{json.dumps(TOOL_SPECS, indent=2)}
""".strip()


# 3) Tool function registry (THIS was missing / wrong in your version)
TOOL_FUNCS: Dict[str, Any] = {
    "list_stations": list_stations,
    "create_station": create_station,
    "get_station": get_station,
    "update_station": update_station,
    "delete_station": delete_station,
    "delete_stations": delete_stations,
    "get_latest_weather_for_station": get_latest_weather_for_station,
    "list_station_weather": list_station_weather,
    "batch_station_weather": batch_station_weather,
    "get_weather_record": get_weather_record,
    "weather_by_coordinates": weather_by_coordinates,
    "weather_by_place": weather_by_place,
    "weather_alerts": weather_alerts,
    "compare_weather": compare_weather,
    "query_weather": query_weather,
    "create_location": create_location,
    "stations_in_location": stations_in_location,
    "aggregated_weather_loc": aggregated_weather_loc,
    "create_people": create_people,
    "get_people": get_people,
    "update_people": update_people,
    "delete_people": delete_people,
}


def _validate_and_coerce(call: ToolCall) -> ToolCall:
    tool = call["tool"]
    if tool not in TOOL_FUNCS:
        raise ValueError(f"Unknown tool: {tool}")

    args = call.get("arguments") or {}
    # Keep explicit nulls out (so tool default args work)
    args = {k: v for k, v in args.items() if v is not None}

    # Common coercions
    for k in ("stationId", "locationId", "personId", "weatherId", "limit", "offset"):
        if k in args:
            args[k] = int(args[k])

    for k in ("lat", "lon", "radiusKm", "maxTemp", "minTemp"):
        if k in args:
            args[k] = float(args[k])

    # Normalize stationIds for compare_weather
    if "stationIds" in args:
        v = args["stationIds"]
        if isinstance(v, list):
            args["stationIds"] = [int(x) for x in v]
        elif isinstance(v, str):
            args["stationIds"] = v.strip()

    return {"tool": tool, "arguments": args}


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral:7b-instruct")

async def llm_complete(prompt: str) -> str:
    # --- HARD ASSERTS to catch the real issue ---
    if not isinstance(prompt, str):
        raise TypeError(f"prompt must be str, got {type(prompt)}")

    if not isinstance(OLLAMA_MODEL, str):
        raise TypeError(f"OLLAMA_MODEL must be str, got {type(OLLAMA_MODEL)} value={OLLAMA_MODEL!r}")

    payload = {
        "model": str(OLLAMA_MODEL),
        "prompt": prompt,
        "stream": False,
        "format": "json",                 # strongly recommended
        "options": {"temperature": 0},
    }

    timeout = httpx.Timeout(connect=10.0, read=180.0, write=10.0, pool=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post(f"{OLLAMA_URL}/api/generate", json=payload)
        r.raise_for_status()
        data = r.json()

    return (data.get("response") or "").strip()
@mcp.tool()
async def nl_to_tool_call(nl: str):
    try:
        raw = await llm_complete(SYSTEM_PROMPT + "\n\nUser:\n" + nl)
    except Exception as e:
        return {
            "error": "LLM call failed",
            "exception": repr(e),
            "ollama_url": OLLAMA_URL,
            "ollama_model": OLLAMA_MODEL,
        }

    # Parse JSON
    try:
        parsed = json.loads(raw)
        tool = parsed["tool"]
        args = parsed.get("arguments", {}) or {}
    except Exception as e:
        return {"error": "LLM output was not valid JSON", "raw": raw, "exception": str(e)}

    # Validate tool name
    if tool not in TOOL_FUNCS:
        return {"error": "Unknown tool", "raw": raw, "selected": {"tool": tool, "arguments": args}}

    # FILTER args to avoid TypeError (prevents your crash)
    filtered_args = _filter_args_for_tool(tool, args)

    # Optional: if we dropped something important, return a debug warning
    dropped = sorted(set(args.keys()) - set(filtered_args.keys()))
    warn = {"dropped_args": dropped} if dropped else None

    # Coerce types (your existing coercions, but applied to filtered_args)
    try:
        tool_call = _validate_and_coerce({"tool": tool, "arguments": filtered_args})
    except Exception as e:
        return {"error": "Invalid tool call", "raw": raw, "selected": {"tool": tool, "arguments": filtered_args}, "exception": str(e), "warn": warn}

    # Dispatch safely
    try:
        fn = TOOL_FUNCS[tool_call["tool"]]
        result = await fn(**tool_call["arguments"])
        return {"selected": tool_call, "result": result, "warn": warn}
    except Exception as e:
        return {"error": "Tool execution failed", "raw": raw, "selected": tool_call, "exception": str(e), "warn": warn}
if __name__ == "__main__":
    mcp.run(transport="streamable-http")  # serves at /mcp by default