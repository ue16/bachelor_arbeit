from common import Config, ollama_chat, extract_first_endpoint
import argparse
import re
import pandas as pd
import json
import asyncio
import time
import csv
out_path="module_a_summary/model_a_gemmaNEW2.csv"
#Execution time: 2294.65 seconds
#Execution time: 3043.91 seconds
def system_prompt_no_spec() -> str:
    return (
        "You are a Natural Language to API translator.\n"
        "You MUST map the user request to EXACTLY ONE REST API endpoint.\n"
        "\n"
        "Rules:\n"
        "1) Output MUST be EXACTLY ONE LINE (no explanations, no code fences).\n"
        "2) Output format MUST be: METHOD /path json: <object|None>}\n"
        "3) METHOD is one of: GET, POST, PUT, DELETE.\n"
        "4) PATH must start with '/' and include query parameters when needed.\n"
        "5) If the method is POST or PUT and a JSON body is needed, put it in json as an object; otherwise write None.\n"
        "6) Never invent unsupported fields; only include parameters and fields implied by the user request.\n"
        "\n"
        "Examples:\n"
        "User: List all stations.\n"
        "Assistant: GET /stations {json: None}\n"
        "User: Get station 2 details.\n"
        "Assistant: GET /stations/2 {json: None}\n"
        "Now translate the next user request.\n"
    )

async def predict(cfg: Config, nl: str) -> str:
    raw = await ollama_chat(cfg, system_prompt_no_spec(), nl)
    return [extract_first_endpoint(raw),raw]


async def main_async():
    print("This is for module a with no context how well does the chat gpt work")

    parser = argparse.ArgumentParser(prog="module_a_no_spec.py")
    parser.add_argument("--model", dest="model", default="qwen2.5:instruct",
                        help="Name of model (Ollama model name)")
    #parser.add_argument("--in", dest="in_path", default="data.jsonl")
    parser.add_argument("--out", dest=out_path, default="out.csv")
    args = parser.parse_args()
    cfg = Config()

    rows = []
    start=time.time()
    with open(cfg.dataset_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            nl = (row.get("NL") or "").strip()
            if not nl:
                continue

            print("start predicting")

            predictline =  await predict(cfg, nl)   # adapt to your predict() signature
            print("line appended")

            rows.append({
                "id": row.get("ID"),
                "nl": nl,
                "raw":predictline[1]
            })
    end=time.time()

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Wrote {len(df)} rows to {out_path}")
    print(f"Execution time: {end - start:.2f} seconds")
def main():
    asyncio.run(main_async())

if __name__ == "__main__":
    main()
