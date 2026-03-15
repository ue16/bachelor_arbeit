from common import Config, ollama_chat, extract_first_endpoint
import summary_builder
import argparse
import re
import pandas as pd
import json
import asyncio
import csv
out_path= "module_c_summary/model_c_extraq.csv"

def system_prompt_extracted(summary: str) -> str:
    return (
        "You are a Natural Language → REST API translator.\n\n"
        "TASK\n"
        "Map the user request to EXACTLY ONE REST API endpoint from the OpenAPI SUMMARY.\n\n"
        "RULES (STRICT)\n"
        "- Use ONLY endpoints that exist in the SUMMARY.\n"
        "- Select EXACTLY ONE METHOD + path.\n"
        "- DO NOT invent endpoints, parameters, or fields.\n"
        "- DO NOT output explanations, markdown, or code fences.\n"
        "- Output EXACTLY ONE LINE.\n\n"
        "OUTPUT FORMAT (STRICT)\n"
        "METHOD /path?query { json: <object|null> }\n\n"
        "QUERY RULES\n"
        "- Query parameters MAY be included in the path after '?'.\n"
        "- Use ONLY query parameters defined in the SUMMARY.\n"
        "- Include query parameters ONLY if required or explicitly requested.\n"
        "- Do NOT include query parameters in json.\n\n"
        "BODY RULES\n"
        "- \"json\" represents the REQUEST BODY ONLY.\n"
        "- If method is GET or DELETE → json: null\n"
        "- If POST/PUT/PATCH and a body is required → json must be an object.\n"
        "- Include ONLY fields defined in the request body schema.\n"
        "- Include ALL required body fields that can be inferred from the user request.\n"
        "- Do NOT guess unknown required values.\n\n"
        "PATH RULES\n"
        "- Fill path parameters directly into the path.\n\n"
        "SELECTION LOGIC\n"
        "- Prefer endpoints that best match the user intent (create/read/update/delete).\n"
        "- Prefer fewer assumptions.\n"
        "- Prefer GET over write operations when ambiguous.\n\n"
        "FAILURE MODE\n"
        "- If no endpoint can satisfy the request, output:\n"
        "  POST /__no_match__ { json: null }\n\n"
        "OpenAPI SUMMARY:\n"
        f"{summary}\n\n"
        "User request:\n"
    )

async def predict(cfg: Config, nl: str) -> str:
    spec = summary_builder.load_openapi_spec(cfg.openapi_path)
    ops = summary_builder.list_operations(spec)
    summary = summary_builder.build_extracted_summary(ops)
    with open("outputsummary.txt", "w", encoding="utf-8") as f:
        f.write(summary)

    raw = await ollama_chat(cfg, system_prompt_extracted(summary), nl)
    return [extract_first_endpoint(raw),raw]
async def main_async():
    print("This is for module c with extracted summary")
    cfg=Config()
    rows=[]
    with open(cfg.dataset_path,"r",encoding="utf-8") as f:
        reader=csv.DictReader(f)
        for row in reader:
            nl = (row.get("NL") or "").strip()
            if not nl:
                continue

            print("start predicting")
            predictline = await predict(cfg,nl)
            print(predictline[1])
            print("line appended")
            rows.append({
                "id":row.get("id"),
                "nl":nl,
                "raw": predictline[1],
            })
        df = pd.DataFrame(rows)
        df.to_csv(out_path,index=False,encoding="utf-8")
        print(f"wrote{len(df)} rows to {out_path}")
def main():
    asyncio.run(main_async())
if __name__ == "__main__":
        main()