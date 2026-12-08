"""
try_rerank.py - send one query to the running server and print the ranking.

Examples
    python try_rerank.py --query "What is the capital of China?" \
        --docs "Beijing is the capital of China." "Shanghai is a financial center."

    python try_rerank.py --query "sort a list" --docs-file docs.txt --top-n 5 --prompt-name code_search

docs.txt: one document per line (blank lines ignored).
Also works with a JSON file:  --docs-json docs.json   (a JSON list of strings)
"""
import argparse
import json
import sys

import requests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--query", required=True)
    ap.add_argument("--docs", nargs="+", help="documents given directly on the command line")
    ap.add_argument("--docs-file", help="text file, one document per line")
    ap.add_argument("--docs-json", help="JSON file containing a list of strings")
    ap.add_argument("--top-n", type=int)
    ap.add_argument("--prompt-name")
    ap.add_argument("--timeout", type=float, default=300)
    args = ap.parse_args()

    if args.docs:
        docs = args.docs
    elif args.docs_file:
        with open(args.docs_file, encoding="utf-8") as fh:
            docs = [line.strip() for line in fh if line.strip()]
    elif args.docs_json:
        with open(args.docs_json, encoding="utf-8") as fh:
            docs = json.load(fh)
    else:
        sys.exit("give --docs, --docs-file or --docs-json")

    body = {"query": args.query, "documents": docs, "return_documents": True}
    if args.top_n:
        body["top_n"] = args.top_n
    if args.prompt_name:
        body["prompt_name"] = args.prompt_name

    r = requests.post(f"{args.url}/v1/rerank", json=body, timeout=args.timeout)
    if r.status_code != 200:
        sys.exit(f"HTTP {r.status_code}: {r.text}")
    j = r.json()

    print(f"request {j['id']}   {j['usage']['documents']} documents   {j['timing']['total_s']}s total "
          f"(queue wait {j['timing']['queue_wait_s']}s, gpu {j['timing']['gpu_s']}s)\n")
    for rank, item in enumerate(j["results"], 1):
        text = item["document"].replace("\n", " ")
        print(f"{rank:>3}. {item['relevance_score']:.4f}  [doc {item['index']}]  {text[:110]}")
    if j["truncated"]:
        print(f"\n{len(j['truncated'])} item(s) were truncated:")
        for t in j["truncated"]:
            what = "query" if t["where"] == "query" else f"doc[{t['index']}]"
            print(f"  {what}: {t['original_tokens']} tokens > limit {t['limit']} (over by {t['over_by']})")


if __name__ == "__main__":
    main()
