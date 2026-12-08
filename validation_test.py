"""
validation_test.py - sends many good and bad requests (documents are generated
automatically) and checks the HTTP status of each.

Usage:  python validation_test.py            (server must be running)
        python validation_test.py --url http://other-host:8000
"""
import argparse

import requests

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://localhost:8000")
a = p.parse_args()

Q = "capital of China"
D = "Beijing is the capital of China."

# (name, request body, expected status; None = just print what happens)
cases = [
    ("1 document",                    {"query": Q, "documents": [D]}, 200),
    ("10 documents",                  {"query": Q, "documents": [D] * 10}, 200),
    ("500 documents (max)",           {"query": Q, "documents": [D] * 500}, 200),
    ("501 documents",                 {"query": Q, "documents": [D] * 501}, 422),
    ("0 documents",                   {"query": Q, "documents": []}, 422),
    ("documents missing",             {"query": Q}, 422),
    ("query missing",                 {"documents": [D]}, 422),
    ("empty query",                   {"query": "", "documents": [D]}, 422),
    ("blank query (spaces)",          {"query": "   ", "documents": [D]}, 422),
    ("one blank document",            {"query": Q, "documents": [D, "  "]}, 422),
    ("documents not a list",          {"query": Q, "documents": D}, 422),
    ("document is a number",          {"query": Q, "documents": [123]}, 422),
    ("top_n = 0",                     {"query": Q, "documents": [D], "top_n": 0}, 422),
    ("top_n = -1",                    {"query": Q, "documents": [D], "top_n": -1}, 422),
    ("top_n = 2 of 5 docs",           {"query": Q, "documents": [D] * 5, "top_n": 2}, 200),
    ("top_n bigger than docs",        {"query": Q, "documents": [D] * 3, "top_n": 50}, None),
    ("unknown prompt_name",           {"query": Q, "documents": [D], "prompt_name": "nonsense"}, 422),
    ("valid prompt_name web_search",  {"query": Q, "documents": [D], "prompt_name": "web_search"}, 200),
    ("query over 2000 chars",         {"query": "a " * 1500, "documents": [D]}, 413),
    ("document over 50000 chars",     {"query": Q, "documents": ["word " * 11000]}, 413),
("long query (truncated, not rejected)", {"query": "capital " * 200, "documents": [D]}, 200),
    ("unicode / emoji",               {"query": "首都 🙂", "documents": ["北京是中国的首都 🙂"]}, 200),
]

fails = 0
for name, body, expected in cases:
    try:
        r = requests.post(f"{a.url}/v1/rerank", json=body, timeout=300)
        code = r.status_code
    except Exception as e:                      # noqa: BLE001
        code = f"ERROR {e}"
    if expected is None:
        tag = "INFO"
    elif code == expected:
        tag = "PASS"
    else:
        tag = "FAIL"
        fails += 1
    print(f"{tag}  {name:<40} got {code}" + (f"  (expected {expected})" if tag == "FAIL" else ""))

# malformed JSON is not expressible through json=, so send it raw
r = requests.post(f"{a.url}/v1/rerank", data="{not json", headers={"Content-Type": "application/json"})
ok = r.status_code == 422
fails += not ok
print(f"{'PASS' if ok else 'FAIL'}  {'malformed JSON':<40} got {r.status_code}")

print("\nALL PASSED" if fails == 0 else f"\n{fails} FAILED")