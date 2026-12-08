"""
load_test.py - simulate N concurrent users, each sending D documents of W words.

  --users  N   concurrent users (each sends ONE request at the same moment)
  --docs   D   documents per request
  --words  W   words per document (about 1.3 tokens per word)

Checks: status codes, latency, throughput, and (unless --no-check) that scores
from the concurrent run match scores when the same request is sent alone.

Examples
  python load_test.py --users 1  --docs 10  --words 100
  python load_test.py --users 10 --docs 100 --words 300
  python load_test.py --users 40 --docs 100 --words 300     # expect some 429
  python load_test.py --users 5  --docs 50  --words 2000    # truncation
"""
import argparse
import concurrent.futures as cf
import random
import time

import requests

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://localhost:8000")
p.add_argument("--users", type=int, default=10)
p.add_argument("--docs", type=int, default=50)
p.add_argument("--words", type=int, default=100)
p.add_argument("--tol", type=float, default=0.05, help="allowed score difference")
p.add_argument("--no-check", action="store_true", help="skip the sequential baseline (faster)")
a = p.parse_args()

TOPICS = ["capital city", "python sorting", "photosynthesis", "flu symptoms", "roman history",
          "sourdough bread", "car engines", "tax deadline"]
FILLER = ("system data model process result value report stage method level record signal "
          "source factor range input output change market energy design field group order").split()


def make(user):
    rnd = random.Random(user)
    q = f"{TOPICS[user % len(TOPICS)]} question number {user}"
    docs = []
    for j in range(a.docs):
        topic = TOPICS[(user + j) % len(TOPICS)]
        words = (topic + " ").split() + [rnd.choice(FILLER) for _ in range(a.words)]
        docs.append(" ".join(words[:max(a.words, 1)]))
    return {"query": q, "documents": docs}


def send(body):
    t = time.time()
    try:
        r = requests.post(f"{a.url}/v1/rerank", json=body, timeout=600)
        return r.status_code, time.time() - t, (r.json() if r.status_code == 200 else None)
    except Exception as e:                       # noqa: BLE001
        return f"ERR {type(e).__name__}", time.time() - t, None


def scores(res):
    out = [0.0] * a.docs
    for item in res["results"]:
        out[item["index"]] = item["relevance_score"]
    return out


bodies = [make(u) for u in range(a.users)]
print(f"{a.users} users x {a.docs} docs x {a.words} words "
      f"(~{int(a.words * 1.3)} tokens/doc, {a.users * a.docs} docs total)")

base = []
if not a.no_check:
    print("1) baseline: one request at a time ...")
    for b in bodies:
        code, _, res = send(b)
        if code != 200:
            raise SystemExit(f"baseline request failed: {code} (try --no-check or smaller numbers)")
        base.append(scores(res))

print("2) concurrent: all users at once ...")
t0 = time.time()
with cf.ThreadPoolExecutor(max_workers=a.users) as ex:
    results = list(ex.map(send, bodies))
wall = time.time() - t0

codes, lats, bad, truncated = {}, [], 0, 0
for i, (code, lat, res) in enumerate(results):
    codes[code] = codes.get(code, 0) + 1
    if code == 200:
        lats.append(lat)
        truncated += len(res.get("truncated", []))
        if base:
            diff = max(abs(x - y) for x, y in zip(scores(res), base[i]))
            if diff > a.tol:
                bad += 1
                print(f"   MISMATCH user {i}: max score diff {diff:.4f}")

print(f"\nstatus codes: {codes}")
if lats:
    lats.sort()
    ok = len(lats)
    print(f"latency  min {lats[0]:.2f}s  median {lats[ok // 2]:.2f}s  max {lats[-1]:.2f}s")
    print(f"wall {wall:.2f}s   {ok / wall:.2f} req/s   {ok * a.docs / wall:.0f} docs/s")
    print(f"truncated items reported: {truncated}")
if base:
    print("MAPPING OK" if bad == 0 else f"MAPPING PROBLEM in {bad} requests")