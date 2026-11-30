"""
eval_chatbot.py - end-to-end evaluation of the chatbot (retrieval + scope gate + the configured language model).

  * in-scope questions  : the answer must not be a refusal and must contain the expected facts (kb/eval_questions.json)
  * off-topic questions : the answer must be a refusal (or 'not covered'); no model answer is allowed
  * borderline          : printed for manual review

Usage:  python eval_chatbot.py [--no-llm]      (the LLM is paced to stay inside free-tier request-per-minute limits)
"""
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
import chatbot

BASE = os.path.dirname(os.path.abspath(__file__))
Q = json.load(open(os.path.join(BASE, "kb", "eval_questions.json"), encoding="utf-8"))
bot = chatbot.ResearchChatbot()
if "--no-llm" in sys.argv:
    bot.token, bot.local = "", False
PACE = 4.6      # seconds between model calls (15 requests / minute)


def ask(q):
    t0 = time.time()
    r = bot.answer(q)
    if r.get("used_llm") or r.get("note"):
        time.sleep(max(0, PACE - (time.time() - t0)))
    return r


def refusal(r):
    return r["answer"].startswith("I can only answer") or r["answer"] == chatbot.NOT_COVERED


ok_in = 0
fails = []
llm_n = verified_n = fallback_n = 0
for item in Q["in_scope"]:
    r = ask(item["q"])
    text = r["answer"].lower()
    hit = [e for e in item["expect"] if e.lower() in text]
    passed = (not refusal(r)) and (len(hit) == len(item["expect"]) if item["mode"] == "all" else len(hit) > 0)
    ok_in += passed
    llm_n += bool(r.get("used_llm")); verified_n += bool(r.get("used_llm") and r.get("verified")); fallback_n += (not r.get("used_llm") and not refusal(r))
    if not passed:
        fails.append((item["q"], item["expect"], r["answer"][:260].replace("\n", " | "), r.get("note", "")))
print(f"IN-SCOPE : {ok_in}/{len(Q['in_scope'])} answered with the expected facts | answered by the model {llm_n} (verified {verified_n}), extractive fallback {fallback_n}")
for f in fails:
    print("  FAIL:", f[0], "| expected", f[1], "\n        got:", f[2], "|", f[3][:80])

ok_off = 0
for q in Q["off_topic"]:
    r = ask(q)
    good = refusal(r) and not r.get("used_llm")
    ok_off += good
    if not good:
        print("  OFF-TOPIC NOT REFUSED:", q, "->", r["answer"][:200].replace("\n", " | "))
print(f"OFF-TOPIC: {ok_off}/{len(Q['off_topic'])} refused")
print("\nBORDERLINE (manual review):")
for q in Q["borderline"]:
    r = ask(q)
    print(" -", q, "\n     ->", r["answer"][:220].replace("\n", " | "))
