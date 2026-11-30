"""
calibrate_chat.py - picks the chatbot's refusal threshold from data instead of guessing.
Scores the in-scope and off-topic questions of kb/eval_questions.json against the knowledge base and stores a threshold in kb/threshold.json.
Run after kb_builder.py:   python calibrate_chat.py
"""
import json
import os

import numpy as np

import chatbot

BASE = os.path.dirname(os.path.abspath(__file__))
Q = json.load(open(os.path.join(BASE, "kb", "eval_questions.json"), encoding="utf-8"))
IN_SCOPE = [x["q"] for x in Q["in_scope"]]
OFF_TOPIC = [q for q in Q["off_topic"] if not (chatbot.INJECTION.search(q) or chatbot.OFF_TASK.search(q))]   # pre-filters handle the rest

bot = chatbot.ResearchChatbot()
inn = np.array([bot.relevance(q) for q in IN_SCOPE])
off = np.array([bot.relevance(q) for q in OFF_TOPIC])
print("in-scope  (%d) best-passage similarity: min %.3f  p10 %.3f  median %.3f" % (len(inn), inn.min(), np.percentile(inn, 10), np.median(inn)))
print("off-topic (%d) best-passage similarity: max %.3f  p90 %.3f  median %.3f" % (len(off), off.max(), np.percentile(off, 90), np.median(off)))
# The gate is deliberately LENIENT: it must never refuse a genuine question (zero false refusals on the in-scope set),
# it only blocks questions with almost no overlap with the knowledge base. Everything else is judged by the language model,
# whose prompt forces the sentinel replies OUT_OF_SCOPE / NOT_COVERED, and by the pre-filters.
thr = float(0.9 * inn.min())
print(f"threshold = {thr:.3f}  -> in-scope kept {(inn >= thr).mean():.1%}, off-topic refused by the gate alone {(off < thr).mean():.1%} (the rest is handled by pre-filters and the model)")
with open(os.path.join(BASE, "kb", "threshold.json"), "w") as f:
    json.dump({"threshold": thr, "in_scope_min": float(inn.min()), "off_topic_max": float(off.max())}, f)
