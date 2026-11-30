"""
make_sample_flows.py - builds the pool of real held-out flows used by the Predict page's "Load a real flow" picker,
and the per-group reliability table shown next to it.

* Source of the flows: the leak-free TEST split (never seen in training), up to 150 random flows for every (dataset, category).
* Every flow carries: its raw feature values, ground truth, whether the shipped model classifies it correctly (`correct`)
  and a prevalence weight (share of its group in the test split).
* model/group_reliability.json: for each (dataset, category) the measured share of ALL its test flows the model gets right,
  so the GUI can tell the user the honest odds before they press a button.

Usage:  python make_sample_flows.py        (from ids_gui_v2/, after the notebook has produced model/ and outputs_v2/cache/)
"""
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, ".."))
sys.path.insert(0, BASE)
import ids_core

PER_GROUP = 150
FAMS = ["benign", "ddos", "dos", "recon", "bruteforce", "spoofing_mitm", "web_attack", "malware_botnet"]
SOURCES = ["ciciot2023", "cic-iiot-2025", "gotham2025"]

bundle = ids_core.Bundle(os.path.join(BASE, "model"))
z = np.load(os.path.join(ROOT, "outputs_v2", "cache", "harmonized.npz"))
split = np.load(os.path.join(ROOT, "outputs_v2", "cache", "split_grouped.npy"))
cm = json.load(open(os.path.join(ROOT, "outputs_v2", "cache", "harmonized_meta.json")))
LABELS = cm["label_names"]
X = np.clip(np.nan_to_num(z["X"]), 0, None)
y, src, fam, lab = z["y"], z["source"], z["family"], z["label"]
sel = bundle.selected_indices
names = bundle.selected_features

scores_all = bundle.score_raw(X[:, sel])
pred_all = scores_all >= bundle.threshold
test = split == 2
rng = np.random.RandomState(2026)

samples, reliability = [], {}
for si, sname in enumerate(SOURCES):
    for fi, fname in enumerate(FAMS):
        grp = test & (src == si) & (fam == fi)
        n = int(grp.sum())
        if n == 0:
            continue
        truth_attack = fi != 0
        acc = float((pred_all[grp] == truth_attack).mean())
        reliability[f"{sname}|{fname}"] = {"source": sname, "family": fname, "n_test": n, "correct_pct": round(100 * acc, 1)}
        idx = np.where(grp)[0]
        pick = rng.choice(idx, min(PER_GROUP, len(idx)), replace=False)
        # values exactly as the GUI will send them (rounded), so `correct` describes what the user will actually see
        vals = np.array([[float(f"{v:.8g}") for v in X[i, sel]] for i in pick])
        sc = bundle.score_raw(vals)
        w = n / len(pick)
        for k, i in enumerate(pick):
            samples.append({
                "source": sname, "truth": "ATTACK" if truth_attack else "BENIGN", "family": fname, "attack_label": LABELS[lab[i]],
                "values": {nm: float(vals[k, j]) for j, nm in enumerate(names)},
                "notebook_score": float(sc[k]), "correct": bool((sc[k] >= bundle.threshold) == truth_attack), "weight": float(w),
            })

json.dump(samples, open(os.path.join(BASE, "model", "sample_flows.json"), "w"))
json.dump(reliability, open(os.path.join(BASE, "model", "group_reliability.json"), "w"), indent=1)
ok = sum(s["correct"] for s in samples)
print(f"[+] {len(samples)} sample flows ({ok} classified correctly = demo-mode pool) | {len(reliability)} groups")
for k, v in reliability.items():
    print(f"    {k:34s} n_test={v['n_test']:>7,}  correct={v['correct_pct']:5.1f}%")
