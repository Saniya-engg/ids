"""
make_sample_files.py - builds ready-to-upload sample files from the real datasets (run from the project root or ids_gui_v2).

Every sample comes from data the shipped model has NEVER trained on (the leak-free test split of IDS_Unified.ipynb):
  * feature_csv/<category>.csv           7 swarm-selected features (+ ground truth columns) for 8 categories, >= 3 rows per dataset per category
  * feature_csv/all_categories_mixed.csv every category together
  * raw/ciciot2023/...                   rows of the official CICIoT2023 *test* file in the ORIGINAL column format
  * raw/cic_iiot_2025/...                rows of CIC-IIoT-2025 taken from the held-out time blocks, ORIGINAL columns
  * raw/gotham_packets/...               raw packets of held-out Gotham capture files (aggregated to flows on upload)
Rows are drawn at random (not cherry-picked), so a few will be misclassified - that is intended.
Categories: benign + the 7 attack families (ddos, dos, recon, bruteforce, spoofing_mitm, web_attack, malware_botnet).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, ".."))
sys.path.insert(0, BASE)
import harmonize as H

OUT = os.path.join(BASE, "sample_data")
CACHE = os.path.join(ROOT, "outputs_v2", "cache")
DATA = os.path.join(ROOT, "data")
FAMS = ["benign", "ddos", "dos", "recon", "bruteforce", "spoofing_mitm", "web_attack", "malware_botnet"]
SOURCES = ["ciciot2023", "cic-iiot-2025", "gotham2025"]
PER = 4                                   # rows per (dataset, category) -> >= 3 guaranteed whenever the dataset has that category
rng = np.random.RandomState(2025)
manifest = []


def add(path, kind, category, rows, desc):
    manifest.append({"file": os.path.relpath(path, OUT).replace("\\", "/"), "kind": kind, "category": category, "rows": int(rows), "description": desc,
                     "size_kb": round(os.path.getsize(path) / 1024, 1)})


meta = json.load(open(os.path.join(BASE, "model", "model_meta.json"), encoding="utf-8"))
sel_idx, sel_names = meta["selected_indices"], meta["selected_features"]
z = np.load(os.path.join(CACHE, "harmonized.npz"))
X, y, src, fam, lab, gfile = [z[k] for k in ["X", "y", "source", "family", "label", "gfile"]]
split = np.load(os.path.join(CACHE, "split_grouped.npy"))
cm = json.load(open(os.path.join(CACHE, "harmonized_meta.json")))
LABELS, GFILES = cm["label_names"], cm.get("gotham_files", [])
FAMNAMES = ["benign"] + [f for f in FAMS if f != "benign"]          # same order as the notebook's FAMILY_NAMES
os.makedirs(os.path.join(OUT, "feature_csv"), exist_ok=True)

# ----------------------------------------------------------------------------------- 1) feature CSVs (held-out test split)
test = split == 2
frames = {}
for f in FAMS:
    parts = []
    for si, sname in enumerate(SOURCES):
        pool = np.where(test & (src == si) & (fam == FAMNAMES.index(f)))[0]
        if len(pool) == 0:
            continue
        pick = rng.choice(pool, min(PER, len(pool)), replace=False)
        d = pd.DataFrame(X[pick][:, sel_idx], columns=sel_names)
        d["truth"] = np.where(y[pick] == 1, "ATTACK", "BENIGN")
        d["family"] = f
        d["attack_label"] = [LABELS[i] for i in lab[pick]]
        d["source"] = sname
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    frames[f] = df
    p = os.path.join(OUT, "feature_csv", f"{f}.csv")
    df.to_csv(p, index=False)
    add(p, "Feature CSV", f, len(df), f"{len(df)} real held-out {f} flows from {', '.join(sorted(df.source.unique()))} (with ground truth)")
mixed = pd.concat(frames.values(), ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)
p = os.path.join(OUT, "feature_csv", "all_categories_mixed.csv")
mixed.to_csv(p, index=False)
add(p, "Feature CSV", "all categories", len(mixed), "every category, all three datasets, shuffled (with ground truth)")

# ----------------------------------------------------------------------------------- 2) raw CICIoT2023 (official test file)
raw_dir = os.path.join(OUT, "raw")
os.makedirs(os.path.join(raw_dir, "ciciot2023"), exist_ok=True)
print("reading CICIoT2023 test.csv ...")
c = pd.read_csv(os.path.join(DATA, "ciciot2023", "CICIOT23", "test", "test.csv"))
c["_fam"] = c["label"].map(H.ciciot_family)
allc = []
for f in FAMS:
    pool = c[c["_fam"] == f]
    if f != "benign":
        # spread over the attack types of that family
        n_lab = pool["label"].nunique()
        per_lab = max(2, int(np.ceil(5 / max(n_lab, 1))))            # >= 5 rows even when the family has a single attack type
        pick = pd.concat([g.sample(min(len(g), per_lab), random_state=3) for _, g in pool.groupby("label")])
        pick = pick.sample(min(len(pick), 5), random_state=3)
    else:
        pick = pool.sample(5, random_state=3)
    pick = pick.drop(columns="_fam")
    allc.append(pick)
    p = os.path.join(raw_dir, "ciciot2023", f"ciciot2023_{f}.csv")
    pick.to_csv(p, index=False)
    add(p, "Raw CICIoT2023", f, len(pick), f"{len(pick)} rows of the official CICIoT2023 test file, original columns")
allc = pd.concat(allc).sample(frac=1, random_state=1)
p = os.path.join(raw_dir, "ciciot2023", "ciciot2023_all_categories.csv")
allc.to_csv(p, index=False)
add(p, "Raw CICIoT2023", "all categories", len(allc), "all categories from the official CICIoT2023 test file, original columns")
del c

IIOT_KEEP = ["timestamp_start", "timestamp_end", "label_full", "label1", "label2", "label3", "network_time-delta_avg", "network_interval-packets",
             "network_packet-size_avg", "network_packet-size_max", "network_packet-size_min", "network_packets_all_count",
             "network_tcp-flags-syn_count", "network_tcp-flags-ack_count", "network_tcp-flags-rst_count", "network_tcp-flags-fin_count",
             "network_tcp-flags-psh_count", "network_protocols_all"]
# ----------------------------------------------------------------------------------- 3) raw CIC-IIoT-2025 (held-out time blocks)
os.makedirs(os.path.join(raw_dir, "cic_iiot_2025"), exist_ok=True)
ii = np.where(src == 1)[0]                                  # cache rows of this source are in original file order
ii_test = split[ii] == 2
want = {}
for f in FAMS:
    pool = np.where(ii_test & (fam[ii] == FAMNAMES.index(f)))[0]
    if len(pool):
        want[f] = set(rng.choice(pool, min(5, len(pool)), replace=False).tolist())
need = set().union(*want.values())
print("reading CIC-IIoT-2025 (original format) ...")
rows, pos = [], 0
for chunk in pd.read_csv(os.path.join(DATA, "cic-iiot-2025", "combined_dataset.csv"), chunksize=200_000):
    idx = [i - pos for i in range(pos, pos + len(chunk)) if i in need]
    if idx:
        rows.append(chunk.iloc[idx][IIOT_KEEP].assign(_pos=[pos + i for i in idx]))
    pos += len(chunk)
r = pd.concat(rows)
alli = []
for f, ps in want.items():
    d = r[r["_pos"].isin(ps)].drop(columns="_pos")
    alli.append(d)
    p = os.path.join(raw_dir, "cic_iiot_2025", f"cic_iiot_2025_{f}.csv")
    d.to_csv(p, index=False)
    add(p, "Raw CIC-IIoT-2025", f, len(d), f"{len(d)} rows from held-out time blocks of CIC-IIoT-2025, original columns")
alli = pd.concat(alli).sample(frac=1, random_state=1)
p = os.path.join(raw_dir, "cic_iiot_2025", "cic_iiot_2025_all_categories.csv")
alli.to_csv(p, index=False)
add(p, "Raw CIC-IIoT-2025", "all categories", len(alli), "all categories from held-out time blocks, original columns")

# ----------------------------------------------------------------------------------- 4) raw Gotham packets (held-out capture files)
os.makedirs(os.path.join(raw_dir, "gotham_packets"), exist_ok=True)
gi = np.where(src == 2)[0]
test_files = sorted(set(gfile[gi][split[gi] == 2].tolist()))
atk_test_files = [f for f in test_files if (y[gi][gfile[gi] == f] == 1).any()]
print("Gotham held-out attack capture files:", [GFILES[f] if GFILES else f for f in atk_test_files])
GCOLS = ["frame.time", "frame.len", "frame.protocols", "eth.src", "eth.dst", "ip.dst", "ip.src", "ip.flags", "ip.ttl", "ip.proto", "ip.checksum", "ip.tos",
         "tcp.srcport", "tcp.dstport", "tcp.flags", "tcp.window_size_value", "tcp.window_size_scalefactor", "tcp.checksum", "tcp.options", "tcp.pdu.size",
         "udp.srcport", "udp.dstport", "label"]
# Gotham raw packets: pick COMPLETE flows (all packets of a bidirectional 5-tuple inside one 5-second window), never slices of packets,
# so the aggregated features are exactly what the model saw in training (slicing a flow distorts duration / rate).
def flow_ids(chunk):
    ts = pd.to_datetime(chunk["frame.time"].astype(str).str.replace(" GMT", "", regex=False), format="%b %d, %Y %H:%M:%S.%f", errors="coerce")
    ok = ts.notna()
    chunk, ts = chunk[ok], ts[ok]
    t = (ts - pd.Timestamp("2025-01-01")).dt.total_seconds()
    col = lambda n: chunk[n] if n in chunk.columns else pd.Series(np.nan, index=chunk.index)
    sp = col("tcp.srcport").fillna(col("udp.srcport")).fillna(0).astype("int64")
    dp = col("tcp.dstport").fillna(col("udp.dstport")).fillna(0).astype("int64")
    a, b = col("ip.src").fillna("").astype(str), col("ip.dst").fillna("").astype(str)
    swap = (a > b) | ((a == b) & (sp > dp))
    fid = (a.where(~swap, b) + "|" + b.where(~swap, a) + "|" + sp.where(~swap, dp).astype(str) + "|" + dp.where(~swap, sp).astype(str) + "|"
           + col("ip.proto").fillna(0).astype("int64").astype(str) + "|" + np.floor(t / H.GOTHAM_WINDOW_S).astype("int64").astype(str))
    return chunk, fid


MAX_PKTS = 25                      # keep the files small: only flows of 2..25 packets are eligible
pool_by_label = {}
for fi in test_files:              # ALL held-out capture files (attack-containing ones plus benign-only ones)
    fname = GFILES[fi] if GFILES else None
    path = os.path.join(DATA, "gothamdataset2025", "processed", fname)
    seen = 0
    for chunk in pd.read_csv(path, chunksize=500_000, low_memory=False, dtype={"tcp.flags": "string"}):
        chunk = chunk[chunk["label"] != "Unknown"]
        chunk, fid = flow_ids(chunk)
        sizes = fid.map(fid.value_counts())
        elig = chunk[(sizes >= 2) & (sizes <= MAX_PKTS)].copy()
        elig["_fid"] = fid[elig.index]
        # label of a flow: first non-benign label inside it, else Benign (same rule as the dataset aggregation)
        lab = elig.groupby("_fid")["label"].agg(lambda s: next((x for x in s if x != "Benign"), "Benign"))
        for lbl in lab.unique():
            fids = lab.index[lab == lbl]
            lst = pool_by_label.setdefault(lbl, [])
            room = (3000 if lbl == "Benign" else 600) - len(lst)
            if room <= 0:
                continue
            pick = np.random.RandomState(len(lst) + 1).choice(fids, min(len(fids), 60, room), replace=False)
            for f_ in pick:
                lst.append(elig[elig["_fid"] == f_].drop(columns="_fid"))
        seen += len(chunk)
        if seen > 25_000_000:
            break
print("Gotham complete-flow candidates per label in held-out captures:", {k: len(v) for k, v in pool_by_label.items()})
fam_to_labels = {}
for lbl in pool_by_label:
    fam_to_labels.setdefault(H.gotham_family(lbl), []).append(lbl)
allg = []
for f in FAMS:
    labels = fam_to_labels.get(f, [])
    if not labels:
        continue
    cands = [cl for lbl in labels for cl in pool_by_label[lbl]]
    order = np.random.RandomState(5).permutation(len(cands))
    want = 8 if f == "benign" else 4
    keep = [cands[k] for k in order[:want]]
    d = pd.concat(keep)[GCOLS]
    flows = H.from_gotham_packets(d)
    n_f = int((flows["truth_family"] == f).sum())
    allg.append(d)
    p = os.path.join(raw_dir, "gotham_packets", f"gotham_packets_{f}.csv")
    d.to_csv(p, index=False)
    add(p, "Raw Gotham packets", f, len(d), f"{len(d)} raw packets -> {n_f} complete {f} flow(s) (held-out capture files)")
if allg:
    d = pd.concat(allg)
    p = os.path.join(raw_dir, "gotham_packets", "gotham_packets_all_categories.csv")
    d.to_csv(p, index=False)
    add(p, "Raw Gotham packets", "all categories", len(d), "complete flows of all available categories (held-out capture files)")

json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
readme = ["# Sample files ready to upload (GUI -> Upload & Scan)\n",
          "All rows are real traffic from CICIoT2023 / CIC-IIoT-2025 / GothamDataset2025 and come from data the shipped model never trained on",
          "(leak-free test split). Rows are random picks, not cherry-picked. Categories: " + ", ".join(FAMS) + ".\n",
          "| file | kind | category | rows | note |", "|---|---|---|---|---|"]
readme += [f"| {m['file']} | {m['kind']} | {m['category']} | {m['rows']} | {m['description']} |" for m in manifest]
open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write("\n".join(readme) + "\n")
print(f"[+] wrote {len(manifest)} sample files into {OUT}")
