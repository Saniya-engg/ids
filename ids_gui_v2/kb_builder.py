"""
kb_builder.py - builds the chatbot's knowledge base (kb/chunks.json) from OUR research only:
  1. the manuscript (.docx)                       -> paragraph/table text, chunked by heading
  2. model/research_facts.json (latest notebook)  -> "latest run" fact chunks (take precedence)
  3. the research title + objectives

Usage:  python kb_builder.py [path/to/manuscript.docx]
"""
import json
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PAPER = os.path.join(BASE, "..", "paper", "paper fix 3", "newids SCI 1st  - Copy.docx")
FACTS_PATH = os.path.join(BASE, "model", "research_facts.json")
OUT_PATH = os.path.join(BASE, "kb", "chunks.json")

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MAX_WORDS = 330
SKIP_HEADINGS = ("reference", "bibliograph", "acknowledg", "declaration", "conflict of interest", "funding", "author contribution", "data availability")


def _para_text(p):
    return "".join(t.text or "" for t in p.iter(W + "t")).strip()


def _para_style(p):
    ppr = p.find(W + "pPr")
    if ppr is not None:
        st = ppr.find(W + "pStyle")
        if st is not None:
            return st.get(W + "val", "")
    return ""


def read_docx_blocks(path):
    """Yield (kind, text) with kind in {'heading','text'} in document order (tables flattened row by row)."""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    body = root.find(W + "body")
    for el in body:
        if el.tag == W + "p":
            txt = _para_text(el)
            if not txt:
                continue
            style = _para_style(el).lower()
            is_heading = style.startswith("heading") or style == "title" or bool(re.match(r"^(\d+(\.\d+)*\.?|[IVX]+\.)\s+[A-Z]", txt) and len(txt.split()) <= 12)
            yield ("heading" if is_heading else "text"), txt
        elif el.tag == W + "tbl":
            for tr in el.iter(W + "tr"):
                cells = [" ".join(_para_text(p) for p in tc.iter(W + "p")).strip() for tc in tr.iter(W + "tc")]
                cells = [c for c in cells if c]
                if cells:
                    yield "text", " | ".join(cells)


def chunk_manuscript(path):
    chunks, title, buf, words = [], "Introduction", [], 0

    def flush():
        nonlocal buf, words
        if buf and not any(title.lower().startswith(s) for s in SKIP_HEADINGS):
            text = " ".join(buf).strip()
            if re.match(r"^\[\d+\]\s*\|", text):      # literature-comparison tables of other people's work are not our research
                pass
            elif len(text.split()) >= 25:
                chunks.append({"title": title, "text": text, "source": "manuscript"})
        buf, words = [], 0

    for kind, txt in read_docx_blocks(path):
        if kind == "heading":
            flush()
            title = txt[:140]
            continue
        n = len(txt.split())
        if words + n > MAX_WORDS and buf:
            flush()
        buf.append(txt)
        words += n
    flush()
    return chunks


def fact_chunks(facts):
    out = []

    def add(title, text):
        out.append({"title": title, "text": text, "source": "latest-run"})

    f = facts
    add("Research title and objectives",
        f"Project title: {f['title']}. Research objectives: "
        f"Objective 2 - {f['objectives']['2']} Objective 3 - {f['objectives']['3']} Objective 4 - {f['objectives']['4']}")
    ds = f["datasets"]
    parts = []
    for k, v in ds["ingest_report"].items():
        parts.append(f"{k}: " + ", ".join(f"{a}={b}" for a, b in v.items()))
    add("Latest run - datasets and splits",
        f"Datasets used: CICIoT2023, CIC-IIoT-2025 and GothamDataset2025. {ds['note']} Ingestion report: " + "; ".join(parts) +
        f". Split sizes: train {f['splits']['train']:,}, validation {f['splits']['val']:,}, test {f['splits']['test']:,}. "
        f"The 13 unified features are: {', '.join(f['unified_features'])}.")
    sw = f["swarm"]
    just = "; ".join(f"{r['Feature set']}: {r['#features']} features, accuracy {r['Accuracy']:.4f}, F1 {r['F1']:.4f}" for r in sw["justification"])
    add("Latest run - swarm feature selection (objective 2)",
        f"The multi-strategy swarm (Grey Wolf exploitation plus Levy-flight exploration; {sw['alpha']} weight on classification error and {sw['beta']} on feature count) "
        f"selected {sw['retained']} features: {', '.join(sw['selected_features'])}. Justification against alternatives with the same learner: {just}.")
    m = f["model"]
    add("Latest run - ContextualFlowNet architecture and training",
        f"ContextualFlowNet is a dual-stream network: temporal stream = {m['temporal_stream']}; spatial stream = {m['spatial_stream']}; fusion = {m['fusion']}. "
        f"Loss: {m['loss']}. Optimizer: {m['optimizer']}. Epochs run: {m['epochs_run']}. Decision threshold {m['threshold']:.2f}. Parameters: {m['parameters']:,}.")
    o = f["test_metrics_overall"]
    add("Latest run - test performance (objective 4)",
        f"Pooled hold-out test results: accuracy {o['Accuracy']:.4f}, precision {o['Precision']:.4f}, recall {o['Recall']:.4f}, F1 {o['F1-Score']:.4f}, "
        f"ROC-AUC {o['ROC-AUC']:.4f}, PR-AUC {o['PR-AUC']:.4f}, MCC {o['MCC']:.4f}, false positive rate {o['FPR']:.4f}, false negative rate {o['FNR']:.4f}.")
    add("Latest run - per-dataset test performance",
        "Per dataset: " + "; ".join(f"{k}: accuracy {v['Accuracy']:.4f}, F1 {v['F1-Score']:.4f}, recall {v['Recall']:.4f}, precision {v['Precision']:.4f} ({v['rows']:,} rows)"
                                    for k, v in f["test_metrics_per_dataset"].items()))
    add("Latest run - benchmark against existing methods (objective 4)",
        "Comparison on the identical split (mean over seeds): " + "; ".join(
            f"{r['Model']}: accuracy {r['Accuracy_mean']:.4f}, F1 {r['F1-Score_mean']:.4f}, ROC-AUC {r['ROC-AUC_mean']:.4f}" for r in f["benchmark"]))
    add("Latest run - attack family detection and classification (objective 3)",
        "Detection rate per family: " + "; ".join(f"{r['family']}: {r['detected_correctly']:.4f} ({r['rows']:,} rows)" for r in f["family_detection"]) +
        (f". Second-stage attack-family classifier macro F1: {f['family_classifier_macro_f1']:.4f}." if f.get("family_classifier_macro_f1") is not None else "."))
    x = f["xai"]
    imp = "; ".join(f"{r['feature']} (mean |SHAP| {r['mean_abs_shap']:.4f}, permutation drop {r['permutation_importance']:.4f})" for r in x["global_importance"])
    pol = "; ".join(f"{k}: {v}" for k, v in x["mitigation_policy"].items())
    add("Latest run - explainability (XAI) and mitigation",
        f"XAI methods: {x['method']}. Global importance: {imp}. Counterfactual mitigation policy: {pol}.")
    lk = f.get("leakage_guard", {})
    add("Latest run - validity checks",
        f"Feasibility gate (Bayes-ceiling accuracy): {f['feasibility']['bayes_ceiling_all13']:.4f} with all 13 features, "
        f"{f['feasibility']['bayes_ceiling_old4']:.4f} with the four features of the earlier version. Leakage guard: {json.dumps(lk)}.")
    return out


def audit_chunks():
    path = os.path.join(BASE, "model", "validity_audit.json")
    if not os.path.exists(path):
        return []
    a = json.load(open(path, encoding="utf-8"))
    g, r = a["group_aware_split"], a["random_split"]
    cross = "; ".join(f"{c['held-out dataset']}: accuracy {c['CFN acc']:.2f}" for c in a["cross_dataset"])
    tr = "; ".join(f"threshold {t['threshold']:.2f}: accuracy {t['accuracy']:.3f}, benign recall {t['benign_recall']:.3f}, attack recall {t['attack_recall']:.3f}" for t in a["threshold_tradeoff"])
    ov = "; ".join(f"{o['source']}: {o['share_exact_vector_in_train']*100:.0f}% of test rows have an identical training vector, accuracy on unseen vectors {o['acc_on_UNSEEN_vectors']:.3f}" for o in a["exact_vector_overlap"])
    text = (f"Overfitting and leakage audit (latest run). Train-minus-test accuracy gap {a['train_test_gap_shipped_model']*100:+.2f} percentage points (negative means no overfitting). "
            f"A model trained on shuffled labels scored {a['label_shuffle_test_acc']:.3f}, equal to the majority-class baseline {a['majority_baseline']:.3f}, so no label leaks through the features. "
            f"The primary split is group-aware: Gotham split by capture file, CIC-IIoT-2025 by contiguous time blocks, CICIoT2023 by its official files. "
            f"Retrained from scratch on that split the accuracy is {g['acc']:.4f} (naive random split {r['acc']:.4f}). Per dataset on the group-aware split: "
            + ", ".join(f"{k} {v:.3f}" for k, v in g["per_source"].items()) + f". Exact duplicate overlap: {ov}. "
            f"Cross-dataset generalisation (train on two datasets, test on the third) is poor: {cross}. Threshold trade-off on the test split: {tr}.")
    return [{"title": "Latest run - overfitting and data-leakage audit", "text": text, "source": "latest-run"}]


BACKGROUND_TITLES = ("introduction", "related work", "optimization-based intrusion detection", "explainable and ensemble-based intrusion detection", "research gap", "problem statement")
STALE = re.compile(r"0\.9\d+|9\d\.\d+\s*%|four (selected )?features|thirteen harmonized features to four|35,819,952|ten training epochs|10 training epochs")


def build(paper_path=DEFAULT_PAPER):
    """Knowledge base = curated system knowledge (live numbers, kb_system.py) + background passages of the manuscript.
    Methodology / result passages of the older manuscript are NOT used: they describe an earlier version with different numbers."""
    from kb_system import system_chunks
    chunks = system_chunks()
    n_sys = len(chunks)
    if os.path.exists(paper_path):
        for c in chunk_manuscript(paper_path):
            if c["title"].strip().lower() in BACKGROUND_TITLES and not STALE.search(c["text"]) and "|" not in c["text"][:80]:
                c["source"] = "manuscript-background"
                chunks.append(c)
    else:
        print(f"[!] manuscript not found: {paper_path}")
    for i, c in enumerate(chunks):
        c["id"] = i
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=1)
    print(f"[+] Wrote {len(chunks)} passages ({n_sys} system, {len(chunks) - n_sys} manuscript background) -> {OUT_PATH}")
    return chunks


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PAPER)
