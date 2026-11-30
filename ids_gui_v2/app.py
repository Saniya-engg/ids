"""
Flask GUI for "Explainable-AI Driven Intrusion Detection System for IoT Botnets".

Pages:  /  (landing)  |  /predict  |  /result/<id>  |  /chat
API:    POST /api/predict, POST /api/predict_batch, GET /api/result/<id>, GET /api/samples, GET /api/meta, POST /api/chat

Every prediction goes through ids_core.predict_one() - the same code path the notebook's parity test validates
(same preprocessor, same weights, eval mode, no randomness).
"""
import io
import json
import os
import time
import uuid
import zipfile
from collections import OrderedDict

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch
from flask import Flask, abort, jsonify, redirect, render_template, request, send_file, send_from_directory

import harmonize
import ids_core

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "model")
RESULTS_DIR = os.path.join(BASE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
torch.set_num_threads(2)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024      # uploads up to 300 MB
MAX_UPLOAD_ROWS = 2_000_000
TABLE_ROWS = 1000                                          # rows returned to the browser table (full results are downloadable)
SAMPLE_DIR = os.path.join(BASE, "sample_data")

bundle = ids_core.Bundle(MODEL_DIR, device="cpu")
META = bundle.meta
with open(os.path.join(MODEL_DIR, "sample_flows.json"), encoding="utf-8") as f:
    SAMPLES = json.load(f)
RESULTS = OrderedDict()

_chatbot = None


def get_chatbot():
    global _chatbot
    if _chatbot is None:
        from chatbot import ResearchChatbot
        _chatbot = ResearchChatbot()
    return _chatbot


def fields_for_form():
    out = []
    for f in bundle.selected_features:
        info = ids_core.FEATURE_INFO[f]
        rng = META["feature_ranges"][f]
        out.append({"name": f, "label": info["label"], "unit": info["unit"], "kind": info["kind"], "desc": info["desc"],
                    "hint": f"typical {rng['p1']:.4g} - {rng['p99']:.4g} (median {rng['median']:.4g})" if info["kind"] == "number" else "0 = absent, 1 = present"})
    return out


def load_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


AUDIT = load_json(os.path.join(MODEL_DIR, "validity_audit.json"))
RELIABILITY = load_json(os.path.join(MODEL_DIR, "group_reliability.json"), {})


def public_meta():
    keys = ["title", "generated", "selected_features", "all_features", "threshold", "metrics_overall", "metrics_per_source",
            "family_info", "family_detection", "feature_ranges", "swarm", "cost", "data", "benchmark", "xai", "training", "leakage_guard", "quick_mode"]
    out = {k: META.get(k) for k in keys}
    out["audit"] = AUDIT
    return out


# ----------------------------------------------------------------------------- pages
@app.route("/")
def home():
    return render_template("index.html", meta=public_meta(), features=fields_for_form(), page="home")


@app.route("/predict")
def predict_page():
    manifest = load_json(os.path.join(SAMPLE_DIR, "manifest.json"), [])
    return render_template("predict.html", meta=public_meta(), fields=fields_for_form(), manifest=manifest, page="predict")


@app.route("/result/<rid>")
def result_page(rid):
    return render_template("result.html", rid=rid, meta=public_meta(), page="result")


@app.route("/upload")
def upload_page():
    """Upload & scan now lives on the Predict page (second tab); keep the old URL working."""
    return redirect("/predict#upload")


@app.route("/samples.zip")
def samples_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(SAMPLE_DIR):
            for fn in files:
                full = os.path.join(root, fn)
                z.write(full, os.path.relpath(full, SAMPLE_DIR))
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name="ids_sample_files.zip", mimetype="application/zip")


@app.route("/samples/<path:fname>")
def sample_file(fname):
    return send_from_directory(SAMPLE_DIR, fname, as_attachment=True)


@app.route("/chat")
def chat_page():
    return render_template("chat.html", meta=public_meta(), page="chat")


# ----------------------------------------------------------------------------- API
def _store(result):
    rid = uuid.uuid4().hex[:12]
    result["id"] = rid
    result["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    RESULTS[rid] = result
    while len(RESULTS) > 500:
        RESULTS.popitem(last=False)
    try:                                    # persistence is a convenience; a failed save must never fail the prediction
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(os.path.join(RESULTS_DIR, rid + ".json"), "w", encoding="utf-8") as f:
            json.dump(result, f)
    except OSError:
        pass
    return rid


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    values = data.get("values", data)
    try:
        result = ids_core.predict_one(bundle, values, explain=True)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    truth = data.get("truth")
    if truth in ("ATTACK", "BENIGN"):
        result["ground_truth"] = {"truth": truth, "family": data.get("truth_family"), "attack_label": data.get("truth_label"),
                                  "source": data.get("truth_source"), "correct": (truth == result["verdict"]),
                                  "demo_sample": bool(data.get("truth_demo"))}
        rel = RELIABILITY.get(f"{data.get('truth_source')}|{data.get('truth_family')}")
        if rel:
            result["reliability"] = rel
    rid = _store(result)
    return jsonify({"id": rid, "verdict": result["verdict"], "score": result["score"], "url": f"/result/{rid}"})


@app.route("/api/result/<rid>")
def api_result(rid):
    r = RESULTS.get(rid)
    if r is None:
        p = os.path.join(RESULTS_DIR, os.path.basename(rid) + ".json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                r = json.load(f)
    if r is None:
        return jsonify({"error": "Result not found"}), 404
    return jsonify(r)


def _prepare_features(flows):
    """Select / validate the model's input columns. Returns (X, ok_mask, missing_columns)."""
    need = bundle.selected_features
    missing = [c for c in need if c not in flows.columns]
    if missing:
        return None, None, missing
    X = flows[need].apply(pd.to_numeric, errors="coerce")
    for c in need:                                         # binary features: any positive value means "present"
        if ids_core.FEATURE_INFO[c]["kind"] == "binary":
            X[c] = (X[c] > 0).astype(float).where(X[c].notna())
    arr = X.to_numpy(dtype="float64")
    ok = pd.Series(np.isfinite(arr).all(axis=1) & (arr >= 0).all(axis=1), index=X.index)
    return X[ok], ok, []


@app.route("/api/upload", methods=["POST"])
@app.route("/api/predict_batch", methods=["POST"])
def api_upload():
    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify({"error": "Choose a CSV file to upload."}), 400
    name = file.filename
    if not name.lower().endswith((".csv", ".csv.gz", ".txt", ".gz")):
        return jsonify({"error": "Unsupported file type. Upload a .csv (or .csv.gz) file."}), 400
    t0 = time.time()
    try:
        df = pd.read_csv(file.stream, nrows=MAX_UPLOAD_ROWS, low_memory=False,
                         compression="gzip" if name.lower().endswith(".gz") else "infer")
    except Exception as e:
        return jsonify({"error": f"Could not read the file as CSV ({type(e).__name__})."}), 400
    if df.empty:
        return jsonify({"error": "The file has no rows."}), 400
    try:
        flows, fmt, note = harmonize.harmonize(df)
    except KeyError as e:
        return jsonify({"error": f"The file looks like a {harmonize.detect_format(df.columns)} export but column {e} is missing."}), 400
    except Exception as e:
        return jsonify({"error": f"Could not convert the file to flow features ({type(e).__name__}: {e})."}), 400
    X, ok, missing = _prepare_features(flows)
    if missing:
        return jsonify({"error": "Missing required column(s): " + ", ".join(missing) + ". Accepted: a CSV with the columns "
                        + ", ".join(bundle.selected_features) + ", or a raw CICIoT2023 / CIC-IIoT-2025 / Gotham file."}), 400
    if len(X) == 0:
        return jsonify({"error": "No valid rows (values must be finite, non-negative numbers)."}), 400
    Xv = X.to_numpy(dtype="float64")
    scores = bundle.score_raw(Xv)
    attack = scores >= bundle.threshold
    conf = np.where(attack, scores, 1 - scores) * 100
    fam = np.array([""] * len(Xv), dtype=object)
    if bundle.family_clf is not None and attack.any():
        probs = bundle.family_clf.predict_proba(bundle.scale(Xv[attack]))
        cls = np.array([str(c) for c in bundle.family_clf.classes_])
        fam[attack] = cls[probs.argmax(1)]
    kept = flows.loc[X.index]
    res = pd.DataFrame(Xv, columns=bundle.selected_features)
    res.insert(0, "row", np.arange(1, len(res) + 1))
    res["score"] = np.round(scores, 6)
    res["verdict"] = np.where(attack, "ATTACK", "BENIGN")
    res["confidence_pct"] = np.round(conf, 2)
    res["predicted_family"] = fam
    has_truth = "truth" in kept.columns and kept["truth"].notna().any()
    out = {"format": fmt, "note": note, "filename": name, "rows_in": int(len(df)), "rows_used": int(len(res)),
           "skipped_invalid": int(len(flows) - len(res)), "attacks": int(attack.sum()), "benign": int((~attack).sum()),
           "attack_rate": float(attack.mean()), "seconds": round(time.time() - t0, 2), "features": bundle.selected_features,
           "families": {k: int(v) for k, v in pd.Series(fam[attack]).value_counts().items()}}
    if has_truth:
        res["truth"] = kept["truth"].values
        res["truth_family"] = kept["truth_family"].values if "truth_family" in kept.columns else ""
        res["truth_label"] = kept["truth_label"].values if "truth_label" in kept.columns else ""
        m = res["truth"].isin(["ATTACK", "BENIGN"])
        if m.any():
            yt = (res.loc[m, "truth"] == "ATTACK").to_numpy()
            yp = attack[m.to_numpy()]
            tp, tn, fp, fn = int((yt & yp).sum()), int((~yt & ~yp).sum()), int((~yt & yp).sum()), int((yt & ~yp).sum())
            n = tp + tn + fp + fn
            prec = tp / (tp + fp) if tp + fp else None
            rec = tp / (tp + fn) if tp + fn else None
            out["evaluation"] = {"rows": n, "accuracy": (tp + tn) / n, "precision": prec, "recall": rec,
                                 "f1": (2 * prec * rec / (prec + rec)) if prec and rec else None, "tp": tp, "tn": tn, "fp": fp, "fn": fn}
            fm = m & (res["truth"] == "ATTACK") & (res["predicted_family"] != "") & (res["truth_family"].astype(str) != "")
            if fm.any():
                out["evaluation"]["family_accuracy_on_detected_attacks"] = float((res.loc[fm, "predicted_family"] == res.loc[fm, "truth_family"]).mean())
    uid = uuid.uuid4().hex[:12]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    res.to_csv(os.path.join(RESULTS_DIR, f"upload_{uid}.csv"), index=False)
    out["id"] = uid
    out["download_url"] = f"/api/upload/{uid}/download"
    out["table"] = json.loads(res.head(TABLE_ROWS).to_json(orient="records"))
    out["table_truncated"] = bool(len(res) > TABLE_ROWS)
    return jsonify(out)


@app.route("/api/upload/<uid>/download")
def api_upload_download(uid):
    p = os.path.join(RESULTS_DIR, f"upload_{os.path.basename(uid)}.csv")
    if not os.path.exists(p):
        abort(404)
    return send_file(p, as_attachment=True, download_name=f"predictions_{uid}.csv", mimetype="text/csv")


@app.route("/api/samples")
def api_samples():
    return jsonify(SAMPLES)


@app.route("/api/reliability")
def api_reliability():
    return jsonify(RELIABILITY)


@app.route("/api/meta")
def api_meta():
    return jsonify(public_meta())


@app.route("/api/chat", methods=["POST"])
def api_chat():
    q = (request.get_json(silent=True) or {}).get("question", "")
    if len(q) > 600:
        return jsonify({"error": "Question too long (max 600 characters)."}), 400
    return jsonify(get_chatbot().answer(q))


@app.route("/health")
def health():
    return jsonify({"status": "ok", "features": bundle.selected_features, "threshold": bundle.threshold})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
