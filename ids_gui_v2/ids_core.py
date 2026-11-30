"""
ids_core.py - single source of truth for the model definition, the preprocessing
and the inference path.

Both the training notebook (IDS_Unified.ipynb) and the Flask GUI import this
module, so training and serving can never drift apart (the old GUI produced
"random" predictions because the notebook trained on raw features while the
GUI applied a scaler that the notebook never created).

Convention (no inversion anywhere):  score close to 1.0 = ATTACK, close to 0.0 = BENIGN.
"""
import json
import os
from itertools import product

import numpy as np
import torch
import torch.nn as nn

TITLE = "Explainable-AI Driven Intrusion Detection System for IoT Botnets"

# --------------------------------------------------------------------------------------
# Unified 13-feature space shared by CICIoT2023, CIC-IIoT-2025 and GothamDataset2025
# --------------------------------------------------------------------------------------
UNIFIED_FEATURE_CORES = [
    "flow_duration", "packet_length_avg", "packet_length_max", "packet_length_min",
    "tcp_flag_syn", "tcp_flag_ack", "tcp_flag_rst", "tcp_flag_fin", "tcp_flag_psh",
    "protocol_tcp", "protocol_udp", "protocol_icmp", "rate_metrics",
]

FEATURE_INFO = {
    "flow_duration":     {"label": "Flow Duration / Inter-arrival",  "unit": "ms",      "kind": "number", "desc": "Temporal metric of the flow (fed to the GRU temporal stream)."},
    "packet_length_avg": {"label": "Average Packet Length",          "unit": "bytes",   "kind": "number", "desc": "Mean packet size of the flow."},
    "packet_length_max": {"label": "Maximum Packet Length",          "unit": "bytes",   "kind": "number", "desc": "Largest packet in the flow."},
    "packet_length_min": {"label": "Minimum Packet Length",          "unit": "bytes",   "kind": "number", "desc": "Smallest packet in the flow."},
    "tcp_flag_syn":      {"label": "TCP SYN flag seen",              "unit": "0/1",     "kind": "binary", "desc": "1 if any SYN flag appears in the flow."},
    "tcp_flag_ack":      {"label": "TCP ACK flag seen",              "unit": "0/1",     "kind": "binary", "desc": "1 if any ACK flag appears in the flow."},
    "tcp_flag_rst":      {"label": "TCP RST flag seen",              "unit": "0/1",     "kind": "binary", "desc": "1 if any RST flag appears in the flow."},
    "tcp_flag_fin":      {"label": "TCP FIN flag seen",              "unit": "0/1",     "kind": "binary", "desc": "1 if any FIN flag appears in the flow."},
    "tcp_flag_psh":      {"label": "TCP PSH flag seen",              "unit": "0/1",     "kind": "binary", "desc": "1 if any PSH flag appears in the flow."},
    "protocol_tcp":      {"label": "Protocol TCP",                   "unit": "0/1",     "kind": "binary", "desc": "1 if the flow carries TCP."},
    "protocol_udp":      {"label": "Protocol UDP",                   "unit": "0/1",     "kind": "binary", "desc": "1 if the flow carries UDP."},
    "protocol_icmp":     {"label": "Protocol ICMP",                  "unit": "0/1",     "kind": "binary", "desc": "1 if the flow carries ICMP."},
    "rate_metrics":      {"label": "Packet Rate",                    "unit": "pkts/s",  "kind": "number", "desc": "Packet rate of the flow / window."},
}

# Heavy tailed columns get log1p before standardisation (see fit_preprocessor)
LOG_FEATURES = ["flow_duration", "packet_length_avg", "packet_length_max", "packet_length_min", "rate_metrics"]


# --------------------------------------------------------------------------------------
# Preprocessing (pure numpy + json -> identical in notebook and Flask, no pickle needed)
# --------------------------------------------------------------------------------------
def fit_preprocessor(X_raw, feature_names=UNIFIED_FEATURE_CORES):
    """Fit on TRAIN data only. X_raw: (n, len(feature_names)) raw values."""
    X = np.asarray(X_raw, dtype=np.float64).copy()
    log_mask = np.array([f in LOG_FEATURES for f in feature_names])
    X[:, log_mask] = np.log1p(np.clip(X[:, log_mask], 0, None))
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-9] = 1.0
    return {
        "feature_names": list(feature_names),
        "log_mask": log_mask.astype(int).tolist(),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
    }


def apply_preprocessor(X_raw, prep, columns=None):
    """Apply the stored transform. `columns` = indices into the 13-feature space
    (the swarm-selected subset) - the matrix X_raw must have exactly those columns."""
    X = np.asarray(X_raw, dtype=np.float64).copy()
    if X.ndim == 1:
        X = X[None, :]
    cols = list(range(len(prep["feature_names"]))) if columns is None else list(columns)
    log_mask = np.array(prep["log_mask"])[cols].astype(bool)
    mean = np.array(prep["mean"])[cols]
    scale = np.array(prep["scale"])[cols]
    X[:, log_mask] = np.log1p(np.clip(X[:, log_mask], 0, None))
    X = (X - mean) / scale
    return np.clip(X, -10.0, 10.0).astype(np.float32)   # guard against absurd user input


# --------------------------------------------------------------------------------------
# CORE MODEL - unchanged architecture from the original research notebook
# --------------------------------------------------------------------------------------
class ContextualFlowNet(nn.Module):
    def __init__(self, total_features):
        super(ContextualFlowNet, self).__init__()
        # Stream A: Temporal (feature column 0)
        self.temporal_stream = nn.GRU(input_size=1, hidden_size=16, num_layers=1, batch_first=True, bidirectional=True)

        # Stream B: Spatial (remaining features)
        spatial_dim = total_features - 1
        self.spatial_stream = nn.Sequential(
            nn.Linear(spatial_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(32 + 32, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        temporal_x = x[:, 0].unsqueeze(1).unsqueeze(2)
        spatial_x = x[:, 1:]

        _, h_n = self.temporal_stream(temporal_x)
        temporal_out = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1)

        spatial_out = self.spatial_stream(spatial_x)

        fused = torch.cat((temporal_out, spatial_out), dim=1)
        return self.fusion(fused)


# --------------------------------------------------------------------------------------
# Bundle loading + inference
# --------------------------------------------------------------------------------------
class Bundle:
    """Everything the GUI needs, loaded from one directory."""

    def __init__(self, bundle_dir, device="cpu"):
        self.dir = bundle_dir
        self.device = torch.device(device)
        with open(os.path.join(bundle_dir, "model_meta.json"), "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        with open(os.path.join(bundle_dir, "preprocessor.json"), "r", encoding="utf-8") as f:
            self.prep = json.load(f)
        self.selected_indices = list(self.meta["selected_indices"])
        self.selected_features = [UNIFIED_FEATURE_CORES[i] for i in self.selected_indices]
        self.threshold = float(self.meta["threshold"])

        self.model = ContextualFlowNet(total_features=len(self.selected_indices)).to(self.device)
        state = torch.load(os.path.join(bundle_dir, "best_flownet.pt"), map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

        # benign reference profile (raw units) used by attribution + counterfactual engine
        base_raw = np.array([self.meta["benign_baseline_raw"][f] for f in self.selected_features], dtype=np.float64)
        self.baseline_raw = base_raw
        self.baseline_scaled = apply_preprocessor(base_raw[None, :], self.prep, self.selected_indices)[0]

        self.family_clf = None
        fam_path = os.path.join(bundle_dir, "family_classifier.joblib")
        if os.path.exists(fam_path):
            import joblib
            self.family_clf = joblib.load(fam_path)
            self.family_classes = list(self.meta.get("family_classes", []))

    # ---- raw -> score ------------------------------------------------------------
    def scale(self, X_raw):
        return apply_preprocessor(X_raw, self.prep, self.selected_indices)

    @torch.no_grad()
    def score_scaled(self, X_scaled, batch_size=8192):
        X_scaled = np.asarray(X_scaled, dtype=np.float32)
        out = []
        for i in range(0, len(X_scaled), batch_size):
            xb = torch.from_numpy(X_scaled[i:i + batch_size]).to(self.device)
            out.append(self.model(xb).cpu().numpy().reshape(-1))
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    def score_raw(self, X_raw):
        return self.score_scaled(self.scale(X_raw))


def validate_input(bundle, values):
    """values: dict feature_name -> value. Returns (clean_list_in_selected_order, errors)."""
    errors, clean = [], []
    for f in bundle.selected_features:
        info = FEATURE_INFO[f]
        raw = values.get(f, None)
        if raw is None or str(raw).strip() == "":
            errors.append(f"'{info['label']}' is required.")
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            errors.append(f"'{info['label']}' must be a number.")
            continue
        if not np.isfinite(v):
            errors.append(f"'{info['label']}' must be finite.")
            continue
        if info["kind"] == "binary" and v not in (0.0, 1.0):
            errors.append(f"'{info['label']}' must be 0 or 1.")
            continue
        if v < 0:
            errors.append(f"'{info['label']}' cannot be negative.")
            continue
        clean.append(v)
    return clean, errors


def exact_shapley(bundle, x_scaled):
    """Exact interventional Shapley values of the attack score w.r.t. the benign baseline.
    k <= 13 features -> at most 8192 coalitions, evaluated in a single batch."""
    k = len(x_scaled)
    base = bundle.baseline_scaled
    coalitions = np.array(list(product([0, 1], repeat=k)), dtype=np.int8)       # (2^k, k)
    X = np.where(coalitions == 1, x_scaled[None, :], base[None, :]).astype(np.float32)
    v = bundle.score_scaled(X)
    value = {tuple(c): s for c, s in zip(coalitions.tolist(), v.tolist())}
    from math import factorial
    phi = np.zeros(k)
    for i in range(k):
        for c in coalitions:
            if c[i] == 1:
                continue
            s = int(c.sum())
            w = factorial(s) * factorial(k - s - 1) / factorial(k)
            c_with = c.copy()
            c_with[i] = 1
            phi[i] += w * (value[tuple(c_with.tolist())] - value[tuple(c.tolist())])
    return phi, float(value[tuple([0] * k)]), float(value[tuple([1] * k)])


def counterfactual(bundle, x_scaled, x_raw, max_steps=60, lr=0.1):
    """Iteratively shifts the vector towards the benign baseline (same vector-shift logic as the
    original notebook, Phase 5) until the model flips to BENIGN. Returns per-feature raw-unit rules."""
    base = bundle.baseline_scaled
    cf = x_scaled.copy().astype(np.float32)
    flipped, steps = False, 0
    for steps in range(1, max_steps + 1):
        cf = cf + lr * (base - cf)
        if bundle.score_scaled(cf[None, :])[0] < bundle.threshold:
            flipped = True
            break
    # translate the scaled counterfactual back to raw units (invert standardisation / log1p)
    cols = bundle.selected_indices
    mean = np.array(bundle.prep["mean"])[cols]
    scale = np.array(bundle.prep["scale"])[cols]
    logm = np.array(bundle.prep["log_mask"])[cols].astype(bool)
    z = cf.astype(np.float64) * scale + mean
    cf_raw = np.where(logm, np.expm1(z), z)
    rules = []
    for j, f in enumerate(bundle.selected_features):
        info = FEATURE_INFO[f]
        cur, tgt = float(x_raw[j]), float(max(cf_raw[j], 0.0))
        if info["kind"] == "binary":
            tgt = float(round(tgt))
            if tgt == cur:
                action, text = "maintain", f"MAINTAIN {info['label']} = {int(cur)}"
            elif tgt < cur:
                action, text = "reduce", f"BLOCK / clear {info['label']} (observed 1 -> expected 0)"
            else:
                action, text = "increase", f"EXPECT {info['label']} to be present (observed 0 -> expected 1)"
        else:
            rel = (tgt - cur) / max(abs(cur), 1.0)
            pct = f"{abs(rel)*100:.0f}%" if abs(rel) <= 5 else "by a large factor"
            if abs(rel) < 0.05:
                action, text = "maintain", f"MAINTAIN {info['label']} near {cur:.4g} {info['unit']}"
            elif tgt < cur:
                action, text = "reduce", f"REDUCE {info['label']} from {cur:.4g} to about {tgt:.4g} {info['unit']} ({pct} lower; rate-limit / throttle)"
            else:
                action, text = "increase", f"INCREASE {info['label']} from {cur:.4g} to about {tgt:.4g} {info['unit']} ({pct} higher; drop undersized / fragment traffic)"
        rules.append({"feature": f, "label": info["label"], "current": cur, "target": tgt, "action": action, "text": text})
    return {"flipped": flipped, "steps": int(steps), "rules": rules}


def predict_one(bundle, values, explain=True):
    """Full pipeline for one flow. `values` = dict(feature_name -> raw value)."""
    clean, errors = validate_input(bundle, values)
    if errors:
        raise ValueError("; ".join(errors))
    x_raw = np.array(clean, dtype=np.float64)
    x_scaled = bundle.scale(x_raw[None, :])[0]
    score = float(bundle.score_scaled(x_scaled[None, :])[0])
    is_attack = score >= bundle.threshold
    conf = score if is_attack else 1.0 - score
    result = {
        "score": score,
        "threshold": bundle.threshold,
        "is_attack": bool(is_attack),
        "verdict": "ATTACK" if is_attack else "BENIGN",
        "confidence": round(conf * 100, 2),
        "borderline": bool(abs(score - bundle.threshold) < 0.15),      # close to the decision threshold -> low-confidence verdict
        "inputs": {f: float(v) for f, v in zip(bundle.selected_features, clean)},
        "scaled_inputs": {f: float(v) for f, v in zip(bundle.selected_features, x_scaled)},
        "family": None,
        "family_probs": None,
        "attribution": None,
        "mitigation": None,
    }
    if is_attack and bundle.family_clf is not None:
        probs = bundle.family_clf.predict_proba(x_scaled[None, :])[0]
        classes = [str(c) for c in bundle.family_clf.classes_]
        order = np.argsort(-probs)
        result["family"] = classes[int(order[0])]
        result["family_probs"] = [{"family": classes[int(i)], "prob": float(probs[int(i)])} for i in order[:4]]
    if explain:
        phi, base_score, full_score = exact_shapley(bundle, x_scaled)
        result["attribution"] = {
            "baseline_score": base_score,
            "method": "exact interventional Shapley values vs. mean-benign baseline",
            "items": [
                {"feature": f, "label": FEATURE_INFO[f]["label"], "value": float(v), "shap": float(p)}
                for f, v, p in zip(bundle.selected_features, clean, phi)
            ],
        }
        if is_attack:
            result["mitigation"] = counterfactual(bundle, x_scaled, x_raw)
    return result
