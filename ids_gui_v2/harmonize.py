"""
harmonize.py - turns an UPLOADED file into the model's flow features.

Accepted formats (auto-detected from the column names):
  * unified      - a CSV that already has the model's feature columns (see model_meta.json)
  * ciciot2023   - a raw CICIoT2023 flow CSV (columns like Header_Length, syn_flag_number, Rate, AVG, ...)
  * cic-iiot-2025- a raw CIC-IIoT-2025 CSV (columns like network_packet-size_avg, network_tcp-flags-syn_count, ...)
  * gotham2025   - a raw Gotham packet CSV (frame.time, frame.len, ip.proto, tcp.flags, ...) -> aggregated to 5 s flows

The formulas are the same as in IDS_Unified.ipynb (Phase 2a), so an uploaded raw row gets exactly the features the model was trained on.
An optional ground-truth column (label / attack_label / truth / is_attack) is used only to report accuracy on the upload.
"""
import numpy as np
import pandas as pd

from ids_core import UNIFIED_FEATURE_CORES

GOTHAM_WINDOW_S = 5.0
CICIOT_SIG = {"syn_flag_number", "Rate", "AVG", "Header_Length"}
IIOT_SIG = {"network_packet-size_avg", "network_time-delta_avg", "network_tcp-flags-syn_count"}
GOTHAM_SIG = {"frame.len", "frame.time", "ip.proto"}

IIOT_FAMILY = {"benign": "benign", "ddos": "ddos", "dos": "dos", "recon": "recon", "bruteforce": "bruteforce",
               "mitm": "spoofing_mitm", "web": "web_attack", "malware": "malware_botnet"}


def ciciot_family(label):
    l = str(label).lower()
    if "benign" in l: return "benign"
    if l.startswith("ddos"): return "ddos"
    if l.startswith("dos"): return "dos"
    if l.startswith("mirai") or "backdoor" in l or "malware" in l: return "malware_botnet"
    if l.startswith("recon") or "vulnerabilityscan" in l: return "recon"
    if "mitm" in l or "spoof" in l: return "spoofing_mitm"
    if "bruteforce" in l: return "bruteforce"
    return "web_attack"


def gotham_family(label):
    l = str(label).lower()
    if l == "benign": return "benign"
    if "scan" in l: return "recon"
    if "brute" in l: return "bruteforce"
    if "flood" in l or "amplification" in l: return "dos"
    return "malware_botnet"


def detect_format(columns):
    cols = set(columns)
    if CICIOT_SIG <= cols: return "ciciot2023"
    if IIOT_SIG <= cols: return "cic-iiot-2025"
    if GOTHAM_SIG <= cols: return "gotham2025"
    return "unified"


def _truth_frame(label_series, family_fn):
    lab = label_series.astype(str)
    fam = lab.map(family_fn)
    return pd.DataFrame({"truth_label": lab.values, "truth_family": fam.values,
                         "truth": np.where(fam.values == "benign", "BENIGN", "ATTACK")}, index=label_series.index)


# ---------------------------------------------------------------------------------------- CICIoT2023
def from_ciciot(df):
    out = pd.DataFrame(index=df.index)
    out["flow_duration"] = df["flow_duration"].astype("float64") * 1000.0
    out["packet_length_avg"] = df["AVG"]
    out["packet_length_max"] = df["Max"]
    out["packet_length_min"] = df["Min"]
    for f, c in [("tcp_flag_syn", "syn_flag_number"), ("tcp_flag_ack", "ack_flag_number"), ("tcp_flag_rst", "rst_flag_number"),
                 ("tcp_flag_fin", "fin_flag_number"), ("tcp_flag_psh", "psh_flag_number")]:
        out[f] = (df[c] > 0).astype("int8")
    out["protocol_tcp"] = (df["TCP"] > 0).astype("int8")
    out["protocol_udp"] = (df["UDP"] > 0).astype("int8")
    out["protocol_icmp"] = (df["ICMP"] > 0).astype("int8")
    out["rate_metrics"] = df["Rate"]
    if "label" in df.columns:
        out = out.join(_truth_frame(df["label"], ciciot_family))
    return out


# ---------------------------------------------------------------------------------------- CIC-IIoT-2025
def from_iiot(df):
    out = pd.DataFrame(index=df.index)
    out["flow_duration"] = df["network_time-delta_avg"].astype("float64") * 1000.0
    out["packet_length_avg"] = df["network_packet-size_avg"]
    out["packet_length_max"] = df["network_packet-size_max"]
    out["packet_length_min"] = df["network_packet-size_min"]
    for f, c in [("tcp_flag_syn", "network_tcp-flags-syn_count"), ("tcp_flag_ack", "network_tcp-flags-ack_count"),
                 ("tcp_flag_rst", "network_tcp-flags-rst_count"), ("tcp_flag_fin", "network_tcp-flags-fin_count"),
                 ("tcp_flag_psh", "network_tcp-flags-psh_count")]:
        out[f] = (df[c] > 0).astype("int8")
    proto = df["network_protocols_all"].astype(str).str.lower()
    out["protocol_tcp"] = proto.str.contains("tcp", regex=False).astype("int8")
    out["protocol_udp"] = proto.str.contains("udp", regex=False).astype("int8")
    out["protocol_icmp"] = proto.str.contains("icmp", regex=False).astype("int8")
    out["rate_metrics"] = df["network_interval-packets"]
    if "label2" in df.columns:
        fam = df["label2"].astype(str).str.lower().map(IIOT_FAMILY).fillna("web_attack")
        lab = df["label3"].astype(str) if "label3" in df.columns else df["label2"].astype(str)
        truth = df["label1"].astype(str).str.lower().map(lambda v: "BENIGN" if v == "benign" else "ATTACK") if "label1" in df.columns \
            else pd.Series(np.where(fam == "benign", "BENIGN", "ATTACK"), index=df.index)
        out["truth_label"], out["truth_family"], out["truth"] = lab.values, fam.values, truth.values
    return out


# ---------------------------------------------------------------------------------------- Gotham packets -> flows
def from_gotham_packets(df):
    """Packets -> bidirectional 5-tuple flows in 5-second windows (identical to the notebook)."""
    has_label = "label" in df.columns
    d0 = df[df["label"] != "Unknown"] if has_label else df
    ts = pd.to_datetime(d0["frame.time"].astype(str).str.replace(" GMT", "", regex=False), format="%b %d, %Y %H:%M:%S.%f", errors="coerce")
    ok = ts.notna()
    d0, ts = d0[ok], ts[ok]
    t = (ts - pd.Timestamp("2025-01-01")).dt.total_seconds()
    col = lambda name: d0[name] if name in d0.columns else pd.Series(np.nan, index=d0.index)
    sp = col("tcp.srcport").fillna(col("udp.srcport")).fillna(0).astype("int64")
    dp = col("tcp.dstport").fillna(col("udp.dstport")).fillna(0).astype("int64")
    a = col("ip.src").fillna("").astype(str)
    b = col("ip.dst").fillna("").astype(str)
    swap = (a > b) | ((a == b) & (sp > dp))
    flags_raw = col("tcp.flags")
    cache = {}

    def hx(v):
        try:
            return int(str(v), 16)
        except Exception:
            return 0
    uniq = flags_raw.dropna().astype(str).unique()
    for u in uniq:
        cache[u] = hx(u)
    fl = flags_raw.astype(str).map(cache).fillna(0).astype("int64")
    if has_label:
        labs = d0["label"].astype(str)
        is_atk = (labs != "Benign").astype("int8").values
        lab_arr = labs.values
    else:
        is_atk = np.zeros(len(d0), dtype="int8"); lab_arr = np.array(["Benign"] * len(d0), dtype=object)
    d = pd.DataFrame({
        "lo_ip": a.where(~swap, b).values, "hi_ip": b.where(~swap, a).values,
        "lo_pt": sp.where(~swap, dp).values, "hi_pt": dp.where(~swap, sp).values,
        "proto": col("ip.proto").fillna(0).astype("int64").values,
        "win": np.floor(t.values / GOTHAM_WINDOW_S).astype("int64"),
        "t": t.values, "len": d0["frame.len"].astype("float64").values,
        "syn": ((fl & 0x02) > 0).astype("int8").values, "ack": ((fl & 0x10) > 0).astype("int8").values,
        "rst": ((fl & 0x04) > 0).astype("int8").values, "fin": ((fl & 0x01) > 0).astype("int8").values,
        "psh": ((fl & 0x08) > 0).astype("int8").values, "atk": is_atk, "lab": lab_arr,
    })
    keys = ["lo_ip", "hi_ip", "lo_pt", "hi_pt", "proto", "win"]
    # label of a flow = the most frequent non-benign label inside it (benign if none)
    d["lab_nb"] = np.where(d["atk"] == 1, d["lab"], "")
    f = d.groupby(keys, sort=False).agg(n=("t", "size"), tmin=("t", "min"), tmax=("t", "max"), lsum=("len", "sum"), lmin=("len", "min"),
                                         lmax=("len", "max"), syn=("syn", "max"), ack=("ack", "max"), rst=("rst", "max"), fin=("fin", "max"),
                                         psh=("psh", "max"), natk=("atk", "sum"),
                                         lab=("lab_nb", lambda s: s[s != ""].mode().iloc[0] if (s != "").any() else "Benign")).reset_index()
    dur_s = (f["tmax"] - f["tmin"]).clip(lower=0)
    out = pd.DataFrame(index=f.index)
    out["flow_duration"] = dur_s * 1000.0
    out["packet_length_avg"] = f["lsum"] / f["n"]
    out["packet_length_max"] = f["lmax"]
    out["packet_length_min"] = f["lmin"]
    out["tcp_flag_syn"], out["tcp_flag_ack"], out["tcp_flag_rst"] = f["syn"], f["ack"], f["rst"]
    out["tcp_flag_fin"], out["tcp_flag_psh"] = f["fin"], f["psh"]
    out["protocol_tcp"] = (f["proto"] == 6).astype("int8")
    out["protocol_udp"] = (f["proto"] == 17).astype("int8")
    out["protocol_icmp"] = (f["proto"] == 1).astype("int8")
    out["rate_metrics"] = (f["n"] / dur_s.clip(lower=1e-3)).clip(upper=1e6)
    out["packets_in_flow"] = f["n"]
    if has_label:
        out = out.join(_truth_frame(f["lab"], gotham_family))
    return out


# ---------------------------------------------------------------------------------------- unified / generic CSV
TRUTH_COLUMNS = ("truth", "attack_label", "label", "is_attack", "actual_label")


def from_unified(df):
    out = df.copy()
    for c in UNIFIED_FEATURE_CORES:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    if "truth" in out.columns:
        t = out["truth"].astype(str).str.upper()
        out["truth"] = np.where(t.isin(["ATTACK", "1", "TRUE"]), "ATTACK", np.where(t.isin(["BENIGN", "0", "FALSE"]), "BENIGN", None))
    elif "is_attack" in out.columns:
        out["truth"] = np.where(pd.to_numeric(out["is_attack"], errors="coerce") == 1, "ATTACK", "BENIGN")
    else:
        for c in ("attack_label", "label", "actual_label"):
            if c in out.columns:
                out["truth"] = np.where(out[c].astype(str).str.lower().str.contains("benign"), "BENIGN", "ATTACK")
                break
    if "family" in out.columns and "truth_family" not in out.columns:
        out["truth_family"] = out["family"]
    if "attack_label" in out.columns and "truth_label" not in out.columns:
        out["truth_label"] = out["attack_label"]
    return out


def harmonize(df):
    """Returns (flows_df, format_name, note). flows_df has the 13 unified features (where derivable) + optional truth_* columns."""
    fmt = detect_format(df.columns)
    note = ""
    if fmt == "ciciot2023":
        flows = from_ciciot(df)
    elif fmt == "cic-iiot-2025":
        flows = from_iiot(df)
    elif fmt == "gotham2025":
        flows = from_gotham_packets(df)
        note = f"{len(df):,} packets were aggregated into {len(flows):,} flows (bidirectional 5-tuple, {GOTHAM_WINDOW_S:.0f}-second windows)."
    else:
        flows = from_unified(df)
    return flows, fmt, note
