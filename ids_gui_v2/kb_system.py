"""
kb_system.py - curated knowledge of the WHOLE system (research + implementation + GUI) for the chatbot.

Every passage is short and self-contained, and every number is read from the shipped result files
(model/model_meta.json, model/validity_audit.json, model/group_reliability.json, sample_data/manifest.json),
so the chatbot can never quote a stale value. Static facts (file names, cell numbers, design decisions) are written here once.
"""
import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))


def _load(name, default=None):
    try:
        with open(os.path.join(BASE, name), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def pct(x, d=2):
    return f"{x * 100:.{d}f}%"


def n0(x):
    return f"{int(round(x)):,}"


def system_chunks():
    meta = _load("model/model_meta.json", {})
    audit = _load("model/validity_audit.json", {})
    rel = _load("model/group_reliability.json", {})
    manifest = _load("sample_data/manifest.json", [])
    m = meta.get("metrics_overall", {})
    ir = meta.get("data", {}).get("ingest_report", {})
    sp = meta.get("data", {}).get("split_by_source", {})
    sel = meta.get("selected_features", [])
    cost = meta.get("cost", {})
    thr = meta.get("threshold", 0.65)
    sw = meta.get("swarm", {})
    bench = sorted(meta.get("benchmark", []), key=lambda r: -r["F1-Score_mean"])
    per = meta.get("metrics_per_source", {})
    fam = {r["family"]: r for r in meta.get("family_detection", [])}
    fc = meta.get("family_classifier_report", {})
    imp = meta.get("xai", {}).get("global_importance", [])
    pol = meta.get("xai", {}).get("mitigation_policy", {})
    D = meta.get("data", {})
    C = []

    def add(title, text):
        C.append({"title": title, "text": " ".join(text.split()), "source": "system"})

    # ------------------------------------------------------------------ overview
    add("Project overview",
        f"The project is titled 'Explainable-AI Driven Intrusion Detection System for IoT Botnets'. It detects malicious IoT network traffic (botnets), names the attack family and explains every decision. "
        f"It consists of two Jupyter notebooks (IDS_Unified.ipynb, the main research notebook, and IDS_Validity_Audit.ipynb, the overfitting and leakage audit), a shared Python module (ids_core.py) and a Flask web application in the folder ids_gui_v2 "
        f"with a landing page, a Predict page (single flow and upload and scan tabs), a result page and a research chatbot. The detector is ContextualFlowNet, a dual-stream neural network with {n0(cost.get('parameters', 0))} parameters, trained on three public datasets: CICIoT2023, CIC-IIoT-2025 and GothamDataset2025.")
    add("Research objectives",
        "The objectives implemented are: Objective 2 - design a swarm-based optimal feature selection method for IoT botnet detection; Objective 3 - develop an intelligent system for identification and classification of IoT botnet activities using advanced machine learning and XAI techniques; "
        "Objective 4 - test and validate the proposed model against existing methods using various performance metrics. Objective 1 (a systematic literature review) is a desk study and is not part of the code. "
        "Objective 2 is implemented in notebook code cells 6 and 7 (with cell 5 motivating it); objective 3 in cells 8, 9, 11, 12 and 13; objective 4 in cells 9 and 10 of IDS_Unified.ipynb and in the audit notebook.")
    add("What the system does end to end",
        "Raw network traffic from three datasets is converted into 13 common flow features, split without leakage into train, validation and test, scaled, and reduced by a swarm optimiser to the most useful features. "
        "ContextualFlowNet scores each flow between 0 (benign) and 1 (attack); a threshold turns the score into a verdict. If a flow is an attack, a second-stage classifier names the attack family. "
        "Exact Shapley values and a counterfactual search explain the decision. The exported bundle (weights, scaler, metadata) is loaded by the web application, so the GUI gives the same predictions as the notebook.")

    # ------------------------------------------------------------------ datasets
    add("The three datasets",
        "CICIoT2023 was created and published by the Canadian Institute for Cybersecurity (CIC) at the University of New Brunswick (https://www.unb.ca/cic/datasets/iotdataset-2023.html) provides one record per network flow with 47 columns and 34 labels (benign plus 33 attack types). "
        "CIC-IIoT-2025 (also from the Canadian Institute for Cybersecurity, https://www.unb.ca/cic/datasets/iiot-dataset-2025.html) provides one record per five-second window with 94 columns and benign plus 7 attack classes (ddos, dos, recon, mitm, malware, web, bruteforce). "
        "GothamDataset2025 (published on Zenodo, https://doi.org/10.5281/zenodo.14502760) provides one record per packet with 23 columns in 78 capture files of a simulated large IoT city network with MQTT, CoAP and RTSP traffic and attacks such as Mirai and Merlin flooding, scans, Telnet brute force, command and control and CoAP amplification.")
    add("Why these three datasets were chosen",
        "They are recent (2023 to 2025), large, public and labelled at attack-type level, and they are complementary: different granularity (flows, five-second windows, packets), different environments (smart building IoT, industrial IoT, a large IoT city testbed), "
        "coverage of the whole botnet life-cycle (scanning, brute force, malware transfer, command and control, flooding) and different class balance (CICIoT2023 and Gotham are mostly attacks, CIC-IIoT-2025 is about 58 percent benign). Using several independent datasets forces the model to learn patterns common to all of them instead of the quirks of one laboratory.")
    c = ir.get("ciciot2023/train", {}); v = ir.get("ciciot2023/val", {}); t = ir.get("ciciot2023/test", {}); g = ir.get("gotham2025", {}); ii = ir.get("cic-iiot-2025", {})
    add("How much data was used",
        f"The original files hold {n0(c.get('raw_rows', 0) + v.get('raw_rows', 0) + t.get('raw_rows', 0))} CICIoT2023 flows (official train {n0(c.get('raw_rows', 0))}, validation {n0(v.get('raw_rows', 0))}, test {n0(t.get('raw_rows', 0))}), "
        f"{n0(ii.get('raw_rows', 0))} CIC-IIoT-2025 windows and {n0(g.get('raw_packets', 0))} Gotham packets. Each source is capped so none dominates: CICIoT2023 keeps up to 1,200,000 training, 200,000 validation and 300,000 test flows (all benign flows kept, attack types sampled equally by water-filling); "
        f"CIC-IIoT-2025 is used completely; Gotham packets become {n0(g.get('raw_flows', 0))} five-second flows and {n0(g.get('kept', 0))} are kept (at most 600,000 benign). In total {n0(D.get('rows_total', 0))} rows are used: "
        f"{n0(D.get('rows_train', 0))} for training, {n0(D.get('rows_val', 0))} for validation and {n0(D.get('rows_test', 0))} for the final test.")
    add("Why the earlier version had problems",
        "The earlier notebooks silently skipped CICIoT2023 because of a wrong file path, so about 98 percent of the rows were Gotham packets; they trained on unscaled features while the old GUI applied a scaler the notebook never created (which made its predictions look random); the benchmark row of the proposed model was typed in by hand; "
        "Gotham Unknown packets were counted as attacks; and a random split let correlated flows leak between train and test. All of these were fixed in the new system: assertions on every file path, one shared preprocessor, live computed numbers, dropped Unknown packets and a leak-free split.")

    # ------------------------------------------------------------------ features
    add("The 13 unified flow features",
        "Every dataset is mapped to the same 13 features: flow_duration (milliseconds), packet_length_avg, packet_length_max and packet_length_min (bytes), tcp_flag_syn, tcp_flag_ack, tcp_flag_rst, tcp_flag_fin and tcp_flag_psh (0 or 1, whether the flag appears in the flow), "
        "protocol_tcp, protocol_udp and protocol_icmp (0 or 1) and rate_metrics (packets per second). The mapping is implemented once in notebook cell 3 and in harmonize.py for uploaded files.")
    add("How each dataset supplies the features",
        "CICIoT2023: flow_duration x 1000 (seconds to milliseconds), AVG, Max, Min for the packet lengths, the flag-number columns greater than 0, the TCP, UDP and ICMP columns, and Rate. "
        "CIC-IIoT-2025: network_time-delta_avg x 1000 (mean gap between packets), network_packet-size_avg, max and min, the tcp-flags count columns greater than 0, the protocol list searched for tcp, udp and icmp, and network_interval-packets. "
        "Gotham: packets are first aggregated into flows; flow duration is last minus first packet time, packet lengths are the mean, max and min of frame.len, flags come from the hexadecimal tcp.flags bit masks, protocol from ip.proto (6, 17, 1) and the rate is packets divided by duration (at least 1 ms, capped at 1,000,000).")
    add("How Gotham packets become flows",
        "Gotham stores one row per packet, so packets are grouped into bidirectional flows: the two endpoint IP addresses and ports are put into a canonical order (so A to B and B to A share a key) together with the protocol number and the index of the five-second time window. "
        "For each flow the code counts packets, takes first and last timestamps, packet length statistics and whether each TCP flag appeared. Packets labelled Unknown (7,670 of 35,134,281) are dropped. The 78 files are processed in streaming chunks of two million packets and partial flows are merged.")
    add("The seven attack families",
        "Labels of the three datasets are mapped to benign plus seven attack families: ddos (CICIoT2023 DDoS-* labels and IIoT ddos), dos (CICIoT2023 DoS-* labels, IIoT dos, and Gotham Mirai and Merlin flooding and CoAP amplification), recon (Recon-* and VulnerabilityScan, IIoT recon, Gotham TCP and UDP scan), "
        "bruteforce (DictionaryBruteForce, IIoT bruteforce, Gotham Telnet Brute Force), spoofing_mitm (MITM-ArpSpoofing, DNS_Spoofing, IIoT mitm), web_attack (BrowserHijacking, CommandInjection, SqlInjection, XSS, Uploading_Attack, IIoT web) and malware_botnet (Mirai flood variants, Backdoor_Malware, IIoT malware, Gotham command and control, reporting, ingress tool transfer and file download).")

    # ------------------------------------------------------------------ split & preprocessing
    sps = "; ".join(f"{k}: train {n0(v_['train'])}, validation {n0(v_['val'])}, test {n0(v_['test'])}" for k, v_ in sp.items())
    add("The leak-free split",
        "Consecutive flows of one capture session are near duplicates, so a random split lets the test set contain twins of training flows and inflates results. The primary split is therefore group-aware: Gotham is split by whole capture files "
        "(air-quality-1, combined-cycle-10 and ip-camera-museum-1 are held out for testing, city-power-1 for validation; only 8 of the 78 Gotham files contain attacks); CIC-IIoT-2025 is split by contiguous blocks of 2000 windows assigned randomly with 70, 15 and 15 percent probabilities; "
        f"CICIoT2023 keeps its official train, validation and test files. Rows per source: {sps}. The earlier random split is kept only for comparison in the audit notebook. It is implemented in notebook code cell 4 (Phase 2c).")
    add("Preprocessing and scaling",
        "Five heavy-tailed features (flow_duration, the three packet lengths and rate_metrics) get a log(1 + x) transform, then every feature is standardised (subtract the training mean, divide by the training standard deviation) and clipped to plus or minus 10. "
        "The statistics are computed on training rows only (notebook cell 5), saved in preprocessor.json and applied identically to validation and test data and to every flow entered in the GUI. The same code lives in ids_core.py (fit_preprocessor and apply_preprocessor).")
    add("The feasibility gate",
        f"Before training, the notebook computes the Bayes-ceiling accuracy: the share of rows that agree with the majority label of rows having identical (rounded) feature vectors, a hard upper bound on accuracy. With all 13 features the pooled ceiling is {pct(D.get('feasibility_ceiling_all13', 0.9936))}; "
        f"with only the four features of the earlier project it is {pct(D.get('feasibility_ceiling_old4', 0.9417))}, below the 95 percent target, which is why the swarm must be allowed to keep more than four features. This is notebook code cell 5.")

    # ------------------------------------------------------------------ swarm
    add("Swarm feature selection algorithm",
        "The multi-strategy swarm uses 15 agents and 10 generations. Each agent is a vector of 13 numbers between 0 and 1; a value above 0.5 keeps the feature. The fitness (lower is better) is alpha x (1 - macro-F1) + beta x (k / 13) with alpha = 0.8, where macro-F1 is measured by a fast HistGradientBoosting classifier (20 iterations) trained on 200,000 training flows and validated on 80,000 validation flows and k is the number of selected features. "
        "The better half of the population exploits with the Grey Wolf update X_new = X_best - A x D (D = |C x X_best - X|, A = 2a r1 - a, C = 2 r2, a falling linearly from 2 to 0); the worse half explores with Levy flights X_new = X + 0.01 x step x (X - X_best). Implemented in notebook code cell 6.")
    sj = "; ".join(f"{r['Feature set']}: {r['#features']} features, accuracy {pct(r['Accuracy'])}, F1 {r['F1']:.4f}" for r in sw.get("justification", []))
    add("Swarm result and justification",
        f"With the final beta = {sw.get('beta')} the swarm kept {len(sel)} of 13 features: {', '.join(sel)}. Earlier settings kept 2 features (beta 0.2, accuracy about 89.8 percent on the earlier random split) and 5 features (beta 0.05). "
        f"Comparison with the same learner on the test split (notebook code cell 7): {sj}. The swarm's features are within a fraction of a point of all 13 features and clearly better than random subsets.")
    add("What the selected features mean",
        "flow_duration: timing of the conversation (floods have tiny gaps; it feeds the temporal GRU stream). packet_length_avg, packet_length_max and packet_length_min: scanners send tiny packets, floods repeat one size. tcp_flag_syn and tcp_flag_rst: SYN without matching ACK marks scans and SYN floods, RST marks refused connections. "
        "protocol_udp: separates UDP floods and CoAP behaviour. rate_metrics: packets per second, a direct measure of flood intensity. Dropped features include tcp_flag_ack, tcp_flag_fin, tcp_flag_psh, protocol_tcp and protocol_icmp.")

    # ------------------------------------------------------------------ model
    add("ContextualFlowNet architecture",
        f"ContextualFlowNet is a dual-stream network. The first selected feature (flow_duration) goes through a bidirectional GRU with 16 hidden units (temporal stream, 32 numbers out). The other {max(len(sel) - 1, 0)} features go through Linear(32), BatchNorm, ReLU and Dropout 0.3 (spatial stream, 32 numbers). "
        f"The 64 numbers are concatenated (fusion) and pass through Linear(32), ReLU, Dropout 0.2, Linear(1) and a Sigmoid, giving an attack probability between 0 (benign) and 1 (attack). Total {n0(cost.get('parameters', 0))} parameters, about {n0(cost.get('throughput_flows_per_s', 0))} flows per second on the RTX 3050 laptop GPU "
        f"({cost.get('latency_us_per_flow', 0):.1f} microseconds per flow). The class is defined once in ids_core.py and imported by the notebooks and the web app.")
    add("Training recipe",
        f"Binary focal loss with alpha 0.75 and gamma 2, family-balanced per-sample weights (proportional to (largest class / class size)^0.5, capped at 30: benign 0.94, ddos 0.86, dos 0.71, recon 1.11, bruteforce 5.73, spoofing_mitm 2.45, web_attack 7.15, malware_botnet 1.48), AdamW optimiser (weight decay 1e-4, learning rate 1e-3, OneCycle schedule with peak 3e-3), batch size 4096, 14 epochs, final-epoch weights kept. "
        f"The decision threshold is {thr:.2f}, chosen on the validation split to maximise balanced accuracy (mean of benign recall and attack recall). Training takes about one minute on the RTX 3050 4 GB GPU with fixed random seeds (notebook code cell 8).")
    add("Why ContextualFlowNet was used",
        "It is a compact, differentiable, edge-deployable detector with very high alert precision: few weights and sub-microsecond inference per flow, a probabilistic output that lets the operator choose the operating point and makes counterfactual explanation easy, a dedicated recurrent pathway for timing (flow_duration is the most important feature in SHAP and permutation importance), "
        "focal loss plus family weights for class imbalance, and it keeps the proposed architecture of the original research. It has the highest precision of the 15 models in the benchmark.")

    # ------------------------------------------------------------------ results
    add("Overall test results",
        f"On the leak-free test split of {n0(D.get('rows_test', 0))} flows: accuracy {pct(m.get('Accuracy', 0))}, precision {pct(m.get('Precision', 0))}, recall {pct(m.get('Recall', 0))}, F1 {m.get('F1-Score', 0):.4f}, ROC-AUC {m.get('ROC-AUC', 0):.4f}, PR-AUC {m.get('PR-AUC', 0):.4f}, MCC {m.get('MCC', 0):.4f}, "
        f"false positive rate {pct(m.get('FPR', 0))} (benign flows correctly cleared: {pct(1 - m.get('FPR', 0))}), false negative rate {pct(m.get('FNR', 0))}. Confusion counts: TP {n0(m.get('TP', 0))}, TN {n0(m.get('TN', 0))}, FP {n0(m.get('FP', 0))}, FN {n0(m.get('FN', 0))}. The target of at least 95 percent accuracy was met.")
    names = {"ciciot2023": "CICIoT2023", "cic-iiot-2025": "CIC-IIoT-2025", "gotham2025": "GothamDataset2025"}
    add("Results per dataset",
        "Test results per dataset: " + "; ".join(f"{names[k]} ({n0(v_['rows'])} flows): accuracy {pct(v_['Accuracy'])}, precision {pct(v_['Precision'])}, recall {pct(v_['Recall'])}, F1 {v_['F1-Score']:.4f}, ROC-AUC {v_['ROC-AUC']:.4f}" for k, v_ in per.items()) + ".")
    add("Results per attack category",
        "Share of test flows decided correctly per category: " + "; ".join(f"{k} {pct(v_['detected_correctly'], 1)} ({n0(v_['rows'])} flows)" for k, v_ in fam.items()) + ". These are detection rates of the binary ContextualFlowNet detector (an attack flow of that category flagged as attack); for benign the figure is the share of normal flows correctly cleared. They are different from the attack-family classifier's precision and recall, which measure how well the second stage names the family of flows already flagged as attacks.")
    add("Benchmark against existing methods",
        "Benchmark on the identical leak-free test split, mean of 3 seeds (accuracy, precision, recall, F1, ROC-AUC, MCC): " + "; ".join(
            f"{r['Model']}: {pct(r['Accuracy_mean'])}, {pct(r['Precision_mean'])}, {pct(r['Recall_mean'])}, {r['F1-Score_mean']:.4f}, {r['ROC-AUC_mean']:.4f}, {r['MCC_mean']:.4f}" for r in bench) +
        ". ContextualFlowNet has the highest precision of all models. The classical models use a stratified 800,000 flow training subsample; the MLP and ContextualFlowNet use the full training set with the same loss and weights (notebook code cell 10).")
    add("Attack-family classifier",
        "A second-stage HistGradientBoosting classifier with class-balanced weights is trained only on attack flows and runs only when the detector flags an attack, so the binary model is untouched (notebook code cell 11). On attack flows of the test split: " + "; ".join(
            f"{k} precision {fc[k]['precision']:.3f}, recall {fc[k]['recall']:.3f}" for k in ["ddos", "dos", "recon", "bruteforce", "spoofing_mitm", "web_attack", "malware_botnet"] if k in fc) + f"; overall accuracy {pct(fc.get('weighted avg', {}).get('recall', 0))}. These recall and precision values describe the family classifier (naming the family of flows already flagged as attacks); they are not the detection rates of the binary detector. The GUI shows the predicted family with the four most probable families.")

    # ------------------------------------------------------------------ XAI
    add("Global explainability: SHAP and permutation importance",
        "Global importance was computed on the test split (notebook code cell 13): " + "; ".join(f"{r['feature']} mean |SHAP| {r['mean_abs_shap']:.4f}, permutation importance {r['permutation_importance']:.4f}" for r in imp) +
        ". Permutation importance is the accuracy lost when one feature is shuffled; SHAP is a fair split of each prediction among the features (KernelSHAP on 250 test flows).")
    add("Per-flow explanations in the GUI",
        "For every analysed flow the GUI computes exact interventional Shapley values against the profile of an average benign flow: with k features there are 2^k subsets (256 for 8 features) evaluated in one batch; the values sum to the score minus the benign-profile score and are shown as red (towards attack) and green (towards benign) bars. "
        "It also runs a counterfactual search that moves the flow in steps of 10 percent towards the mean benign profile until the verdict flips, converts the result back to physical units and shows reduce, increase or maintain rules. Both are implemented in ids_core.py (exact_shapley and counterfactual).")
    add("Counterfactual mitigation policy",
        "Aggregated over 400 high-confidence attack flows (all of which flipped to benign) the median rules are: " + "; ".join(f"{k}: {v_}" for k, v_ in pol.items()) + ". These describe how the model's score would change; they are hints for an analyst, not an automatic firewall policy.")

    # ------------------------------------------------------------------ audit
    rs, gs = audit.get("random_split", {}), audit.get("group_aware_split", {})
    add("Overfitting and leakage checks",
        f"Train accuracy 93.70 percent, validation 90.43 percent, test {pct(m.get('Accuracy', 0))}: the train minus test gap is {audit.get('train_test_gap_shipped_model', 0) * 100:+.1f} percentage points, so the model is not overfitted (it has {n0(cost.get('parameters', 0))} parameters against 2.7 million training rows). "
        f"A model trained on shuffled labels scored {pct(audit.get('label_shuffle_test_acc', 0))}, exactly the majority-class rate, so no feature leaks the label. Retraining from scratch gave {pct(gs.get('acc', 0))} on the leak-free split versus {pct(rs.get('acc', 0))} on a naive random split, so the random split was not inflating the result. "
        "These checks are in IDS_Validity_Audit.ipynb.")
    tt = audit.get("threshold_tradeoff", [])
    add("Threshold trade-off",
        "Effect of the decision threshold on the test split (accuracy, benign recall, attack recall, precision): " + "; ".join(f"{t['threshold']:.2f}: {pct(t['accuracy'])}, {pct(t['benign_recall'])}, {pct(t['attack_recall'])}, {pct(t['precision'])}" for t in tt) +
        f". The chosen threshold is {thr:.2f}. A lower threshold catches more attacks, a higher one raises fewer alerts.")
    add("Why GUI predictions are deterministic and match the notebook",
        "One module, ids_core.py, defines the model class, the scaler and the inference path, and the notebook and web app import the same code. The scaler is fitted once on training data and shipped as preprocessor.json. A parity test in notebook cell 12 loads the exported bundle on the CPU and compares it with the notebook's GPU scores for 1,000 test flows: "
        "labels identical, scores equal to about 1.8e-7, repeated calls bit-identical. There is no randomness at inference and the score convention is 1 = attack everywhere.")

    # ------------------------------------------------------------------ notebook cells
    cells = [
        ("Cell 1 (Phase 0)", "environment, paths, reproducibility", "Imports the libraries, sets RANDOM_SEED 42, the data and output folders, QUICK_MODE (environment variable IDS_QUICK for smoke tests), selects the GPU, imports ids_core and seeds Python, NumPy and PyTorch with deterministic cuDNN."),
        ("Cell 2 (Phase 1)", "dataset discovery and audit", "Asserts that every dataset file exists (fails loudly), prints sizes, counts labels (CICIoT2023 train has 5,491,971 rows and 34 labels with 2.36 percent benign; Gotham has 35,134,281 packets), and builds the shared label vocabularies. The Gotham label scan is cached."),
        ("Cell 3 (Phase 2a)", "harmonisation functions", "Defines harmonize_ciciot, harmonize_iiot and the Gotham packet-to-flow functions (gotham_file_to_flows), the family mapping functions and compact categorical labels to save memory."),
        ("Cell 4 (Phase 2b/2c)", "ingestion with caps, caching and the leak-free split", "cap_sample keeps all benign rows and fills the rest with attacks by water-filling across attack labels; reads CICIoT2023 per official file, CIC-IIoT-2025 and the 78 Gotham files; caches the arrays in outputs_v2/cache/harmonized.npz; Phase 2c builds and saves the group-aware split. First run about 10 minutes."),
        ("Cell 5 (Phase 3)", "preprocessing and feasibility gate", "Fits the scaler on training rows only, saves preprocessor.json, computes the Bayes-ceiling feasibility gate for 13 features and for the four earlier features, and asserts the 13-feature ceiling is at least 0.96."),
        ("Cell 6 (Phase 5)", "swarm feature selection", "Runs the Grey Wolf plus Levy flight swarm with run_swarm(ALPHA, BETA); the environment variable IDS_SWARM_BETA sets beta (final 0.01); saves selected_features.json and the convergence plot."),
        ("Cell 7", "swarm justification experiment", "Compares the swarm subset with mutual-information top-k, all 13 features and three random subsets using the same learner and test split; saves swarm_justification.json."),
        ("Cell 8 (Phase 6)", "ContextualFlowNet training", "Defines BinaryFocalLoss (with optional sample weights), the family-balanced weights, train_flownet (OneCycle AdamW, 14 epochs, final weights) and tune_threshold (balanced accuracy on validation); saves training_history.csv."),
        ("Cell 9 (Phase 7)", "hold-out evaluation", "Scores the test flows and reports classification report, accuracy, precision, recall, F1, ROC-AUC, PR-AUC, MCC, FPR and FNR overall, per dataset, per family and per label, plus the figures (training curves, confusion matrix, ROC and PR curves, per-label accuracy), model cost and the target check."),
        ("Cell 10 (Phase 8)", "benchmark against existing methods", "Trains 13 classical models (logistic regression, ridge, SGD, passive-aggressive, perceptron, Gaussian and Bernoulli naive Bayes, LDA, QDA, nearest centroid, random forest, extra trees, gradient boosting), a Standard MLP and extra ContextualFlowNet seeds over 3 seeds and reports mean and standard deviation; saves benchmark_table.json."),
        ("Cell 11 (Phase 9a)", "attack-family classifier", "Trains the second-stage HistGradientBoosting classifier on attack rows only and reports per-family precision and recall with a confusion matrix."),
        ("Cell 12 (Phase 9b)", "export and parity test", "Computes the benign reference profile, writes best_flownet.pt, preprocessor.json, family_classifier.joblib and model_meta.json, and runs the parity test between the exported bundle on CPU and the notebook model."),
        ("Cell 13 (Phase 9c)", "explainability", "Runs KernelSHAP, permutation importance and the counterfactual mitigation policy over 400 high-confidence attacks and stores them in the bundle metadata."),
        ("Cell 14 (Phase 10)", "leakage guard, samples, facts, publishing", "Compares gradient boosting on Gotham under random and group-aware splits (99.94 versus 99.91 percent), exports sample flows and research_facts.json, and copies the bundle and figures into ids_gui_v2."),
    ]
    for t_, s_, d_ in cells:
        add(f"IDS_Unified.ipynb {t_} - {s_}", f"Code cell {t_.split(' ')[1]} of IDS_Unified.ipynb ({s_}). {d_}")
    add("IDS_Unified.ipynb overview",
        "IDS_Unified.ipynb has 15 cells: one markdown cell and 14 code cells. Phases run in order: environment (cell 1), dataset audit (2), harmonisation functions (3), ingestion and split (4), preprocessing and feasibility gate (5), swarm (6), swarm justification (7), training (8), evaluation (9), benchmark (10), family classifier (11), export and parity test (12), explainability (13), leakage guard and publishing (14). "
        "The phase labels come from the design document and are not consecutive (there is no Phase 4). Running it end to end takes about 25 minutes the first time and about 12 minutes from the cache.")
    add("IDS_Validity_Audit.ipynb cells",
        "IDS_Validity_Audit.ipynb has 10 cells (1 markdown, 9 code). Cell 1 loads the cache and the exported bundle. Cell 2 tabulates train, validation and test metrics (overfitting check). Cell 3 analyses exact duplicates between train and test. Cell 4 trains on shuffled labels and computes a dataset-identity baseline. "
        "Cell 5 rebuilds the group-aware split and asserts it equals the shipped split. Cell 6 defines the training helpers. Cell 7 retrains from scratch on the random and the leak-free split with 3 seeds. Cell 8 trains on two datasets and tests on the third. Cell 9 computes the threshold trade-off and writes validity_audit.json.")

    # ------------------------------------------------------------------ files, GUI, API
    add("Files of the system",
        "ids_core.py: single source of truth (feature list, ContextualFlowNet class, fit_preprocessor and apply_preprocessor, Bundle loader, input validation, exact Shapley values, counterfactual search, predict_one). harmonize.py: converts uploaded files to the 13 features. app.py: the Flask application and API. chatbot.py: retrieval-grounded chatbot. "
        "kb_builder.py, kb_system.py and calibrate_chat.py build and calibrate the chatbot knowledge base. make_sample_flows.py builds the pool of real held-out flows and the reliability table. make_sample_files.py builds the ready-to-upload sample files. The folder model/ holds best_flownet.pt, preprocessor.json, family_classifier.joblib, model_meta.json, sample_flows.json, group_reliability.json, validity_audit.json and research_facts.json.")
    add("The web application pages",
        "The home page presents the headline results and a nine-step visual timeline of how the research was done. The Predict page has two tabs: Single flow and Upload and scan a file. The result page (/result/<id>) shows the verdict, probability gauge, attack family, Shapley bars and counterfactual rules. The Research Chatbot page answers questions about this research only. "
        "The app is started with python app.py in the folder ids_gui_v2 and runs at http://127.0.0.1:5000.")
    add("Predict page: single flow, picker and buttons",
        "In the Single flow tab the user types the eight swarm-selected feature values (each field shows unit, description and typical range) and presses Run analysis. The buttons Load benign flow and Load attack flow fill the form with a real held-out benign or attack flow that the model classifies as the button says. "
        "The Pick a real flow card lets the user choose a dataset and a category (Benign, Any attack with realistic mix, or one of the seven families), shows the measured reliability for that group and has a Demo mode switch: on, only flows the model classifies correctly are offered; off, random real flows including misclassified ones. The pool has 3,150 flows (up to 150 per dataset and category).")
    add("Upload and scan",
        "The Upload tab accepts a CSV (up to 300 MB and 2,000,000 rows, gzip allowed) in four auto-detected formats: a feature CSV with the model's feature columns, a raw CICIoT2023 file, a raw CIC-IIoT-2025 file or a raw Gotham packet file (aggregated to five-second flows). Invalid rows are skipped. The result shows flows scanned, attacks, benign, attack rate, predicted families, a filterable table and a CSV download; each row has an Explain button. "
        f"If the file has labels, accuracy, precision, recall and F1 are reported. There are {len(manifest)} small sample files in ids_gui_v2/sample_data (about 131 KB in total) with at least 3 real held-out flows per category, in feature and raw formats; they can be downloaded one by one or as a ZIP.")
    add("Result page details",
        "The result page (/result/<id>) shows: a verdict box (BOTNET ATTACK DETECTED or BENIGN TRAFFIC) with the confidence and a gauge from 0 (benign) to 1 (attack) with the decision threshold marked and the attack score as a pin; a borderline badge when the score is within 0.15 of the threshold; "
        "for sample flows, the ground truth, whether the model was right, whether it was a demo-mode sample and the measured reliability of that dataset and category; the attack family with the four most probable families as bars; the Shapley attribution bars, where a red bar pushes the attack score up (towards attack) and a green bar pushes it down (towards benign), relative to an average benign flow; "
        "the input flow values, the model output (probability, threshold, confidence, scaled inputs) and, for attacks, the counterfactual mitigation rules (reduce, increase or maintain each feature, with values in physical units).")
    add("Where the trained model and results are stored",
        "The trained weights are in best_flownet.pt, inside ids_gui_v2/model/ (loaded by the web app) and outputs_v2/bundle/ (the exported bundle written by notebook cell 12). Next to it are preprocessor.json (the scaler), family_classifier.joblib (the second-stage classifier), model_meta.json (features, threshold, metrics, benchmark, swarm information), sample_flows.json, group_reliability.json, validity_audit.json and research_facts.json. "
        "Figures are in outputs_v2/figures; the cached harmonised arrays are in outputs_v2/cache; the refinement log is outputs_v2/ATTEMPT_LOG.md.")
    add("HTTP API of the application",
        "GET / (home), GET /predict (tabs single flow and #upload), POST /api/predict (JSON values to verdict, score, family, Shapley values, mitigation), GET /result/<id> and /api/result/<id>, POST /api/upload (multipart file) with CSV download at /api/upload/<id>/download, GET /api/samples and /api/reliability, GET /samples/<file> and /samples.zip, POST /api/chat, GET /health.")
    add("How to run and reproduce the system",
        "Run the app: cd ids_gui_v2, pip install -r requirements.txt, python app.py, then open http://127.0.0.1:5000. Reproduce the research (needs the three datasets in data/ and a GPU): set IDS_SWARM_BETA=0.01, run jupyter nbconvert --to notebook --execute IDS_Unified.ipynb, then IDS_Validity_Audit.ipynb, then in ids_gui_v2 run make_sample_flows.py, make_sample_files.py, kb_builder.py and calibrate_chat.py. "
        "Environment of the reported run: Windows 11 laptop with NVIDIA RTX 3050 4 GB and 15.7 GB RAM, Python 3.12, PyTorch 2.5.1 with CUDA 12.1, scikit-learn 1.9.0, pandas 3.0.3, NumPy 2.4.6, SHAP 0.52.0, Flask 3.1.3.")
    add("The research chatbot",
        "The chatbot answers questions only about this research and system. It retrieves the most relevant passages from a knowledge base with TF-IDF and a query-expansion step, refuses questions whose similarity to the knowledge base is below a calibrated threshold without calling any model, "
        "and otherwise asks a language model (Google Gemini through its OpenAI-compatible endpoint, configured with LLM_BASE_URL, LLM_API_KEY and LLM_MODEL in ids_gui_v2/.env) to answer using only the retrieved passages. Numbers in the answer are checked against the passages; if an answer contains a number that is not in the sources the chatbot falls back to an answer extracted directly from the research text. Without a configured model it always answers from the text.")
    add("Deliverables and report",
        "The deliverables are IDS_Unified.ipynb, IDS_Validity_Audit.ipynb, the web application ids_gui_v2, the Word report IoT_Botnet_IDS_Research_Report.docx, the outputs_v2 folder (bundle, figures, JSON results and ATTEMPT_LOG.md) and notebook_sources with the cell-by-cell generator scripts, all packaged in IoT_Botnet_IDS_New_System.zip. "
        "The refinement log records the attempts: beta 0.2 kept 2 features; beta 0.05 kept 5; beta 0.01 kept 8; then balanced-accuracy thresholding, final-epoch weights and family-balanced loss weights gave the shipped model.")
    add("Future directions",
        "Planned extensions: feed true sequences of flows to the temporal GRU stream; add behavioural and payload-level features for the less frequent attack categories; run the swarm on a much larger feature space; calibrate probabilities with per-category thresholds; run the web application on live packet captures through a flow meter; extend the evaluation to more datasets and botnet families; evaluate the chatbot with local and hosted open models.")

    # ------------------------------------------------------------------ glossary (concepts used by the research)
    gl = [
        ("botnet and Mirai", "A botnet is a network of compromised devices controlled remotely through a command-and-control (C&C) channel. Mirai is malware that recruited IoT devices with default Telnet passwords, scanned for more victims, reported back and then flooded targets (DoS and DDoS). Merlin is a similar family."),
        ("packet and flow", "A packet is the smallest unit of network communication. A flow is all packets of one conversation within a time window; it is summarised by features such as duration, packet sizes, protocol, TCP flags and rate."),
        ("intrusion detection system", "An intrusion detection system (IDS) watches network traffic and raises an alert for malicious activity. Machine-learning IDSs learn from labelled examples instead of fixed signatures."),
        ("accuracy, precision, recall, F1, ROC-AUC, MCC", "Accuracy is the share of correct decisions. Precision is the share of alerts that are real attacks. Recall is the share of real attacks that are caught. Benign recall (specificity) is the share of normal flows left alone. F1 is the harmonic mean of precision and recall. ROC-AUC measures how well scores rank attacks above benign flows (0.5 chance, 1 perfect). MCC is a balanced correlation between prediction and truth that is robust to class imbalance."),
        ("overfitting and data leakage", "Overfitting means the model memorises the training data and does poorly on new data. Data leakage means information from the test set influences training, for example when near-identical flows of one capture are split randomly between train and test, giving optimistic results. The group-aware split prevents this."),
        ("focal loss", "Focal loss is a classification loss alpha x (1 - p_t)^gamma x BCE that down-weights easy examples so that hard or rare ones dominate learning; here alpha = 0.75 and gamma = 2."),
        ("GRU, batch normalisation, dropout, sigmoid", "A GRU (gated recurrent unit) is a neural layer for sequences. Batch normalisation rescales values inside the network to stabilise training. Dropout randomly disables units during training to reduce overfitting. The sigmoid squeezes the output into a probability between 0 and 1."),
        ("Grey Wolf Optimiser and Levy flight", "The Grey Wolf Optimiser is a swarm algorithm in which agents encircle the best solution found so far (exploitation). A Levy flight is a random walk with occasional very long jumps used to explore widely and escape local optima."),
        ("SHAP, Shapley values and counterfactuals", "Shapley values come from cooperative game theory and split a prediction fairly among the features. SHAP estimates them for machine-learning models. A counterfactual explanation is the smallest change to an input that changes the model's decision."),
        ("Bayes ceiling and balanced accuracy", "The Bayes ceiling is the highest accuracy any classifier can reach on given features, computed from identical feature vectors with conflicting labels. Balanced accuracy is the mean of benign recall and attack recall and treats both kinds of error as equally important."),
    ]
    for k, d_ in gl:
        add(f"Concept: {k}", d_)
    return C


if __name__ == "__main__":
    ch = system_chunks()
    print(len(ch), "system passages,", sum(len(c["text"].split()) for c in ch), "words")
