# Explainable-AI Driven Intrusion Detection System for IoT Botnets — GUI

Flask + plain HTML/CSS/JS front-end for the ContextualFlowNet IDS trained in `../IDS_Unified.ipynb`.

| Page | URL | What it does |
|---|---|---|
| Landing | `/` | Title, objectives, pipeline, datasets, swarm-selected features, benchmark, XAI figures |
| Predict | `/predict` | Enter raw flow values (or load a real held-out flow, or upload a CSV) |
| Result | `/result/<id>` | Verdict, probability gauge, attack family, Shapley attribution, counterfactual mitigation |
| Chatbot | `/chat` | Answers only from our research (manuscript + latest run results) |

## Why predictions are no longer random
`ids_core.py` is the single source of truth for the model class, the preprocessing (log1p + standardisation fitted on the
training split only, stored in `model/preprocessor.json`) and the inference path. The notebook imports the same module, and its
parity test asserts that the GUI path reproduces the notebook scores (labels identical, scores within 1e-5). Inference runs in
`eval()` mode with no randomness; score close to 1 = attack (no inverted logic).

## Run
```
cd ids_gui_v2
..\.venv\Scripts\python.exe app.py        # http://127.0.0.1:5000
```

## Chatbot setup (Hugging Face Inference API)
1. Copy `.env.example` to `.env` and put your Hugging Face token in `HF_TOKEN=...` (the file is git-ignored; the token never reaches the browser).
2. Optionally set `HF_MODEL` to a model id served by `https://router.huggingface.co/v1/models`; if empty the app auto-picks a small instruct model.
3. Rebuild the knowledge base if the manuscript or the notebook results change: `python kb_builder.py [manuscript.docx]`, then `python calibrate_chat.py`.

Without a token the chatbot still works in a degraded mode: it returns the most relevant passage from the research.
The chatbot refuses off-topic questions *before* calling the LLM (TF-IDF similarity below a calibrated threshold).

## Files
`app.py` routes · `ids_core.py` model + preprocessing + inference + explanations · `chatbot.py` retrieval + HF call ·
`kb_builder.py` / `calibrate_chat.py` knowledge base · `model/` exported bundle (weights, preprocessor, meta, samples, research facts) ·
`templates/`, `static/` front-end.

## Upload & Scan, and sample files
`/upload` accepts a CSV (up to 300 MB / 2M rows, `.csv.gz` ok) in any of four formats, auto-detected by `harmonize.py`:
a feature CSV, a raw CICIoT2023 file, a raw CIC-IIoT-2025 file, or a raw Gotham packet file (aggregated to 5-second flows).
If the file carries labels, accuracy / precision / recall / F1 on the upload are reported; every row can be opened in the full explanation view, and all predictions can be downloaded as CSV.
`sample_data/` holds 33 ready-to-upload files (>= 3 real held-out flows for each of the 8 categories, in feature and original raw formats);
regenerate with `python make_sample_files.py`. The sample rows come only from data the model never trained on.

## Update notes
* **Upload & Scan** is now the second tab of the Predict page (`/predict#upload`); `/upload` redirects there. `sample_data/` is small (about 140 KB, largest file about 25 KB; raw CIC-IIoT-2025 samples keep only the columns the system reads, raw Gotham samples are complete flows).
* **Chatbot:** the Hugging Face router answered HTTP 402 for every model ("Purchase pre-paid credits ... or subscribe to PRO"): the account has no Inference Providers credits, so no model can be called until credits are added. Until then the chatbot builds the answer directly from the most relevant sentences of our research (no LLM) and says so under the answer; once credits exist it calls the model automatically (set `HF_MODEL` in `.env` to choose one).
* **Predict page sample buttons** draw real flows weighted by their prevalence in the test split; pick a family in the dropdown to see specific (harder) attack types.

## Chatbot (v2) - how it stays on topic and correct
* **Knowledge base** (`kb/chunks.json`, 78 passages): 68 curated system passages written in `kb_system.py` (research, datasets, features, swarm, model, results, audit, every notebook cell, files, GUI pages, API, how to run, glossary) with numbers read live from the result files, plus 10 background passages of the manuscript (methodology/result passages of the older manuscript are deliberately excluded because their numbers are out of date). Rebuild with `python kb_builder.py` and `python calibrate_chat.py`.
* **Guards:** (1) prompt-injection and creative/coding/hacking requests are refused before any model call; (2) a lenient similarity gate blocks questions with almost no overlap; (3) the model must answer only from the retrieved passages, at temperature 0, with the sentinel replies `OUT_OF_SCOPE` / `NOT_COVERED`; (4) every number in the answer must appear in the passages, otherwise the answer is regenerated once and finally replaced by text extracted from the passages.
* **Configuration:** `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` in `.env` (any OpenAI-compatible service; Gemini example in `.env.example`).
* **Evaluation:** `python eval_chatbot.py` runs `kb/eval_questions.json` (in-scope questions with expected facts, off-topic and borderline questions) through the full pipeline.
