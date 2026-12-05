# vLLM Explained Lab

A hands-on lab comparing Hugging Face Transformers with vLLM, illustrating KV-cache allocation, and measuring inference under concurrent load.

**Model:** `HuggingFaceTB/SmolLM-135M`  
**Native vLLM platform:** Apple Silicon with vLLM Metal  
**Use case:** Local learning and benchmarking, not a production capacity guarantee.

## What you'll explore

1. Establish a Hugging Face generation baseline.
2. Compare offline vLLM inference.
3. Simulate contiguous KV-cache allocation waste.
4. Compare the simulation with paged allocation.
5. Start an OpenAI-compatible inference API.
6. Measure throughput across concurrent request counts.
7. Compare vLLM context and concurrency settings.
8. View live metrics and saved results in a Gradio dashboard.

## Platform and prerequisites

- macOS 15 or later on Apple Silicon for the native vLLM Metal setup below
- Python 3.12 or later (use the vLLM Metal managed runtime for vLLM workloads)
- Homebrew
- Hugging Face account/token for model access

The standard vLLM PyPI package is not supported on macOS Apple Silicon. Install the native Metal build using Homebrew:

```bash
brew tap vllm-project/vllm-metal
brew install vllm-project/vllm-metal/vllm-metal
```

Create a Python environment for the lab scripts and install their pip dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Configure Hugging Face authentication:

```bash
cp .env.example .env
# Edit .env and set HF_TOKEN to your own token.
```

`.env` and benchmark output in `.lab_markers/` are excluded from Git. Never commit or share the real token. If it has been exposed, revoke it and create a replacement in your Hugging Face settings.

## Run the lab

Run commands from the repository root, in order:

```bash
python env_verification.py
python 1.hf_baseline.py
python 2.vllm_inference.py
python 3.kv_cache_issue.py
python 4.paged_attention.py
python 5.api.server.py
python 6.multi_user_load.py
python 7.tuning.py
python 8.dashboard.py
```

Tasks 5–8 use the API server on port `8000`; Task 8 serves the dashboard on port `7860`. The vLLM tasks automatically use the Homebrew vLLM Metal Python environment when they cannot import vLLM from `.venv`.

The dashboard reads saved experiment output from `.lab_markers/`. Run Tasks 1, 2, 6, and 7 first for a populated comparison. Task 3 and Task 4 are simulations; their utilization numbers describe the supplied sample requests, not a general measured vLLM guarantee.

## GitHub Pages: static project page only

This repository contains a small static overview in [`docs/`](docs/), deployed by [`.github/workflows/pages.yml`](.github/workflows/pages.yml). GitHub Pages can publish that HTML, but it **cannot run Python, vLLM, the Gradio dashboard, or the inference API**. The interactive dashboard remains a local app and requires a running model server.

To enable deployment after pushing this repository to GitHub:

1. Open **Settings → Pages** and choose **GitHub Actions** as the source.
2. Push a change to `docs/` or the Pages workflow on `main`, or manually run **Deploy GitHub Pages** from the Actions tab.

The landing page links back to the repository and README when served from a standard `*.github.io` URL. For a custom Pages domain, replace those links with the repository's URL.

## Scripts

| File | Purpose |
| --- | --- |
| `env_verification.py` | Check prerequisites, fetch the model, and run a generation smoke test |
| `1.hf_baseline.py` | Measure single-request Transformers throughput |
| `2.vllm_inference.py` | Run offline vLLM inference and compare baseline results |
| `3.kv_cache_issue.py` | Simulate worst-case contiguous cache allocation |
| `4.paged_attention.py` | Simulate fixed-page cache allocation |
| `5.api.server.py` | Start the OpenAI-compatible vLLM API |
| `6.multi_user_load.py` | Measure concurrency, throughput, latency, and success |
| `7.tuning.py` | Compare selected context and sequence limits |
| `8.dashboard.py` | Serve the Gradio metrics dashboard |

## Troubleshooting

- **vLLM module missing in `.venv`:** expected for the Homebrew-managed Metal install. Run the scripts from the repository root; the vLLM tasks select the Homebrew runtime.
- **Model download/authentication fails:** check `HF_TOKEN` in your local `.env`, or try again after confirming the model is accessible to your account.
- **API server is unavailable:** run Task 5 first and check `.lab_markers/vllm_server.log`.
- **Port is already in use:** inspect the listener with `lsof -nP -iTCP:8000 -sTCP:LISTEN` or `lsof -nP -iTCP:7860 -sTCP:LISTEN`; stop only the process you intend to replace.
- **Memory pressure:** reduce `max_model_len` or `max_num_seqs` in the relevant task configuration.

