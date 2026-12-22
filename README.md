<h1 align="center">⚡ vLLM Explained Lab</h1>

<p align="center">
  <b>Eight small scripts that show why vLLM can serve more people from the same memory, from a plain Hugging Face baseline to a tuned API server with a live dashboard.</b>
</p>

<p align="center">
  <a href="#run-the-lab"><b>Run the lab</b></a> ·
  <a href="#the-idea-in-one-result">The idea</a> ·
  <a href="#scripts">Scripts</a> ·
  <a href="#platform-and-prerequisites">Prerequisites</a> ·
  <a href="#troubleshooting">Troubleshooting</a>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white">
  <img alt="vLLM" src="https://img.shields.io/badge/vLLM-Metal-30A2FF">
  <img alt="Hugging Face" src="https://img.shields.io/badge/Hugging_Face-SmolLM--135M-FFD21E?logo=huggingface&logoColor=black">
  <img alt="Gradio" src="https://img.shields.io/badge/Gradio-dashboard-F97316?logo=gradio&logoColor=white">
  <img alt="Apple Silicon" src="https://img.shields.io/badge/Apple_Silicon-000000?logo=apple&logoColor=white">
</p>

<p align="center">
  <img src="docs/media/paged_attention.gif" width="820" alt="Terminal output of 4.paged_attention.py comparing contiguous and paged KV-cache allocation">
  <br><sub>Real output of <code>4.paged_attention.py</code>: 16-token pages use 95.4% of the memory they reserve, against 20.3% for worst-case reservation.</sub>
</p>

---

## The idea in one result

An LLM server keeps a memory cache for every request. A simple server reserves the maximum size each time, even for a short question. vLLM hands out small pages as they're needed.

For the lab's five sample requests (23 to 256 tokens, 512 maximum):

| | Reserve the maximum | 16-token pages |
|---|---:|---:|
| Memory slots reserved | 2,560 | 544 |
| Actually used | 20.3% | 95.4% |
| Requests that fit in 10,000 slots | 19 | 92 |

These numbers come from the simulations in `3.kv_cache_issue.py` and `4.paged_attention.py`. They explain the idea; they aren't a speed benchmark. Scripts 1, 2, 6 and 7 measure real throughput on your own machine.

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

## The simulations

### Where the memory goes

<img src="docs/media/kv_cache_issue.gif" width="820" alt="Terminal output of 3.kv_cache_issue.py showing memory wasted by worst-case reservation">

`3.kv_cache_issue.py` reserves the maximum 512 tokens for each of five sample requests and shows how much of that reservation is never used.

### How paging fixes it

`4.paged_attention.py` hands out 16-token pages only as each request needs them, then compares memory use and how many requests fit in the same space.

---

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

## Dashboard runs locally

The Gradio dashboard is intended to run on the same machine as the lab. It reads benchmark results from the local `.lab_markers/` directory and live metrics from the local vLLM API server. A static host such as GitHub Pages cannot run the dashboard or access those local files and services, so this project does not deploy the dashboard.

Start the API server and run the benchmark tasks locally before launching `python 8.dashboard.py`. Hosting the dashboard elsewhere would also require hosting and securing the inference API and making the benchmark data available there.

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

