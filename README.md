# ai-testgen

Short GitHub name for: **AI-powered test case & test description generation** from user stories (Python, Flask, T5-family seq2seq, Qwen instruct, HTML/CSS).

- **Backends:** default `google/flan-t5-small` and `Qwen/Qwen2.5-0.5B-Instruct`. Point env vars at **your fine-tuned** Hugging Face hub ids or **local directories** after training.
- **Stack:** Flask API + single-page UI, synchronous generation (first load downloads weights).

## Setup

```bash
git clone https://github.com/YOUR_USER/ai-testgen.git
cd ai-testgen
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

## Environment

| Variable | Purpose |
|----------|---------|
| `T5_MODEL_ID` | Hub id or path for T5/Flan-style **seq2seq** checkpoint |
| `QWEN_MODEL_ID` | Hub id or path for Qwen **causal** instruct checkpoint |
| `GENERATION_DEVICE` | `-1` CPU, `0` first GPU |
| `MAX_NEW_TOKENS_T5` / `MAX_NEW_TOKENS_QWEN` | Optional caps |

## API

`POST /api/generate` — JSON `{ "story": "...", "engine": "t5" | "qwen" }`  
Returns `{ "test_cases": [...], "test_descriptions": [...], "raw": "...", "engine": "..." }`.

## Fine-tuned models

Train T5/Flan and Qwen on (story → structured test) pairs, export checkpoints, then set `T5_MODEL_ID` / `QWEN_MODEL_ID` to those paths or private hub repos. The UI prompt enforces a simple `TEST_CASE_START` / `DESCRIPTION_START` layout so parsers keep working.

## Notes

Generation quality depends on base model size and tuning. CPU is slow; use GPU for iterative work.
