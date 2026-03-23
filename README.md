# CoT-Guided Video Generation (Wan2.1)

This repo contains a research pipeline for CoT-guided video generation with Wan2.1, including:

- Phase 1: CoT planning and baseline/VChain experiments
- Phase 2: training-free acceleration experiments (attention pruning)

`CLAUDE.md` and `experiment_plan.md` describe the current research direction and milestones.

## 1) Requirements

- Python 3.11
- NVIDIA GPU + CUDA-compatible PyTorch
- Windows or Linux (Linux recommended for server runs)
- API keys:
  - `GEMINI_API_KEY`
  - `HF_TOKEN`

## 2) Local Setup

```bash
# from repo root
python -m venv venv

# Windows PowerShell
venv\Scripts\Activate.ps1

# Linux/macOS
source venv/bin/activate
```

Install PyTorch first (pick the right CUDA build for your machine), then install project deps:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Create `.env` in repo root:

```env
GEMINI_API_KEY=your_key_here
HF_TOKEN=your_hf_token_here
```

## 3) Quick Start

### Stage A (visual thoughts)
```bash
python scripts/run_vchain_plan.py "A rock and a feather are dropped from the same height" --name rock_feather
```

### Full case pipeline (A -> encode -> B/C)
```bash
python scripts/run_full_case.py rock_feather "A rock and a feather are dropped from the same height" --smoke
```

### Batch runner
```bash
python scripts/run_batch_full.py --smoke
```

### Phase 2 smoke test
```bash
python scripts/smoke_test_phase2.py
```

## 4) Git / Repo Hygiene

This repo is configured to avoid committing generated artifacts:

- `outputs/` is ignored
- large media/checkpoints (`*.mp4`, `*.pt`, `*.safetensors`, etc.) are ignored
- local env and caches are ignored

Before pushing:

```bash
git status
```

You should only see source/docs/config changes, not generated experiment files.

## 5) Upload to GitHub and Continue on Server

### On your local machine
```bash
git init
git add .
git commit -m "Initial project import"
git remote add origin <your-github-repo-url>
git push -u origin main
```

### On server
```bash
git clone <your-github-repo-url>
cd <repo-name>
python3.11 -m venv venv
source venv/bin/activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Create `.env` on server with the same keys, then run scripts as usual.

## 6) Working with Claude Code Across Machines

- Keep these files committed and up to date:
  - `CLAUDE.md`
  - `experiment_plan.md`
  - `docs/knowledge_base.md`
- Keep generated outputs out of Git (already handled by `.gitignore`).
- Pull latest changes on server before new experiment runs:

```bash
git pull
```

