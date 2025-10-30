# SD-RLHF: Modular Stable Diffusion with RLHF

An end-to-end, modular system that pairs Stable Diffusion generation with reinforcement learning from human feedback. The monorepo hosts the FastAPI backend, Celery GPU worker, training pipelines, and a Next.js frontend that collects human preferences to continuously improve image quality.

## Features
- 🔌 **API-first backend**: FastAPI service with PostgreSQL persistence and Celery task dispatch.
- 🧠 **Reward-learning loop**: CLIP-based reward model trained with Bradley–Terry loss, plus reward-weighted LoRA fine-tuning.
- 🖼️ **Responsive UI**: Next.js + Tailwind + shadcn/ui single-page app for prompt submission and preference capture.
- 🧱 **Reusable core**: Shared configuration, logging, database, and utility modules consumable by any Python service.
- 🐳 **Containerised**: One-command startup via `docker compose up` (API, worker, frontend, Redis, Postgres, Nginx static server).
- 🧪 **Tested**: Pytest suite covering utilities, dataset construction, and API workflow with mocked diffusion jobs.

## Repository Layout
```
sd-rlhf/
├── api/           # FastAPI application (models, schemas, routes, Celery client)
├── core/          # Shared Python utilities (config, logging, DB, paths, helpers)
├── data/          # Runtime artefacts (images/, ckpts/, lora/)
├── frontend/      # Next.js 14 app router UI with Tailwind + shadcn/ui
├── infra/         # Dockerfiles, docker-compose, nginx config, helper scripts
├── training/      # Reward model + LoRA training code and dataset tooling
├── worker/        # Celery GPU worker, diffusion pipeline, reward scorer
├── tests/         # Pytest-based unit + integration tests
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Quick Start
1. **Prerequisites**
   - Docker 24+
   - NVIDIA Container Toolkit (for GPU access)
   - 1× GPU with ≥12 GB VRAM recommended

2. **Environment**
   ```bash
   cp .env.example .env
   # Adjust MODEL_ID, DEVICE, or other settings if needed
   ```

3. **Launch the stack**
   ```bash
   docker compose up --build
   ```
   Services:
   - API: http://localhost:8000
   - Frontend: http://localhost:3000
   - Static images: http://localhost:8080/images/

4. **Workflow**
   - Open the frontend, enter a prompt, and generate 4 candidates.
   - Click your favourite image to submit feedback.
   - Preferences persist in Postgres; reward model + LoRA scripts can be scheduled offline or via CI.

## Training Pipelines

### Reward Model
```bash
python -m training.train_reward \
  --batch-size 32 \
  --epochs 5 \
  --lr 2e-5 \
  --device cuda
```
- Loads preferences from the database by default (use `--input-json` for exports).
- Saves checkpoints to `${REWARD_CKPT_PATH}` (`/workspace/data/ckpts/reward.pt` by default).

### LoRA Fine-tuning
```bash
python -m training.train_lora \
  --epochs 1 \
  --batch-size 1 \
  --lr 1e-4 \
  --device cuda
```
- Consumes the latest reward checkpoint for reward-weighted sampling.
- Exports LoRA weights under `${LORA_DIR}` (`/workspace/data/ckpts/lora`).
- Worker auto-loads LoRA weights on startup if available.

## Testing

Run the pytest suite locally:
```bash
cd sd-rlhf
pytest
```
> **Note:** `pytest` was not available in the authoring environment, so the command could not be executed here. Install it via `pip install -r requirements.txt` before running.

## Frontend Development
```bash
cd frontend
npm install
npm run dev
```
Environment variables:
- `NEXT_PUBLIC_API_URL` – URL of the FastAPI service (defaults to `http://localhost:8000`).
- `NEXT_PUBLIC_STATIC_PREFIX` – Base URL where generated images are served (`http://localhost:8080`).

## Extending the System
- **Multi-modal reuse**: `core/` modules are free of diffusion-specific logic and can power text or audio projects.
- **Model variants**: Swap `MODEL_ID` in `.env` to experiment with alternate Stable Diffusion checkpoints.
- **Preference ingestion**: Use `training.dataset.export_preferences_to_json` for data exports or offline analytics.
- **Scheduling**: Wire `training/train_reward.py` and `training/train_lora.py` into Airflow, Argo, or Celery beat.

## Troubleshooting
- Ensure NVIDIA drivers match the CUDA version (`12.x`) used by the containers.
- If Celery tasks hang, confirm Redis connectivity and that the worker container has GPU access (`docker ps --format` + `nvidia-smi` inside container).
- To reset state, stop the stack, delete `data/` and the `dbdata` Docker volume, then rebuild.

## License
MIT-style licensing applies to original code. Dependencies retain their respective licenses.
