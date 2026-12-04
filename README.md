# mocodigi

Experimental project for trying large language models on transcription of biological museum specimen labels, mainly herbarium sheets photographed from one or more angles. It is not in production. There is no stable API, deployment, or guaranteed output schema. Scripts, prompts, and schemas change between trials.

The current path is a settings-driven pipeline under `app/pipeline`. It downloads specimen images from FinBIF, uploads them to Google Cloud Storage, and sends them to Vertex Gemini batch jobs for transcription. Optional later steps turn transcripts into structured fields and write review reports. Step contracts, settings, and commands are in [PIPELINE.md](PIPELINE.md).

Run artifacts go to `app/output/pipeline_runs/<run_id>/` and are not committed. Pipeline settings live in `app/pipeline/settings/` and are not committed either.

## Layout

- `app/pipeline/` — current pipeline (download, upload, transcribe, monitor, report, optional structuring)
- `app/pipeline/schemas/` — JSON schemas for trials that ask the model for structured fields
- `app/utils/` — shared helpers (Gemini, images, caching)
- `app/scripts/` — earlier one-off experiments (consolidation, alignment, Darwin Core, comparisons). Not the current path.
- `app/database/` — earlier locality-name experiments. Postgres is commented out in `docker-compose.yml` and is not part of the current pipeline.

## Setup

Prerequisites: Docker, Docker Compose, and Google Cloud application-default credentials for Vertex AI.

When using a separate gcloud config:

```bash
CLOUDSDK_CONFIG=~/.config/gcloud-work gcloud auth application-default login
```

1. Copy `.env.example` to `.env` and fill in the Google Cloud project, location, credential path, and FinBIF token.
2. Edit `app/pipeline/settings/pipeline_settings.json` and the step settings you need. See [PIPELINE.md](PIPELINE.md).
3. Start the container:

```bash
docker compose up --build
```

The container stays up with the `app/` directory mounted at `/app`. Run a step inside it, for example:

```bash
docker compose exec python-scripts python3 pipeline/download_images.py
```

Batch jobs can be canceled in the [Vertex AI batch predictions console](https://console.cloud.google.com/vertex-ai/batch-predictions).
