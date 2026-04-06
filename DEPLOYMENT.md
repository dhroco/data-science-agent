# Deployment Guide (Without Poetry)

This guide explains how to deploy the Data Science agent without using Poetry.

## Prerequisites

- Python 3.12 or higher
- Google Cloud SDK installed and configured
- Appropriate GCP permissions (Vertex AI, Storage, etc.)

## Quick Start

### 1. Set up the environment

Run the setup script to create a virtual environment and install dependencies:

```bash
python setup_venv.py
```

Or on Windows:
```cmd
python setup_venv.py
```

### 2. Build the wheel file

Before deploying, you need to build the agent wheel file:

```bash
python build_wheel.py
```

This will create a `data_science-0.1.0-py3-none-any.whl` file in the `deployment/` directory.

### 3. Deploy the agent

#### Option A: Using the convenience script

**Linux/Mac:**
```bash
chmod +x deploy.sh
./deploy.sh --create --project_id=incrementa --location=us-central1 --bucket=incrementa-adk-staging
```

**Windows:**
```cmd
deploy.bat --create --project_id=incrementa --location=us-central1 --bucket=incrementa-adk-staging
```

#### Option B: Manual activation

**Linux/Mac:**
```bash
source venv/bin/activate
python deployment/deploy.py --create --project_id=incrementa --location=us-central1 --bucket=incrementa-adk-staging
```

**Windows:**
```cmd
venv\Scripts\activate
python deployment\deploy.py --create --project_id=incrementa --location=us-central1 --bucket=incrementa-adk-staging
```

## Environment Variables

Make sure you have the following environment variables set (either in your shell or in a `.env` file):

- `GOOGLE_CLOUD_PROJECT` (or use `--project_id` flag)
- `GOOGLE_CLOUD_LOCATION` (or use `--location` flag)
- `GOOGLE_CLOUD_STORAGE_BUCKET` (or use `--bucket` flag)

Optional environment variables for agent configuration:
- `ROOT_AGENT_MODEL`
- `ANALYTICS_AGENT_MODEL`
- `BASELINE_NL2SQL_MODEL`
- `BIGQUERY_AGENT_MODEL`
- `BQML_AGENT_MODEL`
- `CHASE_NL2SQL_MODEL`
- `BQ_DATASET_ID`
- `BQ_DATA_PROJECT_ID`
- `BQ_COMPUTE_PROJECT_ID`
- `BQML_RAG_CORPUS_NAME`
- `CODE_INTERPRETER_EXTENSION_NAME`
- `NL2SQL_METHOD`

## Troubleshooting

### Virtual environment not found
Run `python setup_venv.py` to create and configure the virtual environment.

### Wheel file not found
Run `python build_wheel.py` to build the wheel file before deploying.

### Import errors
Make sure the virtual environment is activated and all dependencies are installed:
```bash
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

pip install -r requirements.txt
```

### Permission errors
Ensure your GCP credentials are properly configured:
```bash
gcloud auth application-default login
```

## Alternative: Using uv (if available)

If you have `uv` installed, you can also use it:

```bash
uv build --wheel --out-dir deployment
uv run python deployment/deploy.py --create --project_id=... --location=... --bucket=...
```

