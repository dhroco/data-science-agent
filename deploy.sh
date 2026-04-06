#!/bin/bash
# Script to deploy the agent (Linux/Mac)
# This script activates the venv and runs deploy.py

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Check if venv exists
if [ ! -f "venv/bin/activate" ]; then
    echo "Virtual environment not found. Running setup..."
    python3 setup_venv.py
    if [ $? -ne 0 ]; then
        echo "Setup failed. Please run setup_venv.py manually."
        exit 1
    fi
fi

# Activate venv and run deploy.py
source venv/bin/activate
python deployment/deploy.py "$@"

