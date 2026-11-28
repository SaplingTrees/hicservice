#!/bin/bash

set -e

echo "Installing Python dependencies..."
python -m pip install -r requirements.txt

echo "Installing Playwright Chromium..."
python -m playwright install chromium

echo "Setup complete!"
