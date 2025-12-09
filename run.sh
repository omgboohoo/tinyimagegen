#!/bin/bash

# Tiny Stable Diffusion Image Generator - Run Script
# This script sets up the virtual environment and runs the Flask app

set -e  # Exit on error

# Get the directory where the script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

echo "🔧 Setting up virtual environment..."

# Check if venv exists, create if not
if [ ! -d "venv" ]; then
    echo "📦 Creating new virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "✅ Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip --quiet

# Install/update requirements
echo "📥 Installing dependencies..."
pip install -r requirements.txt --quiet

echo ""
echo "🚀 Starting Tiny Stable Diffusion Web Interface..."
echo "📱 Open your browser and go to: http://localhost:5000"
echo ""

# Run the Flask app
python app.py

