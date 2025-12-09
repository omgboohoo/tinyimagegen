# Tiny Stable Diffusion Image Generator

A lightweight, web-based interface for generating images using Stable Diffusion models. Supports both SD 1.5 and SDXL models with a modern, user-friendly Flask web interface.

## Features

- 🎨 **Multi-Model Support**: Automatically detects and supports both Stable Diffusion 1.5 and SDXL models
- 🖼️ **Real-time Generation**: Generate single or multiple images with streaming support
- ⚙️ **Advanced Controls**: Customize CFG scale, dimensions, inference steps, and sampling methods
- 🎲 **Seed Control**: Set custom seeds for reproducible results or use random seeds
- 💾 **Settings Management**: Save and load generation presets
- 🚀 **GPU Acceleration**: Automatic CUDA support with CPU fallback
- 📱 **Modern UI**: Clean, responsive web interface with dark theme

## Quick Start

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended) or CPU
- 8GB+ RAM (16GB+ recommended for SDXL models)

### Installation

1. Clone or download this repository

2. Run the setup script:
```bash
./run.sh
```

Or manually:
```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py
```

3. Open your browser and navigate to `http://localhost:5000`

## Model Setup

### Supported Model Formats

- `.safetensors` files (recommended)
- Models should be placed in the `models/` directory

### Recommended Models

Based on the included models, here are some excellent options:

#### SDXL Models (High Quality, Larger File Size)

1. **CyberRealistic XL v7.0** (`cyberrealisticXL_v70.safetensors`)
   - Best for: Cyberpunk, futuristic, sci-fi, realistic portraits
   - Size: ~6-7GB
   - Style: High-quality realistic with cyberpunk aesthetics

2. **EpicRealism XL v17 Crystal Clear** (`epicrealismXL_vxviiCrystalclear.safetensors`)
   - Best for: Ultra-realistic portraits, professional photography style
   - Size: ~6-7GB
   - Style: Photorealistic, crystal-clear details

3. **Juggernaut XL Ragnarok** (`juggernautXL_ragnarokBy.safetensors`)
   - Best for: Fantasy, epic scenes, dramatic compositions
   - Size: ~6-7GB
   - Style: Epic, cinematic, fantasy art

#### SD 1.5 Models (Faster, Smaller File Size)

1. **Realism by StableYogi SD15 v9** (`realismByStableYogi_sd15V9.safetensors`)
   - Best for: Realistic portraits, general purpose, faster generation
   - Size: ~2-4GB
   - Style: Photorealistic, versatile

### Where to Download Models

Popular model repositories:
- [Civitai](https://civitai.com/) - Largest collection of community models
- [Hugging Face](https://huggingface.co/models?pipeline_tag=text-to-image) - Official and community models
- [Stable Diffusion Models](https://stable-diffusion-art.com/models/) - Curated model list

### Model Installation

1. Download a `.safetensors` model file
2. Place it in the `models/` directory
3. Restart the application
4. The model will appear in the model selector dropdown

## Usage

### Basic Image Generation

1. Select a model from the dropdown
2. Enter your prompt in the text area
3. Adjust parameters (optional):
   - **CFG Scale**: Controls how closely the model follows your prompt (7-12 recommended)
   - **Width/Height**: Image dimensions (512x512 for SD 1.5, 1024x1024 for SDXL)
   - **Steps**: Number of inference steps (20-50 recommended)
   - **Sampling Method**: Choose from Euler A, Euler, DPM++ 2M Karras, DPM++ SDE Karras, Heun, or DDIM
4. Click "Generate Image"

### Advanced Features

- **Multiple Images**: Set "Number of Images" to generate multiple variations
- **Seed Control**: Enter a specific seed for reproducible results, or leave empty for random
- **Save Settings**: Save your favorite parameter combinations as presets
- **Stop Generation**: Cancel ongoing generation if needed

## API Endpoints

The application provides a REST API for programmatic access:

- `GET /` - Main web interface
- `GET /api/models` - List available models
- `POST /api/generate` - Generate image(s)
- `POST /api/stop-generation` - Stop active generation
- `POST /api/save-settings` - Save generation settings
- `GET /api/presets` - Get saved presets
- `POST /api/presets` - Save a new preset
- `GET /output/<filename>` - Download generated images

### Example API Usage

```bash
# Generate an image
curl -X POST http://localhost:5000/api/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a beautiful landscape",
    "model_path": "models/realismByStableYogi_sd15V9.safetensors",
    "cfg_scale": 7.5,
    "width": 512,
    "height": 512,
    "num_inference_steps": 20
  }'
```

## Configuration

### Port Configuration

To change the default port (5000), edit `app.py`:

```python
app.run(debug=True, host='0.0.0.0', port=YOUR_PORT)
```

### Memory Optimization

The app automatically enables:
- Attention slicing (reduces VRAM usage)
- Model CPU offloading (moves unused parts to CPU)
- Mixed precision (FP16 on GPU, FP32 on CPU)

## Directory Structure

```
tinyimagegen/
├── app.py                 # Main Flask application
├── run.sh                 # Setup and run script
├── requirements.txt       # Python dependencies
├── models/                # Place your .safetensors models here
├── output/                # Generated images are saved here
├── settings/              # Saved settings and presets
└── templates/
    └── index.html         # Web interface
```

## Troubleshooting

### Out of Memory Errors

- Use smaller image dimensions
- Reduce the number of inference steps
- Use SD 1.5 models instead of SDXL
- Close other GPU-intensive applications

### Model Not Loading

- Ensure the model file is in `.safetensors` format
- Check that the file is not corrupted
- Verify you have enough disk space and RAM
- Check console output for specific error messages

### Slow Generation

- Use SD 1.5 models for faster generation
- Reduce image dimensions
- Reduce inference steps
- Ensure CUDA is properly installed if using GPU

## Technical Details

- **Framework**: Flask 2.3+
- **ML Library**: Diffusers (Hugging Face)
- **PyTorch**: 2.0+
- **Supported Devices**: CUDA GPU, CPU
- **Model Formats**: SafeTensors

## License

This project is provided as-is for personal and educational use.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Acknowledgments

- Built with [Stable Diffusion](https://stability.ai/) by Stability AI
- Uses [Diffusers](https://github.com/huggingface/diffusers) library
- Model recommendations based on community favorites

