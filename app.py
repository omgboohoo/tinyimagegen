#!/usr/bin/env python3
"""
Tiny Stable Diffusion 1.5 Image Generator - Web Interface
Flask-based web GUI for generating images with customizable parameters.
"""

import os
import sys
import json
import base64
import io
from pathlib import Path
from datetime import datetime
import torch
from diffusers import (
    StableDiffusionPipeline, 
    StableDiffusionXLPipeline,
    EulerAncestralDiscreteScheduler, 
    DPMSolverMultistepScheduler,
    DDIMScheduler,
    HeunDiscreteScheduler,
    EulerDiscreteScheduler
)

# Try to import DPMSolverSDEScheduler, fall back if not available
try:
    from diffusers import DPMSolverSDEScheduler
    SDE_AVAILABLE = True
except ImportError:
    SDE_AVAILABLE = False
    print("WARNING: DPMSolverSDEScheduler not available. Install torchsde for SDE support.")
from PIL import Image
import time
import random

from flask import Flask, render_template, request, jsonify, send_file, send_from_directory, Response, stream_template
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global variables for model management
pipeline = None
current_model = None
current_sampling_method = None
active_generations = set()
models_dir = Path("models")
output_dir = Path("output")
settings_dir = Path("settings")

def setup_directories():
    """Create necessary directories."""
    models_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    settings_dir.mkdir(exist_ok=True)

def get_file_size_mb(file_path):
    """Get file size in MB."""
    return file_path.stat().st_size / (1024 * 1024)

def detect_model_type(model_path):
    """Detect if a model is SD 1.5 or SDXL based on file size and name patterns."""
    file_size_mb = get_file_size_mb(model_path)
    filename = model_path.name.lower()
    
    # SDXL models are typically much larger (>4GB) and often contain 'xl' in filename
    if file_size_mb > 4000 or 'xl' in filename or 'sdxl' in filename:
        return 'sdxl'
    else:
        return 'sd15'

def find_safetensor_models():
    """Find all safetensor models in the models directory with type detection."""
    if not models_dir.exists():
        return []
    
    safetensor_files = list(models_dir.glob("*.safetensors"))
    model_info = []
    
    for model_file in safetensor_files:
        model_type = detect_model_type(model_file)
        file_size = get_file_size_mb(model_file)
        model_info.append({
            'file': model_file,
            'type': model_type,
            'size_mb': round(file_size, 1)
        })
    
    return model_info

def load_pipeline(model_path, sampling_method="DPM++ 2M Karras"):
    """Load the Stable Diffusion pipeline with GPU acceleration."""
    global pipeline, current_model, current_sampling_method
    
    # Check if we need to reload the model
    if pipeline is not None and current_model == str(model_path) and current_sampling_method == sampling_method:
        return pipeline
    
    print(f"Loading model from: {model_path}")
    print(f"Using sampling method: {sampling_method}")
    
    # Detect model type
    model_type = detect_model_type(Path(model_path))
    print(f"Detected model type: {model_type}")
    
    # Check if CUDA is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    try:
        # Load pipeline from safetensor file based on model type
        if model_type == 'sdxl':
            pipeline = StableDiffusionXLPipeline.from_single_file(
                str(model_path),
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                use_safetensors=True
            )
        else:
            pipeline = StableDiffusionPipeline.from_single_file(
                str(model_path),
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                use_safetensors=True
            )
        
        # Set the scheduler based on sampling method
        print(f"DEBUG: Setting scheduler for method: {sampling_method}")
        if sampling_method == "Euler A":
            pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(pipeline.scheduler.config)
            print("DEBUG: Set to EulerAncestralDiscreteScheduler")
        elif sampling_method == "Euler":
            pipeline.scheduler = EulerDiscreteScheduler.from_config(pipeline.scheduler.config)
            print("DEBUG: Set to EulerDiscreteScheduler")
        elif sampling_method == "DPM++ 2M Karras":
            pipeline.scheduler = DPMSolverMultistepScheduler.from_config(pipeline.scheduler.config)
            print("DEBUG: Set to DPMSolverMultistepScheduler")
        elif sampling_method == "DPM++ SDE Karras":
            if SDE_AVAILABLE:
                pipeline.scheduler = DPMSolverSDEScheduler.from_config(pipeline.scheduler.config)
                print("DEBUG: Set to DPMSolverSDEScheduler")
            else:
                print("DEBUG: SDE not available, falling back to DPM++ 2M Karras")
                pipeline.scheduler = DPMSolverMultistepScheduler.from_config(pipeline.scheduler.config)
                print("DEBUG: Set to DPMSolverMultistepScheduler (fallback)")
        elif sampling_method == "Heun":
            pipeline.scheduler = HeunDiscreteScheduler.from_config(pipeline.scheduler.config)
            print("DEBUG: Set to HeunDiscreteScheduler")
        elif sampling_method == "DDIM":
            pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
            print("DEBUG: Set to DDIMScheduler")
        else:
            print(f"DEBUG: Unknown sampling method: {sampling_method}, keeping default scheduler")
        
        # Move to GPU if available
        pipeline = pipeline.to(device)
        
        # Enable memory efficient attention if on GPU
        if device == "cuda":
            pipeline.enable_attention_slicing()
            pipeline.enable_model_cpu_offload()
        
        current_model = str(model_path)
        current_sampling_method = sampling_method
        
        return pipeline
    
    except Exception as e:
        print(f"Error loading model: {e}")
        raise e

def generate_image(pipeline, prompt, cfg_scale=7.5, width=512, height=512, num_inference_steps=20, seed=None, model_type='sd15'):
    """Generate image from prompt with customizable settings."""
    if seed is None:
        seed = random.randint(0, 2**32 - 1)
    
    print(f"Generating image for: '{prompt[:60]}{'...' if len(prompt) > 60 else ''}'")
    print(f"Settings: CFG={cfg_scale}, Size={width}x{height}, Steps={num_inference_steps}, Seed={seed}, Model={model_type}")
    
    try:
        # Time the image generation
        gen_start_time = time.time()
        
        with torch.autocast("cuda" if torch.cuda.is_available() else "cpu"):
            if model_type == 'sdxl':
                # SDXL uses different parameter names and defaults
                result = pipeline(
                    prompt=prompt,
                    width=width,
                    height=height,
                    guidance_scale=cfg_scale,
                    num_inference_steps=num_inference_steps,
                    generator=torch.Generator().manual_seed(seed)
                )
            else:
                # SD 1.5
                result = pipeline(
                    prompt=prompt,
                    width=width,
                    height=height,
                    guidance_scale=cfg_scale,
                    num_inference_steps=num_inference_steps,
                    generator=torch.Generator().manual_seed(seed)
                )
        
        gen_time = time.time() - gen_start_time
        print(f"Generation time: {gen_time:.1f}s")
        
        image = result.images[0]
        return image, seed, gen_time
        
    except Exception as e:
        print(f"Error generating image: {e}")
        raise e

@app.route('/')
def index():
    """Main page with the image generation interface."""
    models = find_safetensor_models()
    model_info = []
    
    for model in models:
        model_info.append({
            'name': model['file'].name,
            'path': str(model['file']),
            'size_mb': model['size_mb'],
            'type': model['type']
        })
    
    return render_template('index.html', models=model_info)

@app.route('/api/models')
def api_models():
    """API endpoint to get available models."""
    models = find_safetensor_models()
    model_info = []
    
    for model in models:
        model_info.append({
            'name': model['file'].name,
            'path': str(model['file']),
            'size_mb': model['size_mb'],
            'type': model['type']
        })
    
    return jsonify(model_info)

@app.route('/api/generate', methods=['POST'])
def api_generate():
    """API endpoint to generate images with streaming support."""
    try:
        data = request.get_json()
        
        # Extract parameters
        prompt = data.get('prompt', '').strip()
        model_path = data.get('model_path', '')
        sampling_method = data.get('sampling_method', 'DPM++ 2M Karras')
        cfg_scale = float(data.get('cfg_scale', 7.5))
        
        print(f"DEBUG: Received parameters - sampling_method: {sampling_method}, cfg_scale: {cfg_scale}")
        width = int(data.get('width', 512))
        height = int(data.get('height', 512))
        num_inference_steps = int(data.get('num_inference_steps', 20))
        seed = data.get('seed')
        num_images = int(data.get('num_images', 1))
        
        # Debug logging
        print(f"DEBUG: Received data: {data}")
        print(f"DEBUG: Model path: '{model_path}'")
        print(f"DEBUG: Prompt: '{prompt}'")
        
        if not prompt:
            return jsonify({'error': 'Prompt is required'}), 400
        
        if not model_path:
            return jsonify({'error': 'Model path is required'}), 400
        
        model_path_obj = Path(model_path)
        if not model_path_obj.exists():
            return jsonify({'error': f'Model file not found: {model_path}'}), 400
        
        # Detect model type
        model_type = detect_model_type(Path(model_path))
        
        # Load pipeline if needed
        try:
            print(f"DEBUG: Loading pipeline with sampling method: {sampling_method}")
            pipeline = load_pipeline(model_path, sampling_method)
            print(f"DEBUG: Pipeline loaded successfully with scheduler: {type(pipeline.scheduler).__name__}")
        except Exception as e:
            print(f"DEBUG: Error loading pipeline: {e}")
            return jsonify({'error': f'Failed to load model: {str(e)}'}), 500
        
        # For single image, return immediately
        if num_images == 1:
            try:
                image, used_seed, gen_time = generate_image(
                    pipeline, prompt, cfg_scale, width, height, 
                    num_inference_steps, seed, model_type
                )
                
                # Convert image to base64 for web display
                img_buffer = io.BytesIO()
                image.save(img_buffer, format='PNG')
                img_str = base64.b64encode(img_buffer.getvalue()).decode()
                
                # Save image to file
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                safe_prompt = "".join(c for c in prompt[:30] if c.isalnum() or c in (' ', '-', '_')).rstrip()
                safe_prompt = safe_prompt.replace(' ', '_')
                filename = f"{timestamp}_{safe_prompt}.png"
                output_path = output_dir / filename
                image.save(output_path)
                
                return jsonify({
                    'success': True,
                    'image': {
                        'image_base64': img_str,
                        'filename': filename,
                        'seed': used_seed,
                        'generation_time': round(gen_time, 1),
                        'image_number': 1,
                        'total_images': 1,
                        'settings': {
                            'cfg_scale': cfg_scale,
                            'width': width,
                            'height': height,
                            'num_inference_steps': num_inference_steps,
                            'sampling_method': sampling_method
                        }
                    },
                    'total_time': round(gen_time, 1)
                })
                
            except Exception as e:
                return jsonify({'error': f'Failed to generate image: {str(e)}'}), 500
        
        # For multiple images, use streaming
        return Response(stream_with_template(prompt, model_path, sampling_method, cfg_scale, 
                                           width, height, num_inference_steps, seed, num_images, pipeline, model_type),
                       mimetype='text/plain')
        
    except Exception as e:
        return jsonify({'error': f'Unexpected error: {str(e)}'}), 500

def stream_with_template(prompt, model_path, sampling_method, cfg_scale, width, height, 
                        num_inference_steps, seed, num_images, pipeline, model_type):
    """Stream images as they are generated."""
    total_time = 0
    generation_id = id(prompt)  # Simple ID based on prompt
    
    # Add to active generations
    active_generations.add(generation_id)
    
    try:
        for i in range(num_images):
            # Check if generation was stopped
            if generation_id not in active_generations:
                yield f"data: {json.dumps({'stopped': True})}\n\n"
                return
                
            try:
                image, used_seed, gen_time = generate_image(
                    pipeline, prompt, cfg_scale, width, height, 
                    num_inference_steps, seed, model_type
                    )
                
                # Convert image to base64 for web display
                img_buffer = io.BytesIO()
                image.save(img_buffer, format='PNG')
                img_str = base64.b64encode(img_buffer.getvalue()).decode()
                
                # Save image to file
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                safe_prompt = "".join(c for c in prompt[:30] if c.isalnum() or c in (' ', '-', '_')).rstrip()
                safe_prompt = safe_prompt.replace(' ', '_')
                filename = f"{timestamp}_{safe_prompt}_{i+1:03d}.png"
                output_path = output_dir / filename
                image.save(output_path)
                
                total_time += gen_time
                
                # Create image data
                image_data = {
                    'image_base64': img_str,
                    'filename': filename,
                    'seed': used_seed,
                    'generation_time': round(gen_time, 1),
                    'image_number': i + 1,
                    'total_images': num_images,
                    'settings': {
                        'cfg_scale': cfg_scale,
                        'width': width,
                        'height': height,
                        'num_inference_steps': num_inference_steps,
                        'sampling_method': sampling_method
                    }
                }
                
                # Send image data as JSON
                yield f"data: {json.dumps(image_data)}\n\n"
                
            except Exception as e:
                error_data = {'error': f'Failed to generate image {i+1}: {str(e)}'}
                yield f"data: {json.dumps(error_data)}\n\n"
                break
        
        # Send completion signal
        completion_data = {'complete': True, 'total_time': round(total_time, 1)}
        yield f"data: {json.dumps(completion_data)}\n\n"
        
    finally:
        # Remove from active generations
        active_generations.discard(generation_id)

@app.route('/api/stop-generation', methods=['POST'])
def api_stop_generation():
    """API endpoint to stop active generation."""
    try:
        data = request.get_json()
        prompt = data.get('prompt', '')
        generation_id = id(prompt)
        
        # Remove from active generations
        active_generations.discard(generation_id)
        
        return jsonify({'success': True, 'message': 'Generation stopped'})
    except Exception as e:
        return jsonify({'error': f'Failed to stop generation: {str(e)}'}), 500

@app.route('/api/save-settings', methods=['POST'])
def api_save_settings():
    """API endpoint to save settings to settings folder."""
    try:
        data = request.get_json()
        filename = data.get('filename')
        settings = data.get('settings')
        
        if not filename or not settings:
            return jsonify({'error': 'Filename and settings are required'}), 400
        
        # Save settings file
        settings_file = settings_dir / filename
        with open(settings_file, 'w') as f:
            json.dump(settings, f, indent=2)
        
        return jsonify({'success': True, 'message': f'Settings saved as {filename}'})
        
    except Exception as e:
        return jsonify({'error': f'Failed to save settings: {str(e)}'}), 500

@app.route('/api/presets', methods=['GET', 'POST'])
def api_presets():
    """API endpoint to manage presets."""
    presets_file = Path('presets.json')
    
    if request.method == 'GET':
        if presets_file.exists():
            with open(presets_file, 'r') as f:
                presets = json.load(f)
        else:
            presets = {}
        return jsonify(presets)
    
    elif request.method == 'POST':
        data = request.get_json()
        preset_name = data.get('name')
        preset_data = data.get('data')
        
        if not preset_name or not preset_data:
            return jsonify({'error': 'Preset name and data are required'}), 400
        
        # Load existing presets
        if presets_file.exists():
            with open(presets_file, 'r') as f:
                presets = json.load(f)
        else:
            presets = {}
        
        # Save new preset
        presets[preset_name] = preset_data
        
        with open(presets_file, 'w') as f:
            json.dump(presets, f, indent=2)
        
        return jsonify({'success': True})

@app.route('/output/<filename>')
def serve_image(filename):
    """Serve generated images."""
    return send_from_directory(output_dir, filename)

if __name__ == '__main__':
    setup_directories()
    print("🚀 Starting Tiny Stable Diffusion Web Interface...")
    print("📱 Open your browser and go to: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
