# Product Requirements Document (PRD)
## Tiny Stable Diffusion Image Generator

**Version:** 1.0  
**Date:** 2024  
**Status:** Production

---

## 1. Executive Summary

### 1.1 Product Overview
Tiny Stable Diffusion Image Generator is a lightweight, web-based application that provides an intuitive interface for generating high-quality images using Stable Diffusion models. The application supports both SD 1.5 and SDXL architectures, offering users flexibility in model selection based on their quality and speed requirements.

### 1.2 Problem Statement
Users need an easy-to-use, local solution for generating images with Stable Diffusion models without requiring extensive technical knowledge or complex setup procedures. Existing solutions are often too complex, require command-line expertise, or lack user-friendly interfaces.

### 1.3 Solution
A Flask-based web application that automatically detects and supports multiple model types, provides real-time image generation with streaming support, and offers an intuitive web interface accessible from any browser.

---

## 2. Product Goals

### 2.1 Primary Goals
- Provide seamless image generation experience for both technical and non-technical users
- Support multiple Stable Diffusion model formats and architectures
- Enable real-time image generation with progress feedback
- Offer flexible parameter customization for advanced users

### 2.2 Success Metrics
- User can generate an image within 5 minutes of first launch
- Support for both SD 1.5 and SDXL models with automatic detection
- Generation time under 30 seconds for SD 1.5 models (GPU)
- Generation time under 60 seconds for SDXL models (GPU)
- Zero configuration required for basic usage

---

## 3. User Personas

### 3.1 Primary Persona: Creative Professional
- **Name:** Alex, Digital Artist
- **Needs:** Quick image generation for projects, multiple variations, style consistency
- **Pain Points:** Complex setup, slow iteration, lack of visual feedback
- **Goals:** Generate high-quality images quickly with minimal setup

### 3.2 Secondary Persona: Hobbyist
- **Name:** Sam, AI Enthusiast
- **Needs:** Experimentation with different models, parameter tuning, learning
- **Pain Points:** Technical complexity, model management
- **Goals:** Easy model switching, parameter exploration, reproducible results

---

## 4. Features & Requirements

### 4.1 Core Features

#### 4.1.1 Model Management
- **Requirement:** Automatic detection of SD 1.5 and SDXL models
- **Implementation:** File size and filename pattern detection
- **Acceptance Criteria:**
  - Models placed in `models/` directory are automatically detected
  - Model type (SD 1.5 vs SDXL) is correctly identified
  - Model information (name, size, type) displayed in UI

#### 4.1.2 Image Generation
- **Requirement:** Generate images from text prompts
- **Implementation:** Diffusers pipeline with GPU/CPU support
- **Acceptance Criteria:**
  - Single image generation works for both model types
  - Multiple image generation with streaming support
  - Images saved to `output/` directory with timestamps
  - Base64 encoding for web display

#### 4.1.3 Parameter Controls
- **Requirement:** Customizable generation parameters
- **Parameters:**
  - Prompt (required)
  - Model selection (required)
  - CFG Scale (default: 7.5, range: 1-20)
  - Width/Height (default: 512x512 for SD 1.5, 1024x1024 for SDXL)
  - Inference Steps (default: 20, range: 1-100)
  - Sampling Method (Euler A, Euler, DPM++ 2M Karras, DPM++ SDE Karras, Heun, DDIM)
  - Seed (optional, random if not provided)
  - Number of Images (default: 1, range: 1-10)

#### 4.1.4 Web Interface
- **Requirement:** Modern, responsive web UI
- **Features:**
  - Dark theme design
  - Real-time image display
  - Parameter controls with live updates
  - Model selector dropdown
  - Generation progress indicators
  - Stop generation button
  - Settings save/load functionality

### 4.2 Advanced Features

#### 4.2.1 Settings Management
- **Requirement:** Save and load generation presets
- **Implementation:** JSON-based preset storage
- **Storage:** `settings/` directory and `presets.json` file

#### 4.2.2 Streaming Generation
- **Requirement:** Real-time image streaming for multiple generations
- **Implementation:** Server-Sent Events (SSE) for progressive updates
- **Use Case:** Generate multiple variations without waiting for all to complete

#### 4.2.3 Memory Optimization
- **Requirement:** Efficient GPU/CPU memory usage
- **Implementation:**
  - Attention slicing
  - Model CPU offloading
  - Mixed precision (FP16 on GPU, FP32 on CPU)

---

## 5. Technical Architecture

### 5.1 Technology Stack

#### Backend
- **Framework:** Flask 2.3+
- **ML Library:** Diffusers (Hugging Face) 0.24+
- **Deep Learning:** PyTorch 2.0+
- **Image Processing:** Pillow 9.0+

#### Frontend
- **Framework:** Vanilla JavaScript
- **Styling:** CSS3 with modern features
- **Communication:** REST API + Server-Sent Events

#### Infrastructure
- **Python:** 3.8+
- **Virtual Environment:** venv
- **Package Management:** pip

### 5.2 System Architecture

```
┌─────────────┐
│   Browser   │
│  (Client)   │
└──────┬──────┘
       │ HTTP/SSE
       │
┌──────▼──────────┐
│   Flask App     │
│  (app.py)       │
└──────┬──────────┘
       │
┌──────▼──────────┐
│  Diffusers      │
│  Pipeline       │
└──────┬──────────┘
       │
┌──────▼──────────┐
│  PyTorch/CUDA   │
│  (GPU/CPU)      │
└─────────────────┘
```

### 5.3 Data Flow

1. User enters prompt and parameters in web UI
2. Frontend sends POST request to `/api/generate`
3. Backend loads model (if not already loaded)
4. Pipeline generates image(s)
5. Images encoded to base64 and returned via JSON or SSE
6. Images saved to `output/` directory
7. Frontend displays images in real-time

### 5.4 Model Detection Logic

```python
def detect_model_type(model_path):
    file_size_mb = get_file_size_mb(model_path)
    filename = model_path.name.lower()
    
    if file_size_mb > 4000 or 'xl' in filename or 'sdxl' in filename:
        return 'sdxl'
    else:
        return 'sd15'
```

---

## 6. API Specification

### 6.1 Endpoints

#### GET `/`
- **Description:** Main web interface
- **Response:** HTML page

#### GET `/api/models`
- **Description:** List available models
- **Response:**
```json
[
  {
    "name": "model.safetensors",
    "path": "models/model.safetensors",
    "size_mb": 2048.5,
    "type": "sd15"
  }
]
```

#### POST `/api/generate`
- **Description:** Generate image(s)
- **Request Body:**
```json
{
  "prompt": "a beautiful landscape",
  "model_path": "models/model.safetensors",
  "sampling_method": "DPM++ 2M Karras",
  "cfg_scale": 7.5,
  "width": 512,
  "height": 512,
  "num_inference_steps": 20,
  "seed": 12345,
  "num_images": 1
}
```
- **Response (Single Image):**
```json
{
  "success": true,
  "image": {
    "image_base64": "...",
    "filename": "20240101_120000_landscape.png",
    "seed": 12345,
    "generation_time": 12.5,
    "settings": {...}
  }
}
```
- **Response (Multiple Images):** Server-Sent Events stream

#### POST `/api/stop-generation`
- **Description:** Stop active generation
- **Request Body:**
```json
{
  "prompt": "a beautiful landscape"
}
```

#### POST `/api/save-settings`
- **Description:** Save generation settings
- **Request Body:**
```json
{
  "filename": "my_preset.json",
  "settings": {...}
}
```

#### GET `/api/presets`
- **Description:** Get saved presets
- **Response:**
```json
{
  "preset_name": {...}
}
```

#### POST `/api/presets`
- **Description:** Save a new preset
- **Request Body:**
```json
{
  "name": "preset_name",
  "data": {...}
}
```

#### GET `/output/<filename>`
- **Description:** Download generated image
- **Response:** Image file

---

## 7. Model Recommendations

### 7.1 SDXL Models (High Quality)

#### CyberRealistic XL v7.0
- **File:** `cyberrealisticXL_v70.safetensors`
- **Best For:** Cyberpunk, futuristic, sci-fi, realistic portraits
- **Size:** ~6-7GB
- **Style:** High-quality realistic with cyberpunk aesthetics
- **Use Cases:** Character portraits, futuristic scenes, tech aesthetics

#### EpicRealism XL v17 Crystal Clear
- **File:** `epicrealismXL_vxviiCrystalclear.safetensors`
- **Best For:** Ultra-realistic portraits, professional photography
- **Size:** ~6-7GB
- **Style:** Photorealistic, crystal-clear details
- **Use Cases:** Portrait photography, product shots, realistic scenes

#### Juggernaut XL Ragnarok
- **File:** `juggernautXL_ragnarokBy.safetensors`
- **Best For:** Fantasy, epic scenes, dramatic compositions
- **Size:** ~6-7GB
- **Style:** Epic, cinematic, fantasy art
- **Use Cases:** Fantasy art, dramatic landscapes, epic compositions

### 7.2 SD 1.5 Models (Faster Generation)

#### Realism by StableYogi SD15 v9
- **File:** `realismByStableYogi_sd15V9.safetensors`
- **Best For:** Realistic portraits, general purpose, faster generation
- **Size:** ~2-4GB
- **Style:** Photorealistic, versatile
- **Use Cases:** Quick iterations, general purpose, lower VRAM usage

### 7.3 Model Selection Guidelines

**Choose SDXL when:**
- You need highest quality output
- You have 8GB+ VRAM
- Generation speed is not critical
- You want 1024x1024+ resolution

**Choose SD 1.5 when:**
- You need faster generation
- You have limited VRAM (<8GB)
- You're doing rapid iterations
- 512x512 resolution is sufficient

---

## 8. User Experience Flow

### 8.1 First-Time User Flow

1. User runs `./run.sh`
2. Virtual environment created and dependencies installed
3. Browser opens to `http://localhost:5000`
4. User sees model selector (empty if no models)
5. User places model in `models/` directory
6. User refreshes page, model appears in selector
7. User enters prompt and clicks "Generate"
8. Image appears in real-time

### 8.2 Regular User Flow

1. User runs `./run.sh`
2. App loads with previously used model (if available)
3. User selects model and enters prompt
4. User adjusts parameters as needed
5. User generates image(s)
6. User saves settings if desired
7. User downloads or views generated images

---

## 9. Performance Requirements

### 9.1 Generation Speed
- **SD 1.5 (GPU):** <30 seconds for 512x512, 20 steps
- **SDXL (GPU):** <60 seconds for 1024x1024, 20 steps
- **SD 1.5 (CPU):** <5 minutes for 512x512, 20 steps
- **SDXL (CPU):** <10 minutes for 1024x1024, 20 steps

### 9.2 Memory Requirements
- **SD 1.5:** 4-6GB VRAM minimum
- **SDXL:** 8-12GB VRAM minimum
- **CPU Mode:** 16GB+ RAM recommended

### 9.3 Model Loading
- **First Load:** <60 seconds
- **Subsequent Loads:** <10 seconds (if same model)

---

## 10. Security Considerations

### 10.1 Current Implementation
- Local-only access (host: 0.0.0.0, port: 5000)
- No authentication required
- File upload validation (secure_filename)
- Max file size limits (16MB)

### 10.2 Recommendations for Production
- Add authentication if exposed to network
- Implement rate limiting
- Add input sanitization for prompts
- Consider HTTPS for remote access
- Implement request logging

---

## 11. Future Enhancements

### 11.1 Short-Term (v1.1)
- Image-to-image generation
- Inpainting support
- Negative prompt support
- Batch processing from file
- Model preview thumbnails

### 11.2 Medium-Term (v1.2)
- ControlNet integration
- LoRA model support
- Style transfer
- Image upscaling
- History/gallery view

### 11.3 Long-Term (v2.0)
- Multi-user support
- Cloud model storage
- API key authentication
- Webhook notifications
- Docker containerization

---

## 12. Testing Requirements

### 12.1 Unit Tests
- Model detection logic
- Parameter validation
- File I/O operations
- Directory creation

### 12.2 Integration Tests
- API endpoint functionality
- Model loading and switching
- Image generation pipeline
- Settings save/load

### 12.3 User Acceptance Tests
- First-time setup flow
- Image generation workflow
- Multiple model support
- Error handling and recovery

---

## 13. Deployment

### 13.1 Local Deployment
- Run `./run.sh` script
- Access via `http://localhost:5000`
- No additional configuration required

### 13.2 Production Deployment
- Use Gunicorn or uWSGI for production server
- Configure reverse proxy (nginx)
- Set up SSL certificates
- Implement monitoring and logging
- Consider Docker containerization

---

## 14. Maintenance & Support

### 14.1 Dependencies
- Regular updates to PyTorch and Diffusers
- Security patches for Flask
- Model compatibility testing

### 14.2 Documentation
- Keep README updated
- Document new features
- Maintain API documentation
- Provide troubleshooting guide

---

## 15. Success Criteria

### 15.1 Functional
- ✅ Supports SD 1.5 and SDXL models
- ✅ Automatic model detection
- ✅ Real-time image generation
- ✅ Parameter customization
- ✅ Settings management

### 15.2 Performance
- ✅ Generation time meets requirements
- ✅ Memory usage optimized
- ✅ Responsive UI (<100ms interactions)

### 15.3 Usability
- ✅ Zero-configuration setup
- ✅ Intuitive interface
- ✅ Clear error messages
- ✅ Comprehensive documentation

---

## Appendix A: Glossary

- **SD 1.5:** Stable Diffusion 1.5, original model architecture
- **SDXL:** Stable Diffusion XL, newer high-resolution model
- **CFG Scale:** Classifier-Free Guidance scale, controls prompt adherence
- **Inference Steps:** Number of denoising steps in generation process
- **Sampling Method:** Algorithm used for image generation
- **Seed:** Random number seed for reproducible results
- **SafeTensors:** Secure tensor format for model storage

---

## Appendix B: References

- [Stable Diffusion Documentation](https://stability.ai/)
- [Diffusers Library](https://github.com/huggingface/diffusers)
- [Civitai Model Repository](https://civitai.com/)
- [Hugging Face Models](https://huggingface.co/models)

---

**Document Status:** Complete  
**Last Updated:** 2024  
**Next Review:** As needed for new features

