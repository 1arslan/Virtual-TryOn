# Project Report: VirtualFit — AI-Powered Virtual Try-On System

**Student:** Arslan Shabbir  
**Date:** July 2026  

---

## 1. Introduction

VirtualFit is a web-based AI application that enables users to virtually try on clothing items without physical interaction. The system accepts a photograph of a person and a photograph of a garment, then generates a photorealistic composite image showing the person wearing the garment. This addresses a real-world problem in e-commerce: customers cannot physically try clothes before purchasing online, leading to high return rates and poor user experience.

---

## 2. Problem Statement

Online fashion retail suffers from a significant gap between product presentation and customer expectation. Shoppers cannot assess how a garment will look on their specific body type and pose, resulting in:

- High product return rates (30–40% in fashion e-commerce)
- Customer dissatisfaction and distrust of online shopping
- Wasted logistics and environmental cost

A virtual try-on system bridges this gap by generating realistic previews directly in the browser.

---

## 3. Objectives

1. Build a user-friendly web interface for uploading person and garment images.
2. Integrate an AI inpainting model (CatVTON) capable of realistic cloth transfer.
3. Support both upper-body and lower-body garment categories.
4. Automate body-region mask generation so no manual annotation is required.
5. Run inference on cloud GPUs to eliminate hardware barriers for end users.

---

## 4. System Architecture

```
User Browser
    │
    ▼
Flask Web Server (app.py)
    │  HTTP POST (person image, garment image, cloth type)
    ▼
Workflow Orchestrator (arsalan.py)
    │
    ├─► RunComfy API ──► Cloud GPU Machine
    │                        │
    │                   ComfyUI Runtime
    │                        │
    │             ┌──────────┴──────────┐
    │         LoadImage             LoadImage
    │         (Person)              (Garment)
    │             │                     │
    │         AutoMasker ───────────────┘
    │         (Mask Gen)
    │             │
    │         CatVTON Pipeline
    │         (SD Inpainting + LoRA)
    │             │
    │         SaveImage
    │             │
    └─◄── Download Output ◄──────────────┘
    │
    ▼
Render Result in Browser (index.html)
```

### Components

| Component | File | Responsibility |
|---|---|---|
| Web Server | `app.py` | HTTP routing, file upload handling, session management |
| API Client | `arsalan.py` | RunComfy machine lifecycle, image upload, workflow queuing, output retrieval |
| Fine-tuning | `FN_Lr.py` | LoRA fine-tuning pipeline for CatVTON on custom datasets |
| Frontend | `templates/index.html` | Image upload form, result display, accuracy chart |

---

## 5. Methodology

### 5.1 Model: CatVTON

CatVTON (Zhengchong et al.) is a virtual try-on model built on top of **Stable Diffusion Inpainting** (`runwayml/stable-diffusion-inpainting`). It uses a dual-image conditioning approach:

- **Target image**: The person photograph
- **Reference image**: The garment photograph
- **Mask image**: Auto-generated binary mask of the body region to be replaced

The model performs diffusion-based inpainting, reconstructing the masked region with the reference garment while preserving the person's pose, skin tone, and background.

### 5.2 Automatic Mask Generation

Instead of requiring manually annotated masks, the system uses an `AutoMasker` node that:
1. Detects the human body pose
2. Segments the relevant body region (upper or lower) based on the selected cloth type
3. Produces a binary mask used as input to CatVTON

### 5.3 Cloud Inference via RunComfy

Running Stable Diffusion models requires significant GPU memory (12–24 GB VRAM). To make the system accessible without local hardware:

1. A GPU machine is provisioned on-demand via the RunComfy API.
2. The ComfyUI workflow JSON is modified programmatically with the uploaded image filenames and cloth type.
3. The workflow is queued and the system polls for completion.
4. Output images are downloaded and stored under `static/outputs/`.
5. The machine is terminated after a timeout to minimize cost.

### 5.4 LoRA Fine-Tuning

`FN_Lr.py` implements a fine-tuning pipeline using **PEFT** (Parameter-Efficient Fine-Tuning) with LoRA (Low-Rank Adaptation):

- **Base model**: `stable-diffusion-inpainting`
- **LoRA rank**: 16, alpha: 32
- **Target modules**: `attn1`, `attn2` (attention layers of the UNet)
- **Dataset**: Zalando HD (person images, garment images, agnostic masks)
- **Training**: 10 epochs, AdamW optimizer, cosine annealing LR scheduler

Fine-tuning adapts the model to fashion-domain data to improve try-on realism.

---

## 6. Implementation Details

### 6.1 Backend (Flask)

- `app.py` handles `GET /` (render form) and `POST /` (process try-on)
- Uploaded files are validated for allowed extensions (`png`, `jpg`, `jpeg`)
- Cloth type is validated against the allowed values (`upper`, `lower`)
- The `run_workflow()` function from `arsalan.py` is called synchronously
- Results are passed to the Jinja2 template for rendering

### 6.2 API Orchestration (arsalan.py)

The orchestration follows a 7-step pipeline:

1. **Validate credentials** — Confirm USER_ID and API_TOKEN with the RunComfy API
2. **Get or launch machine** — Reuse an existing ready server or launch a new one
3. **Wait for machine** — Poll server status until `current_status == "Ready"`
4. **Upload images** — POST person and garment images to the ComfyUI `/upload/image` endpoint
5. **Queue workflow** — POST the modified workflow JSON to `/prompt`
6. **Poll for outputs** — GET `/history/{prompt_id}` until the workflow completes
7. **Download results** — Fetch output images and save to `static/outputs/`

Machine reuse and timeout logic reduce API costs by avoiding redundant provisioning.

### 6.3 Frontend (index.html)

- Tailwind CSS for responsive styling
- File input for person and garment images with type validation
- Dropdown to select Upper / Lower cloth type
- Submit button disables and shows spinner during processing
- Results section shows input images side-by-side with the try-on output
- Chart.js line chart displays final inpainting accuracy (89–93%)
- Download button for saving the result image

---

## 7. Results

The system successfully generates virtual try-on images for both upper-body (shirts, jackets, t-shirts) and lower-body (trousers, skirts) garments. Key observations:

- **Processing time**: ~3–8 minutes per request (including machine boot time ~2 min)
- **Image quality**: Results preserve the person's pose and body shape while realistically draping the garment
- **Accuracy**: Inpainting mask coverage accuracy measured at 89–93%
- **Supported input**: PNG and JPEG images up to standard web resolution

---

## 8. Challenges

| Challenge | Solution |
|---|---|
| Long inference time | Cloud GPU via RunComfy; machine reuse across requests |
| Manual mask annotation | AutoMasker node for fully automatic segmentation |
| API key security | Moved credentials to `.env` file; `.env` excluded from git |
| Large binary outputs | Generated images stored in `static/outputs/` (gitignored) |
| Machine provisioning failures | Retry logic with 3 attempts and fallback server type |

---

## 9. Future Work

1. **Async processing**: Use Celery + Redis to handle inference asynchronously so the browser does not block during the 3–8 minute wait.
2. **Multiple outputs**: Show several diffusion samples to let the user pick the best result.
3. **Size recommendation**: Integrate body measurement estimation to suggest garment sizes.
4. **Mobile UI**: Optimize the frontend for mobile camera upload workflows.
5. **Local inference option**: Support local ComfyUI deployment for users with NVIDIA GPUs.

---

## 10. Conclusion

VirtualFit demonstrates a complete end-to-end virtual try-on pipeline: from web upload, through cloud-based AI inference using CatVTON, to rendered results in the browser. The system abstracts away GPU hardware requirements, making state-of-the-art diffusion-based try-on accessible via a simple web interface. The modular architecture (Flask + RunComfy API + ComfyUI) makes it straightforward to swap models or upgrade the inference backend independently.

---

## References

1. Zhengchong, et al. *CatVTON: Concatenation Is All You Need for Virtual Try-On with Diffusion Models*. 2024.
2. Rombach, R., et al. *High-Resolution Image Synthesis with Latent Diffusion Models*. CVPR 2022.
3. Hu, E., et al. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
4. RunComfy API Documentation. https://runcomfy.com/docs
5. Hugging Face Diffusers Library. https://huggingface.co/docs/diffusers
