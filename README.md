# VirtualFit — AI-Powered Virtual Try-On

A web application that lets users virtually try on clothing using the **CatVTON** diffusion model. Upload a photo of a person and a garment image, and the app generates a realistic try-on result powered by a RunComfy cloud GPU backend.

## Demo

| Person Image | Garment Image | Try-On Result |
|:---:|:---:|:---:|
| Upload any person photo | Upload any cloth image | AI-generated result |

## Features

- Upload a person photo and a garment image (PNG/JPG)
- Choose cloth type: **Upper** or **Lower** body
- AI try-on powered by **CatVTON** (Stable Diffusion Inpainting + LoRA)
- Automatic mask generation via AutoMasker
- Result preview with download button
- Accuracy metric display with Chart.js visualization
- Cloud GPU execution via **RunComfy** API (no local GPU required)

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, Flask |
| AI Model | CatVTON (zhengchong/CatVTON) |
| Cloud GPU | RunComfy API + ComfyUI |
| Frontend | HTML, Tailwind CSS, Chart.js |
| Fine-tuning | LoRA via PEFT + Accelerate |

## Project Structure

```
virtual-tryon/
├── app.py              # Flask web server and routing
├── arsalan.py          # RunComfy API client & workflow orchestration
├── FN_Lr.py            # LoRA fine-tuning script for CatVTON
├── templates/
│   └── index.html      # Main UI
├── static/
│   └── outputs/        # Generated try-on images (runtime)
├── uploads/            # User-uploaded images (runtime)
├── .env.example        # Environment variable template
└── requirements.txt    # Python dependencies
```

## Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/1arslan/virtual-tryon.git
cd virtual-tryon
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and fill in your [RunComfy](https://runcomfy.com) credentials:

```env
RUNCOMFY_USER_ID=your_user_id_here
RUNCOMFY_API_TOKEN=your_api_token_here
RUNCOMFY_WORKFLOW_VERSION_ID=your_workflow_version_id_here
```

> Get these from your RunComfy dashboard after setting up the CatVTON workflow.

### 4. Run the application

```bash
python app.py
```

Open your browser at `http://127.0.0.1:5000`

## How It Works

1. **Upload** — User uploads a person image and a garment image via the web UI.
2. **Launch** — The app spins up a cloud GPU machine on RunComfy if one isn't already running.
3. **Mask** — `AutoMasker` automatically generates a segmentation mask for the target body region.
4. **Inpaint** — The `CatVTON` pipeline runs Stable Diffusion inpainting, guided by the garment reference image.
5. **Result** — The generated try-on image is downloaded and displayed in the browser.

## Fine-Tuning (Optional)

`FN_Lr.py` contains a LoRA fine-tuning script to adapt CatVTON on a custom dataset (e.g., Zalando HD):

```bash
python FN_Lr.py
```

Requires a local dataset structured as:
```
dataset/
├── image/          # Person images
├── cloth/          # Garment images
└── agnostic-mask/  # Pre-computed masks
```

## Requirements

- Python 3.10+
- A [RunComfy](https://runcomfy.com) account with the CatVTON workflow configured
- (Optional) NVIDIA GPU for local fine-tuning

## License

MIT License
