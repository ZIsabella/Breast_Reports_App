**An AI-powered assistant for breast medical imaging analysis — mammography, ultrasound, MRI, and DICOM support.**

⚠️ **For educational and research purposes only — NOT a diagnostic tool.**

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Supported File Types](#-supported-file-types)
- [Prerequisites](#-prerequisites)
- [Environment Variables](#-environment-variables)
- [Local Installation](#-local-installation)
- [Docker Deployment](#-docker-deployment)
- [Usage Guide](#-usage-guide)
- [Project Structure](#-project-structure)
- [Troubleshooting](#-troubleshooting)
- [Security Notes](#-security-notes)
- [Disclaimer](#-disclaimer)
- [License](#-license)

---

## 🔍 Overview

**Breast Medical Imaging Analysis Agent** is a Streamlit-based AI application designed to assist with the analysis of breast medical imaging studies, including:

- 🔬 **Mammography**
- 🔊 **Ultrasound**
- 🧲 **MRI**
- 🖼️ **Standard image formats** (JPEG, PNG, BMP, TIFF, WEBP, GIF)
- 🏥 **DICOM files**

The application leverages a large language model (via an **OpenAI-compatible API — GapGPT**) combined with **DuckDuckGo search tools** through the [Agno](https://github.com/agno-agi/agno) agent framework to
generate structured, BI-RADS-style analytical reports, along with patient-friendly explanations and consolidated multi-image summaries.

---

## ✨ Features

- ✅ Upload **1–5 images** per patient (standard images or DICOM)
- ✅ Automatic **content-based validation** (not just file extension)
- ✅ DICOM parsing with windowing, rescale slope/intercept, multi-frame, and `MONOCHROME1` inversion support
- ✅ Per-image AI analysis with structured sections:
  - Image Type & Technical Assessment
  - Imaging Findings
  - Clinical Impression
  - Patient-Friendly Explanation
  - Research Context (via DuckDuckGo)
- ✅ **Consolidated (aggregate) report** synthesizing all uploaded images
- ✅ Export results as **PDF** and **Markdown**
- ✅ Patient information form (name, phone, national ID)
- ✅ Environment status indicator in sidebar
- ✅ Retry logic for AI model calls (up to 3 attempts)
- ✅ Automatic temp file cleanup

---

## 🏗️ Architecture

The application follows a modular design with clear separation of concerns:
┌─────────────────┐

│ app.py │ ← Streamlit UI (forms, upload, report rendering)

└────────┬─────────┘

│

┌────────▼─────────┐

│ agent_engine.py │ ← MedicalImagingAgent (Agno agent, image analysis, retries)

└────────┬─────────┘

│

┌────────▼─────────┐ ┌─────────────┐

│ utils.py │◄──────┤ config.py │

│ (image/DICOM/PDF) │ │ (env, prompts)│

└───────────────────┘ └─────────────┘


Module	Responsibility
app.py	Streamlit UI, session state, patient form, upload & preview, report display, PDF/MD download
agent_engine.py	MedicalImagingAgent class — builds the Agno agent, validates/converts images, runs analysis with retry logic
config.py	Loads .env, exposes API credentials, model config, and system prompts (DEFAULT_PROMPT, DEFAULT_AGGREGATE_PROMPT)
utils.py	Image/DICOM loading & conversion, content validation, PDF generation (xhtml2pdf)
📁 Supported File Types

Category	Extensions
Standard Images	.jpg, .jpeg, .png, .bmp, .tiff, .tif, .webp, .gif
DICOM	.dcm, .dicom, .dic
Files are validated by content, not only by extension — DICOM detection checks the DICM magic bytes, and images are verified via PIL decoding.

⚙️ Prerequisites
Python 3.11
A valid GapGPT API key (https://gapgpt.app)
Docker & Docker Compose (optional, for containerized deployment)
🔐 Environment Variables
Create a .env file in the project root (never commit this file):

env

GAPGPT_API_KEY=your_api_key_here

GAPGPT_BASE_URL=https://api.gapgpt.app/v1

GAPGPT_MODEL=gpt-4o-mini


Variable	Required	Default	Description
GAPGPT_API_KEY	✅ Yes	—	Your GapGPT API key. App will not start without it.
GAPGPT_BASE_URL	❌ No	https://api.gapgpt.app/v1	OpenAI-compatible API base URL
GAPGPT_MODEL	❌ No	gpt-4o-mini	Model identifier used for analysis
Config loading uses python-dotenv with override=False, so runtime environment variables always take precedence over the .env file.

💻 Local Installation
bash

1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git

cd <your-repo>

2. Create a virtual environment
python -m venv venv

venv\Scripts\activate # Windows

source venv/bin/activate # macOS/Linux
3. Install dependencies
pip install -r requirements.txt

4. Set up environment variables
cp .env.example .env

then edit .env with your API key
5. Run the app
streamlit run app.py

The app will be available at http://localhost:8501

🐳 Docker Deployment
Build & Run with Docker
bash

docker build -t breast-imaging-agent .

docker run -p 8501:8501 --env-file .env breast-imaging-agent

Using Docker Compose (recommended)
yaml

version: “3.9”

services:

breast-imaging-agent:

build:

context: 

dockerfile: Dockerfile

ports:

“8501:8501”
env_file:

.env
restart: unless-stopped

bash

docker compose up --build -d

Access the application at http://localhost:8501

⚠️ The .env file is not copied into the Docker image (see Dockerfile). It must be injected at runtime via --env-file or env_file in Compose — this keeps secrets out of the built image.

📖 Usage Guide
Enter patient information (first name, last name, phone, national ID) and save.
Upload 1–5 images (standard image or DICOM format).
Preview thumbnails appear automatically.
Click “Analyze Images” — each image is analyzed individually.
Review the per-image reports and the consolidated aggregate report.
Download results as PDF or Markdown.
Click “New Analysis” to reset and start over.
🗂️ Project Structure
.

├── app.py # Streamlit UI & workflow orchestration

├── agent_engine.py # MedicalImagingAgent (Agno-based analysis engine)

├── config.py # Environment config & system prompts

├── utils.py # Image/DICOM processing & PDF export utilities

├── Dockerfile # Container build definition

├── requirements.txt # Python dependencies

├── .env # Local environment variables (not committed)

└── README.md # Project documentation

🛠️ Troubleshooting

Issue	Cause	Solution
401 Unauthorized	Invalid or expired GAPGPT_API_KEY	Verify the key is correct and active on your GapGPT account
Port 8501 already in use	Orphaned container running	Run docker compose down, then restart
.env not found warning in sidebar	Missing .env file	Create .env at the project root with required variables
Empty/failed analysis	Model returned empty response	The engine retries up to 3 times automatically; check API quota/status
🔒 Security Notes
Never commit your .env file — add it to .gitignore.
The .env file is explicitly excluded from the Docker image build (see Dockerfile); it is injected only at container runtime.
Uploaded patient data and images are processed locally within the container/session and are not persisted beyond the temporary analysis lifecycle.
Temporary files created during DICOM/image conversion are automatically cleaned up after analysis.
⚠️ Disclaimer
This tool is intended solely for educational and research purposes. It does not provide medical diagnoses and must not be used as a substitute for professional medical judgment, diagnosis, or treatment. Always consult
a qualified healthcare provider for any medical concerns.

📄 License
This project is provided for educational and research use. Please review and adapt licensing terms according to your institution’s or organization’s policies before production or clinical use.

