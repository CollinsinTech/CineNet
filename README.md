# CineNet Studio

**AI-powered cinematic video processing for Windows.**

CineNet Studio is a desktop application designed to bring cinematic video enhancement, intelligent depth processing, background separation, and professional color grading into one workspace.

## Features

- **AI Depth Estimation** – Estimate scene depth for cinematic depth-aware processing.
- **Background Matting** – AI-powered subject separation using Robust Video Matting.
- **Cinematic Color Grading** – Adjust image appearance with built-in grading controls.
- **3D LUT Support** – Import and apply `.cube` LUTs, including the CineNet SLAY collection.
- **Video Processing** – Load, preview, process, and export video.
- **AI Upscaling** – Integrated Real-ESRGAN upscaler support.
- **Desktop Workspace** – A dedicated interface for cinematic video workflows.

## Screenshots

Screenshots of CineNet Studio will be added here.

## Download

Download the latest Windows installer from the GitHub Releases page:

**[Download CineNet Studio](https://github.com/CollinsinTech/CineNet/releases)**

1. Open the Releases page.
2. Download `CineNet Studio Setup.exe`.
3. Run the installer.
4. Launch CineNet Studio.

## Technology Stack

- Python
- PySide6
- OpenCV
- NumPy
- ONNX Runtime
- MediaPipe
- Robust Video Matting
- ZipDepth
- imageio-ffmpeg
- Real-ESRGAN

## Project Structure

```text
CineNet/
├── cinenet_studio/    # Desktop application
│   ├── assets/        # Application branding and assets
│   ├── engine/        # Video processing engine
│   ├── licensing/     # Licensing components
│   └── utils/         # Utilities
├── models/            # AI models
├── checkpoints/       # Model checkpoints (local)
├── luts/              # Cinematic LUT collection
├── training/          # Model training utilities
├── webcam/            # Real-time camera experiments
├── third_party/       # External model repositories
├── tests/             # Testing utilities
└── README.md
```

## Development Setup

Clone the repository:

```bash
git clone --recurse-submodules https://github.com/CollinsinTech/CineNet.git
cd CineNet
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install the project's Python dependencies:

```powershell
pip install -r requirements.txt
```

Run the application:

```powershell
python -m cinenet_studio.app
```

*Note: Development dependencies and model files must be available locally. The installer is the recommended route for end users.*

## Third-Party Projects

CineNet uses external projects and technologies, including:

- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)
- [ZipDepth](https://github.com/fabiotosi92/ZipDepth)

Please refer to their respective repositories for licensing and attribution information.

## License

See the repository's license and third-party notices for applicable terms.

## Developer

**CollinsinTech**

- GitHub: [@CollinsinTech](https://github.com/CollinsinTech)
- Repository: [CineNet](https://github.com/CollinsinTech/CineNet)

---

*CineNet Studio — Bringing cinematic intelligence to video creation.*
