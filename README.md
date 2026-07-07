# V.I.G.I.L.A.N.T

Video Intrusion Detection and Guarded Intelligent Alert Network Technology

## Overview

VIGILANT is an AI-powered intrusion detection system that uses computer vision to detect unauthorized persons in real-time video feeds and send instant alerts.

## Features

- **Real-time Detection**: Uses YOLO-based object detection for person detection
- **Alert System**: Instant notifications when intrusion is detected
- **Web Dashboard**: Modern web interface for monitoring and management
- **Snapshot Storage**: Automatic capture and storage of intrusion events
- **ML Training Module**: Train custom models with comprehensive evaluation metrics

## Project Structure

```
V.I.G.I.L.A.N.T/
├── vigilant/              # Main application package
│   ├── ai/               # AI detection module
│   ├── backend/          # FastAPI backend
│   ├── frontend/         # Web interface
│   ├── services/         # Business logic
│   └── utilities/        # Helper functions
├── vigilant_ai/          # Standalone intrusion detection demo
├── ml/                   # Machine learning training module
│   ├── models/           # Trained model weights
│   ├── datasets/         # Processed datasets
│   ├── outputs/          # Evaluation metrics and plots
│   └── train_model.py    # Training script
├── annotations/          # COCO dataset annotations
├── val2017/             # COCO validation images
└── run_vigilant.py       # Application entry point
```

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended for ML training)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/Shadow-linux-png/V.I.G.I.L.A.N.T.git
cd V.I.G.I.L.A.N.T
```

2. Install main application dependencies:
```bash
pip install -r vigilant/requirements.txt
```

3. Install ML training dependencies (optional):
```bash
pip install -r ml/requirements.txt
```

## Usage

### Running the Main Application

```bash
python run_vigilant.py
```

The dashboard will be available at `http://localhost:8000`

### Running the Standalone Demo

```bash
cd vigilant_ai/intrusion_detection_demo
python run.py
```

### Training ML Models

```bash
python ml/train_model.py
```

This will:
- Train two ResNet18 models (25 and 35 epochs)
- Generate comprehensive evaluation metrics
- Save models and results to `ml/models/` and `ml/outputs/`

## ML Training Metrics

The training module provides the following evaluation metrics:

- **F1 Score**: Harmonic mean of precision and recall
- **Recall**: Ability to find all positive samples
- **AUC**: Area Under the ROC Curve (0-1 scale)
- **ROC**: Receiver Operating Characteristic curve
- **Confusion Matrix**: Classification performance breakdown
- **Accuracy**: Overall prediction accuracy

For detailed ML documentation, see [ml/README.md](ml/README.md)

## Dataset

The system uses the COCO 2017 dataset:
- **Annotations**: `annotations/instances_val2017.json`
- **Images**: `val2017/` directory

Note: Large datasets are not included in Git due to size. Download separately and place in the project directory.

## Hardware Requirements

### For Main Application
- CPU: Any modern processor
- RAM: 4GB minimum
- Storage: 2GB

### For ML Training
- GPU: CUDA-capable GPU recommended
- RAM: 8GB minimum
- Storage: 5GB for datasets and models

## Configuration

Edit `vigilant/config/settings.py` to configure:
- Host and port settings
- Detection thresholds
- Alert settings
- Storage paths

## API Endpoints

- `GET /` - Web dashboard
- `GET /api/health` - Health check
- `GET /api/detection/start` - Start detection
- `GET /api/detection/stop` - Stop detection
- `GET /api/alerts` - Get alerts
- `GET /api/snapshots` - Get snapshots

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License.

## Acknowledgments

- YOLO (You Only Look Once) for object detection
- COCO Dataset for training data
- FastAPI for web framework
- PyTorch for ML framework
