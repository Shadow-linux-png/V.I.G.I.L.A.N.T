# AI-Based Intrusion Detection System

A real-time intrusion detection system using YOLOv8 and OpenCV that monitors webcam feeds for unauthorized person detection.

## Features

- **Real-time Detection**: Uses YOLOv8 pre-trained model for person detection
- **Severity Classification**: 
  - HIGH alert (> 70% confidence)
  - MEDIUM alert (50-70% confidence)
- **Alert Logging**: JSON-based logging with timestamps and confidence scores
- **Visual Feedback**: Bounding boxes with confidence scores on detected persons
- **Snapshot Capture**: Automatically saves images when intrusions are detected
- **Audio Alerts**: Beep sound on detection (optional)
- **Clean Modular Code**: Well-structured and easy to understand

## Project Structure

```
intrusion_detection_demo/
    intrusion_detector.py    # Main detection script
    requirements.txt        # Python dependencies
    logs/                    # Alert logs directory
    snapshots/              # Saved intrusion images
    README.md              # This file
```

## Requirements

- Python 3.8 or higher
- Webcam access
- Internet connection (for first-time model download)

## Installation

### 1. Clone/Download the Project

```bash
# Navigate to the project directory
cd intrusion_detection_demo
```

### 2. Install Dependencies

```bash
# Install required packages
pip install -r requirements.txt
```

**Manual Installation (if needed):**
```bash
pip install opencv-python ultralytics numpy Pillow torch torchvision playsound
```

### 3. Verify Installation

```bash
# Test YOLO import
python -c "from ultralytics import YOLO; print('YOLOv8 imported successfully')"
```

## Usage

### Web Interface (Recommended)

#### Quick Start
```bash
python run_web.py
```

#### Manual Start
```bash
# Install dependencies first
pip install -r requirements.txt

# Start web server
python app.py
```

#### Web Interface Features
- **Real-time Video Streaming**: Live webcam feed with detection overlays
- **Browser-based Control**: Start/stop detection from web interface
- **Live Status Updates**: Real-time confidence, severity, and alerts
- **WebSocket Communication**: Instant updates without page refresh
- **API Endpoints**: RESTful API for integration

#### Access
- Open browser: `http://localhost:8000`
- Click "Start Detection" to begin monitoring
- Real-time video and detection data will appear

### Desktop Application (Original)

```bash
python intrusion_detector.py
```

#### Controls

- **Press 'q' or ESC**: Quit the application
- **Close window**: Stop detection

### What You'll See

1. **Live Video Feed**: Your webcam feed with real-time detection
2. **Status Text**: "Monitoring..." or "Person Detected!"
3. **Bounding Boxes**: Red boxes for HIGH confidence, Orange for MEDIUM
4. **Console Alerts**: Detailed intrusion information
5. **Timestamp**: Current date and time on video

## Detection Logic

### Person Detection
- Uses YOLOv8 nano model pre-trained on COCO dataset
- Detects "person" class specifically
- Minimum confidence threshold: 50%

### Alert Severity
- **HIGH**: Confidence > 70% (Red bounding box)
- **MEDIUM**: Confidence 50-70% (Orange bounding box)

### Alert Cooldown
- 3-second cooldown between alerts to prevent spam
- Only one alert per detection event

## Output Files

### Alert Logs (`logs/intrusion_alerts.json`)
```json
[
  {
    "timestamp": "2024-01-15T10:30:45.123456",
    "confidence": 0.85,
    "alert_type": "Intrusion Detected - HIGH Severity",
    "snapshot_path": "snapshots/intrusion_20240115_103045_conf_0.85.jpg"
  }
]
```

### Snapshots (`snapshots/`)
- Named with timestamp and confidence
- Format: `intrusion_YYYYMMDD_HHMMSS_conf_XX.XX.jpg`
- Shows the exact moment of detection

## Configuration Options

You can modify the `IntrusionDetector` initialization in `intrusion_detector.py`:

```python
detector = IntrusionDetector(
    confidence_threshold=0.5,    # Minimum confidence for detection
    enable_sound=True,          # Enable/disable beep sound
    save_snapshots=True         # Enable/disable snapshot saving
)
```

## Troubleshooting

### Common Issues

1. **Camera Not Found**
   ```
   Error: Unable to access webcam
   ```
   - Check if webcam is connected
   - Ensure no other application is using the camera
   - Try different camera index (change `cv2.VideoCapture(0)` to `1` or `2`)

2. **YOLO Model Download Error**
   ```
   Error: Could not download YOLO model
   ```
   - Check internet connection
   - Wait for initial download (first run only)
   - Model will be cached locally after first download

3. **Import Errors**
   ```
   ModuleNotFoundError: No module named 'ultralytics'
   ```
   - Ensure all dependencies are installed
   - Check Python version compatibility
   - Try: `pip install --upgrade ultralytics`

4. **Low Performance**
   - Reduce camera resolution in `setup_camera()`
   - Use YOLOv8n (nano) model for faster performance
   - Close other applications using GPU/CPU

### Performance Tips

- **GPU Acceleration**: If you have NVIDIA GPU, install CUDA for faster detection
- **Resolution**: Lower camera resolution for better performance
- **Model Size**: YOLOv8n is fastest, YOLOv8s is more accurate

## System Requirements

### Minimum Requirements
- CPU: Intel i3 or equivalent
- RAM: 4GB
- Camera: 640x480 resolution
- Storage: 500MB free space

### Recommended Requirements
- CPU: Intel i5 or equivalent
- RAM: 8GB
- Camera: 1280x720 resolution
- GPU: NVIDIA GTX 1050 or better (for CUDA acceleration)

## How It Works

1. **Initialization**: Loads YOLOv8 model and sets up camera
2. **Frame Capture**: Continuously captures frames from webcam
3. **Object Detection**: Runs YOLOv8 on each frame
4. **Person Filtering**: Checks if detected objects are persons
5. **Severity Assessment**: Determines alert level based on confidence
6. **Alert Generation**: Triggers alerts if cooldown period has passed
7. **Logging**: Saves alert data and snapshots
8. **Display**: Shows processed frame with bounding boxes

## Security & Privacy

- **Local Processing**: All processing happens on your device
- **No Cloud Upload**: No data is sent to external servers
- **Snapshot Control**: You can disable snapshot saving
- **Logs Management**: Review and manage alert logs as needed

## Advanced Usage

### Custom Detection Classes

Modify the `process_frame()` method to detect other objects:

```python
# Add to existing condition
if class_name in ['person', 'car', 'bicycle']:
    # Process detection
```

### Custom Alert Actions

Add custom actions in `run_detection()` method:

```python
if person_detected:
    # Send email notification
    # Trigger alarm system
    # Call API endpoint
```

## License

This project is for educational and demonstration purposes. Please ensure compliance with local privacy laws when using surveillance systems.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Verify system requirements
3. Review error logs in `logs/system.log`

---

**Happy Monitoring!** Stay secure with AI-powered intrusion detection.
