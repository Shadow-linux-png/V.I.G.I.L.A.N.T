#!/usr/bin/env python3
"""
Simple FastAPI Backend for VIGILANT AI - Working Version
"""

import cv2
import json
import time
import os
import asyncio
import base64
import signal
import sys
from datetime import datetime
from typing import Optional, Dict, Any
import numpy as np
from io import BytesIO

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from ultralytics import YOLO
import logging

# Initialize FastAPI app
app = FastAPI(title="VIGILANT AI - Intrusion Detection System", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
detector_instance = None
detection_running = False
websocket_connections = set()

class SimpleDetector:
    """Simple Intrusion Detection System"""
    
    def __init__(self):
        """Initialize the detector"""
        self.confidence_threshold = 0.5
        self.running = False
        self.target_fps = 10
        self.frame_delay = 1.0 / self.target_fps
        
        # Initialize YOLO model
        print("Loading YOLOv8 model...")
        self.model = YOLO('yolov8n.pt')
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        
        # Create directories
        os.makedirs('logs', exist_ok=True)
        os.makedirs('snapshots', exist_ok=True)
        
        # Alert log file
        self.log_file = 'logs/intrusion_alerts.json'
        self.initialize_alert_log()
        
        # Alert cooldown
        self.alert_cooldown = 3
        self.last_alert_time = 0
        
        # Latest frame and detection info
        self.latest_frame = None
        self.latest_detection = {
            'person_detected': False,
            'confidence': 0.0,
            'severity': 'NONE',
            'timestamp': None
        }
        
        # Camera
        self.cap = None
        
        logging.info("Simple Intrusion Detection System initialized")
    
    def initialize_alert_log(self):
        """Initialize the alert log file"""
        if not os.path.exists(self.log_file):
            with open(self.log_file, 'w', encoding='utf-8') as f:
                json.dump([], f)
    
    def setup_camera(self):
        """Setup webcam camera"""
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            
            if not self.cap.isOpened():
                raise RuntimeError("Unable to access webcam")
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            logging.info("Camera setup complete")
    
    def get_alert_severity(self, confidence: float) -> str:
        """Determine alert severity based on confidence"""
        if confidence > 0.7:
            return 'HIGH'
        else:
            return 'MEDIUM'
    
    def log_alert(self, confidence: float, severity: str, snapshot_path: Optional[str] = None) -> None:
        """Log intrusion alert to JSON file"""
        alert_data = {
            'timestamp': datetime.now().isoformat(),
            'confidence': round(confidence, 3),
            'alert_type': f'Intrusion Detected - {severity} Severity',
            'snapshot_path': snapshot_path
        }
        
        try:
            with open(self.log_file, 'r', encoding='utf-8') as f:
                alerts = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            alerts = []
        
        alerts.append(alert_data)
        
        with open(self.log_file, 'w', encoding='utf-8') as f:
            json.dump(alerts, f, indent=2)
        
        logging.info("Alert logged: %s severity, confidence: %.3f", severity, confidence)
    
    def save_snapshot(self, frame, confidence: float) -> str:
        """Save snapshot image when alert occurs"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"snapshots/intrusion_{timestamp}_conf_{confidence:.2f}.jpg"
        cv2.imwrite(filename, frame)
        return filename
    
    def draw_detection_box(self, frame, box, confidence: float, class_name: str) -> None:
        """Draw bounding box and information on frame"""
        x1, y1, x2, y2 = map(int, box)
        
        if confidence > 0.7:
            color = (0, 0, 255)  # Red for high confidence
            label = f"{class_name} {confidence:.2f} - HIGH"
        else:
            color = (0, 165, 255)  # Orange for medium confidence
            label = f"{class_name} {confidence:.2f} - MEDIUM"
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), color, -1)
        
        cv2.putText(frame, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    def process_frame(self, frame):
        """Process a single frame for intrusion detection"""
        results = self.model(
            frame, 
            conf=self.confidence_threshold,
            verbose=False,
            classes=[0]  # Only detect person class
        )
        
        person_detected = False
        max_confidence = 0
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    class_name = self.model.names[class_id]
                    
                    if class_name == 'person':
                        person_detected = True
                        max_confidence = max(max_confidence, confidence)
                        self.draw_detection_box(frame, box.xyxy[0], confidence, class_name)
        
        return frame, person_detected, max_confidence
    
    def frame_to_base64(self, frame) -> str:
        """Convert frame to base64 string for web transmission"""
        _, buffer = cv2.imencode('.jpg', frame)
        frame_base64 = base64.b64encode(buffer).decode('utf-8')
        return f"data:image/jpeg;base64,{frame_base64}"
    
    async def detection_loop(self):
        """Main detection loop for web interface"""
        global detection_running
        
        if self.cap is None:
            self.setup_camera()
        
        detection_running = True
        frame_count = 0
        start_time = time.time()
        
        try:
            while self.running and detection_running:
                loop_start = time.time()
                
                ret, frame = self.cap.read()
                if not ret:
                    logging.error("Failed to read from camera")
                    await asyncio.sleep(0.1)
                    continue
                
                # Flip frame horizontally
                frame = cv2.flip(frame, 1)
                
                # Process frame
                processed_frame, person_detected, confidence = self.process_frame(frame)
                
                # Update latest detection info
                current_time = datetime.now().isoformat()
                severity = self.get_alert_severity(confidence) if person_detected else 'NONE'
                
                self.latest_detection = {
                    'person_detected': person_detected,
                    'confidence': confidence,
                    'severity': severity,
                    'timestamp': current_time
                }
                
                # Handle intrusion detection
                if person_detected and (time.time() - self.last_alert_time > self.alert_cooldown):
                    # Log alert
                    snapshot_path = None
                    if True:  # save_snapshots
                        snapshot_path = self.save_snapshot(processed_frame, confidence)
                    
                    self.log_alert(confidence, severity, snapshot_path)
                    self.last_alert_time = time.time()
                
                # Add status text
                status_text = "Monitoring..." if not person_detected else f"Person Detected! ({confidence:.2f})"
                cv2.putText(processed_frame, status_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Add timestamp and FPS
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                cv2.putText(processed_frame, timestamp, (10, processed_frame.shape[0] - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                frame_count += 1
                if frame_count % 30 == 0:
                    elapsed_time = time.time() - start_time
                    fps = frame_count / elapsed_time
                    cv2.putText(processed_frame, f"FPS: {fps:.1f}", (10, processed_frame.shape[0] - 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Convert frame to base64
                self.latest_frame = self.frame_to_base64(processed_frame)
                
                # Broadcast to all connected WebSocket clients
                if websocket_connections:
                    await self.broadcast_detection()
                
                # Frame rate limiting
                loop_time = time.time() - loop_start
                if loop_time < self.frame_delay:
                    await asyncio.sleep(self.frame_delay - loop_time)
        
        except Exception as e:
            logging.error(f"Detection loop error: {e}")
        finally:
            detection_running = False
    
    async def broadcast_detection(self):
        """Broadcast detection data to all connected WebSocket clients"""
        if not websocket_connections:
            return
        
        message = {
            'type': 'detection_update',
            'frame': self.latest_frame,
            'detection': self.latest_detection
        }
        
        # Send to all connected clients
        disconnected_clients = set()
        for websocket in websocket_connections:
            try:
                await websocket.send_json(message)
            except Exception as e:
                logging.warning(f"Failed to send to websocket: {e}")
                disconnected_clients.add(websocket)
        
        # Remove disconnected clients
        websocket_connections.difference_update(disconnected_clients)
    
    def cleanup(self):
        """Cleanup resources"""
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.running = False
        detection_running = False
        
        logging.info("Resources cleaned up")

# Initialize detector
detector_instance = SimpleDetector()

# HTML Template
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>VIGILANT AI - Intrusion Detection System</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f0f0f0;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        .header {
            text-align: center;
            color: #333;
            margin-bottom: 20px;
        }
        .video-container {
            text-align: center;
            margin-bottom: 20px;
        }
        #video-feed {
            max-width: 100%;
            border: 2px solid #ddd;
            border-radius: 5px;
            background-color: #000;
            min-height: 400px;
        }
        .controls {
            text-align: center;
            margin: 20px 0;
        }
        .btn {
            padding: 10px 20px;
            margin: 0 10px;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-size: 16px;
        }
        .btn-start {
            background-color: #4CAF50;
            color: white;
        }
        .btn-stop {
            background-color: #f44336;
            color: white;
        }
        .btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        .btn:hover:not(:disabled) {
            opacity: 0.8;
        }
        .status {
            text-align: center;
            padding: 10px;
            margin: 10px 0;
            border-radius: 5px;
            font-weight: bold;
        }
        .status.monitoring {
            background-color: #e8f5e8;
            color: #2e7d32;
        }
        .status.alert {
            background-color: #ffebee;
            color: #c62828;
        }
        .status.error {
            background-color: #fff3e0;
            color: #f57c00;
        }
        .info-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }
        .info-card {
            background-color: #f5f5f5;
            padding: 15px;
            border-radius: 5px;
            text-align: center;
        }
        .info-card h3 {
            margin: 0 0 10px 0;
            color: #333;
        }
        .info-card .value {
            font-size: 24px;
            font-weight: bold;
            color: #2196F3;
        }
        .connection-status {
            text-align: center;
            margin: 10px 0;
            font-size: 14px;
            color: #666;
        }
        .connected {
            color: #4CAF50;
        }
        .disconnected {
            color: #f44336;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1> VIGILANT AI </h1>
            <h2>Intrusion Detection System</h2>
        </div>
        
        <div class="connection-status">
            Connection Status: <span id="ws-status" class="disconnected">Disconnected</span>
        </div>
        
        <div class="video-container">
            <img id="video-feed" src="" alt="Video Feed">
        </div>
        
        <div class="controls">
            <button id="start-btn" class="btn btn-start">Start Detection</button>
            <button id="stop-btn" class="btn btn-stop" disabled>Stop Detection</button>
        </div>
        
        <div id="status" class="status monitoring">
            System Ready - Click "Start Detection" to begin
        </div>
        
        <div class="info-grid">
            <div class="info-card">
                <h3>Status</h3>
                <div id="status-text" class="value">Ready</div>
            </div>
            <div class="info-card">
                <h3>Confidence</h3>
                <div id="confidence" class="value">0.00</div>
            </div>
            <div class="info-card">
                <h3>Severity</h3>
                <div id="severity" class="value">NONE</div>
            </div>
            <div class="info-card">
                <h3>Last Update</h3>
                <div id="timestamp" class="value">--:--:--</div>
            </div>
        </div>
    </div>

    <script>
        const videoFeed = document.getElementById('video-feed');
        const statusDiv = document.getElementById('status');
        const statusText = document.getElementById('status-text');
        const confidenceDiv = document.getElementById('confidence');
        const severityDiv = document.getElementById('severity');
        const timestampDiv = document.getElementById('timestamp');
        const startBtn = document.getElementById('start-btn');
        const stopBtn = document.getElementById('stop-btn');
        const wsStatus = document.getElementById('ws-status');
        
        let ws = null;
        let detectionActive = false;

        function connectWebSocket() {
            try {
                ws = new WebSocket('ws://localhost:8000/ws');
                
                ws.onopen = function() {
                    console.log('WebSocket connected');
                    wsStatus.textContent = 'Connected';
                    wsStatus.className = 'connected';
                };
                
                ws.onmessage = function(event) {
                    try {
                        const data = JSON.parse(event.data);
                        
                        if (data.type === 'detection_update') {
                            // Update video feed
                            if (data.frame) {
                                videoFeed.src = data.frame;
                            }
                            
                            // Update detection info
                            const detection = data.detection || {};
                            statusText.textContent = detection.person_detected ? 'Person Detected' : 'Monitoring';
                            confidenceDiv.textContent = (detection.confidence || 0).toFixed(3);
                            severityDiv.textContent = detection.severity || 'NONE';
                            timestampDiv.textContent = detection.timestamp ? 
                                new Date(detection.timestamp).toLocaleTimeString() : '--:--:--';
                            
                            // Update status styling
                            if (detection.person_detected) {
                                statusDiv.className = 'status alert';
                                statusDiv.textContent = ' INTRUSION DETECTED! - ' + detection.severity + ' Severity ';
                            } else {
                                statusDiv.className = 'status monitoring';
                                statusDiv.textContent = 'Monitoring... No intrusions detected';
                            }
                        }
                    } catch (e) {
                        console.error('Error parsing WebSocket message:', e);
                    }
                };
                
                ws.onclose = function() {
                    console.log('WebSocket disconnected');
                    wsStatus.textContent = 'Disconnected';
                    wsStatus.className = 'disconnected';
                    
                    // Try to reconnect after 2 seconds
                    setTimeout(connectWebSocket, 2000);
                };
                
                ws.onerror = function(error) {
                    console.error('WebSocket error:', error);
                    wsStatus.textContent = 'Error';
                    wsStatus.className = 'disconnected';
                };
                
            } catch (error) {
                console.error('Failed to create WebSocket:', error);
                statusDiv.className = 'status error';
                statusDiv.textContent = 'Failed to connect to server';
            }
        }

        async function startDetection() {
            try {
                startBtn.disabled = true;
                startBtn.textContent = 'Starting...';
                
                const response = await fetch('/api/start', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    }
                });
                
                const data = await response.json();
                
                if (data.status === 'started') {
                    detectionActive = true;
                    startBtn.disabled = true;
                    stopBtn.disabled = false;
                    startBtn.textContent = 'Start Detection';
                    statusDiv.className = 'status monitoring';
                    statusDiv.textContent = 'Detection started - Monitoring for intrusions...';
                } else {
                    throw new Error(data.message || 'Failed to start detection');
                }
            } catch (error) {
                console.error('Failed to start detection:', error);
                statusDiv.className = 'status error';
                statusDiv.textContent = 'Error: ' + error.message;
                startBtn.disabled = false;
                startBtn.textContent = 'Start Detection';
            }
        }

        async function stopDetection() {
            try {
                stopBtn.disabled = true;
                stopBtn.textContent = 'Stopping...';
                
                const response = await fetch('/api/stop', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    }
                });
                
                const data = await response.json();
                
                if (data.status === 'stopped') {
                    detectionActive = false;
                    startBtn.disabled = false;
                    stopBtn.disabled = true;
                    stopBtn.textContent = 'Stop Detection';
                    statusDiv.className = 'status monitoring';
                    statusDiv.textContent = 'Detection stopped - System ready';
                } else {
                    throw new Error(data.message || 'Failed to stop detection');
                }
            } catch (error) {
                console.error('Failed to stop detection:', error);
                statusDiv.className = 'status error';
                statusDiv.textContent = 'Error: ' + error.message;
                stopBtn.disabled = false;
                stopBtn.textContent = 'Stop Detection';
            }
        }

        // Event listeners
        startBtn.addEventListener('click', startDetection);
        stopBtn.addEventListener('click', stopDetection);

        // Initialize WebSocket connection
        connectWebSocket();

        // Set default video feed
        videoFeed.src = 'data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iNjQwIiBoZWlnaHQ9IjQ4MCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KICA8cmVjdCB3aWR0aD0iNjQwIiBoZWlnaHQ9IjQ4MCIgZmlsbD0iIzAwMCIvPgogIDx0ZXh0IHg9IjMyMCIgeT0iMjQwIiB0ZXh0LWFuY2hvcj0ibWlkZGxlIiBmaWxsPSIjZmZmIiBmb250LXNpemU9IjI0Ij5WaWRlbyBGZWVkPC90ZXh0Pgo8L3N2Zz4=';
    </script>
</body>
</html>
"""

# API Routes
@app.get("/", response_class=HTMLResponse)
async def get_index():
    """Serve the main HTML page"""
    return HTMLResponse(content=HTML_TEMPLATE)

@app.post("/api/start")
async def start_detection():
    """Start intrusion detection"""
    global detection_running
    
    if detection_running:
        return {"status": "already_running", "message": "Detection is already running"}
    
    detector_instance.running = True
    asyncio.create_task(detector_instance.detection_loop())
    
    return {"status": "started", "message": "Detection started successfully"}

@app.post("/api/stop")
async def stop_detection():
    """Stop intrusion detection"""
    global detection_running
    
    detector_instance.running = False
    detection_running = False
    
    return {"status": "stopped", "message": "Detection stopped successfully"}

@app.get("/api/status")
async def get_status():
    """Get current detection status"""
    return {
        "running": detection_running,
        "detection": detector_instance.latest_detection
    }

@app.get("/api/alerts")
async def get_alerts():
    """Get all intrusion alerts"""
    try:
        with open(detector_instance.log_file, 'r', encoding='utf-8') as f:
            alerts = json.load(f)
        return {"alerts": alerts}
    except Exception as e:
        return {"alerts": [], "error": str(e)}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time updates"""
    await websocket.accept()
    websocket_connections.add(websocket)
    
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        websocket_connections.remove(websocket)

# Signal handlers for graceful shutdown
def signal_handler(signum, frame):
    """Handle shutdown signals"""
    print("\nShutdown signal received. Cleaning up...")
    if detector_instance:
        detector_instance.cleanup()
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

if __name__ == "__main__":
    print("="*60)
    print("VIGILANT AI - Web Interface")
    print("="*60)
    print("\nStarting web server...")
    print("Open your browser and go to: http://localhost:8000")
    print("Press Ctrl+C to stop the server")
    print("="*60)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
