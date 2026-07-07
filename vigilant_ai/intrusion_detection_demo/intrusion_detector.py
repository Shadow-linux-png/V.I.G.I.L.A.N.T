import cv2
import json
import time
import os
import signal
import sys
from datetime import datetime
from ultralytics import YOLO
import logging
from typing import Optional, Tuple

class IntrusionDetector:
    def __init__(self, confidence_threshold=0.5, enable_sound=True, save_snapshots=True):
        """
        Initialize the Intrusion Detection System
        
        Args:
            confidence_threshold (float): Minimum confidence for detection
            enable_sound (bool): Enable beep sound on detection
            save_snapshots (bool): Save snapshot images when alert occurs
        """
        self.confidence_threshold = confidence_threshold
        self.enable_sound = enable_sound
        self.save_snapshots = save_snapshots
        
        # Control flags
        self.running = True
        self.stopped = False
        
        # Frame rate control
        self.target_fps = 10  # Reduced from unlimited to 10 FPS for stability
        self.frame_delay = 1.0 / self.target_fps
        
        # Initialize YOLO model (pre-trained on COCO dataset)
        print("Loading YOLOv8 model...")
        self.model = YOLO('yolov8n.pt')  # Using nano model for faster performance
        
        # Setup logging
        self.setup_logging()
        
        # Create directories if they don't exist
        os.makedirs('logs', exist_ok=True)
        os.makedirs('snapshots', exist_ok=True)
        
        # Alert log file
        self.log_file = 'logs/intrusion_alerts.json'
        
        # Initialize alert log
        self.initialize_alert_log()
        
        # Camera setup
        self.cap = None
        self.setup_camera()
        
        # Alert cooldown (seconds) to prevent multiple alerts for same detection
        self.alert_cooldown = 3
        self.last_alert_time = 0
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
        
        logging.info("Intrusion Detection System initialized")
        print("System ready! Press 'q' or Ctrl+C to quit.")
    
    def signal_handler(self, signum: int, frame) -> None:
        """Handle Ctrl+C and other signals for graceful shutdown"""
        print("\nShutdown signal received. Cleaning up...")
        self.running = False
        self.cleanup()
        sys.exit(0)
    
    def setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('logs/system.log'),
                logging.StreamHandler()
            ]
        )
    
    def initialize_alert_log(self) -> None:
        """Initialize the alert log file if it doesn't exist"""
        if not os.path.exists(self.log_file):
            with open(self.log_file, 'w', encoding='utf-8') as f:
                json.dump([], f)
    
    def setup_camera(self) -> None:
        """Setup webcam camera"""
        self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            raise RuntimeError("Unable to access webcam")
        
        # Set camera resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        logging.info("Camera setup complete")
    
    def get_alert_severity(self, confidence: float) -> str:
        """
        Determine alert severity based on confidence
        
        Args:
            confidence (float): Detection confidence
            
        Returns:
            str: Alert severity ('HIGH' or 'MEDIUM')
        """
        if confidence > 0.7:
            return 'HIGH'
        else:
            return 'MEDIUM'
    
    def log_alert(self, confidence: float, severity: str, snapshot_path: Optional[str] = None) -> None:
        """
        Log intrusion alert to JSON file
        
        Args:
            confidence (float): Detection confidence
            severity (str): Alert severity
            snapshot_path (str): Path to saved snapshot (optional)
        """
        alert_data = {
            'timestamp': datetime.now().isoformat(),
            'confidence': round(confidence, 3),
            'alert_type': f'Intrusion Detected - {severity} Severity',
            'snapshot_path': snapshot_path
        }
        
        # Read existing alerts
        try:
            with open(self.log_file, 'r', encoding='utf-8') as f:
                alerts = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            alerts = []
        
        # Add new alert
        alerts.append(alert_data)
        
        # Save alerts
        with open(self.log_file, 'w', encoding='utf-8') as f:
            json.dump(alerts, f, indent=2)
        
        logging.info("Alert logged: %s severity, confidence: %.3f", severity, confidence)
    
    def save_snapshot(self, frame, confidence):
        """
        Save snapshot image when alert occurs
        
        Args:
            frame: Camera frame
            confidence (float): Detection confidence
            
        Returns:
            str: Path to saved snapshot
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"snapshots/intrusion_{timestamp}_conf_{confidence:.2f}.jpg"
        cv2.imwrite(filename, frame)
        return filename
    
    def play_alert_sound(self):
        """Play beep sound on detection"""
        if self.enable_sound:
            try:
                # Simple beep using system bell
                print('\a')  # System bell
            except Exception as e:
                logging.warning(f"Could not play alert sound: {e}")
    
    def draw_detection_box(self, frame, box, confidence, class_name):
        """
        Draw bounding box and information on frame
        
        Args:
            frame: Camera frame
            box: Bounding box coordinates
            confidence (float): Detection confidence
            class_name (str): Detected class name
        """
        x1, y1, x2, y2 = map(int, box)
        
        # Determine color based on confidence
        if confidence > 0.7:
            color = (0, 0, 255)  # Red for high confidence
            label = f"{class_name} {confidence:.2f} - HIGH"
        else:
            color = (0, 165, 255)  # Orange for medium confidence
            label = f"{class_name} {confidence:.2f} - MEDIUM"
        
        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Draw label background
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), color, -1)
        
        # Draw label text
        cv2.putText(frame, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    def process_frame(self, frame):
        """
        Process a single frame for intrusion detection
        
        Args:
            frame: Camera frame
            
        Returns:
            tuple: (processed_frame, person_detected, confidence)
        """
        # Run YOLO detection with optimized parameters
        results = self.model(
            frame, 
            conf=self.confidence_threshold,
            verbose=False,  # Reduce console output
            classes=[0]     # Only detect person class (class 0 in COCO)
        )
        
        person_detected = False
        max_confidence = 0
        
        # Process detections
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get class name and confidence
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    class_name = self.model.names[class_id]
                    
                    # Check if person is detected
                    if class_name == 'person':
                        person_detected = True
                        max_confidence = max(max_confidence, confidence)
                        
                        # Draw bounding box
                        self.draw_detection_box(frame, box.xyxy[0], confidence, class_name)
        
        return frame, person_detected, max_confidence
    
    def run_detection(self):
        """Main detection loop"""
        logging.info("Starting intrusion detection...")
        print("\nDetection started. Monitoring for intrusions...")
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while self.running:
                loop_start = time.time()
                
                # Read frame from camera
                ret, frame = self.cap.read()
                if not ret:
                    logging.error("Failed to read from camera")
                    break
                
                # Flip frame horizontally (mirror effect)
                frame = cv2.flip(frame, 1)
                
                # Process frame for detection
                processed_frame, person_detected, confidence = self.process_frame(frame)
                
                # Handle intrusion detection
                current_time = time.time()
                if person_detected and (current_time - self.last_alert_time > self.alert_cooldown):
                    # Determine severity
                    severity = self.get_alert_severity(confidence)
                    
                    # Print alert
                    print(f"\n{'='*50}")
                    print(f"INTRUSION DETECTED!")
                    print(f"Severity: {severity}")
                    print(f"Confidence: {confidence:.3f}")
                    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                    print(f"{'='*50}\n")
                    
                    # Play alert sound
                    self.play_alert_sound()
                    
                    # Save snapshot if enabled
                    snapshot_path = None
                    if self.save_snapshots:
                        snapshot_path = self.save_snapshot(processed_frame, confidence)
                    
                    # Log alert
                    self.log_alert(confidence, severity, snapshot_path)
                    
                    # Update last alert time
                    self.last_alert_time = current_time
                
                # Add status text to frame
                status_text = "Monitoring..." if not person_detected else f"Person Detected! ({confidence:.2f})"
                cv2.putText(processed_frame, status_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Add timestamp and FPS
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                cv2.putText(processed_frame, timestamp, (10, processed_frame.shape[0] - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                frame_count += 1
                if frame_count % 30 == 0:  # Calculate FPS every 30 frames
                    elapsed_time = time.time() - start_time
                    fps = frame_count / elapsed_time
                    cv2.putText(processed_frame, f"FPS: {fps:.1f}", (10, processed_frame.shape[0] - 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Display frame
                cv2.imshow('Intrusion Detection System', processed_frame)
                
                # Check for quit key
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # 'q' or ESC
                    print("\nQuit key pressed. Shutting down...")
                    break
                
                # Frame rate limiting
                loop_time = time.time() - loop_start
                if loop_time < self.frame_delay:
                    time.sleep(self.frame_delay - loop_time)
        
        except KeyboardInterrupt:
            print("\nKeyboard interrupt received. Shutting down...")
            logging.info("Detection stopped by user")
        
        except Exception as e:
            print(f"\nError occurred: {e}")
            logging.error(f"Detection error: {e}")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Cleanup resources"""
        if not self.stopped:
            print("Cleaning up resources...")
            
            if self.cap:
                self.cap.release()
                self.cap = None
            
            cv2.destroyAllWindows()
            
            # Force close all OpenCV windows
            for i in range(4):
                cv2.waitKey(1)
            
            self.stopped = True
            self.running = False
            
            logging.info("Resources cleaned up")
            print("Cleanup complete. Goodbye!")

def main() -> None:
    """Main function to run the intrusion detection system"""
    print("="*60)
    print("AI-BASED INTRUSION DETECTION SYSTEM")
    print("="*60)
    print("\nInitializing system...")
    
    try:
        # Create detector instance
        detector = IntrusionDetector(
            confidence_threshold=0.5,
            enable_sound=True,
            save_snapshots=True
        )
        
        print("\nSystem ready!")
        print("Press 'q' or ESC to quit")
        print("\nStarting detection...")
        
        # Run detection
        detector.run_detection()
        
    except (RuntimeError, ImportError, OSError) as e:
        print(f"Error: {e}")
        logging.error("System error: %s", e)

if __name__ == "__main__":
    main()
