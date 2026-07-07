#!/usr/bin/env python3
"""
Test script to verify intrusion detection setup
"""

import os

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing imports...")
    
    packages = [
        ('cv2', 'OpenCV'),
        ('ultralytics', 'YOLOv8'),
        ('numpy', 'NumPy'),
        ('PIL', 'Pillow'),
        ('torch', 'PyTorch'),
        ('playsound', 'Playsound')
    ]
    
    for package, name in packages:
        try:
            __import__(package)
            print(f"  {name}: OK")
        except ImportError as e:
            print(f"  {name}: FAILED - {e}")
            return False
    
    return True

def test_directories():
    """Test if required directories exist"""
    print("\nTesting directories...")
    
    dirs = ['logs', 'snapshots']
    for dir_name in dirs:
        if os.path.exists(dir_name):
            print(f"  {dir_name}/: OK")
        else:
            print(f"  {dir_name}/: MISSING")
            os.makedirs(dir_name, exist_ok=True)
            print(f"  {dir_name}/: CREATED")

def test_camera():
    """Test if camera can be accessed"""
    print("\nTesting camera access...")
    
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"  Camera: OK (Resolution: {frame.shape[1]}x{frame.shape[0]})")
                cap.release()
                return True
            else:
                print("  Camera: FAILED - Could not read frame")
                cap.release()
                return False
        else:
            print("  Camera: FAILED - Could not open camera")
            return False
    except (ImportError, OSError, RuntimeError) as e:
        print(f"  Camera: FAILED - {e}")
        return False

def test_yolo_model():
    """Test if YOLO model can be loaded"""
    print("\nTesting YOLO model...")
    
    try:
        from ultralytics import YOLO
        YOLO('yolov8n.pt')  # Test loading without storing
        print("  YOLO Model: OK (yolov8n.pt loaded)")
        return True
    except (ImportError, RuntimeError, OSError) as e:
        print(f"  YOLO Model: FAILED - {e}")
        return False

def main():
    """Run all tests"""
    print("="*50)
    print("INTRUSION DETECTION SETUP TEST")
    print("="*50)
    
    all_passed = True
    
    # Test imports
    if not test_imports():
        all_passed = False
    
    # Test directories
    test_directories()
    
    # Test camera
    if not test_camera():
        all_passed = False
    
    # Test YOLO model
    if not test_yolo_model():
        all_passed = False
    
    print("\n" + "="*50)
    if all_passed:
        print("ALL TESTS PASSED! Ready to run intrusion detection.")
        print("\nRun: python intrusion_detector.py")
    else:
        print("SOME TESTS FAILED! Please fix issues before running.")
        print("\nCheck requirements.txt and install missing packages:")
        print("pip install -r requirements.txt")
    print("="*50)

if __name__ == "__main__":
    main()
