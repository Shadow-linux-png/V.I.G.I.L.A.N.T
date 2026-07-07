#!/usr/bin/env python3
"""
Simple run script for intrusion detection system
"""

import subprocess
import sys
import os

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 8):
        print("Error: Python 3.8 or higher is required")
        print(f"Current version: {sys.version}")
        return False
    return True

def install_dependencies():
    """Install required dependencies"""
    print("Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("Dependencies installed successfully!")
        return True
    except subprocess.CalledProcessError:
        print("Failed to install dependencies")
        return False

def run_setup_test():
    """Run setup test to verify everything works"""
    print("Running setup test...")
    try:
        result = subprocess.run([sys.executable, "test_setup.py"], 
                              capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("Warnings/Errors:")
            print(result.stderr)
        return result.returncode == 0
    except Exception as e:
        print(f"Setup test failed: {e}")
        return False

def run_intrusion_detection():
    """Run the main intrusion detection system"""
    print("Starting intrusion detection system...")
    try:
        subprocess.run([sys.executable, "intrusion_detector.py"])
    except KeyboardInterrupt:
        print("\nSystem stopped by user")
    except Exception as e:
        print(f"Error running intrusion detection: {e}")

def main():
    """Main function"""
    print("="*60)
    print("AI-BASED INTRUSION DETECTION SYSTEM")
    print("="*60)
    
    # Check Python version
    if not check_python_version():
        return
    
    # Check if requirements.txt exists
    if not os.path.exists("requirements.txt"):
        print("Error: requirements.txt not found")
        return
    
    # Ask user if they want to install dependencies
    install_deps = input("\nDo you want to install/update dependencies? (y/n): ").lower().strip()
    if install_deps in ['y', 'yes']:
        if not install_dependencies():
            print("Failed to install dependencies. Please install manually:")
            print("pip install -r requirements.txt")
            return
    
    # Run setup test
    run_test = input("\nDo you want to run setup test? (y/n): ").lower().strip()
    if run_test in ['y', 'yes']:
        if not run_setup_test():
            proceed = input("Setup test failed. Continue anyway? (y/n): ").lower().strip()
            if proceed not in ['y', 'yes']:
                return
    
    # Start intrusion detection
    print("\n" + "="*60)
    print("READY TO START INTRUSION DETECTION")
    print("="*60)
    print("\nPress Ctrl+C to stop the system")
    input("\nPress Enter to start...")
    
    run_intrusion_detection()

if __name__ == "__main__":
    main()
