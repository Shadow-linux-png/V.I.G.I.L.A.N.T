#!/usr/bin/env python3
"""
Run script for VIGILANT AI Web Interface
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
    print("Installing dependencies for web interface...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("Dependencies installed successfully!")
        return True
    except subprocess.CalledProcessError:
        print("Failed to install dependencies")
        return False

def main():
    """Main function"""
    print("="*60)
    print("VIGILANT AI - WEB INTERFACE")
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
    
    print("\n" + "="*60)
    print("STARTING VIGILANT AI WEB INTERFACE")
    print("="*60)
    print("\nServer will start at: http://localhost:8000")
    print("Open your browser and navigate to the above URL")
    print("\nPress Ctrl+C to stop the server")
    print("="*60)
    
    # Start the web server
    try:
        import uvicorn
        from app import app
        
        uvicorn.run(app, host="0.0.0.0", port=8000)
    except ImportError as e:
        print(f"Import error: {e}")
        print("Please install dependencies: pip install -r requirements.txt")
    except KeyboardInterrupt:
        print("\nServer stopped by user")
    except Exception as e:
        print(f"Error starting server: {e}")

if __name__ == "__main__":
    main()
