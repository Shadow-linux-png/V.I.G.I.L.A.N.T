#!/usr/bin/env python3
"""
Simple dependency installer for VIGILANT AI
"""

import subprocess
import sys

def install_package(package):
    """Install a single package"""
    try:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"  {package} installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"  Failed to install {package}: {e}")
        return False

def main():
    """Install all required packages"""
    print("="*60)
    print("VIGILANT AI - Dependency Installer")
    print("="*60)
    
    # Core packages in order of dependency
    packages = [
        "opencv-python",
        "numpy", 
        "Pillow",
        "ultralytics",
        "torch",
        "torchvision",
        "fastapi",
        "uvicorn",
        "websockets",
        "python-multipart",
        "aiofiles",
        "playsound"
    ]
    
    failed_packages = []
    
    for package in packages:
        if not install_package(package):
            failed_packages.append(package)
    
    print("\n" + "="*60)
    if failed_packages:
        print(f"Failed to install: {', '.join(failed_packages)}")
        print("Try installing manually:")
        for pkg in failed_packages:
            print(f"  pip install {pkg}")
    else:
        print("All packages installed successfully!")
        print("\nYou can now run:")
        print("  python run_web.py")
    print("="*60)

if __name__ == "__main__":
    main()
