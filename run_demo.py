"""
Quick Start Script for Multimodal Parkinson's Detection Demo
Automatically sets up and runs the system
"""

import os
import sys
import subprocess
import time
from pathlib import Path

def check_requirements():
    """Check if required files and dependencies are available"""
    print("🔍 Checking system requirements...")
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ required")
        return False
    
    # Check if requirements.txt exists
    if not os.path.exists('requirements.txt'):
        print("❌ requirements.txt not found")
        return False
    
    # Check if data files exist
    if not os.path.exists('parkinsons1.csv'):
        print("❌ Voice data (parkinsons1.csv) not found")
        return False
    
    handwriting_dir = 'Parkinsons Hand Written Samples/Dataset/Dataset'
    if not os.path.exists(handwriting_dir):
        print("❌ Handwriting data directory not found")
        return False
    
    # Check if models directory exists
    models_dir = 'models'
    if not os.path.exists(models_dir):
        print("📁 Creating models directory...")
        os.makedirs(models_dir)
    
    print("✅ All requirements satisfied")
    return True

def install_dependencies():
    """Install required Python packages"""
    print("📦 Installing dependencies...")
    
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def train_models():
    """Train the models if they don't exist"""
    print("🤖 Checking for trained models...")
    
    models_exist = (
        os.path.exists('models/voice_model.pkl') and
        os.path.exists('models/handwriting_model.pth') and
        os.path.exists('models/fusion_model.pkl')
    )
    
    if models_exist:
        print("✅ Trained models found")
        return True
    
    print("🏋️ Training models...")
    print("⚠️  This may take 30-60 minutes depending on your system...")
    
    try:
        subprocess.check_call([sys.executable, 'train_models.py'])
        print("✅ Models trained successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to train models: {e}")
        return False

def run_streamlit_app():
    """Launch the Streamlit web application"""
    print("🚀 Launching Streamlit application...")
    print("📱 The app will open in your default browser")
    print("🔗 If it doesn't open automatically, go to: http://localhost:8501")
    print("\n" + "="*60)
    print("🧠 MULTIMODAL PARKINSON'S DETECTION SYSTEM")
    print("="*60)
    print("📋 Instructions:")
    print("1. Load the models from the sidebar")
    print("2. Upload a voice recording (WAV, MP3, M4A)")
    print("3. Upload a handwriting image (PNG, JPG)")
    print("4. Click 'Analyze' to get predictions")
    print("5. View explanations and download reports")
    print("\n⚠️  Press Ctrl+C to stop the application")
    print("="*60)
    
    try:
        subprocess.check_call(['streamlit', 'run', 'app.py'])
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to launch Streamlit app: {e}")
        return False
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
        return True

def main():
    """Main function to run the demo"""
    print("🧠 Multimodal Parkinson's Disease Detection System")
    print("=" * 60)
    
    # Step 1: Check requirements
    if not check_requirements():
        print("❌ System requirements not met. Please check the errors above.")
        return
    
    # Step 2: Install dependencies
    if not install_dependencies():
        print("❌ Failed to install dependencies. Please install manually:")
        print("   pip install -r requirements.txt")
        return
    
    # Step 3: Train models (if needed)
    if not train_models():
        print("❌ Failed to train models. You can train manually:")
        print("   python train_models.py")
        return
    
    # Step 4: Launch application
    print("\n🎉 Setup complete! Launching the application...")
    time.sleep(2)
    
    if not run_streamlit_app():
        print("❌ Failed to launch application")
        return
    
    print("👋 Demo completed successfully!")

if __name__ == "__main__":
    main()





