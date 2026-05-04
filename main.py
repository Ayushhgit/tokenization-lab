import sys
import subprocess
import os

def main():
    print("Welcome to Tokenization Intelligence System (TIS)!")
    print("Starting the interactive Streamlit dashboard...")
    
    # Path to the streamlit app
    ui_app = os.path.join(os.path.dirname(__file__), "ui", "app.py")
    
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", ui_app])
    except KeyboardInterrupt:
        print("\nShutting down TIS...")

if __name__ == "__main__":
    main()
