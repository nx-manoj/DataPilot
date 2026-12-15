import os
import sys
import subprocess

def launch_studio(port: int = 8501):
    """
    Launch the DataPilot Web Studio (Streamlit application).
    
    Args:
        port: The port to run the web application on (default: 8501)
    """
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("port must be an integer from 1 to 65535")
    try:
        import streamlit
    except ModuleNotFoundError as exc:
        if exc.name != "streamlit":
            raise
        raise ImportError("Install Studio with pip install 'datapilot-polars[studio]'") from exc
        
    app_path = os.path.join(os.path.dirname(__file__), "app.py")
    
    print(f"🚀 Launching DataPilot Web Studio on port {port}...")
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", app_path, "--server.port", str(port)], check=True)
    except KeyboardInterrupt:
        print("\n👋 DataPilot Web Studio closed.")
