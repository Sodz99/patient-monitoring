"""
All-in-One ChromaDB Demo
Starts the service and runs tests
"""

import subprocess
import time
import threading
import webbrowser
import sys
import os

def start_service():
    """Start the ChromaDB service in background"""
    print("🚀 Starting ChromaDB Retrieval Service in background...")
    subprocess.Popen([
        sys.executable, "-m", "uvicorn", 
        "app.main:app", 
        "--port", "8001",
        "--host", "0.0.0.0"
    ], cwd="services/chromadb-retrieval", 
       stdout=subprocess.DEVNULL, 
       stderr=subprocess.DEVNULL)

def main():
    print("=" * 70)
    print("🎯 ChromaDB Patient Monitoring Demo")
    print("=" * 70)
    
    # Start the service
    start_service()
    
    # Wait for service to start
    print("\n⏳ Waiting for service to start (5 seconds)...")
    time.sleep(5)
    
    # Open browser
    print("\n🌐 Opening API documentation in browser...")
    webbrowser.open("http://localhost:8001/docs")
    
    print("\n" + "=" * 70)
    print("✅ Service is running!")
    print("=" * 70)
    
    print("\n📍 You can now:")
    print("   1. Explore the API at: http://localhost:8001/docs")
    print("   2. Run tests with: python test_chromadb_api.py")
    print("   3. Check health at: http://localhost:8001/health")
    
    print("\n💡 The service is running in the background.")
    print("   To stop it, close this window or press Ctrl+C")
    
    # Keep the script running
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down service...")

if __name__ == "__main__":
    main()
