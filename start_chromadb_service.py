"""
Start ChromaDB Retrieval Service
"""
import subprocess
import sys
import webbrowser
import time

print("🚀 Starting ChromaDB Retrieval Service...")
print("-" * 50)
print("The service will start at: http://localhost:8001")
print("API Documentation will be at: http://localhost:8001/docs")
print("-" * 50)
print("\nStarting server...")

# Start the server
try:
    # Open browser after 3 seconds
    print("\n✨ Opening API documentation in browser in 3 seconds...")
    time.sleep(3)
    webbrowser.open("http://localhost:8001/docs")
    
    # Run the server
    subprocess.run([
        sys.executable, "-m", "uvicorn", 
        "app.main:app", 
        "--reload", 
        "--port", "8001",
        "--host", "0.0.0.0"
    ], cwd="services/chromadb-retrieval")
    
except KeyboardInterrupt:
    print("\n\n👋 Server stopped by user")
except Exception as e:
    print(f"\n❌ Error: {e}")
