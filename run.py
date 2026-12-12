"""
One-command launcher for the Healthcare Insurance Fraud Detection Platform.
Usage: python run.py
"""

import uvicorn

if __name__ == "__main__":
    print("\nStarting Healthcare Insurance Fraud Detection Platform...")
    print("Dashboard URL : http://127.0.0.1:8000")
    print("API Docs URL  : http://127.0.0.1:8000/docs\n")
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
