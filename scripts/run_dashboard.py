"""
run_dashboard.py
================
CLI Launcher for the Smart Home Security Dashboard.

Usage:
------
    python ml/scripts/run_dashboard.py
    python ml/scripts/run_dashboard.py --port 8501

Author: Auto-generated for Final Year Project
"""

import sys
import argparse
import subprocess
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Launch Smart Home Security Dashboard")
    parser.add_argument("--port", type=int, default=8501, help="Port to run Streamlit on (default: 8501)")
    parser.add_argument("--host", type=str, default="localhost", help="Host address (default: localhost)")
    args = parser.parse_args()

    ml_dir = Path(__file__).resolve().parent.parent
    dashboard_app = ml_dir / "src" / "dashboard" / "app.py"

    if not dashboard_app.exists():
        print(f"Error: Dashboard script not found at {dashboard_app}")
        sys.exit(1)

    print("=" * 70)
    print("      SMART HOME EDGE SECURITY & CETI DASHBOARD LAUNCHER")
    print("=" * 70)
    print(f"  • App Script : {dashboard_app}")
    print(f"  • Local URL  : http://{args.host}:{args.port}")
    print("=" * 70)

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(dashboard_app),
        f"--server.port={args.port}",
        f"--server.address={args.host}",
        "--browser.gatherUsageStats=false",
    ]

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n[INFO] Dashboard stopped by user.")

if __name__ == "__main__":
    main()
