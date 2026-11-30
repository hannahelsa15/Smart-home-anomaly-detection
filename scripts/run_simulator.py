"""
run_simulator.py
================
CLI Runner for the ESP32 Fleet Telemetry Simulator.

Usage Examples:
---------------
    # 1. Normal baseline telemetry
    python ml/scripts/run_simulator.py --scenario normal --count 2

    # 2. Single sensor glitch (tested by CETI false alarm suppression)
    python ml/scripts/run_simulator.py --scenario glitch

    # 3. Coordinated Mirai botnet attack (tested by CETI >= 70% consensus)
    python ml/scripts/run_simulator.py --scenario mirai

    # 4. Continuous live background streaming
    python ml/scripts/run_simulator.py --scenario live --delay 2.0

Author: Auto-generated for Final Year Project
"""

import sys
from pathlib import Path

# Add src to python path
_ML_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ML_DIR))

from src.gateway.esp32_simulator import main

if __name__ == "__main__":
    main()
