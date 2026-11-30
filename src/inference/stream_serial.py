import serial
import json
from ml.src.inference.unified_inference import process_packet

# Open serial port with a 1-second timeout so it never freezes permanently
SERIAL_PORT = '/dev/ttyACM0'
BAUD_RATE = 115200

print(f"Opening serial port {SERIAL_PORT} at {BAUD_RATE} baud...")
try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1.0)
    ser.flushInput()
except Exception as e:
    print(f"❌ Error opening serial port: {e}")
    exit(1)

print("✅ Streaming and running live inference... (Waiting for ESP32 packets)")

while True:
    try:
        raw_line = ser.readline()
        if not raw_line:
            # Timeout reached, loop again (prevents freezing)
            continue
            
        line = raw_line.decode('utf-8', errors='ignore').strip()
        if line:
            # Uncomment the line below if you want to inspect raw incoming strings:
            # print(f"RAW DEBUG: {line}")
            
            try:
                data = json.loads(line)
                process_packet(data,ser)
            except json.JSONDecodeError:
                # If it's not valid JSON yet (like a boot message), ignore quietly
                continue
                
    except KeyboardInterrupt:
        print("\nStopping live stream.")
        break
    except Exception as e:
        print(f"⚠️ Stream error: {e}")
