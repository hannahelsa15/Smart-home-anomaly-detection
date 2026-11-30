
from datetime import datetime, timezone

from scapy.all import (
     sniff, IP, IPv6, TCP, UDP, ICMP, ICMPv6ND_RA,
     ARP, IGMP, Raw
)


def extract_packet_features(packet):
    """Extract network metadata without retaining raw payload."""

    features = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "src_ip": None,
        "dst_ip": None,
        "src_port": 0,
        "dst_port": 0,
        "proto": "OTHER",
        "packet_length": len(packet),
        "payload_length": 0,
        "direction": "UNKNOWN",
    }

    # IPv4 and IPv6 addresses
    if IP in packet:
        features["src_ip"] = packet[IP].src
        features["dst_ip"] = packet[IP].dst

    elif IPv6 in packet:
        features["src_ip"] = packet[IPv6].src
        features["dst_ip"] = packet[IPv6].dst

    # Transport protocols
    if TCP in packet:
        features["proto"] = "TCP"
        features["src_port"] = packet[TCP].sport
        features["dst_port"] = packet[TCP].dport
        features["payload_length"] = len(bytes(packet[TCP].payload))

    elif UDP in packet:
        features["proto"] = "UDP"
        features["src_port"] = packet[UDP].sport
        features["dst_port"] = packet[UDP].dport
        features["payload_length"] = len(bytes(packet[UDP].payload))

    elif ICMP in packet:
        features["proto"] = "ICMP"

    elif IPv6 in packet and packet[IPv6].nh == 58:
         features["proto"] = "ICMPv6"
    
    elif IGMP in packet:
        features["proto"] = "IGMP"

    elif ARP in packet:
        features["proto"] = "ARP"

    # Payload length for other packet types
    if features["proto"] not in ("TCP", "UDP") and Raw in packet:
        features["payload_length"] = len(packet[Raw].load)

    return features


def process_packet(packet):
    """Display extracted metadata."""

    features = extract_packet_features(packet)

    print(
        f"[{features['timestamp']}] "
        f"{features['proto']} | "
        f"{features['src_ip']}:{features['src_port']} -> "
        f"{features['dst_ip']}:{features['dst_port']} | "
        f"Size: {features['packet_length']} bytes | "
        f"Payload: {features['payload_length']} bytes"
    )


def start_capture(interface="wlan0"):
    """Start live packet capture."""

    print(f"Starting live capture on {interface}...")
    print("Press CTRL+C to stop.\n")

    try:
        sniff(
            iface=interface,
            prn=process_packet,
            store=False
        )

    except KeyboardInterrupt:
        print("\nPacket capture stopped.")

    except PermissionError:
        print("Permission denied. Run with sudo.")

    except Exception as error:
        print(f"Capture error: {error}")


if __name__ == "__main__":
    start_capture()
