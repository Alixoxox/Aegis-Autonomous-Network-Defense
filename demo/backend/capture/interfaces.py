"""Windows network interface enumeration using Scapy + psutil."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import psutil
from scapy.all import get_working_ifaces


def list_network_interfaces() -> List[Dict[str, Any]]:
    """Enumerate available Windows network interfaces with IP, MAC, and status."""
    stats = psutil.net_if_stats()
    ifaces: List[Dict[str, Any]] = []
    seen_ids = set()

    for iface in get_working_ifaces():
        name = str(getattr(iface, "name", "") or "")
        network_name = str(getattr(iface, "network_name", "") or name)
        if not network_name or network_name in seen_ids:
            continue
        seen_ids.add(network_name)

        description = str(getattr(iface, "description", "") or name)
        ip = str(getattr(iface, "ip", "") or "")
        mac = str(getattr(iface, "mac", "") or "")
        is_loopback = "loopback" in name.lower() or "loopback" in network_name.lower() or ip == "127.0.0.1"

        st = stats.get(name)
        is_up = bool(st.isup) if st is not None else (bool(ip) or is_loopback)
        speed_mbps = int(st.speed) if st is not None and st.speed else 0

        kind = "loopback" if is_loopback else (
            "wifi" if ("wi-fi" in name.lower() or "wlan" in name.lower() or "wireless" in description.lower())
            else ("ethernet" if ("ethernet" in name.lower() or "eth" in name.lower()) else "virtual")
        )

        ifaces.append({
            "id": network_name,
            "name": name or description,
            "description": description,
            "ip": ip or None,
            "mac": mac or None,
            "status": "up" if is_up else "down",
            "is_up": is_up,
            "is_loopback": is_loopback,
            "kind": kind,
            "speed_mbps": speed_mbps,
        })

    # Sort: Wi-Fi and Ethernet up interfaces first, then Loopback, then others
    priority = {"wifi": 0, "ethernet": 1, "loopback": 2, "virtual": 3}
    ifaces.sort(key=lambda x: (0 if x["is_up"] else 1, priority.get(x["kind"], 9), x["name"].lower()))
    return ifaces


def resolve_interface(identifier: Optional[str]) -> Dict[str, Any]:
    """Resolve an interface by id, name, or description, or pick the best active default."""
    ifaces = list_network_interfaces()
    if not ifaces:
        raise RuntimeError("No working Npcap/Scapy network interfaces found.")
    if identifier:
        needle = identifier.strip().lower()
        for item in ifaces:
            if (
                item["id"].lower() == needle
                or item["name"].lower() == needle
                or item["description"].lower() == needle
            ):
                return item
        if needle == "loopback":
            for item in ifaces:
                if item["is_loopback"]:
                    return item
        for item in ifaces:
            if needle in item["name"].lower() or needle in item["description"].lower():
                return item
        raise ValueError(f"Network interface {identifier!r} not found.")

    # Default: first active Wi-Fi or Ethernet interface, else first up interface
    for item in ifaces:
        if item["is_up"] and item["kind"] in {"wifi", "ethernet"}:
            return item
    return ifaces[0]
