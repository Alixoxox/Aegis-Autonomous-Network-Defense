import type { SelectOption } from "../components/SelectField";
import type { NetworkInterface } from "../types/aegis";

export function interfaceSelectOptions(interfaces: NetworkInterface[]): SelectOption[] {
  return interfaces.map((iface) => ({
    value: iface.id,
    label: iface.name,
    description: `${iface.ip ?? "No IP"}${iface.mac ? ` · ${iface.mac}` : ""} · ${iface.description}`,
    badge: `${iface.kind.toUpperCase()} · ${iface.status.toUpperCase()}`,
    badgeTone: iface.is_up ? (iface.is_loopback ? "blue" : "emerald") : "neutral",
  }));
}
