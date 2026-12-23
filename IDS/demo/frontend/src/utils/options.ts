import type { SelectOption } from "../components/SelectField";
import type { NetworkInterface } from "../types/aegis";

export function interfaceSelectOptions(interfaces: NetworkInterface[]): SelectOption[] {
  return interfaces
    .filter((iface) => iface.is_up && iface.kind !== "virtual")
    .map((iface) => ({
      value: iface.id,
      label: iface.name,
      description: `${
        iface.is_loopback ? "Localhost only (127.0.0.1 / ::1)" : "Host traffic on this adapter"
      } · ${iface.ip ?? "No IP"}${iface.mac ? ` · ${iface.mac}` : ""} · ${iface.description}`,
      badge: `${iface.kind.toUpperCase()} · ${iface.status.toUpperCase()}`,
      badgeTone: iface.is_up ? (iface.is_loopback ? "blue" : "emerald") : "neutral",
    }));
}
