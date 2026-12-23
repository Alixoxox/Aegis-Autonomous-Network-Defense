"""AEGIS Live Host IPS Sidecar package."""

from __future__ import annotations

__version__ = "0.2.0"

from IPS.sidecar.enforcer import (
    BaseEnforcer,
    DryRunEnforcer,
    EnforcementResult,
    SimulatedEnforcer,
    WindowsFirewallEnforcer,
    validate_ip,
)
from IPS.sidecar.guardrails import (
    ActiveBlock,
    AllowlistEntry,
    GuardrailOutcome,
    GuardrailsConfig,
    GuardrailsManager,
    HostProtectionDetector,
    IPSMode,
)
from IPS.sidecar.policy import HostIPSAction, PolicyConfig, PolicyDecision, PolicyEngine
from IPS.sidecar.store import IPSStore

__all__ = [
    "__version__",
    "ActiveBlock",
    "AllowlistEntry",
    "BaseEnforcer",
    "DryRunEnforcer",
    "EnforcementResult",
    "GuardrailOutcome",
    "GuardrailsConfig",
    "GuardrailsManager",
    "HostIPSAction",
    "HostProtectionDetector",
    "IPSMode",
    "IPSStore",
    "PolicyConfig",
    "PolicyDecision",
    "PolicyEngine",
    "SimulatedEnforcer",
    "WindowsFirewallEnforcer",
    "validate_ip",
]
