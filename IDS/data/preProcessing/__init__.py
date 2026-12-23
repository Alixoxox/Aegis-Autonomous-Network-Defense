"""Aegis Data PreProcessing Package.

Contains dataset normalization, validation, cleaning, feature engineering,
and modular enterprise/attack telemetry ingestion adapters.
"""

def __getattr__(name: str):
    if name == "adapters":
        from importlib import import_module

        return import_module(".adapters", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "adapters",
]
