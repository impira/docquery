"""Pydantic imports for DocQuery's argument validators."""

try:
    from pydantic.v1 import validate_arguments
    from pydantic.v1.fields import ModelField
except ImportError:
    from pydantic import validate_arguments
    from pydantic.fields import ModelField


__all__ = ["ModelField", "validate_arguments"]
