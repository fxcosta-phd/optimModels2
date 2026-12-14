"""Deprecated location: FBA moved to optimModels.experimental.stoic.analysis (see MIGRATION.md)."""
from optimModels._deprecation import moved_attributes

__getattr__ = moved_attributes(__name__, {"FBA": "optimModels.experimental.stoic.analysis"})
