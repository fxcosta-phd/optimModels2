"""Helpers that keep deprecated import paths and names working while warning about them.

Functionality for stoichiometric, GECKO and community models moved to
``optimModels.experimental``. The old modules keep resolving the moved names
through a module-level ``__getattr__`` (PEP 562), so importing them does not
require the optional dependencies (cobra, geckopy) until a moved name is used.

Names that used the "EA" abbreviation were renamed to spell out "evolutionary algorithm"
(e.g. ``EAConfigurations`` -> ``EvolutionaryAlgorithmConfigurations``); the old names
resolve the same way.

See MIGRATION.md at the repository root for how to update imports.
"""
import importlib
import os
import warnings

MIGRATION_GUIDE = "MIGRATION.md"

# Attribute warnings to the user's code, not to optimModels or the import machinery.
_SKIP_FRAMES = (
    os.path.dirname(os.path.abspath(__file__)),
    os.path.dirname(os.path.abspath(importlib.__file__)),
    "<frozen importlib",
)


def warn_deprecated(message):
    warnings.warn(message, DeprecationWarning, skip_file_prefixes=_SKIP_FRAMES)


def moved_attributes(old_module, moved):
    """Build a module ``__getattr__`` that resolves names moved to other modules.

    Args:
        old_module (str): Dotted name of the module that used to define the names.
        moved (dict): ``{name: new_module_dotted_name}``.

    Returns:
        callable: Function to assign to the old module's ``__getattr__``.
    """

    def __getattr__(name):
        new_module = moved.get(name)
        if new_module is None:
            raise AttributeError(f"module {old_module!r} has no attribute {name!r}")
        warn_deprecated(
            f"'{old_module}.{name}' has moved to '{new_module}.{name}'. Importing it from "
            f"'{old_module}' is deprecated and will stop working in a future release. "
            f"See {MIGRATION_GUIDE} for how to update your imports."
        )
        return getattr(importlib.import_module(new_module), name)

    return __getattr__


def renamed_attributes(old_module, new_module, renamed):
    """Build a module ``__getattr__`` that resolves names that were renamed.

    Args:
        old_module (str): Dotted name of the module where the old names are looked up.
        new_module (str): Dotted name of the module that defines the new names (may be ``old_module``).
        renamed (dict): ``{old_name: new_name}``.

    Returns:
        callable: Function to assign to the old module's ``__getattr__``.
    """

    def __getattr__(name):
        new_name = renamed.get(name)
        if new_name is None:
            raise AttributeError(f"module {old_module!r} has no attribute {name!r}")
        warn_renamed(f"{old_module}.{name}", f"{new_module}.{new_name}")
        return getattr(importlib.import_module(new_module), new_name)

    return __getattr__


def warn_renamed(old_name, new_name):
    """Warn that a function, class, method or argument was renamed."""
    warn_deprecated(
        f"'{old_name}' has been renamed to '{new_name}'. The old name is deprecated and will "
        f"stop working in a future release. See {MIGRATION_GUIDE}."
    )


def warn_moved_module(old_module, new_module):
    """Warn that a whole module now lives elsewhere (used by shim modules)."""
    warn_deprecated(
        f"The module '{old_module}' has moved to '{new_module}'. Importing '{old_module}' "
        f"is deprecated and will stop working in a future release. "
        f"See {MIGRATION_GUIDE} for how to update your imports."
    )
