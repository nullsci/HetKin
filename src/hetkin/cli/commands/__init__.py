"""Per-command-group modules for the HetKin CLI.

Each module owns one group's handlers plus the ``_add_*_parser`` function that
``hetkin.cli.parser.build_parser`` calls to register that group's subcommands.
Shared imports, constants, and helpers live in :mod:`hetkin.cli._shared`.
"""

from __future__ import annotations
