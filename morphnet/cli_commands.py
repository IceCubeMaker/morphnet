"""CLI command implementations for MorphNet (barrel module)."""
from __future__ import annotations

from morphnet.cli_gen import cmd_gen
from morphnet.cli_git import cmd_pull, cmd_sync
from morphnet.cli_inspect import (
    cmd_champions,
    cmd_demo,
    cmd_emergent,
    cmd_eval,
    cmd_problems,
    cmd_solve,
    _demo_problems,
    _print_champion_table,
    _print_group_table,
)
from morphnet.cli_train import (
    cmd_train,
    _is_tty,
    _load_config,
    _load_problems,
)

__all__ = [
    "cmd_demo",
    "cmd_gen",
    "cmd_train",
    "cmd_eval",
    "cmd_champions",
    "cmd_emergent",
    "cmd_problems",
    "cmd_solve",
    "cmd_sync",
    "cmd_pull",
    "_load_config",
    "_load_problems",
    "_is_tty",
    "_demo_problems",
    "_print_champion_table",
    "_print_group_table",
]
