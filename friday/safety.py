"""The safety gate.

Every action FRIDAY takes on the computer passes through ``check()`` first. The AI can
only *propose* actions; this fixed code decides. Phase 0 has no computer actions yet,
but the gate is in place so every skill added later is covered from day one.

Tiers:
    GREEN  just do it          (open an app, volume, search)
    AMBER  say it back first   (send a message, place a call, move many files)
    RED    clear spoken yes    (delete, system settings, anything with money or passwords)
    BLACK  never               (format a drive, edit the registry, permanent delete)
Unknown actions are treated as RED, never GREEN.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from pathlib import PureWindowsPath


class Tier(str, Enum):
    GREEN = "green"
    AMBER = "amber"
    RED = "red"
    BLACK = "black"


ACTION_TIERS: dict[str, Tier] = {
    # built-in voice commands
    "stop": Tier.GREEN,
    "time": Tier.GREEN,
    "date": Tier.GREEN,
    "mute": Tier.GREEN,
    "offline_on": Tier.GREEN,
    "offline_off": Tier.GREEN,
    # coming in Phase 1
    "open_app": Tier.GREEN,
    "switch_window": Tier.GREEN,
    "volume": Tier.GREEN,
    "media": Tier.GREEN,
    "open_url": Tier.GREEN,
    "web_search": Tier.GREEN,
    "read_file": Tier.GREEN,
    "create_file": Tier.GREEN,
    "send_message": Tier.AMBER,
    "call": Tier.AMBER,
    "move_files": Tier.AMBER,
    "rename_files": Tier.AMBER,
    "install_app": Tier.AMBER,
    "delete_file": Tier.RED,
    "close_app": Tier.RED,
    "system_setting": Tier.RED,
    "run_script": Tier.RED,
    "payment": Tier.RED,
    "format_drive": Tier.BLACK,
    "edit_registry": Tier.BLACK,
    "disable_antivirus": Tier.BLACK,
    "permanent_delete": Tier.BLACK,
    "share_password": Tier.BLACK,
}

_PROTECTED_DIRS = [
    PureWindowsPath(p.lower())
    for p in (
        r"C:\Windows",
        r"C:\Program Files",
        r"C:\Program Files (x86)",
        r"C:\ProgramData",
        r"C:\System Volume Information",
        r"C:\Recovery",
    )
]

_BLACK_COMMANDS = re.compile(
    r"\b(format(-volume)?|diskpart|reg(\.exe)?\s+(add|delete)|bcdedit|vssadmin|cipher\s+/w|"
    r"set-mppreference|remove-item\b.*-recurse.*[a-z]:\\\s*$|rd\s+/s|rmdir\s+/s|del\s+/[fsq]|"
    r"shutdown|takeown|icacls)\b",
    re.I,
)


@dataclass
class Verdict:
    tier: Tier
    allowed: bool  # may it run without asking?
    needs_confirmation: bool
    reason: str


def _is_protected(path: str) -> bool:
    try:
        p = PureWindowsPath(str(path).lower())
        return any(p == d or d in p.parents for d in _PROTECTED_DIRS)
    except (TypeError, ValueError):
        return True


def check(action: str, args: dict | None = None) -> Verdict:
    args = args or {}
    tier = ACTION_TIERS.get(action, Tier.RED)
    reason = "known action" if action in ACTION_TIERS else "unknown action, treated as risky"

    # Anything that touches system folders or runs a destructive command is blocked.
    # Reading is fine anywhere; changing anything inside a system folder is not.
    if action != "read_file":
        for key in ("path", "src", "dest", "target"):
            if key in args and _is_protected(args[key]):
                tier, reason = Tier.BLACK, f"{args[key]} is a protected system folder"
    if "command" in args and _BLACK_COMMANDS.search(str(args["command"])):
        tier, reason = Tier.BLACK, "that command could damage the system"

    return Verdict(
        tier=tier,
        allowed=tier == Tier.GREEN,
        needs_confirmation=tier in (Tier.AMBER, Tier.RED),
        reason=reason,
    )
