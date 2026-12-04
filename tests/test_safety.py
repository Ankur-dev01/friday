from friday.safety import Tier, check


def test_known_tiers():
    assert check("open_app").tier is Tier.GREEN
    assert check("open_app").allowed
    assert check("send_message").needs_confirmation
    assert check("delete_file").tier is Tier.RED
    assert check("format_drive").tier is Tier.BLACK
    assert not check("format_drive").allowed


def test_unknown_action_is_risky_not_green():
    v = check("something_new")
    assert v.tier is Tier.RED and not v.allowed and v.needs_confirmation


def test_system_folders_blocked():
    assert check("create_file", {"path": r"C:\Windows\System32\x.txt"}).tier is Tier.BLACK
    assert check("move_files", {"dest": r"C:\Program Files\App"}).tier is Tier.BLACK
    assert check("read_file", {"path": r"C:\Windows\win.ini"}).tier is Tier.GREEN
    assert check("create_file", {"path": r"C:\Users\ankur\notes.txt"}).tier is Tier.GREEN


def test_dangerous_commands_blocked():
    for cmd in ["format D:", "reg delete HKLM\\Software\\X", "rd /s /q C:\\", "Set-MpPreference -DisableRealtimeMonitoring $true"]:
        assert check("run_script", {"command": cmd}).tier is Tier.BLACK, cmd
    assert check("run_script", {"command": "Get-Date"}).tier is Tier.RED
