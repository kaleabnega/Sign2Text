"""Opt-in device test. Start the installed bridge at its Ready screen first."""

import os
import re
import subprocess
from pathlib import Path
from xml.etree import ElementTree

import pytest

from sign2text.android import phone_clip


pytestmark = pytest.mark.skipif(
    os.environ.get("SIGN2TEXT_USB_TEST") != "1", reason="requires a dedicated Android test session"
)


def bridge_controls():
    result = subprocess.run(
        ["adb", "-d", "shell", "-tt", "uiautomator", "dump", "/dev/tty"],
        capture_output=True, text=True, check=True, timeout=15,
    ).stdout
    assert "<hierarchy" in result, "Unlock Android and leave Sign2Text Bridge open."
    tree = ElementTree.fromstring(result[result.index("<hierarchy"):result.index("</hierarchy>") + 12])
    return {
        node.get("text").casefold(): node.get("bounds")
        for node in tree.iter("node")
        if node.get("package") == "org.sign2text.bridge" and node.get("enabled") == "true"
    }


def tap(controls, label):
    assert label in controls, f"Expected enabled bridge control {label}"
    x, y, right, bottom = map(int, re.findall(r"\d+", controls[label]))
    subprocess.run(["adb", "-d", "shell", "input", "tap", str((x + right) // 2),
                    str((y + bottom) // 2)], timeout=5, check=True)


def test_cancel_then_reopen_clip_listener():
    pattern = Path(__file__).resolve().parents[1] / "android-bridge/src/main/res/raw/test_pattern.mp4"
    start = "test usb with color bars"
    controls = bridge_controls()
    assert "ready" in controls and "choose recorded sign" in controls
    tap(controls, start)
    tap(bridge_controls(), "cancel transfer")
    controls = bridge_controls()
    assert "clip transfer canceled." in controls
    tap(controls, start)
    assert "cancel transfer" in bridge_controls(), "Second offer failed after cancellation"
    with phone_clip() as received:
        assert received.read_bytes() == pattern.read_bytes()
    assert "clip sent to the laptop." in bridge_controls()
