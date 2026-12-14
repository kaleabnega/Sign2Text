import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest
from dbus_fast import Variant

from sign2text import glasses as g


def test_protocol():
    # Real camera control response on A02S_V2.0.
    assert g.packet(0x41, b"\x03") == bytes.fromhex("bc410100ff4103")
    assert g.packet(0x41, g.START).hex() == "bc4104009e9c02011401"
    address = bytes([192, 168, 49, 182])
    event = g.packet(0x73, b"\x08" + address)
    assert g.stream_ip(event) == "192.168.49.182"
    assert g.stream_ip(event[:-1]) is None
    assert g.stream_ip(event[:-1] + b"\x00") is None
    assert g.stream_ip(g.packet(0x73, bytes([8, 127, 0, 0, 1]))) is None
    assert g.stream_ip(g.packet(0x73, bytes([8, 8, 8, 8, 8]))) is None


@pytest.mark.parametrize("scenario", ["no_peer", "late_ip", "early_ip"])
def test_preview_cleanup(monkeypatch, scenario):
    bus = Mock()
    monkeypatch.setattr(g, "MessageBus", Mock(return_value=Mock(connect=AsyncMock(return_value=bus))))
    writer, reader, wifi = Mock(), Mock(), AsyncMock()
    monkeypatch.setattr(g, "connect", AsyncMock(return_value=("AA:BB:CC:DD:FB:F8", writer, reader)))
    reader.get_interface.return_value.call_start_notify = AsyncMock()
    writes = []

    def respond(reply):
        notify = reader.get_interface.return_value.on_properties_changed.call_args.args[0]
        notify(g.CHAR, {"Value": Variant("ay", reply)}, [])

    address = g.packet(0x73, bytes([8, 192, 168, 49, 3]))

    async def send(message, options):
        writes.append(message)
        if message == g.packet(0x41, g.START):
            respond(address if scenario == "early_ip" else g.packet(0x41, b"\x03"))

    async def join(adapter, names):
        if scenario == "no_peer":
            raise RuntimeError("No Wi-Fi Direct peer.")
        if scenario == "late_ip":
            respond(address)

    wifi.join.side_effect = join
    writer.get_interface.return_value.call_write_value = send

    @asynccontextmanager
    async def discover():
        yield wifi, "adapter"

    monkeypatch.setattr(g, "discovery", discover)

    async def session():
        async with g.preview("M02S_FBF8") as source:
            assert source == "rtsp://192.168.49.3:8554/ch0"
            raise RuntimeError("stream ended")

    error = "No Wi-Fi Direct peer.*0x03" if scenario == "no_peer" else "stream ended"
    with pytest.raises(RuntimeError, match=error):
        asyncio.run(session())
    assert writes == [g.packet(0x41, g.START), g.packet(0x41, g.STOP)]
    wifi.join.assert_awaited_once_with("adapter", {"M02S_FBF8", "M02S_AABBCCDDFBF8"})
    bus.disconnect.assert_called_once()
