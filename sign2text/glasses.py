"""M02S camera control via BlueZ, with video over Wi-Fi Direct.

Protocol references and firmware limitations are in README.md.
"""

import asyncio
import ipaddress
import re
import struct
from contextlib import asynccontextmanager

from dbus_fast import BusType, Variant
from dbus_fast.aio import MessageBus

from .wifi import discovery

WRITE = "de5bf72a-d711-4e47-af26-65e3012a5dc7"
NOTIFY = "de5bf729-d711-4e47-af26-65e3012a5dc7"
START = bytes.fromhex("02 01 14 01")
STOP = bytes.fromhex("02 01 15 01")
DEVICE = "org.bluez.Device1"
CHAR = "org.bluez.GattCharacteristic1"


def packet(command, payload):
    crc = 0xFFFF
    for value in payload:
        crc ^= value
        for _ in range(8):
            crc = (crc >> 1) ^ (0xA001 if crc & 1 else 0)
    return struct.pack("<BBHH", 0xBC, command, len(payload), crc) + payload


def stream_ip(data):
    if len(data) < 11 or data != packet(data[1], data[6:]):
        return None
    if data[1] == 0x73 and data[6] == 8:
        raw = data[7:11]
    elif data[1] == 0x41 and data[6:8] == b"\x02\x03" and len(data) >= 12:
        raw = data[8:12]
    else:
        return None
    ip = ipaddress.IPv4Address(bytes(raw))
    if ip.is_private and not (ip.is_loopback or ip.is_unspecified or ip.is_reserved):
        return str(ip)


async def proxy(bus, path):
    xml = await bus.introspect("org.bluez", path)
    return bus.get_proxy_object("org.bluez", path, xml)


async def find_device(bus, manager, name):
    objects = await manager.call_get_managed_objects()
    adapter = next((p for p, obj in objects.items() if "org.bluez.Adapter1" in obj), None)
    if adapter is None:
        raise RuntimeError("No Bluetooth adapter available")
    radio = (await proxy(bus, adapter)).get_interface("org.bluez.Adapter1")
    scanning = False
    try:
        for _ in range(24):
            matches = [p for p, obj in objects.items() if DEVICE in obj
                       and "Name" in obj[DEVICE] and obj[DEVICE]["Name"].value == name]
            if len(matches) > 1:
                raise RuntimeError(f"Multiple Bluetooth devices named {name}")
            if matches:
                return matches[0]
            if not scanning:
                await radio.call_start_discovery()
                scanning = True
            await asyncio.sleep(0.5)
            objects = await manager.call_get_managed_objects()
        raise RuntimeError(f"{name} not found. Turn on the glasses and close the phone app.")
    finally:
        if scanning:
            await radio.call_stop_discovery()


async def connect(bus, name):
    if not re.fullmatch(r"M02S_[0-9A-Fa-f]{4}", name):
        raise ValueError("Use the Bluetooth name printed by the glasses, e.g. M02S_FBF8")
    manager = (await proxy(bus, "/")).get_interface("org.freedesktop.DBus.ObjectManager")
    path = await find_device(bus, manager, name)
    device = (await proxy(bus, path)).get_interface(DEVICE)
    address = await device.get_address()
    # On dual-mode devices the first Connect can establish only classic audio.
    # A second Connect asks BlueZ to open the other bearer (GATT).
    for attempt in range(3):
        objects = await manager.call_get_managed_objects()
        chars = {obj[CHAR]["UUID"].value: p for p, obj in objects.items()
                 if p.startswith(path + "/") and CHAR in obj}
        if WRITE in chars and NOTIFY in chars and await device.get_connected():
            return address, await proxy(bus, chars[WRITE]), await proxy(bus, chars[NOTIFY])
        if attempt < 2:
            await asyncio.wait_for(device.call_connect(), 15)
            await asyncio.sleep(1)
    raise RuntimeError("M02S camera controls unavailable. Check the BLE connection and firmware.")


@asynccontextmanager
async def preview(name):
    bus = await MessageBus(bus_type=BusType.SYSTEM).connect()
    try:
        address, writer, reader = await connect(bus, name)
        print(f"Connected to {name}. Starting Wi-Fi Direct preview.", flush=True)
        ready = asyncio.get_running_loop().create_future()
        control_status = None

        def changed(interface, props, invalidated):
            nonlocal control_status
            if interface == CHAR and "Value" in props and not ready.done():
                message = bytes(props["Value"].value)
                # A02S V2 returned the same one-byte reply for preview start,
                # stop and media count. Its meaning is undocumented.
                if len(message) == 7 and message == packet(0x41, message[6:]):
                    control_status = message[6]
                ip = stream_ip(message)
                if ip:
                    ready.set_result(ip)

        async def send(payload):
            await writer.get_interface(CHAR).call_write_value(
                packet(0x41, payload), {"type": Variant("s", "command")})

        reader.get_interface("org.freedesktop.DBus.Properties").on_properties_changed(changed)
        await reader.get_interface(CHAR).call_start_notify()
        async with discovery() as (wifi, adapter):
            try:
                await send(START)
                try:
                    await wifi.join(adapter, {name.upper(), "M02S_" + address.replace(":", "").upper()})
                    try:
                        ip = await asyncio.wait_for(ready, 15)
                    except TimeoutError as exc:
                        raise RuntimeError("No camera IP received from M02S.") from exc
                except RuntimeError as exc:
                    if control_status is None:
                        raise
                    raise RuntimeError(
                        f"{exc} M02S control reply 0x{control_status:02X} (meaning unknown). "
                        "Check live preview in HeyCyan or import a sign with --clip."
                    ) from exc
                yield f"rtsp://{ip}:8554/ch0"
            finally:
                await send(STOP)
    finally:
        bus.disconnect()
