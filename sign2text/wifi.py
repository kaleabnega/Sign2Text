"""Temporary Wi-Fi Direct link to a specific M02S peer via NetworkManager."""

import asyncio
import logging
from contextlib import asynccontextmanager

from dbus_fast import BusType, Message, MessageType, Variant
from dbus_fast.aio import MessageBus

NM = "org.freedesktop.NetworkManager"
ROOT = "/org/freedesktop/NetworkManager"
P2P = NM + ".Device.WifiP2P"


class WifiDirect:
    def __init__(self, bus):
        self.bus = bus

    async def call(self, path, interface, member, signature="", *body):
        reply = await asyncio.wait_for(self.bus.call(Message(
            destination=NM, path=path, interface=interface, member=member,
            signature=signature, body=list(body),
        )), timeout=10)
        if reply.message_type == MessageType.ERROR:
            raise RuntimeError(f"NetworkManager {member}: {reply.body}")
        return reply.body

    async def objects(self):
        result, = await self.call("/org/freedesktop", "org.freedesktop.DBus.ObjectManager", "GetManagedObjects")
        return result

    async def adapter(self):
        for path, interfaces in (await self.objects()).items():
            if P2P in interfaces and interfaces[NM + ".Device"]["State"].value == 30:  # disconnected
                return path
        raise RuntimeError("No free NetworkManager Wi-Fi Direct adapter. Check nmcli device.")

    async def join(self, adapter, names):
        for _ in range(40):
            objects = await self.objects()
            for path in objects[adapter][P2P]["Peers"].value:
                peer = objects[path][NM + ".WifiP2PPeer"]
                if peer["Name"].value.upper() in names:
                    await self.activate(adapter, peer["HwAddress"].value)
                    return
            await asyncio.sleep(0.5)
        raise RuntimeError("M02S Wi-Fi Direct peer not found. Check firmware and close HeyCyan.")

    async def activate(self, adapter, address):
        # Bind this volatile profile to our own bus connection. Disconnecting the
        # bus tears it down even if the process crashes. Keep other routes intact.
        profile = {
            "connection": {
                "id": Variant("s", "Sign2Text preview"),
                "type": Variant("s", "wifi-p2p"),
                "autoconnect": Variant("b", False),
            },
            "wifi-p2p": {"peer": Variant("s", address)},
            "ipv4": {"method": Variant("s", "auto"), "never-default": Variant("b", True)},
            "ipv6": {"method": Variant("s", "disabled")},
        }
        options = {"persist": Variant("s", "volatile"), "bind-activation": Variant("s", "dbus-client")}
        _, active, _ = await self.call(ROOT, NM, "AddAndActivateConnection2", "a{sa{sv}}ooa{sv}",
                                       profile, adapter, "/", options)
        for _ in range(50):
            state, = await self.call(active, "org.freedesktop.DBus.Properties", "Get", "ss",
                                     NM + ".Connection.Active", "State")
            if state.value == 2:
                return
            if state.value > 2:
                break
            await asyncio.sleep(0.5)
        raise RuntimeError("Wi-Fi Direct connection failed. Check NetworkManager logs.")


@asynccontextmanager
async def discovery():
    bus = await MessageBus(bus_type=BusType.SYSTEM).connect()
    try:
        wifi = WifiDirect(bus)
        adapter = await wifi.adapter()
        await wifi.call(adapter, P2P, "StartFind", "a{sv}", {"timeout": Variant("i", 25)})
        try:
            yield wifi, adapter
        finally:
            try:
                await wifi.call(adapter, P2P, "StopFind")
            except (RuntimeError, TimeoutError) as exc:
                logging.warning("Wi-Fi Direct discovery cleanup: %s", exc)
    finally:
        bus.disconnect()
