package org.sign2text.bridge;

import android.bluetooth.BluetoothDevice;
import android.content.*;
import android.net.wifi.WpsInfo;
import android.net.wifi.p2p.*;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import androidx.core.content.ContextCompat;
import androidx.localbroadcastmanager.content.LocalBroadcastManager;
import com.oudmon.ble.base.bluetooth.*;
import com.oudmon.ble.base.communication.LargeDataHandler;
import com.oudmon.ble.base.communication.bigData.resp.GlassesDeviceNotifyListener;
import com.oudmon.ble.base.communication.bigData.resp.GlassesDeviceNotifyRsp;
import java.io.IOException;
import java.net.Inet4Address;
import java.net.InetAddress;
import java.util.Arrays;
import java.util.Locale;
import java.util.function.Consumer;

/** All connection state changes run on the activity's main thread. */
final class PreviewSession implements AutoCloseable {
    private static final String TAG = "Sign2Text";
    private static final int LISTENER = 321;
    private static boolean initialized;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final BridgeActivity activity;
    private final String address;
    private final Consumer<String> status, finish;
    private final WifiP2pManager manager;
    private WifiP2pManager.Channel channel;
    private BleOperateManager bluetooth;
    private LargeDataHandler sdk;
    private boolean closed, ready, started, joining, joined;
    private Inet4Address camera;
    private CameraPipe pipe;
    private SpeechPipe speech;
    private String stage = "Bluetooth";
    private String power = "";
    private boolean previewUnconfirmed;
    private final Runnable timeout = () -> {
        if (previewUnconfirmed && !joining) {
            fail("Camera did not confirm preview." + power
                + " Check battery and reconnect the glasses in HeyCyan. Close HeyCyan before retrying.");
        } else fail("Timed out waiting for " + stage + ".");
    };
    private final Runnable heartbeat = new Runnable() {
        @Override public void run() {
            if (closed) return;
            try {
                sdk.syncHeartBeat(4);
                ui.postDelayed(this, 5000);
            } catch (RuntimeException e) { fail("Bluetooth heartbeat failed."); }
        }
    };

    PreviewSession(BridgeActivity activity, String address, Consumer<String> status,
                   Consumer<String> finish) {
        this.activity = activity;
        this.address = address;
        this.status = status;
        this.finish = finish;
        manager = activity.getSystemService(WifiP2pManager.class);
    }

    private void show(String value) {
        if (closed) return;
        status.accept(value);
        Log.i(TAG, value);
    }

    private void fail(String value) {
        if (closed) return;
        Log.w(TAG, value);
        finish.accept(value);
    }

    void start() {
        try {
            if (manager == null) { fail("Wi-Fi Direct unavailable."); return; }
            channel = manager.initialize(activity, ui.getLooper(), () -> fail("Wi-Fi Direct unavailable."));
            IntentFilter wifi = new IntentFilter(WifiP2pManager.WIFI_P2P_PEERS_CHANGED_ACTION);
            wifi.addAction(WifiP2pManager.WIFI_P2P_CONNECTION_CHANGED_ACTION);
            ContextCompat.registerReceiver(activity, receiver, wifi, ContextCompat.RECEIVER_EXPORTED);
            bluetooth = BleOperateManager.getInstance(activity.getApplication());
            bluetooth.setApplication(activity.getApplication());
            if (!initialized) { bluetooth.init(); initialized = true; }
            BleBaseControl.getInstance(activity).setmContext(activity.getApplication());
            sdk = LargeDataHandler.getInstance();
            LocalBroadcastManager.getInstance(activity).registerReceiver(events, BleAction.getIntentFilter());
            show("Connecting to glasses via Bluetooth…");
            ui.postDelayed(timeout, 45000);
            bluetooth.connectDirectly(address);
        } catch (RuntimeException e) { fail("Connection failed. " + e.getMessage()); }
    }

    private final QCBluetoothCallbackCloneReceiver events = new QCBluetoothCallbackCloneReceiver() {
        @Override public void connectStatue(BluetoothDevice device, boolean connected) {
            ui.post(() -> { if (!connected && ready) fail("Glasses disconnected."); });
        }
        @Override public void onServiceDiscovered() { ui.post(PreviewSession.this::connected); }
    };

    private void connected() {
        if (closed || ready) return;
        ready = true;
        sdk.initEnable();
        bluetooth.setReady(true);
        sdk.addOutDeviceListener(LISTENER, new GlassesDeviceNotifyListener() {
            @Override public void parseData(int command, GlassesDeviceNotifyRsp reply) {
                if (reply == null || reply.getLoadData() == null) return;
                byte[] packet = reply.getLoadData().clone();
                ui.post(() -> notification(packet));
            }
        });
        show("Bluetooth connected. Preparing preview…");
        sdk.addBatteryCallBack(TAG, (cmd, reply) -> {
            if (reply == null) return;
            int level = reply.getBattery();
            boolean charging = reply.isCharging();
            ui.post(() -> {
                if (closed || level < 0 || level > 100) return;
                power = " Glasses battery " + level + "%" + (charging ? " (charging)." : ".");
                if (!started) show("Bluetooth connected." + power);
            });
        });
        sdk.syncBattery();
        ui.postDelayed(() -> manager.requestConnectionInfo(channel, info -> {
            if (closed) return;
            if (info.groupFormed) {
                fail("A Wi-Fi Direct group already exists. Disconnect it first.");
                return;
            }
            stage = "the glasses’ Wi-Fi Direct peer";
            manager.discoverPeers(channel, new WifiP2pManager.ActionListener() {
                public void onFailure(int code) { fail("Wi-Fi discovery failed (" + code + ")."); }
                public void onSuccess() {
                    if (closed) return;
                    started = true;
                    show("Requesting camera. Waiting for Wi-Fi Direct…" + power);
                    sdk.glassesControl(new byte[]{2, 1, 20, 1}, (cmd, reply) -> {
                        if (reply == null) return;
                        Log.i(TAG, "SDK control type " + reply.getDataType()
                            + ", work type " + reply.getGlassWorkType() + ", status " + reply.getErrorCode());
                        // The SDK can leave both fields at zero on a short V2 reply.
                        // Still allow discovery to finish. Only a peer and camera IP confirm readiness.
                        if (reply.getDataType() == 0 && reply.getGlassWorkType() == 0) ui.post(() -> {
                            if (closed || joining) return;
                            previewUnconfirmed = true;
                            show("Glasses have not confirmed preview. Still checking Wi-Fi Direct." + power);
                        });
                    });
                    ui.post(heartbeat);
                    findPeer();
                }
            });
        }), 1500);
    }

    private void notification(byte[] packet) {
        if (closed || !started || packet.length < 7) return;
        int type = packet[6] & 255;
        if (type == 9) show("Glasses reported a Wi-Fi error. Waiting for connection…");
        if (type != 8 || packet.length < 11) return;
        try {
            InetAddress ip = InetAddress.getByAddress(Arrays.copyOfRange(packet, 7, 11));
            if (ip instanceof Inet4Address && ip.isSiteLocalAddress()) {
                camera = (Inet4Address) ip;
                open();
            }
        } catch (IOException e) { fail("Invalid camera address."); }
    }

    private final BroadcastReceiver receiver = new BroadcastReceiver() {
        @Override public void onReceive(Context context, Intent intent) {
            if (closed || !started) return;
            if (WifiP2pManager.WIFI_P2P_PEERS_CHANGED_ACTION.equals(intent.getAction())) findPeer();
            if (joining && WifiP2pManager.WIFI_P2P_CONNECTION_CHANGED_ACTION.equals(intent.getAction())) {
                manager.requestConnectionInfo(channel, info -> {
                    if (closed) return;
                    if (!info.groupFormed && joined) fail("Wi-Fi Direct disconnected.");
                    if (!info.groupFormed || joined) return;
                    joined = true;
                    stage = "the camera address";
                    show("Wi-Fi Direct connected. Waiting for camera address…");
                    if (camera == null && !info.isGroupOwner && info.groupOwnerAddress instanceof Inet4Address
                            && info.groupOwnerAddress.isSiteLocalAddress()) {
                        camera = (Inet4Address) info.groupOwnerAddress;
                    }
                    open();
                });
            }
        }
    };

    private void findPeer() {
        if (joining || closed) return;
        manager.requestPeers(channel, peers -> {
            if (closed || joining) return;
            String mac = address.replace(":", "");
            for (WifiP2pDevice d : peers.getDeviceList()) {
                String name = String.valueOf(d.deviceName).toUpperCase(Locale.ROOT);
                if (!address.equalsIgnoreCase(d.deviceAddress) && !name.endsWith("M02S_" + mac)
                        && !name.endsWith("M02S_" + mac.substring(8))) continue;
                joining = true;
                stage = "Wi-Fi Direct approval";
                show("Found glasses. Accept Android’s Wi-Fi Direct request.");
                WifiP2pConfig config = new WifiP2pConfig();
                config.deviceAddress = d.deviceAddress;
                config.wps.setup = WpsInfo.PBC;
                config.groupOwnerIntent = 15;
                manager.connect(channel, config, new WifiP2pManager.ActionListener() {
                    public void onSuccess() {}
                    public void onFailure(int code) { fail("Wi-Fi Direct connection failed (" + code + ")."); }
                });
                return;
            }
        });
    }

    private void open() {
        if (!joined || camera == null || closed || pipe != null) return;
        try {
            pipe = new CameraPipe(camera, s -> ui.post(() -> { ui.removeCallbacks(timeout); show(s); }), s -> ui.post(() -> fail(s)));
            try {
                speech = new SpeechPipe(activity.getSystemService(android.media.AudioManager.class), address);
                speech.start();
            } catch (IOException error) {
                Log.w(TAG, "USB speech unavailable, video can still run", error);
            }
            pipe.start();
            ui.removeCallbacks(timeout);
            stage = "the laptop";
            ui.postDelayed(timeout, 60000);
            show("Ready for USB. Start Sign2Text on the laptop.");
        } catch (IOException e) { fail("Cannot create USB channel. " + e.getMessage()); }
    }

    @Override public void close() {
        closed = true;
        ui.removeCallbacksAndMessages(null);
        if (pipe != null) pipe.close();
        if (speech != null) speech.close();
        LocalBroadcastManager.getInstance(activity).unregisterReceiver(events);
        try { activity.unregisterReceiver(receiver); } catch (IllegalArgumentException ignored) {}
        if (started) {
            try { sdk.glassesControl(new byte[]{2, 1, 21, 1}, (cmd, result) -> {}); }
            catch (RuntimeException error) { Log.w(TAG, "Could not send preview stop"); }
        }
        if (ready) {
            sdk.removeOutDeviceListener(LISTENER);
            sdk.removeBatteryCallBack(TAG);
        }
        if (channel != null) {
            try {
                if (started) manager.stopPeerDiscovery(channel, null);
                if (joined) manager.removeGroup(channel, null);
                else if (joining) manager.cancelConnect(channel, null);
            } catch (SecurityException ignored) {}
            channel.close();
        }
        if (bluetooth != null) {
            bluetooth.setNeedConnect(false);
            ui.postDelayed(() -> {
                bluetooth.setReady(false);
                bluetooth.disconnect();
            }, 750);
        }
    }
}
