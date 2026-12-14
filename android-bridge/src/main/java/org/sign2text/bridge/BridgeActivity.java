package org.sign2text.bridge;

import static android.Manifest.permission.*;
import android.app.Activity;
import android.content.Intent;
import java.io.IOException;
import android.bluetooth.BluetoothAdapter;
import android.bluetooth.BluetoothManager;
import android.bluetooth.BluetoothDevice;
import android.content.pm.PackageManager;
import android.graphics.Typeface;
import android.location.LocationManager;
import android.net.wifi.WifiManager;
import android.os.Build;
import android.os.Bundle;
import android.view.View;
import android.view.WindowManager;
import android.widget.*;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Foreground-only. A user tap always starts the camera, never an intent. */
public final class BridgeActivity extends Activity {
    private EditText address;
    private TextView status;
    private Button toggle, choose, test;
    private ClipPipe clip;
    private PreviewSession session;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        var page = new ScrollView(this);
        page.setFitsSystemWindows(true);
        var layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        int pad = (int)(24 * getResources().getDisplayMetrics().density);
        layout.setPadding(pad, pad, pad, pad);
        page.addView(layout);
        text(layout, "Sign2Text Bridge", 26).setTypeface(Typeface.DEFAULT_BOLD);
        text(layout, "Live video and glasses audio over USB", 18);
        text(layout, "Pair the glasses in Android Bluetooth settings. Close HeyCyan. Keep Wi-Fi, Bluetooth and Location on for Wi-Fi Direct. The laptop can return spoken labels to the paired glasses during preview.", 15);
        text(layout, "Bluetooth address of the glasses", 14);
        address = new EditText(this);
        address.setSingleLine(true);
        address.setHint("AA:BB:CC:DD:EE:FF");
        address.setText(getPreferences(0).getString("target", getIntent().getStringExtra("address")));
        layout.addView(address);
        toggle = new Button(this);
        toggle.setText("Start preview");
        layout.addView(toggle);
        choose = new Button(this);
        choose.setText("Choose recorded sign");
        choose.setOnClickListener(v -> {
            if (clip != null) {
                stopClip("Clip transfer canceled.");
                return;
            }
            startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT)
                .addCategory(Intent.CATEGORY_OPENABLE).setType("video/*")
                .putExtra(Intent.EXTRA_LOCAL_ONLY, true), 2);
        });
        layout.addView(choose);
        test = new Button(this);
        test.setText("Test USB with color bars");
        test.setOnClickListener(v -> offer(android.net.Uri.parse(
            "android.resource://" + getPackageName() + "/" + R.raw.test_pattern)));
        layout.addView(test);
        status = text(layout, "Ready", 19);
        status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        text(layout, "Keep this screen open. Stopping the preview or leaving the app ends the camera session. No video is saved on the phone.", 15);
        toggle.setOnClickListener(v -> {
            if (session == null) prepare();
            else finishSession("Preview stopped.");
        });
        setContentView(page);
    }

    private TextView text(LinearLayout layout, String value, int size) {
        TextView t = new TextView(this);
        t.setText(value);
        t.setTextSize(size);
        t.setPadding(0, 12, 0, 12);
        layout.addView(t);
        return t;
    }

    @Override protected void onActivityResult(int code, int result, Intent data) {
        super.onActivityResult(code, result, data);
        if (code != 2 || result != RESULT_OK || data == null || data.getData() == null) return;
        if (!"content".equals(data.getData().getScheme())) return;
        offer(data.getData());
    }

    private void offer(android.net.Uri video) {
        try {
            ClipPipe transfer = new ClipPipe();
            clip = transfer;
            test.setEnabled(false);
            toggle.setEnabled(false);
            choose.setText("Cancel transfer");
            status.setText("Clip ready. Run Sign2Text with --phone-clip on your laptop.");
            getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            transfer.start(getContentResolver(), video, message -> runOnUiThread(() -> {
                if (clip == transfer) stopClip(message);
            }));
            choose.postDelayed(() -> {
                if (clip == transfer) stopClip("Transfer expired. Choose a clip to retry.");
            }, 120000);
        } catch (IOException e) {
            android.util.Log.e("Sign2Text", "Could not bind clip listener", e);
            status.setText("USB transfer unavailable. Close Sign2Text Bridge, reopen it and choose the clip again.");
        }
    }

    private void stopClip(String message) {
        if (clip == null) return;
        clip.close();
        clip = null;
        test.setEnabled(true);
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        choose.setText("Choose recorded sign");
        toggle.setEnabled(true);
        status.setText(message);
    }

    private void prepare() {
        List<String> required = new ArrayList<>(java.util.Arrays.asList(ACCESS_COARSE_LOCATION, ACCESS_FINE_LOCATION));
        if (Build.VERSION.SDK_INT >= 31) {
            required.add(BLUETOOTH_CONNECT);
            required.add(BLUETOOTH_SCAN);
        }
        if (Build.VERSION.SDK_INT >= 33) required.add(NEARBY_WIFI_DEVICES);
        if (required.stream().anyMatch(p -> checkSelfPermission(p) != PackageManager.PERMISSION_GRANTED)) {
            requestPermissions(required.toArray(new String[0]), 1);
            return;
        }
        BluetoothAdapter adapter = getSystemService(BluetoothManager.class).getAdapter();
        if (adapter == null || !adapter.isEnabled() || !getSystemService(WifiManager.class).isWifiEnabled()
                || !getSystemService(LocationManager.class).isLocationEnabled()) {
            status.setText("Turn on Wi-Fi, Bluetooth and Location, then retry.");
            return;
        }
        String target = address.getText().toString().trim().toUpperCase(Locale.ROOT);
        if (target.isEmpty()) {
            List<BluetoothDevice> devices = new ArrayList<>();
            for (BluetoothDevice d : adapter.getBondedDevices()) {
                if (d.getName() != null && d.getName().startsWith("M02S_")) devices.add(d);
            }
            if (devices.size() == 1) {
                address.setText(devices.get(0).getAddress());
                status.setText("Found " + devices.get(0).getName() + ". Tap Start preview to connect.");
                return;
            }
        }
        if (!BluetoothAdapter.checkBluetoothAddress(target)) {
            status.setText("Enter the address listed under My glasses in HeyCyan.");
            return;
        }
        getPreferences(0).edit().putString("target", target).apply();
        test.setEnabled(false);
        choose.setEnabled(false);
        address.setEnabled(false);
        toggle.setText("Stop preview");
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        session = new PreviewSession(this, target, status::setText, this::finishSession);
        session.start();
    }

    @Override public void onRequestPermissionsResult(int code, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(code, permissions, results);
        status.setText("Tap Start preview after allowing the requested permissions.");
    }

    private void finishSession(String message) {
        if (session == null) return;
        PreviewSession old = session;
        session = null;
        old.close();
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        test.setEnabled(true);
        choose.setEnabled(true);
        address.setEnabled(true);
        toggle.setEnabled(false);
        toggle.postDelayed(() -> { if (clip == null) toggle.setEnabled(true); }, 1000);
        toggle.setText("Start preview");
        status.setText(message);
    }

    @Override protected void onStop() {
        stopClip("Clip transfer stopped.");
        finishSession("Preview stopped while app was in background.");
        super.onStop();
    }
}
