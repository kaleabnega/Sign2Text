package org.sign2text.bridge;

import android.net.LocalSocket;
import java.io.Closeable;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.Inet4Address;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.util.function.Consumer;

/** One interleaved RTSP/TCP session. No listening IP port on the phone. */
final class CameraPipe implements Closeable {
    private final UsbListener listener = new UsbListener("rtsp");
    private final Inet4Address camera;
    private final Consumer<String> status;
    private final Consumer<String> finished;
    private volatile LocalSocket laptop;
    private volatile Socket glasses;
    private volatile boolean closed;

    CameraPipe(Inet4Address camera, Consumer<String> status, Consumer<String> finished)
            throws IOException {
        this.camera = camera;
        this.status = status;
        this.finished = finished;
    }

    void start() {
        new Thread(this::serve, "camera-pipe").start();
    }

    private void serve() {
        try {
            laptop = listener.accept();
            if (closed) return;
            glasses = new Socket();
            if (closed) return;
            glasses.connect(new InetSocketAddress(camera, 8554), 5000);
            glasses.setTcpNoDelay(true);
            glasses.setSoTimeout(15000);
            status.accept("Camera connected. Waiting for video…");
            new Thread(this::requests, "rtsp-requests").start();
            copy(glasses.getInputStream(), laptop.getOutputStream(), true);
            if (!closed) finished.accept("Camera stream ended.");
        } catch (IOException e) {
            if (!closed) finished.accept("Camera link closed. " + e.getMessage());
        } finally {
            close();
        }
    }

    private void requests() {
        try {
            copy(laptop.getInputStream(), glasses.getOutputStream(), false);
            if (!closed) finished.accept("Laptop disconnected.");
        } catch (IOException e) {
            if (!closed) finished.accept("USB link closed.");
        } finally {
            close();
        }
    }

    private void copy(InputStream input, OutputStream output, boolean count) throws IOException {
        byte[] buffer = new byte[32768];
        long total = 0, next = 0;
        for (int n; !closed && (n = input.read(buffer)) != -1;) {
            output.write(buffer, 0, n);
            total += n;
            if (count && total >= next) {
                status.accept("Camera → USB   ·   " + (total / 1024) + " KB transferred");
                next = total + 256 * 1024;
            }
        }
    }

    @Override public void close() {
        closed = true;
        listener.close();
        closeQuietly(glasses);
    }

    private static void closeQuietly(Closeable object) {
        if (object != null) try { object.close(); } catch (IOException ignored) {}
    }
}
