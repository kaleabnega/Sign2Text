package org.sign2text.bridge;

import android.net.LocalServerSocket;
import android.net.LocalSocket;
import android.system.ErrnoException;
import android.system.Os;
import android.system.OsConstants;
import android.util.Log;

import java.io.Closeable;
import java.io.IOException;

/** A single ADB client. Cancellation must also release the abstract socket name. */
final class UsbListener implements Closeable {
    private final LocalServerSocket server;
    private LocalSocket client;
    private boolean closed;

    UsbListener(String channel) throws IOException {
        server = new LocalServerSocket("org.sign2text.bridge." + channel);
    }

    LocalSocket accept() throws IOException {
        while (true) {
            synchronized (this) {
                if (closed) throw new IOException("USB listener stopped");
            }
            LocalSocket incoming = server.accept();
            boolean accepted = false;
            try {
                int uid = incoming.getPeerCredentials().getUid();
                // ADB runs as shell, or root on engineering builds.
                if (uid != 2000 && uid != 0) continue;
                synchronized (this) {
                    if (closed) throw new IOException("USB listener stopped");
                    client = incoming;
                    accepted = true;
                    return client;
                }
            } finally {
                if (!accepted) incoming.close();
            }
        }
    }

    @Override public synchronized void close() {
        if (closed) return;
        closed = true;
        // On Android 11 close() alone can leave a concurrent accept() blocked
        // with a reference to the bound socket. Wake it before releasing the fd.
        try {
            Os.shutdown(server.getFileDescriptor(), OsConstants.SHUT_RDWR);
        } catch (ErrnoException e) {
            Log.w("Sign2Text", "USB listener shutdown failed", e);
        }
        try { server.close(); } catch (IOException e) {
            Log.w("Sign2Text", "USB listener close failed", e);
        }
        if (client != null) {
            try { client.close(); } catch (IOException ignored) {}
        }
    }
}
