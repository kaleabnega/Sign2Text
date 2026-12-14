package org.sign2text.bridge;

import android.content.ContentResolver;
import android.net.LocalSocket;
import android.net.Uri;
import java.io.Closeable;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.function.Consumer;

/** Send only the file the user picked. A zero-length chunk marks a complete transfer. */
final class ClipPipe implements Closeable {
    private final UsbListener listener = new UsbListener("clip");

    ClipPipe() throws IOException {}

    void start(ContentResolver resolver, Uri uri, Consumer<String> done) {
        new Thread(() -> {
            String message = "Clip sent to the laptop.";
            try {
                LocalSocket laptop = listener.accept();
                try (InputStream video = resolver.openInputStream(uri)) {
                    if (video == null) throw new IOException("Cannot open video");
                    DataOutputStream out = new DataOutputStream(laptop.getOutputStream());
                    byte[] buffer = new byte[65536];
                    int count;
                    while ((count = video.read(buffer)) != -1) {
                        if (count == 0) continue;
                        out.writeInt(count);
                        out.write(buffer, 0, count);
                    }
                    out.writeInt(0);
                    out.flush();
                }
            } catch (IOException | SecurityException e) {
                message = "USB transfer failed. Choose the clip again.";
            } finally {
                close();
            }
            done.accept(message);
        }, "selected-clip").start();
    }

    @Override public void close() {
        listener.close();
    }
}
