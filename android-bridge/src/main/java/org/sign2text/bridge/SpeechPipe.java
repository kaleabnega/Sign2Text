package org.sign2text.bridge;

import android.media.*;
import android.net.LocalSocket;
import android.os.SystemClock;
import android.util.Log;
import java.io.*;

/** Return 48 kHz mono PCM from one laptop to this preview's Bluetooth device. */
final class SpeechPipe implements Closeable {
    private static final int RATE = 48000;
    private final UsbListener listener = new UsbListener("speech");
    private final AudioManager audio;
    private final String address;
    private volatile boolean closed;

    SpeechPipe(AudioManager audio, String address) throws IOException {
        this.audio = audio;
        this.address = address;
    }

    void start() {
        new Thread(this::serve, "glasses-speech").start();
    }

    private AudioDeviceInfo output() throws IOException {
        for (AudioDeviceInfo device : audio.getDevices(AudioManager.GET_DEVICES_OUTPUTS)) {
            if (device.getType() == AudioDeviceInfo.TYPE_BLUETOOTH_A2DP
                    && address.equalsIgnoreCase(device.getAddress())) return device;
        }
        throw new IOException("Connect media audio to the glasses on Android.");
    }

    private void serve() {
        try {
            LocalSocket socket = listener.accept();
            DataInputStream in = new DataInputStream(socket.getInputStream());
            OutputStream out = socket.getOutputStream();
            output();
            out.write(1);
            while (!closed) {
                int length = in.readInt();
                if (length <= 0 || length > RATE * 2 * 4 || length % 2 != 0)
                    throw new IOException("Invalid speech length");
                byte[] pcm = new byte[length];
                in.readFully(pcm);
                play(pcm);
                out.write(1);
            }
        } catch (EOFException ignored) {
        } catch (IOException | RuntimeException error) {
            if (!closed) Log.w("Sign2Text", "Glasses speech unavailable", error);
        } finally {
            close();
        }
    }

    private void play(byte[] pcm) throws IOException {
        AudioDeviceInfo target = output();
        AudioTrack track = new AudioTrack.Builder()
            .setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
            .setAudioFormat(new AudioFormat.Builder().setSampleRate(RATE)
                .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                .setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
            .build();
        try {
            if (!track.setPreferredDevice(target)) throw new IOException("Cannot select glasses");
            track.play();
            // Prime in silence so we can check Android's actual output before sending speech.
            byte[] silence = new byte[Math.max(RATE / 5, track.getBufferSizeInFrames() * 2)];
            if (track.write(silence, 0, silence.length) != silence.length)
                throw new IOException("Audio initialization failed");
            long deadline = SystemClock.elapsedRealtime() + 1500;
            while (!closed && track.getRoutedDevice() == null && SystemClock.elapsedRealtime() < deadline)
                SystemClock.sleep(10);
            for (int offset = 0; offset < pcm.length;) {
                checkRoute(track, target);
                int count = track.write(pcm, offset, Math.min(1920, pcm.length - offset));
                if (count <= 0) throw new IOException("Audio playback failed");
                offset += count;
            }
            deadline = SystemClock.elapsedRealtime() + 5000;
            while (track.getPlaybackHeadPosition() < (silence.length + pcm.length) / 2) {
                checkRoute(track, target);
                if (SystemClock.elapsedRealtime() >= deadline) throw new IOException("Audio stalled");
                SystemClock.sleep(15);
            }
            Log.i("Sign2Text", "Speech played on glasses A2DP output");
        } finally {
            track.release();
        }
    }

    private void checkRoute(AudioTrack track, AudioDeviceInfo target) throws IOException {
        AudioDeviceInfo actual = track.getRoutedDevice();
        if (closed || actual == null || actual.getId() != target.getId())
            throw new IOException("Glasses audio route unavailable");
    }

    @Override public void close() {
        closed = true;
        listener.close();
    }
}
