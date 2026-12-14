# Sign2Text Bridge

The phone has two independent paths. **Choose recorded sign** sends a local video selected through the Android system picker. **Start preview** requests a live feed on compatible glasses. A phone can transfer a clip even if the camera cannot stream. See [the laptop instructions](../README.md#android-usb-transfer-with-sign2text-bridge).

## Build and install

Use Android SDK platform 36, JDK 17 and Gradle 8.14.3. The SDK download is pinned by commit and SHA-256. The library and generated APK are excluded from Git. Use one USB-connected Android phone with debugging authorized.

```sh
cd android-bridge
export ANDROID_HOME="$HOME/Android/Sdk"
./fetch-sdk.sh
gradle assembleDebug
adb -d install -r build/outputs/apk/debug/Sign2TextBridge-debug.apk
```

The debug APK uses the local Android debug key. Open Sign2Text Bridge. For live preview enter the Bluetooth address shown in HeyCyan under My glasses. With one paired M02S device, leaving the field blank and tapping Start preview can fill it automatically. No Bluetooth or location permissions are needed to transfer an existing clip. For live Wi-Fi Direct discovery, enable Bluetooth, Wi-Fi and Location. Disconnect other camera apps first. The laptop command creates and removes an ephemeral forward for one session. Disable USB debugging when finished if it is no longer needed.

## Transport and limitations

- The picker only opens a local video explicitly selected by the user. The bridge sends 4-byte big-endian lengths and up to 64 KiB per chunk. A zero length ends the transfer. The laptop rejects incomplete transfers and clips over 128 MiB. The phone stops offering the clip after two minutes or when the activity leaves the foreground.
- Live mode uses the [published Android SDK](https://github.com/ebowwa/HeyCyanSmartGlassesSDK) and the preview sequence in the [M02S V1 report](https://gist.github.com/vortex1024/2a9e0bada7692900a3bb4285362d8a2a). The [HeyCyan Live project](https://github.com/jacob-kruger-work/heycyan_live_stream) describes preferring Android as Wi-Fi Direct group owner. The bridge forwards interleaved RTSP/TCP through an Android local socket to PyAV on the laptop. The phone does not expose an IP listener. For this path the laptop decoder needs RTSP over TCP.
- The M02S V2 initially returned only 0x03. In subsequent tests with Android Bluetooth media audio connected, it returned a full preview reply, established Wi-Fi Direct and delivered 1600 × 1200 video at 30 fps. See [live preview instructions](../README.md#live-glasses-preview-with-android).
- During preview, `--phone-audio` opens a second ADB channel for synthesized English speech. The phone checks for the configured Bluetooth address and acknowledges readiness with byte 1. Each utterance has a four-byte big-endian byte count and up to four seconds of mono 48 kHz signed 16-bit little-endian PCM. The bridge verifies Android’s output route before and during playback and sends byte 1 after playback. Disconnecting ends the session. No microphone access is needed.
- The built-in color bars are a generated two-second MP4 for testing the USB path. They do not test the camera. Regenerate with `ffmpeg -f lavfi -i smptebars=size=320x240:rate=16:duration=2 -an -pix_fmt yuv420p -c:v libx264 -movflags +faststart src/main/res/raw/test_pattern.mp4` if missing.

## Check cancellation and retry on Android

After installing the bridge, open its Ready screen with one unlocked USB test phone attached. From the repository root run the following test. It taps the built-in color bar button, cancels the pending transfer, sends the pattern again and verifies the received bytes. Leave the screen untouched until the test finishes.

```sh
SIGN2TEXT_USB_TEST=1 .venv/bin/python -m pytest -q tests/test_bridge_device.py
```

The device test is skipped by default. If a transfer expires or you leave the app before starting the laptop command, select the clip again. Use **Cancel transfer** to replace a waiting clip.
