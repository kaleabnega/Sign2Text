# Sign2Text on Linux

A laptop receives video, optionally records a silent MP4, runs the bundled Arabic Sign Language word classifier locally, and speaks stable English labels through a selected Bluetooth output. The CLI works offline. The older browser demo is optional.

**M02S_FBF8 V2 live preview works via Android.** The unmodified glasses delivered 1600 × 1200 video at 30 fps through Wi-Fi Direct and USB. The phone can also play the laptop’s spoken predictions through the glasses over Bluetooth. A direct laptop-to-glasses camera connection remains unverified.

## Submission contents

The CSBP421 submission ZIP adds files that Git ignores. The demo video (3:21, with captions) is in `demo-video/Sign2Text-demo.mp4`. A prebuilt bridge app is in `android-bridge/apk/Sign2TextBridge-debug.apk`. The ten KArSL reference clips are in `livestream-test/clips/`, and the run reports cited in the paper are in `training/artifacts/runs/`. The final report is `report/Sign2Text-Paper.pdf`.

## Try it in a browser

**Live demo: https://kaleabnega.github.io/Sign2Text/**

`docs/` holds this web version. It needs no glasses, Python or install. Open it, allow the camera and make one of the ten signs, or press **Play example** to run a KArSL reference clip through the same tracker and model. Video stays in the browser. It uses MediaPipe Tasks 0.10.21 and the same camera model, features and decision rules as the laptop app. `node docs/check-model.mjs` checks the JavaScript model against PyTorch reference scores. `python -m training.export_web` regenerates `docs/model.json`. To run it locally:

```sh
python3 -m http.server 8421 --directory docs
```

Then open http://localhost:8421. Browsers only allow camera access on `localhost` or HTTPS.

## Setup

Run commands from the directory containing this README. On Ubuntu, use Python 3.12, FFmpeg with the Flite filter, PipeWire, BlueZ and NetworkManager. For Android USB input, install Android platform tools (`adb`).

```sh
sudo apt install python3-venv ffmpeg pipewire-bin bluez network-manager adb
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Interactive hand visualization

After setup, use the ten local reference clips for a silent desktop demonstration without a camera. Keep the MP4s in `livestream-test/clips/` when copying the project. Git excludes these files.

```sh
.venv/bin/python -m sign2text --benchmark --preview
```

![Engineer in the simulated replay using the KArSL test clips](docs/preview.png)

The same display opens for live cameras with `--preview` and the default hand model. Focus the window and use A/D to rotate the 3D view, W/S to tilt, R to reset, H to toggle the video skeleton, T to toggle fingertip trails and Q to exit. The last accepted word stays visible until replaced. The preview shows processed frames per second and the time spent extracting landmarks and updating recognition per sample. This excludes capture, rendering and speech. Replay uses simulated timestamps even when the computer displays frames more slowly.

[Landmark extraction](sign2text/landmarks.py) maps the 21 points per hand from the detector crop back to source pixels before classifier normalization. [Rendering](sign2text/graphics.py) fits the frame without stretching it and connects the joints. Trails show up to 0.55 seconds of motion. Colors follow the nearest wrist and may switch if hands cross. Each 3D hand is centered and scaled independently, rotated about Y and X, then projected using perspective. Depth is relative to each wrist. The view cannot measure physical distance between hands. The separate full-screen glasses test keeps its original display to avoid feeding overlays back to the camera.

## Record the demo window

With the bridge ready, save the full 1200 × 720 rendered view, including the signer, skeleton, trails, 3D rotation, tracking status and predictions.

```sh
python -m sign2text --bridge --preview --phone-audio --record-preview recordings/glasses-demo.mp4
```

Press Q in the preview to finish the MP4. Use a fresh filename each time. Only the dashboard is captured. The H.264 file is silent, so add narration separately. Speech still plays through the glasses. The recording includes the camera image even with the skeleton hidden. Get permission from anyone visible. Add `--record recordings/raw.mp4` for a separate original video. The automatic physical `--live-test` remains recording-free.

For a simulated replay without hardware or a desktop window, run the following. Add `--preview` to watch and interact during export.

```sh
python -m sign2text --benchmark --record-preview recordings/replay.mp4
```

## Live glasses preview with Android

1. Use the [Sign2Text Bridge Android app](android-bridge/README.md). Pair M02S_FBF8 in Android Bluetooth settings and connect for media audio. Keep Wi-Fi and Location enabled. The laptop can leave Bluetooth off.
2. Close HeyCyan. Connect the authorized phone to the laptop over USB, tap **Start preview** in Sign2Text Bridge and keep it open. Accept Wi-Fi Direct if prompted.
3. When the phone says **Ready for USB**, run this from the repository root within one minute.

```sh
.venv/bin/python -m sign2text --bridge --preview --phone-audio
```

Hold both hands in view and make one of the [supported signs](#recognition-and-limits). Press **q** in the preview to stop. No footage is saved unless you add `--record recordings/session.mp4`. Use `--mute` instead of `--phone-audio` for silent video. The phone forwards only camera video, leaving the rest of the Android display private.

To test with a signing video on the laptop, point the glasses at the signer and make the hands large enough to see. Play one Arabic sign at a time. Use the command below to keep the preview window from covering the video. Begin playback when the terminal reports that video is arriving. At the end of the test, the terminal reports how many samples contained hands. A low count suggests checking the framing, glare and lighting first.

```sh
.venv/bin/python -m sign2text --bridge --phone-audio --seconds 45
```

If the bridge reports an unconfirmed camera request, check its battery readout and Android media audio. Reconnect in HeyCyan until it shows the battery level, then close HeyCyan and tap **Start preview** again. The underlying reason for the short response on this unit is unknown. Each preview accepts one laptop session. Audio and video use separate temporary USB connections. A completed laptop session can show “Laptop disconnected” on Android.

## Automatic ten-sign test

Run the following command when the bridge shows **Ready for USB**. Point the glasses at the laptop. Leave the player in the browser closed. A full-screen window automatically plays the ten [local reference clips](livestream-test/README.md) after the first camera frame arrives. The three-second lead-in, half-speed gestures and two-second gaps take about 51 seconds. Press **q** to cancel. This mode never records the camera.

```sh
.venv/bin/python -m sign2text --bridge --phone-audio --live-test --report live-results.json
```

The green indicator shows whether the camera detected a hand in the previous 350 ms. If it stays gray during a sign, adjust the viewing angle or move closer. When camera arrivals stall for more than half a second, the test pauses its playback clock. If the session ends early, the report marks it incomplete, scores only finished trials and includes any decisions made before the interruption.

For a repeatable comparison without hardware, the following command places the same clips in a simulated 1600 × 1200 view, with a 500-pixel square signer video off center. The virtual stream samples at 13 Hz. The detector and recognizer run continuously, without access to clip labels or boundaries.

```sh
.venv/bin/python -m sign2text --benchmark --report simulation.json
```

Both commands print a score and optionally save a new JSON file. Use a new filename per run or omit `--report`. Each sign earns one point only if it produces exactly one matching decision before the next clip starts. The following pause counts toward that sign. The report lists repeated labels, extra decisions outside the trials, and samples with at least one detected hand during the signs. A positive time is a decision after the clip ended. Negative values mean the model responded earlier. Times exclude speech synthesis and playback. Simulated times use the virtual playback clock and cannot measure device latency.

## Optional laptop Bluetooth output

For a laptop-connected audio device, pair the glasses in the laptop’s Bluetooth settings and connect for media audio. Confirm that the name is listed as an output and play a test word.

```sh
python -m sign2text --devices
python -m sign2text --test-audio --speaker M02S_FBF8
python -m sign2text --demo --speaker M02S_FBF8
```

The demo runs a cached validation sequence through the model and speaks its prediction without using a camera. The output can be a unique description or an exact PipeWire node name. Reconnect and restart if the output disappears. Use `--mute` instead of `--speaker NAME` for silent tests. The app never selects the system default implicitly.

## Choose a video input

### One sign recorded on the glasses

Record a short video, import it with the companion app, then copy it to the laptop. Trim it to one sign with hands in view. This path works with either phone platform and does not require the phone and laptop to be connected to the glasses simultaneously.

```sh
python -m sign2text --clip /path/to/sign.avi --speaker M02S_FBF8
```

### Android USB transfer with Sign2Text Bridge

The bridge is a separate Android app. It uses a local Android socket and ADB USB forwarding. It does not need access to your whole gallery. Build instructions and test details are in [android-bridge](android-bridge/README.md).

1. Import one sign from the glasses in HeyCyan. Save it to local phone storage so Android’s file picker can select it.
2. Connect one authorized Android phone to the laptop over USB. Open **Sign2Text Bridge → Choose recorded sign**. Choose the video and keep the app open.
3. Within two minutes run the command below from the repository root with the virtual environment active. If the glasses are connected for audio to the phone, first use `--mute` or switch media audio to the laptop.

```sh
python -m sign2text --phone-clip --speaker M02S_FBF8
```

The laptop receives a single video up to 128 MiB into anonymous memory and classifies it as one sign. For a connection test, choose **Test USB with color bars** and run `python -m sign2text --phone-clip --mute`. The expected result is no confident sign. This test transferred all 32 frames on the connected Android 11 phone.

If a video contains several signs, select one without editing the original. These options work with both `--phone-clip` and `--clip PATH`. Select the video again on the phone for each USB transfer.

```bash
python -m sign2text --phone-clip --last-sign --mute
python -m sign2text --phone-clip --start-at 3.5 --end-at 6.5 --mute
```

`--last-sign` uses a gap of at least half a second without detected hands to separate movements. It picks the last interval lasting at least half a second and eight frames. Tracking loss can split a sign, and continuous signing can merge several signs. In either case, use the second command with your own start and end times in seconds. The end time is exclusive. Replace `--mute` with `--speaker M02S_FBF8` for speech when the glasses are connected to the laptop.


### Android display capture if HeyCyan already shows a live view

Use this when the Android companion app can display the live camera and the laptop can stay connected to the glasses for media audio. If the phone takes the audio connection, disable media audio for the glasses on the phone and reconnect from the laptop. Check `--devices` again. If the glasses only support one connection at a time, use the clip workflow.

1. Enable USB debugging on your Android phone, connect it by USB to this laptop, and authorize this computer. Use one USB device.
2. Open the glasses’ live view full-screen in HeyCyan, keep the orientation fixed and silence notifications. **The entire phone display is captured**, including any notifications or other apps you open. Only use `--record` when the display is safe to save.
3. Run the command below. Use `q` in the preview or Ctrl+C to stop. Disable USB debugging when finished.

```sh
python -m sign2text --android --speaker M02S_FBF8 --preview --seconds 120 --record recordings/session.mp4
```

The bridge uses [Android screenrecord](https://developer.android.com/tools/adb#screenrecord) over USB. It requires raw H.264 output support, stops at the device recording limit (typically three minutes), and cannot capture protected displays. It was tested with a simulated H.264 source. A physical phone and concurrent glasses audio still need verification.

### Direct M02S preview on compatible firmware

Close the phone app. Turn on Wi-Fi and Bluetooth and check that `nmcli device` shows an available `wifi-p2p` adapter.

```sh
python -m sign2text --glasses M02S_FBF8 --preview --record recordings/direct.mp4
```

The app looks up the exact device name through BlueZ, subscribes to camera notifications, requests preview, and looks for a matching Wi-Fi Direct peer. A temporary NetworkManager profile avoids changing the default route. The app waits for the camera IP and opens `rtsp://<camera-ip>:8554/ch0`. Shutdown requests preview stop and releases the temporary Wi-Fi connection. It leaves Bluetooth available for audio.

This implementation draws on the [M02S V1 live preview report](https://gist.github.com/vortex1024/2a9e0bada7692900a3bb4285362d8a2a), [BLE framing notes](https://github.com/pepebot-space/nisaetus/blob/main/ARCHITECTURE.md) and [NetworkManager Wi-Fi Direct API](https://networkmanager.dev/docs/api/latest/gdbus-org.freedesktop.NetworkManager.Device.WifiP2P.html). The report tested V1 Wi-Fi Direct. It describes a separate hotspot request in the app but does not demonstrate that mode.

#### V2 investigation on M02S_FBF8

The device reported main firmware `A02S_2.00.20_261015` on `A02S_V2.0` and Wi-Fi firmware `WIFIA02S_3.00.07_2602021600A01` on `WIFIA02S_V2.0`.

| Check | Observed result |
| --- | --- |
| Firmware and battery queries | Received valid replies |
| Media count, preview start and preview stop | Identical one-byte control reply `0x03` |
| Wi-Fi Direct preview with and without Bluetooth write acknowledgement | No matching peer during 20 seconds of discovery and no camera IP notification |
| Initial Android 11 preview with the public 2025 HeyCyan SDK | Bluetooth connected. Same one-byte reply, SDK parser error and no matching Wi-Fi Direct peer before timeout |
| Later Android 11 preview with glasses paired for media audio | Full preview response, matching peer, Wi-Fi Direct group, camera address notification and live H.264 frames |
| Video-only RTSP over TCP via Android | 1600 × 1200 at 30 fps. First frame about 1.2 seconds after laptop connection in one test, excluding Wi-Fi setup |
| Simultaneous audio test | Android confirmed the glasses A2DP route during playback of a cached Doctor prediction while live video was running |
| 45-second live test of a Doctor video on a screen | Hands detected in 131 of 479 inference samples. Three Engineer predictions reached the glasses. Recognition of Doctor in this setup remains unreliable |
| Separate 15-second hotspot preview request | Same reply and no IP notification. Hotspot association was not attempted |

The meaning of the initial `0x03` reply remains unknown. The working Android session received a full control response followed by a camera address. The tests do not isolate which change made the glasses accept preview. The laptop uses PyAV to request video over interleaved TCP and limit initial buffering.

### Any accessible live feed

Use an existing RTSP or HTTP video stream, a virtual camera showing a mirrored preview, or a USB camera. Replace the example source with the actual URL or camera from `--devices`. On the test laptop, `/dev/video1` is the built-in HD camera. It is useful for checking recognition and glasses audio separately.

```sh
python -m sign2text --source /dev/video1 --speaker M02S_FBF8 --preview
python -m sign2text --source rtsp://CAMERA_IP:8554/ch0 --speaker M02S_FBF8 --record recordings/stream.mp4
```

Live inputs only save video with `--record PATH.mp4`. Use a new filename each time. The recording contains the incoming video before recognition overlays, without microphone or spoken audio. The app will not replace an existing recording. Stop normally to finalize the MP4.

## Recognition and limits

The checked-in model recognizes ten isolated Arabic signs with English labels.

**God · Thank God · Doctor · Engineer · Father · Happy · Mother · Sad · Young Man · Young Woman**

Face one signer, keep both hands visible and make one sign over roughly two seconds. Move hands out of view for at least one second before repeating a label. The model was trained on isolated KArSL examples. It cannot translate sentences, and unrelated gestures can receive high scores.

- `video.py` records on the capture thread and keeps only the newest frame for the consumer. Inference samples up to 16 times per second. Very slow cameras stretch the recognition window.
- `landmarks.py` uses the largest visible face to frame a signer's upper body every six live samples. A brief occlusion retains the crop. Two missed face checks restore the entire frame. Hand landmarks are measured anew in every sample and missing hands stay zero. The original clip detector still processes the full frame.
- Live inputs and `--benchmark` use `sign2text/weights/camera-v1.pt` by default. It uses 32 frames of 126 hand coordinates, retains the ten labels and adds UNKNOWN. Use `--original-model` for a comparison. The demo, isolated clip paths and legacy API retain their original checkpoint. The CLI can test other trained checkpoints with `--candidate PATH.pt`.
- `recognition.py` requires a hand in at least 21 of the 32 resampled frames and a score of 0.90 (adjust with `--confidence`). Live mode checks every four hand detections after the first window. It requires two matches for the initial prediction and three to switch without a pause. Half a second without hands ends the gesture. A full second of rest allows the same label again. A camera stall clears the partial gesture and preserves duplicate suppression. Short gestures need at least eight samples spanning 0.8 seconds, plus agreement with a second window ending two samples earlier. An explicit UNKNOWN prediction stays silent.
- `audio.py` synthesizes the English label locally with FFmpeg Flite and targets the selected PipeWire sink or sends speech to Android over USB. Playback runs on one worker, with at most one pending label.

## Tests and optional browser demo

See the [training and comparison guide](training/README.md) for the model variants, training data, validation split and evaluation commands.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m uvicorn sign2text.api:app --host 127.0.0.1 --port 8000
```

Open [the local demo](http://127.0.0.1:8000/). This manual webcam demo still loads MediaPipe scripts from a CDN. Predictions go to the local `/predict` endpoint by default. The API accepts `{"sequence": [[...], ...]}` with 32 × 126 finite values and returns `prediction`, `confidence` and `scores`. Empty hands and malformed inputs receive HTTP 422. The browser does not control the glasses.

Training, evaluation and dataset preparation are in [the original KArSL notebook](sign-language-detection/arsl-word-level-detection/arsl-word-level-detection.ipynb). Run it from its own directory with Jupyter, pandas, scikit-learn and the training dataset available. Set `ARSLConfig.dataset_root` to the folder containing `train/WORD/instance/frames` and `val/WORD/instance/frames`. Keep the label order consistent between splits and save the matching weights and map together.

## Code map

| Path | Purpose |
|---|---|
| `sign2text/__main__.py` | Command-line entry point. Chooses the input, sampling loop, preview, recording and speech output. |
| `sign2text/video.py` | Capture thread, one-frame latest-frame queue, MP4 recording. |
| `sign2text/landmarks.py` | Face-guided crop, MediaPipe hand landmarks, mapping back to camera pixels, classifier normalization. |
| `sign2text/graphics.py` | Viewport fit, skeleton rendering, yaw/pitch rotation, perspective projection, wrist matching, fingertip trails. |
| `sign2text/recognition.py` | Coverage and confidence gates, stable-prediction checks, repeat suppression. |
| `sign2text/model.py` | Loads the original TCN checkpoint and the camera-trained model behind one interface. |
| `sign2text/audio.py` | FFmpeg Flite speech synthesis, PipeWire output, speech transfer to Android. |
| `sign2text/android.py`, `glasses.py`, `wifi.py` | ADB/USB input from the bridge app, M02S Bluetooth control, Wi-Fi Direct link. |
| `sign2text/benchmark.py` | Simulated continuous replay of the ten reference clips with scoring. |
| `sign2text/api.py` | Optional FastAPI endpoint for the browser demo. |
| `android-bridge/` | Android app (Java) that starts the glasses preview and forwards RTSP video and speech over USB. |
| `training/` | Dataset fetch, feature extraction, the camera-view temporal model, training and evaluation. |
| `livestream-test/` | Manifest and player for the ten KArSL reference clips. |
| `tests/` | Pytest suite for tracking, graphics, recognition, video/audio, training and the bridge. |
| `sign-language-detection/arsl-word-level-detection/` | Original KArSL notebook, TCN checkpoint, label map and browser front end. |
| `docs/` | Browser demo for GitHub Pages: page, JavaScript model and recognizer, exported weights and example clips. |
| `report/` | Final report (`Sign2Text-Paper.pdf`) and its LaTeX source. |
| `recordings/` | Glasses recordings, the phone view and the final demo video (excluded from Git). |

## Authorship, reused code and AI use

**Written by the team (Kaleab Nega and Robera Abera) for CSBP421.** Everything in `sign2text/`, `training/`, `tests/`, `livestream-test/` and `android-bridge/src/`, including the coordinate mapping, rotation and perspective projection, skeleton and trail rendering, recognition gates, the Android bridge and the evaluation scripts.

**Adapted from earlier work or other sources.**

- `sign-language-detection/arsl-word-level-detection/`: the TCN classifier, notebook and browser demo come from an earlier Applied Computer Vision course project by Kaleab Nega with Hasan Zokrait, Moataz Tayfor and Yonathan Demeke ([repository history](https://github.com/kaleabnega/Sign2Text)). Sign2Text reuses its checkpoint, label map and landmark normalization.
- HeyCyan Smart Glasses SDK, downloaded at a pinned revision by `android-bridge/fetch-sdk.sh`: [ebowwa/HeyCyanSmartGlassesSDK](https://github.com/ebowwa/HeyCyanSmartGlassesSDK).
- Glasses protocol details from the [M02S V1 live preview report](https://gist.github.com/vortex1024/2a9e0bada7692900a3bb4285362d8a2a), [BLE framing notes](https://github.com/pepebot-space/nisaetus/blob/main/ARCHITECTURE.md), [HeyCyan Live](https://github.com/jacob-kruger-work/heycyan_live_stream) and the [NetworkManager Wi-Fi Direct API](https://networkmanager.dev/docs/api/latest/gdbus-org.freedesktop.NetworkManager.Device.WifiP2P.html).
- Libraries: [MediaPipe](https://github.com/google-ai-edge/mediapipe) (hand and face landmarks), PyTorch, OpenCV, NumPy, PyAV, FastAPI and FFmpeg Flite.
- Data: the [KArSL database](https://hamzah-luqman.github.io/KArSL/) by Sidig et al. (see Citation).

**Produced with AI help.**

- OpenAI Codex agents helped implement and test code across `sign2text/`, `training/`, `tests/` and `android-bridge/`, and helped draft and edit the report. The team directed the design, reviewed the changes and ran the experiments.
- The demo video's narration is synthetic speech generated from recordings of our own voices with [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice), run through [VoiceStudio](https://github.com/debpalash/VoiceStudio). Robera and Kaleab wrote and approved the narration script and agreed to the use of their voices. Claude (Anthropic) helped regenerate the narration and assemble the video. Claude also helped build the browser demo in `docs/` and the weight export in `training/export_web.py`.

## Citation

If you use this work or the KArSL dataset, please cite:

```
@article{sidig2021karsl,
  title={KArSL: Arabic Sign Language Database},
  author={Sidig, Alamin Abdelhakam Idris and Luqman, Hafizah and Mahmoud, Samhaa R. and Mohandes, Muhammad},
  journal={ACM Transactions on Asian and Low-Resource Language Information Processing},
  volume={20},
  number={1},
  pages={1--19},
  year={2021},
  doi={10.1145/3423420}
}
```
