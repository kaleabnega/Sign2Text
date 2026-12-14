# Ten signs for testing the glasses

Open `index.html` in a browser with the adjacent `clips` directory intact. The standalone `KArSL-10.html` in the parent workspace embeds all ten clips and also works offline. Neither player activates a camera. The generated MP4s stay local and are excluded by the repository's video ignore rule.

## Automatic test

Pair the glasses with Android for media audio, close HeyCyan, and tap **Start preview** in Sign2Text Bridge. Point the glasses at the laptop. When Android shows **Ready for USB**, run this from the Sign2Text directory. The test displays the clips itself. No browser interaction is needed. The report contains timings, recognition results and hand detection counts. Choose a new filename for each run.

```sh
.venv/bin/python -m sign2text --bridge --phone-audio --live-test --report live-results.json
```

## Manual playback

To use the browser controls instead, begin a fresh bridge session and run the command below.

```sh
.venv/bin/python -m sign2text --bridge --phone-audio --seconds 45
```

Once the laptop reports that video is arriving, select **Play all 10** and press **F** for full screen. Keep the signer large in the glasses' view. The default half-speed sequence takes about 39 seconds including 1.25-second pauses. To isolate a problem, select a sign and turn on **Repeat**. Space pauses or resumes playback. The arrow keys change signs.

## What this tests

Each MP4 represents one complete recording from signer 01 in the KArSL test split. The player starts with Doctor and Engineer so you can compare the two. The source labels are the expected answers. The glasses pipeline receives only the image seen by the camera.

The 256 × 256 RGB sequences came from the [KArSL-502 test shards](https://huggingface.co/datasets/sondosafify/KArSL-502/tree/main). The sign IDs were checked against [the authors' label index](https://drive.google.com/file/d/1pyJcn9GlSifEFsHDDag5990ZSwpXXlVJ/view). Each MP4 uses the original frame order, H.264 at 30 fps and no audio. See [manifest.json](manifest.json) for the source recording IDs, frame counts, model indices and file checksums.

The model classified all ten files correctly when fed directly. This is a playback check on one example per class. Training overlap is unknown, and live recognition depends on the camera view and hand tracking.

A. A. I. Sidig, H. Luqman, S. Mahmoud and M. Mohandes (2021), [KArSL: Arabic Sign Language Database](https://doi.org/10.1145/3423420). [Dataset page](https://hamzah-luqman.github.io/KArSL/).
