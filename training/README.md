# Training and comparing Sign2Text models

The default live weights are [camera-v1.pt](../sign2text/weights/camera-v1.pt). The ten classes keep the original label order. An eleventh output, UNKNOWN, suppresses speech for unsupported movements. The model learns from hand positions relative to the hand center, their changes over time, and coarse gesture order. It does not translate sentences.

## Data and evaluation

The [KArSL dataset](https://hamzah-luqman.github.io/KArSL/) accompanies [Sidig et al., 2021](https://doi.org/10.1145/3423420). We use a pinned revision of [the RGB mirror](https://huggingface.co/datasets/sondosafify/KArSL-502/tree/f56ff8c1c1a9960ad25d47454c9867c20e8505f7). The exact slices and SHA-256 digests are in [fetch.py](fetch.py).

- The 390 recordings come from the mirror’s train split. Each signer contributes ten examples for each supported label and three examples each of ten unsupported signs. The unsupported sign IDs for signer 03 differ from those for 01 and 02.
- The new training subset uses signers 01 and 02. We reserved 03 for comparison. These are contiguous examples, so the scores describe this sample. Only the holistic experiment guarantees signer separation. The other models use the repository’s older cache, which contains no recording or signer IDs. Overlap with it cannot be ruled out.
- The live model combines 421 older training sequences with 260 new camera-view sequences. Of those 681, 671 passed the hand-coverage gate. Camera augmentation holds framing, distance, brightness and roll consistent within each clip. Each training epoch also varies the gesture endpoints, coordinates and tracking gaps. We left the comparison clips unchanged.
- The automated ten-sign demonstration uses a separate set of ten recordings from the mirror’s test split. It does not feed the expected word or sign boundaries into the model. The same signer also appears in training, so that test checks playback and integration.

### Recorded comparisons

The same minimum score of 0.90 and 21-of-32 hand-coverage requirement apply to all four models. Models were compared on the same 130 recordings from signer 03. The first three use hand landmarks and the last uses a separate extractor. A false acceptance means the system assigned a supported word to an unsupported sign.

| Model | Correct out of 100 supported | Wrong supported word | Silent on supported | False accepts out of 30 unsupported |
| --- | ---: | ---: | ---: | ---: |
| Original checkpoint | 90 | 0 | 10 | 18 |
| Retrained on cached hands | 95 | 0 | 5 | 12 |
| Camera views and cached hands, live default | 99 | 0 | 1 | 4 |
| Hands, upper body and face | 80 | 0 | 20 | 4 |

The live default missed one Mother recording and incorrectly announced Happy three times and God once for unsupported signs. We chose this model because it detected more known signs while matching the lowest observed false-accept count. These model-selection results need confirmation on new people and real glasses footage.

In continuous simulated playback the previous tracking and timing logic produced seven exact matches, with hands in 293 of 361 active samples. The current system produced ten exact matches, no duplicates, and hands in 341 of 361 samples. The latest correct decision was 0.52 seconds after a clip ended on the simulated timeline. These figures do not measure live Bluetooth delay. With the new pipeline the original model also passed the ten-clip test.

## Reproduce

Run from the repository root after installing the project environment. Choose fresh output paths. The public data download needs network access, FFmpeg with libx264, and about 168 MiB of transferred data. The local `training/artifacts/` directory already contains the recovered clips, features, models and reports on the development laptop. Generated files are ignored by Git. The commands below use a separate folder.

```sh
source .venv/bin/activate
work=training/artifacts/reproduction
python -m training.fetch "$work/clips"
python -m training.extract "$work/clips" --camera-views --output "$work/features"
python -m training.train --camera-views "$work/features" --output "$work/camera.pt"
python -m sign2text --benchmark --candidate "$work/camera.pt" --report "$work/camera-playback.json"
```

For the comparison models, run the following commands in the same shell. The holistic model uses normalized hand geometry, shoulder-relative upper body points and a subset of facial expression landmarks. It requires enough visible hands to recognize a sign.

```sh
python -m training.train --cached-hands --output "$work/hands.pt"
python -m training.evaluate "$work/clips/03" --candidate "$work/hands.pt" --output "$work/hands-03.json"
python -m training.extract "$work/clips" --output "$work/features"
python -m training.train --features "$work/features" --output "$work/holistic.pt"
python -m sign2text --benchmark --candidate "$work/holistic.pt"
python -m sign2text --benchmark --original-model
```

The feature cache uses the extraction schema and clip SHA-256. Use a fresh output tree if you change the encoder, detector, sampling policy, or augmentation. Training writes a JSON evaluation alongside each new checkpoint. It does not replace the live model automatically. Compare supported-word misses and unsupported-sign errors before deploying new weights.
