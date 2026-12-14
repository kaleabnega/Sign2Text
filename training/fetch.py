"""Recreate the 390-recording RGB subset with python -m training.fetch NEW_FOLDER.

Source: KArSL by A. A. I. Sidig, H. Luqman, S. Mahmoud and M. Mohandes
(2021), https://doi.org/10.1145/3423420. See https://hamzah-luqman.github.io/KArSL/
for the original labels and https://huggingface.co/datasets/sondosafify/KArSL-502
for the repackaged RGB frames. Only the mirror's train shards are used here.

The pinned selection consists of ten complete recordings per supported sign
and three per unsupported sign for each signer. The clips are contiguous
examples, not a random sample. The default evaluation holds out signer 03,
whose ten unsupported sign IDs differ from those of signers 01 and 02.
Each verified range starts at the first JPEG and ends after the last frame's
JSON record. No full dataset download, login, or archive unpacking is needed.
FFmpeg 6.1.1 was used for the original MP4s. Encoder differences can change
file hashes, so use a fresh feature directory after changing FFmpeg versions.
"""

import argparse
import hashlib
import io
import json
import re
import subprocess
import tarfile
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import Request, urlopen

REVISION = "f56ff8c1c1a9960ad25d47454c9867c20e8505f7"
BASE = f"https://huggingface.co/datasets/sondosafify/KArSL-502/resolve/{REVISION}"
KNOWN = {
    195: "FATHER", 196: "MOTHER", 203: "YOUNG MAN", 204: "YOUNG WOMAN",
    238: "HAPPY", 239: "SAD", 356: "GOD", 418: "THANK GOD",
    459: "ENGINEER", 497: "DOCTOR",
}

# Signer, sign ID, shard, inclusive start, exclusive stop, SHA-256 of source bytes.
SELECTION = [
    (1, 134, 2, 359739904, 360848896, "674aed4f2c1dca1295dec4fd340711bbcabd038d61b8b11394ede4a8c0953167"),
    (1, 193, 3, 502467584, 504643584, "6bc92bb5f94ebae61960aa265e96dec20b6b46fbb42b097aa444da997b7368dd"),
    (1, 195, 3, 541023232, 544551936, "f41c3de8754aaa8723dde7929cc4621d8d6829df4690934feb7f1ceb3c2510d8"),
    (1, 196, 3, 558077952, 561333760, "ad04f8e6b56353d6cdf0b73d2be3e8562da7589ec76977662055eaf2cc1d2d18"),
    (1, 198, 3, 599633408, 600843264, "396be2cd646899cc2ef6f10f22f6835e7450b975dd18d6b496b21f27be2f1630"),
    (1, 203, 3, 681857024, 685318144, "74451305fe421dc076b8baf39b06491cbfb1f84b905d20d68d939ecd90f23123"),
    (1, 204, 3, 689496064, 696160256, "d83de49b2d03b295871bfde596c966cb4a25716159a1edbc86373dd137e4247b"),
    (1, 236, 4, 214875136, 216193024, "9fc4ab733403f393fc7cff1a1de4debfe3954b7b8054d837e9e0d44e6ef68b9b"),
    (1, 238, 4, 248607232, 252327424, "ecbec21dbbe285602fe283383deda1b7ec512f4f6d07596fb7bd407486cdea20"),
    (1, 239, 4, 267177984, 272157184, "35e1bd2409f027d6d47684065cc007e27e7085b10ff101a439276f0c9cbbb007"),
    (1, 241, 4, 315843072, 318069760, "21075ce98920be53ea26d4a4e607fbd4e4402b95790a0890039207d5bea5ed7a"),
    (1, 294, 5, 162159104, 162979840, "135fd26cbe0a2d01918e47f443f61dd7b6daa5b675e7e53036fa90e37194830d"),
    (1, 318, 5, 574761984, 575678976, "0e4ed84c2ff8387663d8a08505b4c869b4535433bed938cd7cd46aef12c52faf"),
    (1, 354, 6, 71396864, 72905728, "d2cc122d2ad5a62be998d66c9af60110f6c7a7bacd3cb734314eaa191c4bf91f"),
    (1, 356, 6, 105753600, 108572672, "96e3a41f326b6afb2b429118904aa8e10b59207d0dad239d14d41382f8d89b91"),
    (1, 410, 7, 13085696, 14176768, "635d4b0327cd6039fd5e7a4b5de712a042cc490fa24e0554bf67a2c24b08ecca"),
    (1, 418, 7, 169660416, 173883904, "e0a9a66e97654cf0ba339b4e066b75d1f0e069ca2142927930a97448d1b1a2bf"),
    (1, 459, 7, 959228928, 964230144, "1aaa5706654ffbcf460ddb24d0e45c42e2e3468fa4ff65d846e0e04c6906177f"),
    (1, 461, 7, 1000375296, 1001872384, "dad85cdeaf80f301f164aa91227ef5bdcd9b0177deb8e64005ffd1b408f0ba56"),
    (1, 497, 8, 701512192, 706125312, "19eb65c5f722eea994159b376c3c9ab83f72278994bb98c496f2fd8f3072846b"),
    (2, 134, 10, 524013568, 525402624, "10ee63f27a174d1f24dd58f53c7c9dc2149b7aa5bda6a4b5419bf56cb4d086af"),
    (2, 193, 11, 611873792, 614189056, "414d925cac910369d37442bcd2b30fb8f1cb0f073a0e1eef87d37d6ccc6f0270"),
    (2, 195, 11, 637863424, 641277952, "758463a3d550fd697f2a8da910bd3c5fb018199e3eb987c51611b4c2128741d8"),
    (2, 196, 11, 657216000, 660870656, "6d25d898d3c8d8ce791827063e2676d3457b5ac22dc881198a8fb7a8c1c91725"),
    (2, 198, 11, 698782720, 699994112, "226d3bc4a4d37ba423ea07d1f059e5c288adad8541b5c88216ea3d00a7dcc310"),
    (2, 203, 11, 783452160, 787658752, "4528df69946d4cd1eee6d5b45f8b4f52437f9d7a3e96acb662aa834daa9a40d4"),
    (2, 204, 11, 803224064, 810121728, "ad9a942cb0f03e856662891e2d3bb7710dc7cc313637da3f64f71af38df146cb"),
    (2, 236, 12, 319493632, 321448448, "295023893867dd008b0f94fa4cddb4e035b7830964ca9d892bed5bd0baf813cb"),
    (2, 238, 12, 341008896, 343966208, "f48fc776732eb3dc0729bcd2180ad786fc035f02198e7865e3001f06ddb68043"),
    (2, 239, 12, 357483008, 360998400, "7a3b724128b5021c12d28cae33a91c140f4989be61636fd3e4e518ca37410a57"),
    (2, 241, 12, 402207232, 403713024, "1e955d2bc079a11c863d97c05a1719e092f29340ff75bd0b85ac532cceb3ce5f"),
    (2, 294, 13, 163571200, 164608000, "e15cc935b6f050936c6cbccff997b689e8cf86085eb8410b04818f5001df07c5"),
    (2, 318, 13, 550124032, 551143424, "35c95bc504f04e621cfe081a5d7a526d27352fcfbc7e119bbdf838cb2b24de59"),
    (2, 354, 14, 88056320, 89394176, "9a58b65a4b13c07f61e5e7f695f0c55d11913c50e4689f33d9446073ae9d439e"),
    (2, 356, 14, 121772544, 125292544, "0903552233e182b27a0621d59448242ae692af6ac536b4baae9e7b98b19d942b"),
    (2, 410, 15, 36263424, 37435392, "13647738e8f18ef35a56aa012884c386076e94e5911c5477487154cbe4ff931f"),
    (2, 418, 15, 157943808, 161517056, "53411aa9fc099d960077875d796c9b04a887547d88a8d4b56786a98321cf33da"),
    (2, 459, 15, 795999744, 800357888, "328c5abe29efa911e2a2e96cc0a88d3133b27c0a121228cbfbd41c9433985a23"),
    (2, 461, 15, 829690880, 830711296, "1fc220c42e4bb11a725a00bb7a09424ff706c3452818e4e4ed07e1614882d299"),
    (2, 497, 16, 276948992, 280855552, "148fd822407300053038f9b7f8968f198ca407e540e6fc84d23c1cc8631dd875"),
    (3, 132, 19, 88568320, 90099200, "efaee379f806472c99c7385829bcd7ef2b4f060c06f82ee2864e27ee3de71051"),
    (3, 194, 20, 473876480, 475253248, "fb1363e4bc0b9fabc3e9216ad1baaa4ca8a6156da71d98e9bd461e9905caa002"),
    (3, 195, 20, 483700224, 486952448, "55b932b0c350cb7b00dc378039d092b657d65e1b7faa9e8a5d5b7b854bd65a72"),
    (3, 196, 20, 498264576, 501433344, "151619d1124c616a32760751886b8d26a85cfffe07ec4887134550568320bdd1"),
    (3, 197, 20, 529979392, 531857920, "0993066868fa07e39fe1b7ab857224a6b8c8aa73dae3dbd781fbab37de4721a5"),
    (3, 203, 20, 640393728, 646206976, "7b1b6abc5cbd4208fc4ce3b871a8d6d285ab60c1cef97d977c852185de1863a4"),
    (3, 204, 20, 670621696, 679281152, "e73861c9c9e8b454b9b95d17d48c682eef3fd42162d19773a7414c8be320cf59"),
    (3, 235, 21, 248883200, 250633728, "7ee6e47b555406b8c52235aecdca14fa751bf47b0ee113f1a63ae69b70121447"),
    (3, 238, 21, 304855552, 309223936, "dfd953f279441c969a5b18a8a7dc43e95a1439c6a0a799ce8f7e798ab0a544da"),
    (3, 239, 21, 324239360, 327929856, "b11d543409a855c7c54ea92b0926751444d4fa8251188af11e36b3c5a0c81189"),
    (3, 242, 21, 385710080, 387172352, "a76946b7646dec2d7c3c016ce0e43ef2c04c86b8ff4f404028b3e487d778d7fe"),
    (3, 293, 22, 246886400, 248133120, "3ae9eb2946e5fbec38b922477b79c86e5fde57cbd391c7bda0451c51a5d5f7da"),
    (3, 319, 22, 776576000, 777695744, "bf0f8bfa0c23cbb7aa9413e215fb9af62a67935d874957656d416206fe30def6"),
    (3, 353, 23, 407677952, 409247232, "bd91ffb9330960e959728a57720d9b9c4fbaeb5f6dbb417ac6b94ae297612793"),
    (3, 356, 23, 459343360, 462728192, "1b7e96a8006cf206b7de08155932e687a9e4240d10d943b5bb2d929c0f1d0510"),
    (3, 411, 24, 616829952, 618913280, "7b4042b377d98ec22e5ab05546b4cb47c43c071e81af493a65ccbe8fdc4dca81"),
    (3, 418, 24, 772430848, 778847232, "ff4b6af9b4248dc840767211dfaa5ae401675edc38f26bf573bd5348e0db6a0f"),
    (3, 459, 25, 542658560, 548242944, "2fcd6680d0b15af8e8705712ece37c747cdb5e0fe933b58325bad206666490f1"),
    (3, 463, 25, 630925312, 632877568, "1ac7627110e23e5342ec16a5fc34e7bc3e2fc7b356c2ab79843147024b6eb9e2"),
    (3, 497, 26, 293225984, 298182656, "732466e9796e778d8436e054f872c410936d8978cc23d3280d0e1fdb542b2b9f"),
]


def download(shard, start, stop, digest):
    url = f"{BASE}/train-{shard:05d}.tar"
    request = Request(url, headers={"Range": f"bytes={start}-{stop-1}"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=60) as response:
                if response.status != 206:
                    raise ValueError("Server did not return a partial archive")
                payload = response.read(stop - start + 1)
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"Unexpected content in shard {shard}, bytes {start} to {stop}")
            return payload
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def recordings(payload, signer, sign):
    """Check frame pairing, order, completeness and label identity before encoding."""
    label = KNOWN.get(sign, "UNKNOWN")
    clips = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as archive:
        members = iter(archive)
        for jpeg in members:
            # Each frame has a JPEG followed by a JSON sidecar.
            meta = next(members, None)
            if not (jpeg.isfile() and meta and meta.isfile()):
                raise ValueError(f"Expected paired frame files in {jpeg.name}")
            row = json.load(archive.extractfile(meta))
            key = row["recording_id"]
            if not re.fullmatch(r"[A-Za-z0-9_()]+", key):
                raise ValueError("Invalid recording name")
            frames, expected = clips.setdefault(key, ([], row["num_frames"]))
            index = len(frames) + 1
            prefix = f"{signer:02d}/train/{sign:04d}/{key}/frame_{index:06d}"
            if (jpeg.name != prefix + ".jpg" or meta.name != prefix + ".json"
                    or row["split"] != "train" or row["signer"] != f"{signer:02d}"
                    or row["sign_id"] != sign or row["frame_index"] != index
                    or row["num_frames"] != expected
                    or (sign in KNOWN and row["label_en"].strip().upper() != label)):
                raise ValueError(f"Inconsistent frame metadata in {jpeg.name}")
            frames.append(archive.extractfile(jpeg).read())
    if len(clips) != (10 if sign in KNOWN else 3):
        raise ValueError(f"Wrong recording count for signer {signer}, sign {sign}")
    for key, (frames, count) in clips.items():
        if len(frames) != count:
            raise ValueError(f"Incomplete recording {key}")
        yield Path(f"{signer:02d}", label, key + ".mp4"), frames


def encode(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-threads", "1", "-framerate", "30",
        "-f", "mjpeg", "-i", "-", "-filter_threads", "1", "-threads", "1",
        "-c:v", "libx264", "-crf", "15", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-f", "mp4", "-n", str(path),
    ], input=b"".join(frames), check=True)


def main():
    parser = argparse.ArgumentParser(description="Fetch only the 390 selected KArSL training recordings.")
    parser.add_argument("destination", type=Path, help="new directory for signer/label/recording.mp4")
    args = parser.parse_args()
    dest = args.destination
    if dest.exists() or dest.is_symlink():
        parser.error("Choose a new destination directory.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        staging = Path(temp) / "clips"
        for i, (signer, sign, *source) in enumerate(SELECTION, 1):
            payload = download(*source)
            for name, frames in recordings(payload, signer, sign):
                encode(staging / name, frames)
            print(f"{i}/{len(SELECTION)} signer {signer:02d} sign {sign:04d}", flush=True)
        staging.rename(dest)


if __name__ == "__main__":
    main()
