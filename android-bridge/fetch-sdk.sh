#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p libs
curl -fsSL --max-time 60 -o libs/glasses.download \
  https://raw.githubusercontent.com/ebowwa/HeyCyanSmartGlassesSDK/f76a8bf40928d96387d1cc28984e7a29a9cd7ad1/android/glasses_sdk_20250723_v01.aar
echo "10b88d83b21a97235e264751362605ce94d3d686395f98cd47a9964aff48f8c3  libs/glasses.download" | sha256sum -c -
mv libs/glasses.download libs/glasses.aar
