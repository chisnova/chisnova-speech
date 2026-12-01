# Mercury C++ Speech Recognition Engine

This C++17 runtime recognizes speech and scores pronunciation in real time from 16 kHz mono audio. Run the commands below from the `cpp/` directory.

## Build requirements and outputs

All platforms require CMake 3.16 or later and either Make or Ninja.

| Target | Requirements | Build outputs |
| --- | --- | --- |
| Linux | C++17 compiler and a JDK with JNI headers. Set `JAVA_HOME` if CMake cannot find the JDK. | `libasr_api.so`, `api_tester`, `java_api_test`, and a runnable JAR in `build/` |
| Android | Android NDK. Set `ANDROID_NDK_HOME` if CMake cannot find the NDK. | `build/dist/lib/android/<ABI>/libasr_api.so` for `arm64-v8a` and `armeabi-v7a` |
| iOS | macOS and Xcode with the device and simulator SDKs | `build/ios/dist/lib/ios/<SDK>/MercuryAsr.framework` and static libraries for `iphoneos` and `iphonesimulator`, both arm64 |

## Build

On Linux, the default build also targets both Android ABIs when CMake finds the NDK.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
```

For an iOS-only build, run these commands on macOS.

```bash
cmake -S . -B build/ios -DMERCURY_EXPORT_ONLY=ON
cmake --build build/ios --target export_ios
```

To use the framework in the iOS app, run `cmake --build build/ios --target copy_ios_to_app` next. This packages the device and simulator frameworks into `ios/Engine/lib/MercuryAsr.xcframework` in the repository.

## Run and test on Linux

The model directory must contain `model.json` and the weights. In the WAV list, put one path to a 16 kHz mono 16-bit PCM WAV file on each line. Relative paths resolve from the directory containing the list.

```bash
model=../arifact/stream_conformer_cpp_export
./build/api_tester "$model" decode/java_api/wav.list
./build/java_api_test "$model" decode/java_api/wav.list
(cd build && ctest --output-on-failure)
```

## LibriSpeech benchmark

The main README reports word recognition rate (WRR) and real-time factor (RTF) for both full test sets. [LibriSpeech benchmark results](../README.md#librispeech-benchmark-results)

With Python 3.8 or later, run `benchmark/run.py` to measure WER, latency, and throughput using `build/api_tester` and `libasr_api.so`. The default model is `../arifact/stream_conformer_cpp_export`. To use another model, pass its path with `--model`.

```bash
./benchmark/run.py --limit 3                     # 3 utterances from each test set
./benchmark/run.py                               # Both full test sets in offline mode
./benchmark/run.py --split clean --mode realtime # test-clean only, in 100 ms chunks
```

Each test set has two lists in `benchmark/libri_test_clean/` or `benchmark/libri_test_other/`. The benchmark matches entries by utterance ID. Use `ID<TAB>WAV path` in `wav.list` and `ID<TAB>reference transcript` in `lab.list`. WAV files must be 16 kHz mono PCM16. Relative WAV paths resolve from the directory containing the list.

The benchmark writes results to `benchmark/results/<timestamp>/`. The `utterances.jsonl` file contains each utterance’s reference and predicted transcripts. The `summary.json` file contains per-set and overall metrics. The `hypothesis` field holds the second-pass Transformer decoder’s beam search result (beam size 3). The benchmark computes WER separately for this transcript and the CTC transcript.

Processing time excludes model loading and WAV reads. In `realtime` mode, the benchmark feeds audio at its original playback rate. Use `final_latency_ms` to see how long the engine takes to respond after the utterance ends. [Benchmark details](benchmark/README.md)
