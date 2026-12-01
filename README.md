# chisnova speech

chisnova speech is a C++ engine for real-time speech recognition and pronunciation scoring on mobile devices and servers. **Both tasks run entirely on the CPU, even on low-end edge devices.** The engine takes 16 kHz mono audio as input.

The C++ engine runs a streaming Conformer model trained in Python. Android uses the engine through JNI, and iOS uses it through an Objective-C bridge.

| Directory | Purpose |
| --- | --- |
| [model](model/README.md) | Prepare training data, train the PyTorch model, and export it for C++ inference |
| [cpp](cpp/README.md) | Build the shared library and the C++ and Java executables with CMake for each platform |
| [cpp/benchmark](cpp/benchmark/README.md) | Measure word error rate (WER), throughput, and latency on LibriSpeech test-clean and test-other |
| [android](android/) | Kotlin app for speech recognition, pronunciation practice, reviewing results, and tracking learning history |
| [ios](ios/project.yml) | Swift app and XcodeGen project that use the XCFramework built with CMake |

## LibriSpeech benchmark results

We ran the default model on Linux using CPU-only inference. We evaluated both full test sets in `offline` mode, supplying each utterance in full. The table compares the two transcripts produced at the end of each utterance. Word recognition rate (WRR) is 100% minus the word error rate (WER).

| Test set | Utterances | Second-pass Transformer WRR | Second-pass CTC WRR | Real-time factor (RTF) |
| --- | ---: | ---: | ---: | ---: |
| test-clean | 2,620 | 94.39% | 96.27% | 0.0510 |
| test-other | 2,939 | 91.10% | 90.65% | 0.0507 |

RTF is total processing time divided by total audio duration. [Benchmark instructions](cpp/benchmark/README.md)

## Model size and architecture

The deployed model is a two-stage Conformer with **48,106,959 parameters** (48.1 million). The C++ engine uses FP32 weights.

| File | Size |
| --- | ---: |
| PyTorch checkpoint `asr_model.pt` | 183.9 MiB |
| C++ inference package `stream_conformer_cpp_export.tar.gz` | 181.4 MiB |
| Unpacked inference package, including weights, tokenizer, and pronunciation dictionary | 206.0 MiB |

```mermaid
flowchart TD
    audio["16 kHz mono audio"] --> stream["First-pass streaming Conformer encoder"]
    stream --> partial["Streaming CTC head → partial transcript"]
    stream -->|Accumulated encoder states| full["Second-pass full-context Conformer encoder"]
    full --> ctc["Full-context CTC head → CTC transcript"]
    full --> word["Second-pass Transformer word decoder → final transcript"]
    full --> phone["Transformer phoneme decoder → phoneme scores"]
```

1. **First-pass streaming CTC encoder** — A 17-layer Conformer processes incoming audio in chunks. Its connectionist temporal classification (CTC) head produces partial transcripts while the speaker is talking.
2. **Second-pass full-context CTC encoder** — At the end of the utterance, an 8-layer Conformer processes the complete sequence of first-pass encoder states. Its CTC head produces a full-utterance transcript using greedy decoding.
3. **Second-pass Transformer decoding** — A 4-layer word decoder attends to the same full-context encoder states and uses beam search over 1,024 subword tokens to produce the final transcript.

For pronunciation scoring, a separate 4-layer Transformer decoder uses the full-context encoder states to score 47 phoneme symbols. The engine uses both phoneme and word scores.

Both encoders and both decoders have a model dimension of 256 and four attention heads. [Model definition](model/app/asr_stream_conformer.py)

## Download the model

Use `stream_conformer.tar.gz` for the training checkpoint and `stream_conformer_cpp_export.tar.gz` for recognition and benchmarking. Run these commands from the repository root to download, verify, and unpack the inference model. [Model release](https://github.com/chisnova/chisnova-speech/releases/tag/stream-conformer-20261125)

```bash
mkdir -p arifact
gh release download stream-conformer-20261125 --repo chisnova/chisnova-speech \
  --pattern stream_conformer_cpp_export.tar.gz --pattern SHA256SUMS --dir arifact
(cd arifact && sha256sum --ignore-missing -c SHA256SUMS && tar -xzf stream_conformer_cpp_export.tar.gz)
```

## Run speech recognition on Linux

Install a C++17 compiler, CMake 3.16 or later, Make or Ninja, and a JDK with JNI headers. From the repository root, build the engine and transcribe the sample WAV file.

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DMERCURY_TEST_MODEL_DIR="$PWD/arifact/stream_conformer_cpp_export"
cmake --build cpp/build --parallel 4
cpp/build/api_tester arifact/stream_conformer_cpp_export cpp/decode/java_api/wav/conan00000.wav
```

## Mobile apps

To prepare the model for both apps, copy the downloaded inference package into the Android assets directory. The repository includes the app-specific `model.json`. The iOS app uses the same assets.

```bash
rsync -a --exclude=model.json arifact/stream_conformer_cpp_export/ android/app/src/main/assets/model_state/
```

- **Android** — Use JDK 17, Android SDK 34, and the Android NDK. After configuring CMake as shown above, run `cmake --build cpp/build --target export_android` followed by `cmake --build cpp/build --target copy_android_to_app`. Build the APK with `(cd android && ./gradlew assembleDebug)`.
- **iOS** — On macOS with Xcode installed, build and copy the iOS framework. Then run `(cd ios && xcodegen generate)` and open the generated project. [Framework build instructions](cpp/README.md#build)

Supply the apps’ learning content bundles and shared policy resources (`legal/`) separately.
