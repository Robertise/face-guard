<div align="center">

# FaceGuard

**A face recognition system built and trained from scratch, and a red-team study that breaks one and then defends it.**

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/training-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/runtime-ONNX%20on%20CPU-005CED?logo=onnx&logoColor=white)
![License](https://img.shields.io/badge/code-MIT-3B6D1F)

<table>
<tr>
<td align="center" width="25%"><h2>99.2%</h2>LFW accuracy<br><sub>1.2 M weights, trained from scratch</sub></td>
<td align="center" width="25%"><h2>20 ms</h2>per face<br><sub>one laptop CPU core, no GPU</sub></td>
<td align="center" width="25%"><h2>87% → 0%</h2>impersonation<br><sub>adversarial glasses, certified defense</sub></td>
<td align="center" width="25%"><h2>0 / 450</h2>transferred attacks<br><sub>old attacks on the new recognizer</sub></td>
</tr>
</table>

<a href="docs/assets/demo.mp4"><img src="docs/assets/demo.webp" width="960" alt="A camera sees a face. Six checks run on every frame: find the face, liveness, head pose, light, embedding, compare. The app recognises an enrolled person. Adversarial glasses are then accepted as someone else, and the certified defense stops them."></a>

**[Watch the full demo with sound (93 s)](docs/assets/demo.mp4)**<br>
<sub>The person in the app and the voice are AI-generated (<a href="https://elevenlabs.io">elevenlabs.io</a>). The app, its boxes and its scores are real.</sub>

[How it works](#how-it-works) · [Recognizers](#the-recognizers) · [Red team](#the-red-team-study) · [Run it](#run-it) · [Limits](#known-limits)

</div>

<br>

## How it works

<p align="center"><img src="docs/assets/flow_pipeline.svg" width="960" alt="Every frame goes through face front-end, liveness, pose and light, recognition and match. A phone replay is stopped at liveness, a stranger ends as unknown, an enrolled person is accepted."></p>

- **Six small stages, one YAML file.** Each stage is tested, timed and swapped on its own.
- **Liveness runs first.** A photo of an enrolled person is refused before it is compared with anyone.
- **Everything stays on the machine.** Faces live in a local SQLite file and are deleted with one click.

Design and reasons: [ARCHITECTURE.md](docs/ARCHITECTURE.md)

<br>

## The recognizers

<p align="center"><img src="docs/assets/flow_recognizer.svg" width="960" alt="CASIA-WebFace, overlap audit, two networks trained from random weights, ONNX export, LFW scores"></p>

| | LFW | CFP-FP<br><sub>side views</sub> | AgeDB-30<br><sub>years apart</sub> | LFW, raw photos<br><sub>through the whole app path</sub> | CPU, 1 thread |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **R1**, 1.2 M weights (default) | 99.17 | 93.63 | 92.50 | 98.32 | **20 ms** |
| **R2**, 43.6 M weights | 99.28 | 96.43 | 93.58 | 98.30 | 338 ms |
| Pretrained buffalo_l (reference) | 99.80 | 99.24 | 98.12 | 98.97 | – |
| Coursework recognizer (before) | – | – | – | 92.63 | – |

- **The test sets were cleaned first.** 175 training people who also appear in LFW, CFP-FP or AgeDB were found by face similarity and removed before training.
- **The default was chosen by a rule written before training:** the most accurate model under 80 ms per face. The small one won.
- **The pretrained model is still better.** It saw far more people, and it is not licensed for commercial use, so it is only a yardstick here.

Training data, thresholds, low-resolution scores and failure cases: [MODEL_CARDS.md](docs/MODEL_CARDS.md) · Train them yourself: [TRAINING.md](docs/TRAINING.md)

<br>

## The red-team study

Liveness stops photos and screens. It does not stop a **live** person wearing something printed.
This study attacks the coursework recognizer with full access to its weights, finds where the fake identity sits, and builds a defense with a guarantee.

<p align="center"><img src="docs/assets/redteam_story.svg" width="960" alt="Attack, diagnose, defend, adaptive attack, certify"></p>

<p align="center"><img src="docs/assets/redteam_realframe.webp" width="860" alt="Adversarial glasses against no defense, the purifier and the certified defense"></p>
<p align="center"><sub>A session never used for tuning. Red means the system accepted the attacker as the victim.</sub></p>

| Recordings never used for tuning | No defense | Purifier | Certified |
| :--- | :---: | :---: | :---: |
| Real user accepted (author / volunteer) | 97.3 / 97.3% | 90.7 / 96.0% | **96.0 / 97.3%** |
| Adversarial glasses, 3 runs | 69–87% | 0% | **0%** |
| Attacker who knows the purifier | 44% | 56% | **0%** |

<p align="center"><img src="docs/assets/certified_consensus.svg" width="960" alt="Certified multi-mask consensus"></p>

**Do the old attacks work on the new recognizer?** No: 0 of 450 frames on R1, while the same frames still fool the coursework model 44–87% of the time. That is not proof that R1 is robust; an attacker with R1's weights was not tested.

<details>
<summary><b>More demos and plots</b></summary>
<br>

The attacker who knows the purifier moves the pattern to a ring just outside the erased band:

<p align="center"><img src="docs/assets/redteam_adaptive_ring.webp" width="820" alt="Adaptive ring attack demo"></p>

A real user, to show what the guarantee costs:

<p align="center"><img src="docs/assets/redteam_genuine.webp" width="820" alt="Genuine user demo"></p>

| Where the fake identity lives | Attack success and distance to the pupils |
| :---: | :---: |
| <img src="docs/assets/band_occlusion.png" width="420"> | <img src="docs/assets/attack_clearance.png" width="420"> |
| **Adaptive rings against each defense** | **What each mask set costs real users** |
| <img src="docs/assets/adaptive_rings.png" width="420"> | <img src="docs/assets/certified_cost.png" width="420"> |

</details>

Every experiment, with the rule written before each number: [EXPERIMENTS.md](docs/redteam/EXPERIMENTS.md) · Commands: [REPRODUCE.md](docs/redteam/REPRODUCE.md)

<br>

## Run it

Python 3.12 or newer. No GPU.

```bash
git clone https://github.com/Robertise/face-guard.git faceguard
cd faceguard
pip install -e ".[app]"
faceguard setup      # downloads the two MediaPipe files and checks their hashes
faceguard app        # http://127.0.0.1:7860
```

Or with Docker:

```bash
docker compose up --build      # http://127.0.0.1:7860
```

| Command | What it does |
| :--- | :--- |
| `faceguard app` | recognise, enrol, inspect every stage, manage people |
| `faceguard bench my_frames/` | time each stage on your own computer |
| `faceguard eval recognition` | score the recognizers on LFW from raw photos |
| `faceguard redteam --help` | the attack, the defenses and the transfer check |
| `pip install -e ".[dev]"`, then `pytest tests/unit` | the tests; they need no model files |

<br>

## Known limits

- **Liveness is the weakest part.** On our webcam clips it refuses every phone video and every distant photo, but mostly because the face on the phone is small: 258 of 278 video frames only got "move closer". A video held close to the camera is almost untested. It refuses 84% of photos held close, and accepts a real person who moves a lot only 74% of the time. The clips show one person and one phone, and it was never tested against masks.
- **The default recognizer needs light.** In near darkness strangers start to look alike to it, so the app refuses to recognise or enrol anyone there. The limit was set on photos darkened in software.
- **Digital attacks only.** Printer colours cut the attack to 5%, so printed glasses were never tested against the defenses.
- **Small red-team sample.** Two attackers, 75 frames per session: read each rate as ±5 to 8 points.
- **The guarantee has a shape.** It covers glasses up to 5.6 mm beyond the band and forehead accessories, not anything on the face.
- **Accuracy per skin tone, age or gender was not measured.** Do not use this to make decisions about people.

<br>

---

<sub>FaceGuard grew out of a team project for COS30082 Applied Machine Learning at Swinburne University of Technology. The liveness work and the red-team study were my part of it. I then rebuilt the whole system alone: pipeline, recognizers, pose, lighting, emotion, app and tests. The one piece of my teammates' code still here is the coursework recognizer and its lighting enhancer (`src/faceguard/redteam/target/legacy*.py`), kept unchanged as the target of the attack.</sub>

<sub>Code: MIT. The model weights were trained on research datasets and are for research and demonstration only.</sub>
