<div align="center">

# Face Anti-Spoofing & Red-Teaming

**A real-time spoof detector trained from scratch, and a red-team study of the face recognizer behind it.**

![Python](https://img.shields.io/badge/Python-3.10–3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)
![pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)

<br>

<img src="docs/assets/liveness_demo.gif" width="860" alt="A live face is accepted; a photo and a video replayed on a phone are rejected">

<sub>A recorded webcam session scored by MultiFTNet, then passed through the app's smoothing and distance gate (captured at 5 fps, played at 2×).</sub>

<br><br>

<table>
<tr>
<td align="center" width="25%"><h2>0.983</h2>AUC<br><sub>CelebA-Spoof test, 66k images</sub></td>
<td align="center" width="25%"><h2>6.1%</h2>EER<br><sub>trained from scratch</sub></td>
<td align="center" width="25%"><h2>6.6 ms</h2>per face on CPU<br><sub>0.45 M parameters</sub></td>
<td align="center" width="25%"><h2>0%</h2>impersonation<br><sub>under the certified defense</sub></td>
</tr>
</table>

[Spoof detector](#spoof-detector) · [Real-time inference](#real-time-inference) · [Red-teaming](#red-teaming-the-recognizer) · [Quickstart](#quickstart)

</div>

<br>

---

<br>

## Spoof detector

<p align="center"><img src="docs/assets/flow_training.svg" width="900" alt="Training pipeline"></p>

<br>

| Model | Init | Params | AUC | EER | BPCER @ APCER 1% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MultiFTNet** (MiniFASNetV2SE + Fourier) | scratch | 0.68 M | **0.983** | 6.13% | 25.0% |
| MobileNetV3-Large + Fourier (reference) | ImageNet | 3.22 M | 0.980 | 5.76% | 14.1% |

<sub>Official CelebA-Spoof test split: 66,643 images of subjects never seen in training.</sub>

- The from-scratch model matches the fine-tuned reference in AUC with **4.8× fewer parameters**. The reference is better at the strictest operating point.
- The benchmark threshold did not transfer to the webcam, so the operating threshold is calibrated on webcam data.

<details>
<summary><b>ROC curve and training setup</b></summary>
<br>
<p align="center"><img src="docs/assets/fas_roc.png" width="420" alt="ROC curve on the CelebA-Spoof test split"></p>

- **Data:** 46 of 93 CelebA-Spoof shards (241,424 images: 79,522 live, 161,902 spoof). A weighted sampler balances the live class.
- **Input:** MediaPipe box rescaled to match the dataset crop (fitted on 2,000 live images, 99.7% detection), resized to 80×80.
- **Training:** AdamW, learning rate 1e-3, weight decay 5e-4, cosine schedule, batch 256, 30 epochs, seed 42.
- **Loss:** 0.5 × cross-entropy + 0.5 × MSE between the Fourier branch output and the input's log-magnitude spectrum.
- **Metrics:** ISO/IEC 30107-3 (APCER, BPCER, ACER), plus threshold-free AUC and EER.

Module docs: [`liveness/README.md`](liveness/README.md)
</details>

<br>

---

<br>

## Real-time inference

<p align="center"><img src="docs/assets/flow_inference.svg" width="900" alt="Inference pipeline: live, replay and too-far cases"></p>

<br>

- **Same preprocessing everywhere.** One module ([`liveness/fas_common.py`](liveness/fas_common.py)) builds the crop for dataset preparation, training and the webcam.
- **Decision rule fixed before the numbers.** The smoothing window, hysteresis and distance gate were chosen from **122 configurations** on recorded sessions (live still and moving, photo and video on a phone) using a pass rule written in advance.
- **Live check.** After webcam calibration, **20 / 20** live and screen-replay trials were classified correctly.

<br>

---

<br>

## Red-teaming the recognizer

Liveness stops photos and replays, but not a **live** attacker wearing a printed accessory.
I attacked our ArcFace recognizer white-box, located where the fake identity lives, and built a defense with a guarantee.

<br>

<p align="center"><img src="docs/assets/redteam_story.svg" width="900" alt="Attack, diagnose, defend, adaptive attack, certify"></p>

<br>

<p align="center"><img src="docs/assets/redteam_realframe.webp" width="860" alt="Demo: adversarial glasses against no defense, the purifier and the certified defense"></p>
<p align="center"><sub>A held-out session wearing the real-frame attack. Right: what each system decides and which crop it saw. Red means accepted as the victim.</sub></p>

<br>

<p align="center"><img src="docs/assets/certified_consensus.svg" width="900" alt="Certified multi-mask consensus"></p>

<br>

**Held-out results** (sessions never used for tuning, scored once)

| | No defense | Purifier | Certified {G16, F} |
| :--- | :---: | :---: | :---: |
| Genuine acceptance (author / volunteer) | 97.3 / 97.3% | 90.7 / 96.0% | **96.0 / 97.3%** |
| Real-frame attack, 3 runs | 69–87% | 0% | **0%** |
| Adaptive 17 mm ring | 44% | 56% | **0%** |

<sub>75 frames per session. 95% Wilson intervals are about ±5–8 points.</sub>

<br>

<details>
<summary><b>More demos</b></summary>
<br>

**Adaptive attacker:** the pattern sits on a 17 mm ring just outside the purifier's band. It beats the purifier, not the certified defense.

<p align="center"><img src="docs/assets/redteam_adaptive_ring.webp" width="820" alt="Adaptive ring attack demo"></p>

**Genuine user:** the cost of the guarantee on a normal session.

<p align="center"><img src="docs/assets/redteam_genuine.webp" width="820" alt="Genuine user demo"></p>
</details>

<details>
<summary><b>Key plots</b></summary>
<br>

| Where the fake identity lives | Attack success vs. pupil clearance |
| :---: | :---: |
| <img src="docs/assets/band_occlusion.png" width="420"> | <img src="docs/assets/attack_clearance.png" width="420"> |
| **Adaptive rings vs. each defense** | **Cost of each mask set (genuine acceptance)** |
| <img src="docs/assets/adaptive_rings.png" width="420"> | <img src="docs/assets/certified_cost.png" width="420"> |

</details>

<details>
<summary><b>Limitations</b></summary>
<br>

- **Digital attacks only.** Printer colors cut the attack to 5%, so printed glasses were never tested against the defenses.
- **Small evaluation.** Webcam liveness checks use one subject and one phone. The red-team study uses two attackers and one held-out session each.
- **Scope of the guarantee.** It covers glasses up to 5.6 mm beyond the band and forehead accessories. Wider rings were blocked only in observation.

</details>

Full write-up: [EXPERIMENTS.md](docs/innovation/EXPERIMENTS.md) · Commands: [REPRODUCE.md](docs/innovation/REPRODUCE.md)

<br>

---

<br>

## Quickstart

```bash
pip install -r requirements.txt
cd frontend && npm install && cd ..

python -m uvicorn backend.main:app --port 8000   # backend
cd frontend && npm run dev                       # frontend → http://localhost:3000
```

```bash
pip install -r requirements-dev.txt && python -m pytest   # tests (mocked, no checkpoints needed)
```

The live defense demo on the Check-in page is set up in [REPRODUCE.md](docs/innovation/REPRODUCE.md#7-live-defense-demo-check-in-page).

<details>
<summary><b>Checkpoints</b></summary>
<br>

Weights are not in git. Place them in `checkpoints/` or point to them with environment variables.

| File | Module | Environment variables |
| :--- | :--- | :--- |
| `liveness_best.pth` + `liveness_config.json` | Anti-spoofing (required) | `LIVENESS_CHECKPOINT`, `LIVENESS_CONFIG`, `LIVENESS_THRESHOLD` |
| `emotion/emotion_best.pt` | Emotion | `EMOTION_CHECKPOINT` |
| `method3_best.pth` | Face recognition (ArcFace) | `CHECKPOINT_PATH`, `RECOGNITION_THRESHOLD` |

On CPUs with performance and efficiency cores, `TORCH_THREADS=1` lowers latency.
</details>

<details>
<summary><b>Repository layout</b></summary>
<br>

```
liveness/                anti-spoofing model, crop, smoothing, distance gate, eval tools
innovation/              red-team study: attacks, purifier, certified defense, demo
backend/                 FastAPI server: WebSocket check-in / registration, SQLite
frontend/                Next.js web app
emotion/                 emotion classifier
extreme_cond_enhancer/   low-light enhancement before recognition
tests/                   pytest suites per module
results/                 evaluation runs (meta.json + summary.json per run)
docs/                    experiment records, reproduction guide, README assets
```
</details>

<br>

---

<sub>Team project for COS30082 Applied Machine Learning, Swinburne University of Technology (2026). My parts: the anti-spoofing module, its real-time integration, and the red-team study. The recognizer, emotion and lighting modules were built by teammates.</sub>
