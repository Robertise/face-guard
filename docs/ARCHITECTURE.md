# Architecture

FaceGuard answers one question for every camera frame: *is this a live person we know, and who?*
This page explains how the code is cut up, what travels between the parts, and why.

![What happens to every frame](assets/flow_pipeline.svg)

## The pipeline

A **stage** is one unit of work with a name and a `run(ctx)` method. The **context** holds the frame
and the result of every stage that already ran. A stage reads what it needs, returns its own result,
and may return a reason to **stop**. After a stop, nothing later in the list runs.

```mermaid
flowchart LR
    Y[configs/pipeline.yaml] --> R[registry: name to class]
    R --> P[Pipeline]
    F[Frame] --> P
    P --> C["Context: results, timings, stop reason"]
    C --> S[FaceGuardService]
    DB[(SQLite: people, templates, log)] <--> S
    S --> U[Gradio app]
```

| Stage | Input | Result | Can stop the run with |
| --- | --- | --- | --- |
| `frontend` | camera frame | face box, 478 landmarks, 112 × 112 aligned face | `no_face`, `no_landmarks` |
| `liveness` | wide crop around the face box | live or spoof, smoothed over time | `spoof`, `checking`, `move_closer`, `move_back` |
| `headpose` | 22 landmarks | yaw, pitch, roll in degrees | `extreme_pose` |
| `lighting` | aligned face | normal, dark or bright; enough light to enrol | `too_dark` |
| `emotion` (off by default) | aligned face | one of 7 expressions | never |
| `recognition` | aligned face | 512-number embedding | never |

Why stages and a YAML file, and not one function: each part can be tested alone with a fake
neighbour, timed alone (`faceguard bench`), switched off, or replaced. Changing the recognizer from
R1 to R2 is one word in the config.

The order is a security decision. Liveness comes before recognition, so a photo of an enrolled
person is refused before the system ever compares it with anyone. The light check also comes before
recognition: in near darkness every face turns into the same noise, and strangers start to match.

## The face front-end

MediaPipe finds the face box and 478 landmarks. Five of them (two irises, nose tip, two mouth
corners) are moved onto five fixed positions in a 112 × 112 picture by a **similarity transform**:
one rotation, one scale and one shift, solved in closed form (Umeyama's method, `core/align.py`).
Every face then reaches the recognizer with the eyes in the same place, which is what the training
photos look like. The coursework version skipped this step.

## Liveness

The network looks at a crop that is wider than the face, because the edge of a phone or a sheet of
paper is a strong clue. One frame is noisy, so a **smoother** keeps the last 1.5 seconds and uses two
thresholds: the average score must rise above the upper one to become *live*, and fall below the
lower one to stop being *live* (**hysteresis**). The answer then does not flicker. A size gate refuses faces that are too small to judge.

## Recognition and matching

The recognizer turns an aligned face into an **embedding**: 512 numbers of total length 1, arranged
so that photos of one person point the same way. Two faces are compared with the **cosine** of the
angle between their embeddings (1 is the same direction, 0 is unrelated). A new face is accepted as
the closest enrolled person when that cosine reaches the model's threshold.

Each model has its own scale, so each has its own threshold. It is the cosine that 1 in 10,000 pairs
of strangers in LFW would reach (a **false-accept rate** of 1e-4), measured the way the app runs: raw
photo, our own detection and alignment, one view of the face. With many enrolled people a stranger
gets one chance per person, so a large gallery needs a stricter threshold; the app lets you raise it.

An embedding only means something to the model that made it. The database therefore stores the model
name with every template, and keeps the aligned face so people can be enrolled again after a model
change without standing in front of the camera.

## The red-team study

`faceguard.redteam` attacks and defends the *coursework* recognizer, which is kept unchanged in
`redteam/target/legacy*.py`. All red-team code reaches a system through one small interface,
`redteam/target/base.py`: a name, a threshold and `embed(frame)`. That is what makes the transfer
check possible: the stored attacks are replayed on FaceGuard's own recognizers with the same code.
See [redteam/EXPERIMENTS.md](redteam/EXPERIMENTS.md).

## Where things are

```
src/faceguard/
    core/          frame, context, stage, pipeline, config, alignment, matching
    stages/        the six stages above; thin wrappers around the packages below
    liveness/      crop, size gate, smoother
    pose/          head angle from 22 landmarks, enrolment guidance
    lighting/      brightness statistics and correction methods
    recognition/   ONNX embedder, training/test overlap audit
    emotion/       labels and preprocessing
    models/        network definitions, losses, ONNX export
    train/         data loading, augmentation, training loops
    eval/          benchmarks and end-to-end evaluation
    app/           service, web UI, drawing
    redteam/       attack, defenses, analysis, transfer check
    store.py       SQLite database
    assets.py      model downloads pinned by SHA-256
    cli.py         the `faceguard` command
```

Training needs PyTorch. Running the app does not: every network is an ONNX file executed by ONNX
Runtime on the CPU, and each export is checked against PyTorch before it is accepted.
