# Model cards

What each network is, what it was trained on, how well it works, and where it fails.
Raw numbers: [`results/recognition/eval`](../results/recognition/eval),
[`results/emotion`](../results/emotion), [`results/liveness`](../results/liveness).

**Licence of the weights.** The code is MIT. The weights were trained on research datasets
(CASIA-WebFace, CelebA-Spoof, FER2013 with FER+ labels) whose terms do not allow commercial use, so
treat the weights as **research and demonstration only**.

## Recognition: R1 and R2

| | R1 (`fast`, default) | R2 (`accurate`) |
| --- | --- | --- |
| Network | MobileFaceNet style, 1.2 M weights | IResNet-50, 43.6 M weights |
| Loss | ArcFace (margin 0.5) | AdaFace (margin 0.4) |
| Training | 40 epochs, 2 h 15 min on one GPU | 30 epochs, 6.4 h on one GPU |
| Data | CASIA-WebFace, 10,397 people, 461,303 photos | the same |
| File | 4.8 MB | 174 MB (not in git) |

ArcFace and AdaFace are training losses that ask for a gap (a *margin*) between a person and
everybody else. AdaFace makes the gap depend on how clear the photo is, so blurred photos are not
forced as hard.

**Accuracy.** The first three columns are the standard test sets, already aligned. "Raw photos" runs
the original LFW pictures through our own detection and alignment, as the app does.

| Model | LFW | CFP-FP (side views) | AgeDB-30 (years apart) | LFW, raw photos | Same person accepted at FAR 1e-3 |
| --- | :---: | :---: | :---: | :---: | :---: |
| R1 | 99.17 | 93.63 | 92.50 | 98.32 | 97.53 |
| R2 | 99.28 | 96.43 | 93.58 | 98.30 | 98.10 |
| P1, pretrained buffalo_l (reference) | 99.80 | 99.24 | 98.12 | 98.97 | 98.69 |
| Coursework recognizer | – | – | – | 92.63 | 49.68 |

**Low resolution.** LFW accuracy when the face is shrunk to N pixels and scaled back up:

| Model | 112 | 56 | 40 | 28 |
| --- | :---: | :---: | :---: | :---: |
| R1 | 98.17 | 97.83 | 98.00 | 95.33 |
| R2 | 98.58 | 98.42 | 98.17 | 96.83 |
| Coursework recognizer | 91.92 | 91.42 | 88.08 | 84.08 |

**Light.** R1 needs light. LFW accuracy at a fixed threshold, with the photos made darker or brighter
in software: 99.0% in normal light, 95.6% at a third of the light, 81.9% at an eighth. Below that the
camera noise takes over and the embeddings of different people collapse together: at a twentieth of
the light, 84% of strangers matched. The app therefore refuses to recognise or enrol anyone when the
bright end of the face is below a limit (`lighting` stage). With that gate, none of 6,695 stranger
pairs in mixed light matched, and 0.1% of normal photos were refused. The limits were chosen on the
same photos, and the darkness is simulated. Four ways of brightening the face first, one of them a
network trained for it, made recognition worse, so none is used
([results](../results/lighting)). Not measured for R2.

**Speed**, one face on an i5-13500H laptop: R1 20 ms on one thread, 10 ms on four; R2 338 ms and
106 ms. The rule for the default was fixed before training: the most accurate of our models that
needs at most 80 ms on one thread. R2 is over that limit, so R1 is the default.

**Thresholds in the app** (FAR 1e-4, one view, raw photos): R1 0.48, R2 0.36, P1 0.29. At these, R1
accepts 94.0% of same-person pairs in LFW and R2 96.4%, each pair being one photo against one photo.
Enrolling several views of a person helps.

**Read these numbers with care**
- P1 is better than both. It was trained on many times more photos of many more people.
- 175 people of CASIA-WebFace who also appear in the test sets were found by embedding similarity
  and removed before training. The audit can miss some.
- The saved epoch was the best one on the three standard test sets, so those columns are slightly
  optimistic. The raw-photo columns were not used for any choice of epoch.
- Our alignment costs about one point against the pre-aligned files.
- R1 and R2 differ in size and in loss. The experiment that separates the two (R2 with ArcFace) was
  not run, so nothing here says which loss is better.
- CASIA-WebFace is mostly photos of Western celebrities. Accuracy per skin tone, age or gender was
  not measured. Do not use these models to make decisions about people.

## Liveness

MobileNetV3-Large with a Fourier branch, 80 × 80 input, fine-tuned from ImageNet weights on 46 of the
93 CelebA-Spoof shards. During training, an extra branch learns to draw the picture's frequency
spectrum, where screens and prints leave patterns; it is dropped for use. 12.4 MB, 1.7 ms per face.

- CelebA-Spoof test split (66,643 photos): AUC 0.980.
- Our own webcam clips, one person and one phone, scored one second at a time by the whole stage:

| Situation | Correct seconds | Target | |
| --- | :---: | :---: | --- |
| Live, sitting still | 100% | 95% | met |
| Live, moving | 74% | 95% | **missed** |
| Photo on a phone, far | 100% | 90% | met |
| Photo on a phone, close | 84% | 90% | **missed** |
| Video on a phone | 100% | 90% | met |

**Read the two 100% rows with care.** They come mostly from the distance rule, not from the network. A
phone at arm's length shows a small face, and the stage answers "move closer" without judging it: that
is 258 of the 278 video frames and 259 of the 277 frames of the far photo. Only 19 video frames were
close enough for the network (10 fake, 8 still checking, 1 real), so a video held close to the camera
is almost untested ([`frames.csv`](../results/liveness/replay/frames.csv)).

A real person who moves a lot is sometimes asked to wait, and a phone photo held close is sometimes
accepted for a moment. 120 other smoother settings were tried and none fixed both, so this is a limit
of the model and its training data, not of the settings. It has never been tested against masks.

## Emotion (optional, off by default)

A small residual network, 2.8 M weights, 48 × 48 grey input, trained from scratch on FER2013 photos
with FER+ labels. Test accuracy **84.0%** on 3,492 photos (macro-F1 0.72).

| happy | neutral | surprise | angry | sad | fear | disgust |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 91% | 89% | 88% | 83% | 68% | 50% | 23% |

These are recalls: how many photos of that class were found. Fear and disgust are rare in the data
and unreliable. An expression on a face is not proof of what a person feels.
