# Driver Drowsiness Detection 🚗

A real-time deep learning system that monitors a driver through a camera and detects signs of drowsiness to help prevent fatigue-related accidents.

**Status:** 🚧 In progress. The data pipeline (landmark extraction, ROI cropping, datasets, splits) is ready. Models and the real-time system are being built by the other members.

## 👥 Team Members

* Manar Abu Irsheid (منار أبو ارشيد)
* Sondos Abu shunar (سندس أبو شنار)
* Noor Al-Sherman (نور الشرمان)
* Hala Abu Shindi (هالة أبو شندي)

## Overview

The system is designed to track three key indicators of fatigue:

* **Eye closure:** detecting prolonged or frequent eye closing.
* **Yawning:** detecting yawns as an early sign of tiredness.
* **Head pose:** monitoring head direction and nodding.

When drowsiness is detected, the system will trigger an alert to wake the driver and draw their attention back to the road.

## Approach

The project combines three components:

* **MediaPipe:** extract facial landmarks (eyes, mouth, head orientation) from the video stream in real time.
* **CNN:** classify the state of the eyes and mouth (open/closed, yawning/not yawning).
* **LSTM:** model the sequence of frames over time, so decisions are based on behavior across several frames rather than a single image.

## Planned Features

* Real-time detection from a webcam
* Multi-signal analysis (eyes, yawning, head pose)
* Temporal modeling for more reliable predictions
* Automatic alert when drowsiness is detected

## Roadmap

- [x] Collect and prepare the dataset
- [x] Extract facial landmarks with MediaPipe
- [ ] Train the CNN model
- [ ] Train the LSTM model
- [ ] Build the real-time detection pipeline
- [ ] Evaluate and document results

## Repository structure

* `data_pipeline/`: dataset preparation, landmark extraction, ROI cropping, tf.data loaders and splits. See `data_pipeline/README.md` for details and known limitations.

## Data

* **MRL Eye Dataset** (eye open/closed): Kaggle copy `imadeddinedjerarda/mrl-eye-dataset`, 84,898 images, split by subject.
* **NITYMED** (yawning / microsleep videos): Kaggle `nikospetrellis/nitymed`, licence CC BY-ND 4.0. Frames, crops and features derived from it are **not committed**; they are regenerated with the scripts in `data_pipeline/`.

## Setup

Requires `mediapipe>=0.10.30` (`mp.solutions` was removed in recent versions, so the code uses `FaceLandmarker`).

    pip install -r requirements.txt

## Known limitations (data pipeline)

* Yawn labels come from a rule on mouth openness (MAR), not manual annotation.
* The mouth split is by video, not by driver, so test accuracy may be optimistic.
* No model has been trained or evaluated yet in the data pipeline; results belong to the model sections.
