# Driver Drowsiness Detection 🚗

A real-time deep learning system that monitors a driver through a camera and detects signs of drowsiness to help prevent fatigue-related accidents.

## Status

✅ Completed. The real-time Driver Drowsiness Detection system has been implemented and tested.

The system combines data processing, facial landmark extraction, deep learning models, real-time detection, and an alert mechanism to identify driver fatigue.

---

## 👥 Team Members

* Manar Abu Irsheid (منار أبو ارشيد)
* Sondos Abu Shunar (سندس أبو شنار)
* Noor Al-Sherman (نور الشرمان)
* Hala Abu Shindi (هالة أبو شندي)

---

## Overview

The system monitors three main indicators of driver fatigue:

* **Eye closure:** detecting prolonged or frequent eye closing.
* **Yawning:** detecting yawning patterns as an early sign of tiredness.
* **Head pose:** monitoring head direction and detecting head nodding.

When drowsiness is detected, the system triggers a warning and activates an audio alarm to alert the driver.

---

## System Approach

The project combines three main components:

* **MediaPipe:** extracts facial landmarks (eyes, mouth, and head orientation) from the video stream in real time.
* **CNN:** classifies eye and mouth states such as open/closed eyes and yawning.
* **LSTM:** analyzes sequences of frames over time to improve drowsiness prediction reliability.

---

## Implemented Features

* Real-time detection using a webcam.
* Eye closure detection.
* Yawning detection.
* Head pose estimation.
* Head nodding detection.
* PERCLOS calculation.
* LSTM temporal analysis.
* Visual warning messages.
* Automatic audio alarm when drowsiness is detected.

---

## Repository Structure

```
Synapse/
│
├── realtime/
│   ├── main.py
│   ├── alert.py
│   ├── head_pose.py
│   └── detection modules
│
├── data_pipeline/
│   ├── dataset preparation
│   ├── landmark extraction
│   └── preprocessing scripts
│
├── models/
│
├── requirements.txt
└── README.md
```

---

## Data

* **MRL Eye Dataset:** used for eye open/closed classification.
* **NITYMED Dataset:** used for yawning and microsleep-related analysis.

Raw datasets and generated features are not included in the repository. They can be regenerated using the provided data pipeline scripts.

---

## Technologies Used

* Python
* OpenCV
* MediaPipe Face Mesh
* TensorFlow / Keras
* NumPy
* Scikit-learn
* Pandas
* Matplotlib
* Pygame

---

## Installation

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment:

### Windows

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Project

Run the real-time detection system:

```bash
python realtime/main.py
```

Make sure that a webcam is connected before running the application.

---

## Future Improvements

* Improve detection accuracy under different lighting conditions.
* Reduce false alarms during normal talking or blinking.
* Optimize the system for embedded devices and real-world deployment.