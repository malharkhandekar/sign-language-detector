# Real-Time Sign Language Detection

A collaborative computer vision prototype exploring webcam-based recognition of hand signs to support accessible communication.

[Watch the project demo](https://github.com/user-attachments/assets/c7bc7a52-f6e3-49f3-b10f-2752fc89190e)

## Features

- Live webcam capture and MediaPipe hand landmark detection.
- Static alphabet recognition using two EfficientNet-B0 models for edge and finger representations.
- Temporal smoothing across frames to stabilize static predictions.
- Separate landmark-based motion recognition experiments using a PyTorch MLP.
- Two-hand and selected facial landmark data collection.

## Technology stack

Python, OpenCV, MediaPipe, PyTorch, torchvision, NumPy and Pillow.

## Workflow

Webcam → landmark detection → hand preprocessing → model inference → temporal smoothing → prediction display (static recognition pipeline).

## Repository structure

| Path | Purpose |
| --- | --- |
| `model/` | Static inference scripts and model checkpoints |
| `motion_filter/` | Motion data collection, training and inference experiments |
| `pre_processing/` | Hand masks, filters and live capture |
| `data_collect_two_hand_and_face.py` | Two-hand and face landmark recording |
| `Published_Paper_Files/` | Research documentation |

## Local setup

Use a Python environment compatible with MediaPipe and PyTorch, and a working webcam.

```bash
git clone https://github.com/malharkhandekar/sign-language-detector.git
cd sign-language-detector
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install opencv-python mediapipe numpy torch torchvision pillow
cd model
python static_prediction.py
```

For the separate motion experiment, run `python one_hand_prediction.py` from `motion_filter/` with its checkpoint and metadata present. These commands are based on the repository source; runtime compatibility has not been independently tested.

## Scope and limitations

This is a research prototype, not a complete sign-language translation system. The static classifier uses the configured alphabet classes; motion experiments are separate. Accuracy and generalization require evaluation on representative signers and conditions.

## Credits

Collaborative team project. This repository is a fork of [Shivamk0805/sign-language-detector](https://github.com/Shivamk0805/sign-language-detector). Original contributor history and research materials are preserved.
