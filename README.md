# CS6476 Final Project: Classification and Detection with Convolutional Neural Networks

An end-to-end computer vision system to detect and classify multi-digit house numbers from natural scene images and video using Maximally Stable Extremal Regions (MSER) and Convolutional Neural Networks (CNN / VGG16).

## Project Overview

This project implements a full digit detection and classification pipeline trained on the Street View House Numbers (SVHN) dataset (`Format1_10classes`):

1. **Data Preparation & Model Training (`Format1_10classes.ipynb`)**: Preprocesses the 10-class SVHN dataset (`0–9`) and trains the convolutional neural network models saved as `model1_c10.hdf5`, `model2_c10.hdf5`, and `model3_c10.hdf5` (exported HTML notebook also included in `Format1_10classes.html`).
2. **Image Detection & Classification Pipeline (`run.py`)**:
   - Detects candidate areas of interest using **MSER** and **Forced-MSER**.
   - Classifies candidate digit regions using the trained `.hdf5` models.
   - Outputs annotated images with bounding boxes and predicted address digits (`1.jpg` → `1.png` through `5.jpg` → `5.png`, plus `graded_images/`).
3. **Video Detection Pipeline (`run_video.py`)**: Processes frame-by-frame house number detection on video (`input.mp4` → `result.mp4`).

## Repository Structure

```text
├── Format1_10classes.ipynb   # Dataset preprocessing, CNN/VGG16 architecture, and training
├── Format1_10classes.html    # Rendered HTML export of the training notebook
├── run.py                    # End-to-end MSER + CNN digit detection pipeline for images
├── run_video.py              # Video digit detection and labeling pipeline
├── model1_c10.hdf5           # Trained model weights 1 (tracked via Git LFS)
├── model2_c10.hdf5           # Trained model weights 2 (tracked via Git LFS)
├── model3_c10.hdf5           # Trained model weights 3 (tracked via Git LFS)
├── 1.jpg ... 5.jpg           # Sample input house number images
├── 1.png ... 5.png           # Annotated detection output images
├── graded_images/            # Evaluation / graded image outputs
├── input.mp4                 # Sample input video for digit detection
├── result.mp4                # Annotated output video
├── report.pdf                # Final project report
├── presentation.mp4          # Final project video presentation
├── .gitattributes            # Git LFS tracking configuration for .hdf5 files
└── README.md
```

## Setup & Usage

### 1. Clone the Repository (with Git LFS)
Because the trained `.hdf5` model weights are stored using Git LFS, make sure Git LFS is installed before cloning:

```bash
git lfs install
git clone https://github.com
cd CV-Final-Project
```

### 2. Run Image Inference
Run `run.py` on input images to detect and label house address digits:

```bash
python run.py
```

### 3. Run Video Inference
Run `run_video.py` to process `input.mp4` and generate `result.mp4`:

```bash
python run_video.py
```

## Deliverables
- **Project Report**: `report.pdf`
- **Video Presentation**: `presentation.mp4`
