# 🚧 YOLO11 Pothole Detection

A custom YOLO11-based object detection system trained to detect potholes on roads using transfer learning, with performance evaluation through Precision, Recall, and mAP metrics.

## Overview

Potholes are a common road-safety problem that can damage vehicles and increase the risk of road accidents. This project explores automated pothole detection using computer vision and deep learning.

The project uses a COCO-pretrained **YOLO11n** model fine-tuned on a custom pothole dataset. The trained model is evaluated on a separate test set and integrated into a Streamlit application for interactive image-based inference.

The application allows users to upload road images, adjust the detection confidence threshold, visualize predicted bounding boxes, inspect individual confidence scores, and download annotated images.

## Key Features

- Dataset exploration and annotation integrity analysis.
- Bounding-box distribution and spatial analysis.
- Pretrained YOLO11n baseline inspection.
- Conversion of polygon annotations into bounding-box format.
- Transfer learning using COCO-pretrained YOLO11n.
- Model training with AdamW optimizer and early stopping.
- Evaluation using Precision, Recall, mAP@50 and mAP@50–95.
- Confusion matrix and prediction visualization.
- Custom TP, FP and FN error analysis.
- Interactive Streamlit application.
- Adjustable detection confidence threshold.
- Original and annotated image comparison.
- Individual detection confidence scores.
- Annotated image download functionality.

## Project Structure

```text
YOLO-Pothole-Detection/
│
├── app/
│   └── app.py
│
├── notebooks/
│   ├── 01_data_preparation_and_baseline.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_model_evaluation.ipynb
│
├── screenshots/
│   ├── app-home.png
│   ├── detection-result.png
│   ├── detection-details.png
│   ├── training-results.png
│   └── confusion_matrix_normalized.png
│
├── runs/
│   └── pothole_yolo11n_v1/
│       └── weights/
│           └── best.pt
│
├── .gitignore
├── README.md
├── requirements.txt
└── requirements-lock.txt
```

The original dataset, annotation backups, virtual environment, pretrained checkpoint and intermediate training outputs are excluded from the repository.

## Dataset

The project uses the **Pothole Detection YOLOv8 dataset, Version 5**, obtained from Roboflow Universe.

**Dataset source:** [Roboflow Universe – Pothole Detection](https://universe.roboflow.com/ag-brjfn/pothole-detection-yolov8-ehkp9-sf7fa/dataset/5)

**Dataset license:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

### Dataset Distribution

| Split | Images | Labels |
|---|---:|---:|
| Training | 8,139 | 8,139 |
| Validation | 762 | 762 |
| Testing | 385 | 385 |
| **Total** | **9,286** | **9,286** |

The dataset contains a single detection class: `pothole`.

### Dataset Preparation

The dataset preparation process included:

1. Inspection of image and annotation directory structures.
2. Verification of image-label correspondence.
3. Identification of empty, malformed and invalid annotations.
4. Analysis of normalized bounding-box widths, heights, areas and aspect ratios.
5. Spatial distribution analysis of pothole bounding boxes.
6. Visual inspection of annotated training images.
7. Conversion of 219 polygon annotations into YOLO bounding-box format.
8. Verification of the resulting annotations.

The final annotation inspection confirmed that the converted training annotations followed the standard five-value YOLO detection format.

## Model Architecture and Training

**Architecture:** YOLO11n  
**Approach:** Transfer Learning  
**Pretrained weights:** COCO-pretrained `yolo11n.pt`  
**Task:** Object Detection

### Baseline Inspection

Before fine-tuning, the original COCO-pretrained YOLO11n model was tested on sample validation images.

Since the original model was trained on COCO classes rather than potholes, this experiment provided a reference point before adapting the model to the target dataset.

### Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLO11n |
| Initial weights | COCO-pretrained |
| Configured epochs | 50 |
| Completed epochs | 44 |
| Best epoch | 34 |
| Image size | 640 × 640 |
| Batch size | 8 |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Early stopping patience | 10 |
| Random seed | 42 |
| Training device | NVIDIA GPU |

Training was configured for a maximum of 50 epochs with early stopping enabled.

The training process stopped after 44 epochs. The checkpoint from epoch 34 achieved the highest validation mAP@50–95 and was selected as the final model.

### Best Validation Performance

| Metric | Score |
|---|---:|
| Precision | 65.82% |
| Recall | 60.88% |
| mAP@50 | 66.68% |
| mAP@50–95 | 35.04% |

**Selected checkpoint:** `runs/pothole_yolo11n_v1/weights/best.pt`

### Training Visualization

The following figure presents the training and validation performance across the training process.

![YOLO11 Training Results](screenshots/training-results.png)

*Figure 1. YOLO11n training results, including loss and detection performance metrics.*

## Model Evaluation

The selected checkpoint was evaluated on the separate test split containing 385 images and 1,595 ground-truth pothole instances.

Evaluation was performed using an image size of 640 × 640 and a batch size of 8.

### Official Test Results

| Metric | Test Performance |
|---|---:|
| Precision | 73.2% |
| Recall | 60.4% |
| mAP@50 | 68.7% |
| mAP@50–95 | 36.0% |

### Understanding the Metrics

- **Precision:** Measures how many predicted potholes were correct.
- **Recall:** Measures how many actual potholes were successfully detected.
- **mAP@50:** Measures mean average precision at an IoU threshold of 0.50.
- **mAP@50–95:** Measures average precision across IoU thresholds from 0.50 to 0.95.

### Confusion Matrix

![Normalized Confusion Matrix](screenshots/confusion_matrix_normalized.png)

*Figure 2. Normalized confusion matrix showing the distribution of correct and incorrect model predictions on the test dataset.*

### Custom Error Analysis

A separate error-analysis procedure was implemented to inspect individual predictions across all 385 test images.

Predictions were matched against ground-truth bounding boxes using an IoU threshold of 0.50 and a confidence threshold of 0.25.

| Category | Count |
|---|---:|
| True Positives (TP) | 1,017 |
| False Positives (FP) | 417 |
| False Negatives (FN) | 578 |

These counts were obtained through custom IoU-based matching and are separate from the official Ultralytics evaluation metrics.

### Error Analysis Observations

The analysis revealed several areas for improvement:

- Small and closely spaced potholes were particularly challenging in some images.
- Some actual potholes were missed by the model.
- Certain predictions had bounding boxes larger than their corresponding ground-truth regions.
- Road textures resembling potholes may contribute to false-positive detections.

The results indicate that recall and bounding-box localization are important areas for further improvement.

## Streamlit Application

The trained YOLO11n checkpoint is integrated into a Streamlit application for interactive pothole detection.

The application provides a simple interface for uploading road images and obtaining pothole predictions without manually executing inference scripts.

### Application Interface

![PotholeAI Application Interface](screenshots/app-home.png)

*Figure 3. PotholeAI landing page with image upload functionality and detection confidence configuration.*

### Pothole Detection Results

![Pothole Detection Results](screenshots/detection-result.png)

*Figure 4. Original road image and its corresponding YOLO11n pothole detection output.*

### Detection Metrics and Confidence Scores

![Detection Details](screenshots/detection-details.png)

*Figure 5. Detection count, average confidence and individual pothole detection confidence scores.*

### Application Features

1. Upload road images in JPG, JPEG or PNG format.
2. Adjust the detection confidence threshold.
3. Run inference using the custom-trained YOLO11n model.
4. View original and annotated images side by side.
5. View the total number of detected potholes.
6. Inspect individual detection confidence scores.
7. View average detection confidence.
8. Download the annotated prediction image.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/soham-can/YOLO-Pothole-Detection.git
cd YOLO-Pothole-Detection
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**

```powershell
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

The project was developed using Python 3.13.5.

For GPU acceleration, install the appropriate PyTorch and Torchvision builds for your CUDA environment. Refer to the official [PyTorch installation guide](https://pytorch.org/get-started/locally/).

### 4. Obtain the Trained Checkpoint

The application expects the trained model at:

```text
runs/pothole_yolo11n_v1/weights/best.pt
```

The checkpoint is included in this repository.

### 5. Launch the Application

From the project root, execute:

```bash
streamlit run app/app.py
```

The application will open in your default web browser.

## Development Environment

The project was developed and tested using:

| Component | Specification |
|---|---|
| Operating System | Windows 11 |
| Python | 3.13.5 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| GPU Memory | 4 GB |
| System RAM | 16 GB |
| PyTorch | 2.11.0+cu128 |
| CUDA | 12.8 |
| Ultralytics | 8.4.239 |
| Streamlit | 1.68.0 |

## Limitations

- Detection performance depends on image quality, lighting and road conditions.
- Small, partially occluded and closely spaced potholes can be difficult to detect.
- The model may produce false positives on road textures that resemble potholes.
- Localization accuracy can vary depending on pothole shape and size.
- The current application supports individual image inference rather than continuous video processing.

## Future Improvements

- Expand the dataset with more diverse road conditions.
- Improve recall and localization performance.
- Experiment with larger YOLO architectures.
- Investigate additional data augmentation strategies.
- Extend the application to support video-based pothole detection.
- Explore real-time detection using vehicle-mounted cameras.
- Investigate deployment on edge devices.

## Acknowledgements

- **Ultralytics:** For the YOLO11 object detection framework.
- **Roboflow Universe:** For providing the pothole detection dataset.
- **PyTorch:** For the deep learning framework.
- **Streamlit:** For the interactive application framework.

### Dataset Attribution and License

Dataset: [Pothole Detection – Roboflow Universe, Version 5](https://universe.roboflow.com/ag-brjfn/pothole-detection-yolov8-ehkp9-sf7fa/dataset/5)

License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The dataset is credited to its original source and used in accordance with its stated license.

---

**Project:** YOLO11 Pothole Detection  
**Framework:** Ultralytics YOLO11  
**Application:** Streamlit  
**Model:** YOLO11n
