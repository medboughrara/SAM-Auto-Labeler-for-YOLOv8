# SAM Auto-Labeler for YOLOv8

![SAM Auto-Labeler UI](image.png)

A local web application that utilizes Segment Anything Models (SAM 2 & SAM 3) to dramatically accelerate image annotation for YOLOv8 segmentation and detection tasks.

## Features

* **Local Web UI**: Upload and annotate images directly from your browser.
* **Auto-Segmentation**: Simply draw a bounding box around an object, and SAM automatically generates a precise polygon segmentation mask.
* **Model Switching**: Dynamically swap between SAM 2 and SAM 3 depending on your accuracy and speed requirements.
* **YOLOv8 Export**: Annotations are formatted directly into YOLOv8 structure:
  * Polygon segmentation labels (`.txt`)
  * Bounding box detection labels (`.txt`)
  * Configuration (`data.yaml`)
  * One-click `.zip` export

## Prerequisites

* Python 3.8+
* SAM model weights (e.g. `sam2_b.pt`, `sam3_b.pt`) located in the root directory.

## Installation

1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   
   # Windows
   .\venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the application:
   ```bash
   python sam2_labeler.py
   ```
2. The web interface will automatically open at `http://127.0.0.1:5000`.
3. **Workflow**:
   * **Upload**: Drag & drop or upload an image.
   * **Classify**: Type a new class label or pick an existing one.
   * **Draw**: Draw a bounding box around the object you want to annotate.
   * **Segment**: Click "Segment with SAM". You can switch models between SAM2 and SAM3 via the dropdown.
   * **Save**: Click "Add to Dataset" to finalize the annotation.
   * **Export**: When finished, click "Export YOLOv8 Dataset (.zip)" to download the dataset.

## Folder Structure

* `sam2_labeler.py`: The main Flask web application and UI.
* `requirements.txt`: Python package dependencies.
* `yolo_dataset/`: (Generated) The working directory where images and labels are stored before export.

## Ignoring Large Files

Note: Pre-trained `.pt` model files and the exported `yolo_dataset.zip` are ignored by git to keep the repository lightweight. Users cloning this repository should download the necessary YOLO/SAM weights manually.
