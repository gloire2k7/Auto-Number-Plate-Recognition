# Automatic License Plate Recognition System

This repository provides a lightweight, CPU-based pipeline for real-time license plate detection and extraction using classical computer vision techniques.

The pipeline consists of three core phases:
1. **Detection**: Identifying potential license plate regions using edge detection, contours, and geometric properties.
2. **Alignment**: Straightening the detected plates utilizing perspective transformation.
3. **Extraction & Validation**: Reading characters via OCR (Tesseract), matching against standard formats using regex, and employing a temporal buffer for stability.

## Directory Layout

- `data/plates/` - Directory for saving optional snapshots of plates.
- `data/logs/` - Stores generated CSV logs containing extracted plate data.
- `src/` - Python source files containing the pipeline stages.
- `book/` - Reserved for documentation or PDFs.

## Installation

A Python virtual environment is recommended. Ensure you have the necessary dependencies installed:

```powershell
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

**Note:** You must have Tesseract OCR installed on your machine and properly configured in your system `PATH`.

## Module Usage

You can test individual components of the system independently.

**1. Camera Verification**
To verify live camera feed:
```powershell
python src\camera.py
```

**2. Contour Detection Test**
To preview identified bounding boxes:
```powershell
python src\detect.py
```

**3. Perspective Alignment Test**
To observe the flat, aligned image of the plate:
```powershell
python src\align.py
```

**4. Raw OCR Check**
To run optical character recognition on aligned plates:
```powershell
python src\ocr.py
```

**5. Regex Filtering**
To ensure OCR results match standard license plate formats:
```powershell
python src\validate.py
```

**6. Full System (Temporal Tracking & Storage)**
To run the complete pipeline which saves confirmed readings into a CSV file:
```powershell
python src\temporal.py
```

## Logging

Valid plate numbers are automatically appended to:
- `data/logs/plates_log.csv`

The log file maintains the detected plate text alongside a precise timestamp.

## Additional Information

- Press the `q` key on your keyboard to close any active OpenCV window.
- The default video source index is `0`. If you use an external camera, you may need to modify `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` inside the source code appropriately.
- For optimal OCR accuracy, ensure your camera has good lighting, and the license plates appear sharp and horizontally centered.
