# Contour OCR & Text Exporter

A Python script using **OpenCV** and **Tesseract OCR** (`pytesseract`) to detect text blocks with image thresholding, dilation, and contours, extract text from each region, and save the results to a text file—or run direct full-image OCR.

## Features
- **Contour-Based Text Region Detection:** Converts the image to grayscale, applies Otsu inverse binary thresholding, dilates with a configurable rectangular kernel, and finds external contours.
- **File & Image Validation:** Checks that the input image exists and loads properly before processing, and resolves Tesseract via `TESSERACT_CMD` or system `PATH`.
- **Clean Cropping & File Output:** Crops text regions from the grayscale image for OCR, writes output to `recognized.txt`, and optionally saves an image showing detected bounding boxes (`detected_blocks.png`).
- **Direct OCR Mode:** Supports running `pytesseract.image_to_string` directly on the full image when contour segmentation is not needed.

## Prerequisites
1. **Python 3.8+**
2. **Tesseract OCR Engine** installed on your system (Windows installer, `sudo apt install tesseract-ocr`, or `brew install tesseract`).
3. **Python Packages:**
   ```bash
   pip install opencv-python pytesseract
