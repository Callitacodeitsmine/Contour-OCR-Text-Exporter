from pathlib import Path
import shutil
from typing import Optional
import cv2
import pytesseract


def configure_tesseract(tesseract_cmd: Optional[str] = None) -> None:
    """Configure Tesseract OCR executable path from an explicit path or system PATH."""
    if tesseract_cmd:
        cmd_path = Path(tesseract_cmd)
        if not cmd_path.exists():
            raise FileNotFoundError(
                f"Tesseract executable not found at '{cmd_path}'. "
                "Update 'TESSERACT_CMD' with your tesseract.exe path or set it to None if on PATH."
            )
        pytesseract.pytesseract.tesseract_cmd = str(cmd_path)
        return

    found_in_path = shutil.which("tesseract")
    if found_in_path:
        pytesseract.pytesseract.tesseract_cmd = found_in_path
    else:
        print(
            "Warning: 'tesseract' was not found on PATH. "
            "Set 'TESSERACT_CMD' to your tesseract.exe path if OCR fails "
            "(e.g., r'C:\\Program Files\\Tesseract-OCR\\tesseract.exe')."
        )


def load_image(image_path: str):
    """Validate and load an image file with OpenCV."""
    source_file = Path(image_path)
    if not source_file.exists():
        raise FileNotFoundError(
            f"Image file '{source_file}' was not found. "
            "Update 'IMAGE_PATH' with the name or path of your image file."
        )

    img = cv2.imread(str(source_file))
    if img is None:
        raise ValueError(
            f"Could not read image '{source_file}'. "
            "Use a valid image file such as .jpg, .jpeg, or .png."
        )
    return img


def run_direct_ocr(image_path: str, tesseract_cmd: Optional[str] = None, lang: str = "eng") -> str:
    """Run Tesseract OCR directly on the full image."""
    configure_tesseract(tesseract_cmd)
    img = load_image(image_path)
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return pytesseract.image_to_string(rgb_img, lang=lang)


def run_contour_ocr(
    image_path: str,
    output_txt_path: str = "recognized.txt",
    annotated_img_path: Optional[str] = "detected_blocks.png",
    tesseract_cmd: Optional[str] = None,
    kernel_size: tuple[int, int] = (18, 18),
    lang: str = "eng",
) -> str:
    """Detect text regions via thresholding, dilation, and contours, then save OCR output."""
    configure_tesseract(tesseract_cmd)
    img = load_image(image_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh1 = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU | cv2.THRESH_BINARY_INV)

    # Adjust kernel_size (e.g., (10, 10) for smaller/word blocks vs. (18, 18) for wider blocks).
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    dilation = cv2.dilate(thresh1, rect_kernel, iterations=1)

    contours, _ = cv2.findContours(dilation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    # Sort top-to-bottom so extracted text reads in a more natural vertical order.
    sorted_contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[1])

    annotated = img.copy()
    extracted_chunks: list[str] = []

    for cnt in sorted_contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 5 or h < 5:
            continue

        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Crop from the clean grayscale image rather than the rectangle-annotated copy.
        cropped_rgb = cv2.cvtColor(gray[y : y + h, x : x + w], cv2.COLOR_GRAY2RGB)
        text = pytesseract.image_to_string(cropped_rgb, lang=lang).strip()
        if text:
            extracted_chunks.append(text)

    out_txt = Path(output_txt_path)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with out_txt.open("w", encoding="utf-8") as file:
        file.write("\n".join(extracted_chunks) + ("\n" if extracted_chunks else ""))

    if annotated_img_path:
        cv2.imwrite(annotated_img_path, annotated)

    return "\n".join(extracted_chunks)


if __name__ == "__main__":
    # Replace "your_image.jpg" with the name or path of your target image.
    IMAGE_PATH = "your_image.jpg"

    # Set to None if 'tesseract' is on system PATH, or set full path to tesseract.exe.
    TESSERACT_CMD: Optional[str] = None

    # Choose mode: "contour" (saves bounding-box crops to text file) or "direct" (full image OCR).
    MODE = "contour"

    if MODE == "direct":
        result = run_direct_ocr(IMAGE_PATH, tesseract_cmd=TESSERACT_CMD)
        print(result)
    else:
        result = run_contour_ocr(
            image_path=IMAGE_PATH,
            output_txt_path="recognized.txt",
            annotated_img_path="detected_blocks.png",
            tesseract_cmd=TESSERACT_CMD,
            kernel_size=(18, 18),
        )
        print(f"Saved OCR text to 'recognized.txt'. Detected {len(result.splitlines())} block(s).")
