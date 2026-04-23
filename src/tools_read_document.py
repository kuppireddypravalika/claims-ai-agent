from __future__ import annotations

import os
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps
from pypdf import PdfReader
import pytesseract
import pypdfium2 as pdfium

from src.config import Settings
from src.models import DocumentRecord
from src.utils_text import fingerprint_text, normalize_text


class ReadDocumentTool:
    name = "read_document"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

        if settings.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd

        if settings.tessdata_prefix:
            os.environ["TESSDATA_PREFIX"] = settings.tessdata_prefix

    def run(self, doc: DocumentRecord) -> DocumentRecord:
        path = Path(doc.path)
        ext = path.suffix.lower()
        warnings: list[str] = []
        text = ""
        method = "unknown"
        native_text_chars = 0
        ocr_text_chars = 0
        ocr_attempted = False

        if doc.read and doc.text:
            return doc

        if ext in {".txt", ".md", ".csv", ".json", ".eml"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            method = "text"

        elif ext == ".pdf":
            text, method, warnings, native_text_chars, ocr_text_chars, ocr_attempted = self._read_pdf(path)

        elif ext in {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}:
            text, method, warnings, ocr_text_chars = self._read_image(path)
            ocr_attempted = True

        else:
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
                method = "best_effort_text"
            except Exception:
                warnings.append(f"Unsupported or unreadable extension: {ext}")
                text = ""

        text = normalize_text(text)
        doc.read = True
        doc.text = text
        doc.read_method = method
        doc.text_quality = self._infer_quality(text)
        doc.fingerprint = fingerprint_text(text if text else doc.file_name)
        doc.warnings.extend(warnings)
        doc.warnings.append(f"OCR attempted: {ocr_attempted}")
        doc.warnings.append(f"Native text chars: {native_text_chars}")
        doc.warnings.append(f"OCR text chars: {ocr_text_chars}")

        return doc

    def _read_pdf(self, path: Path) -> tuple[str, str, list[str], int, int, bool]:
        warnings: list[str] = []
        text_parts: list[str] = []

        try:
            reader = PdfReader(str(path))
            for page in reader.pages:
                extracted = page.extract_text() or ""
                if extracted.strip():
                    text_parts.append(extracted)
        except Exception as exc:
            warnings.append(f"PDF text extraction failed: {exc}")

        text = "\n".join(text_parts).strip()
        native_text_chars = len(text)
        if len(text) > 80:
            return text, "pdf_text", warnings, native_text_chars, 0, False

        warnings.append("PDF text was weak; trying OCR.")
        try:
            pdf = pdfium.PdfDocument(str(path))
            ocr_parts: list[str] = []

            for i in range(len(pdf)):
                page = pdf[i]
                bitmap = page.render(scale=2.2)
                pil_image = bitmap.to_pil()
                page_text = self._ocr_with_rotations(pil_image)
                if page_text.strip():
                    ocr_parts.append(page_text)

            ocr_text = "\n".join(ocr_parts).strip()
            ocr_text_chars = len(ocr_text)

            if not ocr_text:
                warnings.append("PDF OCR returned no text.")

            return ocr_text, "pdf_ocr", warnings, native_text_chars, ocr_text_chars, True

        except Exception as exc:
            warnings.append(f"PDF OCR failed: {exc}")
            return text, "pdf_text", warnings, native_text_chars, 0, True

    def _read_image(self, path: Path) -> tuple[str, str, list[str], int]:
        warnings: list[str] = []

        try:
            image = Image.open(path)
            text = self._ocr_with_rotations(image)

            if not text.strip():
                warnings.append("Image OCR returned no text. Check Tesseract installation, tessdata path, image quality, or rotation.")

            return text, "image_ocr", warnings, len(text)

        except Exception as exc:
            warnings.append(f"Image OCR failed: {exc}")
            return "", "image_ocr", warnings, 0

    def _ocr_with_rotations(self, image: Image.Image) -> str:
        candidates: list[str] = []

        for angle in [0, 90, 180, 270]:
            rotated = image.rotate(angle, expand=True) if angle else image
            text = self._ocr_image_variants(rotated)
            candidates.append(text or "")

        return max(candidates, key=lambda x: len((x or "").strip()), default="")

    def _ocr_image_variants(self, image: Image.Image) -> str:
        variants = self._build_preprocessed_variants(image)
        candidates: list[str] = []

        for img in variants:
            for psm in [6, 11]:
                try:
                    text = pytesseract.image_to_string(
                        img,
                        config=f"--oem 3 --psm {psm}",
                        timeout=25,
                    )
                    candidates.append(text or "")
                except RuntimeError:
                    candidates.append("")
                except Exception:
                    candidates.append("")

        return max(candidates, key=lambda x: len((x or "").strip()), default="")

    def _build_preprocessed_variants(self, image: Image.Image) -> list[Image.Image]:
        variants: list[Image.Image] = []

        gray = ImageOps.grayscale(image)
        gray = ImageOps.autocontrast(gray)
        variants.append(gray)

        upscaled = gray.resize((max(1, gray.width * 2), max(1, gray.height * 2)))
        upscaled = upscaled.filter(ImageFilter.SHARPEN)
        variants.append(upscaled)

        thresholded = upscaled.point(lambda x: 0 if x < 170 else 255, mode="1")
        variants.append(thresholded)

        denoised = upscaled.filter(ImageFilter.MedianFilter(size=3))
        variants.append(denoised)

        return variants

    def _infer_quality(self, text: str) -> str:
        if len(text) > 700:
            return "high"
        if len(text) > 150:
            return "medium"
        return "low"