# agent_engine.py

import tempfile
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import pydicom
from PIL import Image as PILImage
from pydicom.dataset import Dataset

from agno.agent import Agent
from agno.media import Image as AgnoImage
from agno.models.openai.like import OpenAILike
from agno.run.agent import RunOutput
from agno.tools.duckduckgo import DuckDuckGoTools

from config import (
    GAPGPT_API_KEY,
    GAPGPT_BASE_URL,
    GAPGPT_MODEL,
    DEFAULT_PROMPT,
    DEFAULT_AGGREGATE_PROMPT,
)


# ============================================================================
# Constants
# ============================================================================

# حداکثر حجم هر فایل ورودی
MAX_IMAGE_UPLOAD_SIZE_MB = 50

# حداکثر زمان نگهداری فایل موقت؛ فعلاً برای سازگاری نگه داشته شده است
MAX_TEMP_FILE_LIFETIME_SECONDS = 300

# حداکثر اندازه هر ضلع تصویر برای ارسال به مدل
MAX_ANALYSIS_DIMENSION = 2560


# ============================================================================
# Section 1: Agent Class
# ============================================================================

class MedicalImagingAgent:
    """
    Manages the AI agent for standard medical images and DICOM files.

    Supported formats:
        - PNG
        - JPG/JPEG
        - BMP
        - TIFF
        - DICOM (.dcm)
    """

    def __init__(self):
        """Initializes the agent and its configuration."""
        if not GAPGPT_API_KEY:
            raise ValueError(
                "GAPGPT_API_KEY is not set in the configuration."
            )

        self.agent = self._build_agent()

    # ------------------------------------------------------------------
    # Agent initialization
    # ------------------------------------------------------------------

    def _build_agent(self) -> Agent:
        """Builds and configures the Agno agent."""
        try:
            model = OpenAILike(
                id=GAPGPT_MODEL,
                api_key=GAPGPT_API_KEY,
                base_url=GAPGPT_BASE_URL,
            )

            return Agent(
                model=model,
                tools=[DuckDuckGoTools()],
                markdown=True,
            )

        except Exception as error:
            raise RuntimeError(
                f"Failed to build Agno agent: {error}"
            ) from error

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_image(self, image_path: str) -> str:
        """
        Analyzes a single image or DICOM file.

        Args:
            image_path: Path to the uploaded image.

        Returns:
            AI-generated analysis as a string.

        Raises:
            ValueError: If the path is invalid or file is too large.
            RuntimeError: If image conversion or AI analysis fails.
        """
        source_path = Path(image_path)

        self._validate_input_file(source_path)

        temp_img_path: Optional[str] = None

        try:
            # تبدیل تصویر معمولی یا DICOM به PNG
            temp_img_path = self._convert_to_png(source_path)

            agno_image = AgnoImage(filepath=temp_img_path)

            response: RunOutput = self._run_with_retry(
                agent=self.agent,
                prompt=DEFAULT_PROMPT,
                image=agno_image,
            )

            response_content = getattr(response, "content", None)

            if not response_content:
                raise RuntimeError(
                    "AI service returned an empty response. "
                    "Please try again."
                )

            return str(response_content)

        except Exception as error:
            raise RuntimeError(
                f"Image analysis failed: {error}"
            ) from error

        finally:
            # حذف فایل PNG موقت
            if temp_img_path:
                self._cleanup_temp_file(temp_img_path)

    def analyze_images(self, image_paths: List[str]) -> List[str]:
        """
        Analyzes multiple image files independently.

        Args:
            image_paths: List of input image paths.

        Returns:
            A list of analysis results preserving input order.
        """
        results: List[str] = []

        for image_path in image_paths:
            results.append(self.analyze_image(image_path))

        return results

    def aggregate_reports(self, image_reports: List[str]) -> str:
        """
        Combines multiple image analysis reports into one report.

        Args:
            image_reports: Individual image analysis results.

        Returns:
            Consolidated Markdown report.
        """
        if not image_reports:
            raise ValueError(
                "image_reports cannot be empty."
            )

        combined_input = "\n\n".join(
            f"--- Image {index} Analysis ---\n{report}"
            for index, report in enumerate(image_reports, start=1)
        )

        full_prompt = (
            f"{DEFAULT_AGGREGATE_PROMPT}\n\n"
            f"{combined_input}"
        )

        try:
            response: RunOutput = self._run_with_retry(
                agent=self.agent,
                prompt=full_prompt,
                image=None,
            )

            response_content = getattr(response, "content", None)

            if not response_content:
                raise RuntimeError(
                    "AI service returned an empty response. "
                    "Please try again."
                )

            return str(response_content)

        except Exception as error:
            raise RuntimeError(
                f"Report aggregation failed: {error}"
            ) from error

    # ------------------------------------------------------------------
    # Validation and conversion
    # ------------------------------------------------------------------

    def _validate_input_file(self, source_path: Path) -> None:
        """Validates path, existence, and file size."""
        if not source_path.exists():
            raise ValueError(
                f"File does not exist: {source_path}"
            )

        if not source_path.is_file():
            raise ValueError(
                f"Path is not a file: {source_path}"
            )

        file_size_mb = (
            source_path.stat().st_size / (1024 * 1024)
        )

        if file_size_mb > MAX_IMAGE_UPLOAD_SIZE_MB:
            raise ValueError(
                "Image file exceeds the maximum size limit of "
                f"{MAX_IMAGE_UPLOAD_SIZE_MB} MB. "
                f"Current size: {file_size_mb:.2f} MB."
            )

    def _convert_to_png(self, source_path: Path) -> str:
        """
        Converts a regular image or DICOM file to a temporary PNG file.

        Returns:
            Path to the generated temporary PNG file.
        """
        with tempfile.NamedTemporaryFile(
            suffix=".png",
            delete=False,
        ) as temp_file:
            temp_png_path = temp_file.name

        try:
            if self._is_dicom_file(source_path):
                image = self._load_dicom_as_pil(source_path)
            else:
                image = self._load_regular_image_as_pil(source_path)

            image = self._resize_for_analysis(
                image,
                MAX_ANALYSIS_DIMENSION,
            )

            # PNG از حالت‌های رایج پشتیبانی می‌کند؛ RGB ایمن‌تر است
            if image.mode not in ("L", "RGB", "RGBA"):
                image = image.convert("RGB")

            image.save(temp_png_path, format="PNG")

            return temp_png_path

        except Exception:
            self._cleanup_temp_file(temp_png_path)
            raise

    def _is_dicom_file(self, source_path: Path) -> bool:
        """
        Detects DICOM files using extension and DICOM magic bytes.

        DICOM files do not always have a .dcm extension.
        """
        if source_path.suffix.lower() == ".dcm":
            return True

        try:
            with source_path.open("rb") as file:
                file.seek(128)
                magic = file.read(4)

            return magic == b"DICM"

        except OSError:
            return False

    def _load_regular_image_as_pil(
        self,
        source_path: Path,
    ) -> PILImage.Image:
        """Loads a regular image using Pillow."""
        with PILImage.open(source_path) as image:
            return image.copy()

    def _load_dicom_as_pil(
        self,
        source_path: Path,
    ) -> PILImage.Image:
        """
        Reads a DICOM file and converts its pixel data to a PIL image.

        Handles:
            - MONOCHROME1
            - MONOCHROME2
            - RGB
            - YBR color images
            - 8-bit and 16-bit pixel data
            - Multi-frame files by selecting the first frame
        """
        try:
            dataset: Dataset = pydicom.dcmread(
                str(source_path),
                force=False,
            )

            if not hasattr(dataset, "PixelData"):
                raise ValueError(
                    "The DICOM file does not contain PixelData."
                )

            pixel_array = dataset.pixel_array

        except Exception as error:
            raise ValueError(
                "Unable to read DICOM pixel data. "
                "The file may be compressed or invalid. "
                "For compressed DICOM files, install the required "
                "pydicom pixel-data plugin. "
                f"Original error: {error}"
            ) from error

        # اگر فایل چندفریمی باشد، فریم اول استفاده می‌شود
        if pixel_array.ndim == 4:
            pixel_array = pixel_array[0]

        elif pixel_array.ndim == 3:
            samples_per_pixel = int(
                getattr(dataset, "SamplesPerPixel", 1)
            )

            # حالت تک‌کاناله با ابعاد (frames, height, width)
            if samples_per_pixel == 1:
                pixel_array = pixel_array[0]

        # اعمال Rescale Slope و Intercept در تصاویر پزشکی
        pixel_array = pixel_array.astype(np.float32)

        slope = float(
            getattr(dataset, "RescaleSlope", 1.0)
        )
        intercept = float(
            getattr(dataset, "RescaleIntercept", 0.0)
        )

        pixel_array = pixel_array * slope + intercept

        photometric = str(
            getattr(dataset, "PhotometricInterpretation", "")
        ).upper()

        # DICOM رنگی
        if pixel_array.ndim == 3 and pixel_array.shape[-1] in (3, 4):
            pixel_array = self._normalize_to_uint8(pixel_array)

            if photometric == "YBR_FULL":
                try:
                    color_image = PILImage.fromarray(
                        pixel_array[:, :, :3],
                        mode="RGB",
                    )
                    return color_image.convert("RGB")

                except Exception:
                    pass

            return PILImage.fromarray(
                pixel_array[:, :, :3],
                mode="RGB",
            )

        # DICOM تک‌رنگ
        pixel_array = self._normalize_to_uint8(pixel_array)

        # در MONOCHROME1، مقدار کمتر روشن‌تر نمایش داده می‌شود
        if photometric == "MONOCHROME1":
            pixel_array = 255 - pixel_array

        return PILImage.fromarray(
            pixel_array,
            mode="L",
        )

    @staticmethod
    def _normalize_to_uint8(
        array: np.ndarray,
    ) -> np.ndarray:
        """
        Normalizes a NumPy array to uint8 in range 0..255.

        This is useful for converting 12-bit/16-bit DICOM images
        to a format accepted by PNG and vision models.
        """
        array = np.asarray(array, dtype=np.float32)

        finite_mask = np.isfinite(array)

        if not np.any(finite_mask):
            raise ValueError(
                "DICOM pixel array does not contain valid numeric values."
            )

        valid_values = array[finite_mask]
        minimum = float(valid_values.min())
        maximum = float(valid_values.max())

        if maximum <= minimum:
            return np.zeros(
                array.shape,
                dtype=np.uint8,
            )

        normalized = (
            (array - minimum) /
            (maximum - minimum) *
            255.0
        )

        normalized = np.clip(
            normalized,
            0,
            255,
        )

        return normalized.astype(np.uint8)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resize_for_analysis(
        self,
        image: PILImage.Image,
        max_dimension: int,
    ) -> PILImage.Image:
        """Resizes an image while preserving its aspect ratio."""
        from utils import resize_if_larger

        return resize_if_larger(
            image,
            max_dimension,
        )

    def _run_with_retry(
        self,
        agent: Agent,
        prompt: str,
        image: Optional[AgnoImage],
        attempts: int = 3,
        delay: int = 2,
    ) -> RunOutput:
        """Runs the agent with retry logic."""
        last_error: Optional[Exception] = None

        for attempt in range(1, attempts + 1):
            try:
                if image is not None:
                    return agent.run(
                        prompt,
                        images=[image],
                    )

                return agent.run(prompt)


            except Exception as error:

                last_error = error

                msg = str(error).lower()

                if "invalid" in msg and "token" in msg or "unauthorized" in msg or "401" in msg:
                    raise  # auth error نباید retry شود

                if attempt < attempts:
                    time.sleep(delay)

        raise last_error or RuntimeError(
            f"Operation failed after {attempts} attempts."
        )

    @staticmethod
    def _cleanup_temp_file(temp_file_path: str) -> None:
        """Deletes a temporary file safely."""
        try:
            path = Path(temp_file_path)

            if path.exists():
                path.unlink(missing_ok=True)

        except Exception as cleanup_error:
            print(
                "Warning: Failed to clean up temporary file "
                f"{temp_file_path}: {cleanup_error}"
            )
