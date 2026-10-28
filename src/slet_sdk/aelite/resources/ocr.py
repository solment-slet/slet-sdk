import pathlib
import asyncio
from io import BytesIO
from typing import Union

from slet_sdk.core.mixins import BaseResource
from slet_sdk.aelite.schemas.ocr import OCRResponse, VLOCRResponse, VLTask

ImageSource = Union[bytes, bytearray, pathlib.Path]


class OCRResource(BaseResource):
    async def extract_text(
        self,
        image: ImageSource,
        *,
        combine_line_breaks: bool = False,
        task: VLTask | None = None,
    ) -> VLOCRResponse:
        """
        Extract text from an image via VL OCR pipeline.

        Parameters
        ----------
        image : bytes, bytearray, or pathlib.Path
            Raw image bytes or a path to an image file.
            Supported formats: PNG, JPEG, TIFF, BMP, WEBP.
        combine_line_breaks : bool
            Whether to merge consecutive line breaks in the output.
        task : VLTask, optional
            VL task preset (ocr | table | formula | chart | spotting).
            Defaults to the server's default prompt ("OCR:").

        Returns
        -------
        VLOCRResponse
            OCR result from the API.

        Raises
        ------
        ValueError
            If the image format is unrecognized or unsupported,
            or ``task`` is not a valid VLTask value.
        TypeError
            If ``image`` is not bytes, bytearray, or pathlib.Path.
        FileNotFoundError
            If ``image`` is a path that does not exist.
        """
        files_payload = await OCRResource._normalize_image(image)

        data = {
            "pipeline": "vl",
            "combine_line_breaks": "true" if combine_line_breaks else "false",
        }
        if task is not None:
            data["task"] = VLTask(task).value

        return await self._request(
            "POST",
            "/image",
            schema=VLOCRResponse,
            data=data,
            files=files_payload,
        )

    async def extract_spotting(
        self,
        image: ImageSource,
        *,
        combine_line_breaks: bool = False,
    ) -> VLOCRResponse:
        """
        Extract text lines together with their coordinates (VL "Spotting:" task).

        Returns
        -------
        VLOCRResponse
            ``spotting`` holds the lines with ``bbox`` / ``polygon`` in pixels of
            the original image; ``plain_text`` is clean text without location tokens.
            If the model returned no coordinates, ``spotting`` is empty or ``None``.
        """
        return await self.extract_text(
            image,
            combine_line_breaks=combine_line_breaks,
            task=VLTask.spotting,
        )

    async def extract_blocks(  # DEPRECATED! The recognition quality is too low! Use `extract_text` instead.
        self,
        image: ImageSource,
        *,
        combine_line_breaks: bool = False,
    ) -> OCRResponse:
        """
        DEPRECATED! The recognition quality is too low! Use `extract_text` instead.

        Extract text blocks from an image via classic OCR pipeline.

        Parameters
        ----------
        image : bytes, bytearray, or pathlib.Path
            Raw image bytes or a path to an image file.
            Supported formats: PNG, JPEG, TIFF, BMP, WEBP.
        combine_line_breaks : bool
            Whether to merge consecutive line breaks in the output.

        Returns
        -------
        OCRResponse
            Parsed OCR result from the API.

        Raises
        ------
        ValueError
            If the image format is unrecognized or unsupported.
        TypeError
            If ``image`` is not bytes, bytearray, or pathlib.Path.
        """
        files_payload = await OCRResource._normalize_image(image)

        return await self._request(
            "POST",
            "/image",
            schema=OCRResponse,
            data={
                "pipeline": "classic",
                "combine_line_breaks": "true" if combine_line_breaks else "false",
            },
            files=files_payload,
        )

    @staticmethod
    async def _normalize_image(image: ImageSource) -> dict[str, tuple]:
        if isinstance(image, pathlib.Path):
            image = await asyncio.to_thread(image.read_bytes)

        if not isinstance(image, (bytes, bytearray)):
            raise TypeError(
                f"Unsupported image source type: {type(image).__name__}. "
                "Expected bytes, bytearray, or pathlib.Path."
            )

        data = bytes(image)
        ext, mime = OCRResource._detect_format(data)
        return {"file": (f"image.{ext}", BytesIO(data), mime)}

    @staticmethod
    def _detect_format(data: bytes) -> tuple[str, str]:
        if len(data) < 4:
            raise ValueError("Image data too short to detect format.")

        # PNG
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            return "png", "image/png"
        # JPEG
        if data[:3] == b"\xff\xd8\xff":
            return "jpg", "image/jpeg"
        # TIFF (MM*\0 or II*\0)
        if data[:4] in (b"MM\x00*", b"II*\x00"):
            return "tiff", "image/tiff"
        # BMP
        if data[:2] == b"BM":
            return "bmp", "image/bmp"
        # WEBP (RIFF....WEBP)
        if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            return "webp", "image/webp"

        raise ValueError("Unsupported or unrecognized image format.")