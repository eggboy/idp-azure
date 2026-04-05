"""Vision processing for complex images using Azure OpenAI.

Used *selectively* — only for charts, diagrams, handwriting, and complex
visual content that text-based extractors cannot fully capture.
"""

from __future__ import annotations

import base64
import logging
import os
from pathlib import Path

from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AzureOpenAI

from idp_azure.shared.resilience import retry_on_transient

logger = logging.getLogger(__name__)

MIME_MAP: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tiff": "image/tiff",
    ".bmp": "image/bmp",
}

VISION_PROMPT = (
    "Analyze this image and extract ALL content as structured markdown.\n"
    "- Describe charts with data points, labels, trends, and key takeaways\n"
    "- Convert any visible tables to markdown tables\n"
    "- Describe diagrams with component relationships and flow\n"
    "- Extract text exactly as it appears\n"
    "- Use LaTeX notation for mathematical content ($...$)\n"
    "- Skip decorative elements (logos, watermarks, backgrounds)\n"
    "Output ONLY the structured markdown content."
)


def create_openai_client(endpoint: str | None = None) -> AzureOpenAI:
    """Create an Azure OpenAI client.

    Uses API-key auth (``AZURE_OPENAI_API_KEY``) when available,
    otherwise falls back to ``DefaultAzureCredential``.
    """
    endpoint = endpoint or os.environ["AZURE_OPENAI_ENDPOINT"]
    api_key = os.getenv("AZURE_OPENAI_API_KEY")

    if api_key:
        return AzureOpenAI(
            azure_endpoint=endpoint,
            api_key=api_key,
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2025-03-01-preview"),
        )

    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(),
        "https://cognitiveservices.azure.com/.default",
    )
    return AzureOpenAI(
        azure_endpoint=endpoint,
        azure_ad_token_provider=token_provider,
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2025-03-01-preview"),
    )


@retry_on_transient()
def analyze_image_with_vision(
    client: AzureOpenAI,
    image_bytes: bytes,
    deployment: str = "gpt-5.4-mini",
    prompt: str = VISION_PROMPT,
    mime_type: str = "image/png",
) -> str:
    """Send an image to Azure OpenAI Vision for detailed analysis."""
    b64 = base64.b64encode(image_bytes).decode("utf-8")

    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{b64}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ],
        max_completion_tokens=4096,
        temperature=0.0,
    )
    if not response.choices:
        return ""
    return response.choices[0].message.content or ""


def analyze_with_vision(vision_client: AzureOpenAI, file_path: Path) -> str:
    """Full document analysis via Vision (page-by-page for PDFs).

    For image files the file is sent directly. For PDFs each page is
    rendered as a 200-DPI PNG and processed individually.
    """
    import pymupdf

    suffix = file_path.suffix.lower()

    # Direct image files
    if suffix in MIME_MAP:
        image_bytes = file_path.read_bytes()
        mime = MIME_MAP.get(suffix, "image/png")
        return analyze_image_with_vision(vision_client, image_bytes, mime_type=mime)

    # PDF — render each page as image and process
    if suffix == ".pdf":
        doc = pymupdf.open(str(file_path))
        pages_md: list[str] = []
        zoom = 200 / 72
        mat = pymupdf.Matrix(zoom, zoom)
        for i, page in enumerate(doc):
            pix = page.get_pixmap(matrix=mat)
            page_md = analyze_image_with_vision(
                vision_client,
                pix.tobytes("png"),
                mime_type="image/png",
            )
            pages_md.append(f"<!-- Page {i + 1} -->\n{page_md}")
        doc.close()
        return "\n\n---\n\n".join(pages_md)

    # Unsupported for vision — fall back to text read
    return file_path.read_text(encoding="utf-8", errors="replace")


def hybrid_extract(
    file_path: Path,
    cu_client,
    vision_client: AzureOpenAI,
    vision_deployment: str = "gpt-5.4-mini",
) -> tuple[str, list[str]]:
    """Hybrid extraction: Content Understanding for text + Vision for complex images.

    Returns:
        A tuple of (markdown, image_descriptions).
    """
    from idp_azure.ingestion.content_understanding import analyze_with_content_understanding

    # Phase 1: Structural extraction
    markdown = analyze_with_content_understanding(cu_client, file_path)

    image_descriptions: list[str] = []

    # Phase 2: Extract complex images from PDFs with Vision
    if file_path.suffix.lower() == ".pdf":
        import pymupdf

        doc = pymupdf.open(str(file_path))
        for i, page in enumerate(doc):
            images = page.get_images(full=True)
            if images:
                for img_info in images:
                    xref = img_info[0]
                    base_image = doc.extract_image(xref)
                    if base_image and base_image["width"] > 400 and base_image["height"] > 400:
                        desc = analyze_image_with_vision(
                            vision_client,
                            base_image["image"],
                            deployment=vision_deployment,
                            prompt=(
                                "Describe this chart/diagram in detail. Include all "
                                "data points, labels, trends, and key takeaways."
                            ),
                        )
                        image_descriptions.append(f"### Image from Page {i + 1}\n\n{desc}")
        doc.close()

    return markdown, image_descriptions
