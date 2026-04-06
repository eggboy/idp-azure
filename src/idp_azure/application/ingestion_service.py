"""Application service for document ingestion.

Coordinates the ingestion bounded context (routing, extraction) with
the chunking and search bounded contexts to ingest documents end-to-end.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from idp_azure.chunking.noise import remove_noise
from idp_azure.chunking.pipeline import chunk_document_by_page
from idp_azure.config import Settings, get_settings
from idp_azure.domain.exceptions import IngestionError
from idp_azure.domain.models import ExtractedDocument
from idp_azure.ingestion.content_understanding import (
    analyze_document_content,
    create_cu_client,
)
from idp_azure.ingestion.document_intelligence import create_di_client
from idp_azure.ingestion.figure_triage import (
    FigureAction,
    build_figure_descriptions,
    triage_figures,
)
from idp_azure.ingestion.router import SUPPORTED_EXTENSIONS, ingest_document, validate_file
from idp_azure.ingestion.speaker_notes import extract_speaker_notes
from idp_azure.ingestion.vision import (
    analyze_image_with_vision,
    create_openai_client,
)
from idp_azure.search.indexing import delete_document_chunks, index_chunks

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from idp_azure.domain.models import Chunk

logger = logging.getLogger(__name__)


class IngestionService:
    """Ingests documents through extraction, chunking, and indexing.

    Usage::

        service = IngestionService()
        count = service.ingest(Path("report.pdf"))
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._use_hybrid_vision = os.getenv("IDP_USE_HYBRID_VISION", "").lower() in ("1", "true", "yes")

        self._cu_client = create_cu_client(
            endpoint=self._settings.content_understanding.endpoint,
            key=self._settings.content_understanding.key,
        )
        self._openai_client = create_openai_client(self._settings.openai.endpoint)

        di = self._settings.document_intelligence
        self._di_client = create_di_client(endpoint=di.endpoint, key=di.key) if di.endpoint else None

    def ingest(
        self,
        file_path: Path,
        on_progress: Callable[[str, str], None] | None = None,
    ) -> int:
        """Ingest a document: extract → denoise → chunk → embed → index.

        Removes stale chunks before indexing so re-ingestion is safe.
        Uses CU ``DocumentContent`` metadata for noise filtering and
        figure triage when available.

        Args:
            file_path: Path to the document file.
            on_progress: Optional callback ``(stage, message)`` invoked at
                each pipeline stage boundary for progress reporting.

        Returns the number of chunks indexed.
        """

        def _progress(stage: str, message: str) -> None:
            if on_progress is not None:
                on_progress(stage, message)

        metadata = validate_file(file_path)
        logger.info("Ingesting %s (%s)", metadata.file_name, metadata.file_type.value)

        # Extract content — use rich CU API for structured metadata
        _progress("extracting", f"Analyzing {metadata.file_name}…")
        analyzer_id = self._settings.content_understanding.analyzer_id

        if self._use_hybrid_vision:
            doc, document_content = self._extract_hybrid(file_path, metadata, analyzer_id, _progress)
        else:
            doc, document_content = self._extract_standard(file_path, metadata, analyzer_id)

        # Extract speaker notes from .pptx files (not available via CU/DI)
        speaker_notes = extract_speaker_notes(file_path)
        if speaker_notes:
            doc.image_descriptions.extend(speaker_notes)

        # Denoise — remove headers/footers/page numbers
        _progress("denoising", f"Filtering noise from {metadata.file_name}…")
        doc.markdown = remove_noise(doc.markdown, document_content)
        logger.info("Denoised markdown: %d characters", len(doc.markdown))

        full_content = doc.full_content
        logger.info("Extracted %d characters of content", len(full_content))

        # Chunk — unified page-first pipeline for all document types.
        # Splits on page markers, merges mid-sentence page breaks,
        # and only uses RecursiveChunker for oversized page blocks.
        _progress("chunking", f"Chunking {len(full_content):,} characters…")
        chunks = chunk_document_by_page(
            full_content,
            chunk_size=1024,
            source_file=metadata.file_name,
            file_type=metadata.file_type.value,
        )
        logger.info("Created %d chunks", len(chunks))

        # Contextual enrichment (opt-in)
        enriched_texts: list[str] | None = None
        if self._settings.enrichment.enabled:
            enriched_texts = self._enrich(chunks, full_content, _progress)

        # Remove stale chunks (after successful extraction so we don't destroy data on failure)
        _progress("cleanup", f"Removing stale chunks for {metadata.file_name}…")
        deleted = delete_document_chunks(
            endpoint=self._settings.search.endpoint,
            index_name=self._settings.search.index_name,
            source_file=metadata.file_name,
        )
        if deleted:
            logger.info("Removed %d stale chunks for %s", deleted, metadata.file_name)

        # Embed and index
        _progress("indexing", f"Embedding and indexing {len(chunks)} chunks…")
        count = index_chunks(
            endpoint=self._settings.search.endpoint,
            index_name=self._settings.search.index_name,
            openai_client=self._openai_client,
            chunks=chunks,
            source_file=metadata.file_name,
            file_type=metadata.file_type.value,
            embedding_deployment=self._settings.openai.embedding_deployment,
            enriched_texts=enriched_texts,
        )
        logger.info("Indexed %d chunks for %s", count, metadata.file_name)
        return count

    def _extract_standard(self, file_path, metadata, analyzer_id):
        """Standard extraction: CU with noise/figure metadata."""
        from idp_azure.domain.models import AnalyzerChoice

        document_content = None

        if metadata.analyzer == AnalyzerChoice.CONTENT_UNDERSTANDING:
            # Use rich CU API for paragraph roles and figure metadata
            document_content = analyze_document_content(
                self._cu_client,
                file_path,
                analyzer_id=analyzer_id,
            )
            markdown = document_content.markdown or ""

            # Build figure descriptions from CU metadata
            figure_infos = triage_figures(document_content)
            cu_figure_descs = build_figure_descriptions(figure_infos)

            # Figures needing Vision fallback
            vision_descs = self._vision_fallback_for_figures(
                file_path,
                figure_infos,
            )

            image_descriptions = cu_figure_descs + vision_descs
            doc = ExtractedDocument(
                metadata=metadata,
                markdown=markdown,
                image_descriptions=image_descriptions,
            )
        else:
            # Direct-read, DI, or Vision path — no CU metadata available
            markdown = ingest_document(
                file_path,
                cu_client=self._cu_client,
                di_client=self._di_client,
                vision_client=self._openai_client,
            )
            doc = ExtractedDocument(metadata=metadata, markdown=markdown)

        return doc, document_content

    def _extract_hybrid(self, file_path, metadata, analyzer_id, _progress):
        """Hybrid extraction: CU for text + figure-aware Vision triage."""
        document_content = analyze_document_content(
            self._cu_client,
            file_path,
            analyzer_id=analyzer_id,
        )
        markdown = document_content.markdown or ""

        # Use CU figure metadata for triage instead of raw PyMuPDF size check
        figure_infos = triage_figures(document_content)
        cu_figure_descs = build_figure_descriptions(figure_infos)

        # Vision fallback for UNKNOWN figures without CU descriptions
        _progress("extracting", "Processing figures with Vision…")
        vision_descs = self._vision_fallback_for_figures(
            file_path,
            figure_infos,
        )

        image_descriptions = cu_figure_descs + vision_descs
        doc = ExtractedDocument(
            metadata=metadata,
            markdown=markdown,
            image_descriptions=image_descriptions,
        )
        return doc, document_content

    def _vision_fallback_for_figures(self, file_path, figure_infos):
        """Send UNKNOWN figures to Vision by cropping their page region."""
        from idp_azure.ingestion.figure_triage import _parse_bbox_from_source

        vision_figures = [f for f in figure_infos if f.action == FigureAction.SEND_TO_VISION]
        if not vision_figures or file_path.suffix.lower() != ".pdf":
            return []

        import pymupdf

        descriptions: list[str] = []
        doc = pymupdf.open(str(file_path))
        try:
            for fig in vision_figures:
                page_num = fig.page_number
                if page_num < 1 or page_num > len(doc):
                    logger.warning("Figure page %d out of range, skipping", page_num)
                    continue

                page = doc[page_num - 1]  # 0-indexed
                bbox = _parse_bbox_from_source(fig.source)
                if bbox is None:
                    logger.warning("Cannot parse figure bbox from '%s', skipping", fig.source)
                    continue

                # CU uses inches for PDFs; PyMuPDF uses points (72 pt/inch)
                clip = pymupdf.Rect(
                    bbox[0] * 72,
                    bbox[1] * 72,
                    bbox[2] * 72,
                    bbox[3] * 72,
                )
                # Clip to page bounds
                clip = clip & page.rect

                if clip.is_empty:
                    logger.warning("Figure clip is empty on page %d, skipping", page_num)
                    continue

                zoom = 200 / 72
                mat = pymupdf.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, clip=clip)

                desc = analyze_image_with_vision(
                    self._openai_client,
                    pix.tobytes("png"),
                    deployment=self._settings.openai.vision_deployment,
                    prompt=(
                        "Describe this chart/diagram in detail. Include all "
                        "data points, labels, trends, and key takeaways."
                    ),
                )
                descriptions.append(f"### Figure from Page {page_num}\n\n{desc}")
        finally:
            doc.close()

        return descriptions

    def _enrich(
        self,
        chunks: list[Chunk],
        full_content: str,
        _progress: Callable[[str, str], None],
    ) -> list[str] | None:
        """Run contextual enrichment, falling back to ``None`` on failure."""
        from idp_azure.chunking.enrichment import (
            enrich_chunks,
            generate_chunk_contexts,
            generate_document_summary,
        )

        deployment = self._settings.enrichment.deployment or self._settings.openai.deployment_name
        try:
            _progress("enriching", "Generating document summary…")
            summary = generate_document_summary(full_content, self._openai_client, deployment)

            _progress("enriching", f"Generating context for {len(chunks)} chunks…")
            contexts = generate_chunk_contexts(
                summary,
                chunks,
                self._openai_client,
                deployment,
                max_concurrent=self._settings.enrichment.max_concurrent,
            )

            enriched = enrich_chunks(chunks, contexts)
            logger.info("Enriched %d chunks", len(enriched))
            return enriched
        except Exception:
            logger.warning("Contextual enrichment failed, falling back to raw chunks", exc_info=True)
            return None

    def ingest_directory(self, directory: Path) -> dict[str, int]:
        """Ingest all supported documents from a directory.

        Returns ``{filename: chunk_count}`` (``-1`` on failure).
        """
        results: dict[str, int] = {}
        for file_path in sorted(directory.iterdir()):
            if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                try:
                    count = self.ingest(file_path)
                    results[file_path.name] = count
                except IngestionError:
                    logger.exception("Failed to process %s", file_path.name)
                    results[file_path.name] = -1
        return results
