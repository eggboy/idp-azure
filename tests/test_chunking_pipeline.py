"""Tests for the chunking pipeline — merge logic and chunk_document."""

from __future__ import annotations

from chonkie.types.base import Chunk as ChonkieChunk

from idp_azure.chunking.pipeline import _merge_small_chonkie_chunks


class TestMergeSmallChonkieChunks:
    """Tests for _merge_small_chonkie_chunks."""

    def test_empty_list(self):
        assert _merge_small_chonkie_chunks([], 64) == []

    def test_no_small_chunks(self):
        chunks = [
            ChonkieChunk(text="A" * 100, start_index=0, end_index=100, token_count=100),
            ChonkieChunk(text="B" * 100, start_index=101, end_index=200, token_count=100),
        ]
        result = _merge_small_chonkie_chunks(chunks, 64)
        assert len(result) == 2

    def test_small_chunk_merged_with_previous(self):
        chunks = [
            ChonkieChunk(text="Large chunk", start_index=0, end_index=100, token_count=100),
            ChonkieChunk(text="Tiny", start_index=101, end_index=105, token_count=10),
        ]
        result = _merge_small_chonkie_chunks(chunks, 64)
        assert len(result) == 1
        assert "Large chunk" in result[0].text
        assert "Tiny" in result[0].text
        assert result[0].token_count == 110
        assert result[0].start_index == 0
        assert result[0].end_index == 105

    def test_first_small_chunk_merged_forward(self):
        chunks = [
            ChonkieChunk(text="Tiny", start_index=0, end_index=4, token_count=10),
            ChonkieChunk(text="Large chunk", start_index=5, end_index=100, token_count=100),
        ]
        result = _merge_small_chonkie_chunks(chunks, 64)
        assert len(result) == 1
        assert "Tiny" in result[0].text
        assert "Large chunk" in result[0].text
        assert result[0].start_index == 0

    def test_middle_small_chunk(self):
        chunks = [
            ChonkieChunk(text="First big", start_index=0, end_index=100, token_count=100),
            ChonkieChunk(text="Small", start_index=101, end_index=106, token_count=10),
            ChonkieChunk(text="Third big", start_index=107, end_index=200, token_count=100),
        ]
        result = _merge_small_chonkie_chunks(chunks, 64)
        assert len(result) == 2
        assert "First big" in result[0].text
        assert "Small" in result[0].text
        assert result[1].text == "Third big"

    def test_consecutive_small_chunks(self):
        chunks = [
            ChonkieChunk(text="Big", start_index=0, end_index=100, token_count=100),
            ChonkieChunk(text="S1", start_index=101, end_index=103, token_count=5),
            ChonkieChunk(text="S2", start_index=104, end_index=106, token_count=5),
        ]
        result = _merge_small_chonkie_chunks(chunks, 64)
        assert len(result) == 1
        assert "Big" in result[0].text
        assert "S1" in result[0].text
        assert "S2" in result[0].text

    def test_all_small_chunks(self):
        chunks = [
            ChonkieChunk(text="A", start_index=0, end_index=1, token_count=5),
            ChonkieChunk(text="B", start_index=2, end_index=3, token_count=5),
            ChonkieChunk(text="C", start_index=4, end_index=5, token_count=5),
        ]
        result = _merge_small_chonkie_chunks(chunks, 64)
        assert len(result) == 1
        assert "A" in result[0].text
        assert "B" in result[0].text
        assert "C" in result[0].text

    def test_single_chunk_unchanged(self):
        chunks = [ChonkieChunk(text="Only", start_index=0, end_index=4, token_count=10)]
        result = _merge_small_chonkie_chunks(chunks, 64)
        assert len(result) == 1
        assert result[0].text == "Only"

    def test_zero_min_token_count_skips_merge(self):
        chunks = [
            ChonkieChunk(text="A", start_index=0, end_index=1, token_count=1),
            ChonkieChunk(text="B", start_index=2, end_index=3, token_count=1),
        ]
        result = _merge_small_chonkie_chunks(chunks, 0)
        assert len(result) == 2

    def test_merged_text_uses_double_newline_separator(self):
        chunks = [
            ChonkieChunk(text="First", start_index=0, end_index=5, token_count=100),
            ChonkieChunk(text="Second", start_index=6, end_index=12, token_count=5),
        ]
        result = _merge_small_chonkie_chunks(chunks, 64)
        assert result[0].text == "First\n\nSecond"
