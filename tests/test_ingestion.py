"""
Unit tests for app.ingestion — pure logic, no network or external
services required, so these always run in CI.
"""
import pytest
from app.ingestion import chunk_text, Chunk, UnsupportedFileType, load_pages


class TestChunkText:
    def test_empty_string_returns_no_chunks(self):
        assert chunk_text("", chunk_size=500, overlap=50) == []

    def test_whitespace_only_returns_no_chunks(self):
        assert chunk_text("   \n\t  ", chunk_size=500, overlap=50) == []

    def test_short_text_returns_single_chunk(self):
        text = "one two three four five"
        chunks = chunk_text(text, chunk_size=500, overlap=50)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_exact_multiple_of_chunk_size(self):
        words = [f"w{i}" for i in range(1000)]
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=500, overlap=50)
        # 1000 words, chunk_size 500, overlap 50 -> starts at 0, 450, 900
        assert len(chunks) == 3

    def test_chunks_have_correct_overlap(self):
        words = [f"w{i}" for i in range(120)]
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=100, overlap=20)
        first_words = chunks[0].split()
        second_words = chunks[1].split()
        # last 20 words of chunk 1 should equal first 20 words of chunk 2
        assert first_words[-20:] == second_words[:20]

    def test_no_word_is_lost(self):
        words = [f"w{i}" for i in range(1234)]
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=500, overlap=50)
        all_words_seen = set()
        for c in chunks:
            all_words_seen.update(c.split())
        assert all_words_seen == set(words)

    def test_single_word_text(self):
        assert chunk_text("hello", chunk_size=500, overlap=50) == ["hello"]

    def test_invalid_overlap_raises(self):
        with pytest.raises(ValueError):
            chunk_text("a b c", chunk_size=10, overlap=10)  # overlap == chunk_size

        with pytest.raises(ValueError):
            chunk_text("a b c", chunk_size=10, overlap=-1)

    def test_invalid_chunk_size_raises(self):
        with pytest.raises(ValueError):
            chunk_text("a b c", chunk_size=0, overlap=0)


class TestLoadPages:
    def test_unsupported_extension_raises(self, tmp_path):
        bad_file = tmp_path / "notes.xyz"
        bad_file.write_text("hello")
        with pytest.raises(UnsupportedFileType):
            load_pages(str(bad_file))

    def test_txt_file_loads_as_single_page(self, tmp_path):
        txt_file = tmp_path / "notes.txt"
        txt_file.write_text("Hello world, this is a test document.")
        pages = load_pages(str(txt_file))
        assert len(pages) == 1
        assert pages[0]["page_number"] == 1
        assert "Hello world" in pages[0]["text"]

    def test_empty_txt_file_returns_no_pages(self, tmp_path):
        txt_file = tmp_path / "empty.txt"
        txt_file.write_text("   ")
        pages = load_pages(str(txt_file))
        assert pages == []


class TestChunkDataclass:
    def test_chunk_holds_expected_fields(self):
        c = Chunk(text="hello", source="doc.pdf", page=1, chunk_id="doc.pdf_p1_c0")
        assert c.text == "hello"
        assert c.source == "doc.pdf"
        assert c.page == 1
        assert c.chunk_id == "doc.pdf_p1_c0"
