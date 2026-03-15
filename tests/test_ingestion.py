import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'ingestion'))

import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document

from document_loader import load_documents
from text_Splitter import split_documents


# ── document_loader tests ──────────────────────────────────────────────────

class TestLoadDocuments:

    @patch("document_loader.PyPDFLoader")
    def test_returns_list_of_documents(self, mock_loader_cls):
        mock_doc = Document(page_content="Hello world", metadata={"source": "test.pdf"})
        mock_loader_cls.return_value.load.return_value = [mock_doc]

        result = load_documents("data/pdf/Interview_Questions.pdf")

        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0].page_content == "Hello world"

    @patch("document_loader.PyPDFLoader")
    def test_loader_called_with_correct_path(self, mock_loader_cls):
        mock_loader_cls.return_value.load.return_value = []

        load_documents("data/pdf/Interview_Questions.pdf")

        mock_loader_cls.assert_called_once_with("data/pdf/Interview_Questions.pdf")

    def test_raises_on_missing_file(self):
        with pytest.raises(Exception):
            load_documents("data/pdf/nonexistent.pdf")


# ── text_Splitter tests ────────────────────────────────────────────────────

class TestSplitDocuments:

    def _make_docs(self, content):
        return [Document(page_content=content, metadata={"source": "test.pdf"})]

    def test_returns_list(self):
        docs = self._make_docs("Python is great. " * 50)
        result = split_documents(docs)
        assert isinstance(result, list)

    def test_splits_long_document_into_multiple_chunks(self):
        # chunk_size=300, so 2000 chars should produce multiple chunks
        docs = self._make_docs("word " * 400)
        result = split_documents(docs)
        assert len(result) > 1

    def test_short_document_stays_as_single_chunk(self):
        docs = self._make_docs("Short text.")
        result = split_documents(docs)
        assert len(result) == 1

    def test_chunks_are_documents_with_metadata(self):
        docs = self._make_docs("word " * 400)
        result = split_documents(docs)
        for chunk in result:
            assert isinstance(chunk, Document)
            assert "source" in chunk.metadata

    def test_empty_input_returns_empty_list(self):
        result = split_documents([])
        assert result == []
