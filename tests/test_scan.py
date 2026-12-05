from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from docquery.cmd import scan
from docquery.cmd.__main__ import main
from docquery.document import UnsupportedDocument


@pytest.fixture
def load_document(monkeypatch):
    loader = Mock(side_effect=UnsupportedDocument("test document"))
    monkeypatch.setattr(scan, "load_document", loader)
    return loader


@pytest.mark.parametrize("url", ["http://example.test/document.pdf", "https://example.test/document.pdf"])
def test_scan_url_without_filesystem_lookup(monkeypatch, load_document, url):
    path = Mock(side_effect=OSError("URL cannot be used as a local path"))
    monkeypatch.setattr(scan, "pathlib", SimpleNamespace(Path=path))

    main(["scan", "What is the document number?", url])

    path.assert_not_called()
    load_document.assert_called_once_with(url, ocr_reader=None, use_embedded_text=True)


def test_scan_local_directory(load_document, tmp_path):
    document = tmp_path / "document.pdf"
    document.touch()
    subdirectory = tmp_path / "subdirectory"
    subdirectory.mkdir()
    nested_document = subdirectory / "nested.pdf"
    nested_document.touch()

    main(["scan", "What is the document number?", str(tmp_path)])

    assert load_document.call_count == 2
    load_document.assert_has_calls(
        [
            call(str(document), ocr_reader=None, use_embedded_text=True),
            call(str(nested_document), ocr_reader=None, use_embedded_text=True),
        ],
        any_order=True,
    )
