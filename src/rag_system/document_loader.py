"""Document loader for multiple file formats."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Union

import markdown
from bs4 import BeautifulSoup
from pypdf import PdfReader

from .models import Document

# Configure logger
logger = logging.getLogger(__name__)


class DocumentLoader:
    """Loader for documents in multiple formats (PDF, HTML, Markdown, JSON, TXT)."""

    SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm", ".md", ".markdown", ".json", ".txt"}

    def __init__(self):
        """Initialize the document loader."""
        self.logger = logging.getLogger(self.__class__.__name__)

    def load_document(self, file_path: Union[str, Path]) -> Optional[Document]:
        """
        Load and parse a single document.

        Args:
            file_path: Path to the document file

        Returns:
            Document object or None if loading fails

        Raises:
            FileNotFoundError: If the file does not exist
            ValueError: If the file format is not supported
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if not file_path.is_file():
            raise ValueError(f"Path is not a file: {file_path}")

        file_suffix = file_path.suffix.lower()
        if file_suffix not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format: {file_suffix}. "
                f"Supported formats: {', '.join(self.SUPPORTED_EXTENSIONS)}"
            )

        try:
            self.logger.info(f"Loading document: {file_path}")

            # Extract text content based on file type
            content = self._extract_content(file_path, file_suffix)

            if not content or not content.strip():
                self.logger.warning(f"Empty content extracted from {file_path}")
                return None

            # Extract metadata
            metadata = self._extract_metadata(file_path, file_suffix)

            # Create document
            document = Document(content=content, metadata=metadata)

            self.logger.info(
                f"Successfully loaded document: {file_path.name} "
                f"(type: {metadata.get('type')}, length: {len(content)} chars)"
            )

            return document

        except UnicodeDecodeError as e:
            self.logger.error(f"Encoding error when reading {file_path}: {e}")
            # Try with different encodings
            return self._try_alternative_encodings(file_path, file_suffix)
        except Exception as e:
            self.logger.error(f"Error loading document {file_path}: {e}", exc_info=True)
            return None

    def load_directory(
        self, directory_path: Union[str, Path], recursive: bool = False
    ) -> List[Document]:
        """
        Load all supported documents from a directory.

        Args:
            directory_path: Path to the directory
            recursive: Whether to search subdirectories recursively

        Returns:
            List of Document objects
        """
        directory_path = Path(directory_path)

        if not directory_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")

        if not directory_path.is_dir():
            raise ValueError(f"Path is not a directory: {directory_path}")

        documents = []
        pattern = "**/*" if recursive else "*"

        for file_path in directory_path.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                doc = self.load_document(file_path)
                if doc:
                    documents.append(doc)

        self.logger.info(f"Loaded {len(documents)} documents from {directory_path}")
        return documents

    def _extract_content(self, file_path: Path, file_suffix: str) -> str:
        """Extract text content from a file based on its type."""
        if file_suffix == ".pdf":
            return self._extract_pdf_content(file_path)
        elif file_suffix in {".html", ".htm"}:
            return self._extract_html_content(file_path)
        elif file_suffix in {".md", ".markdown"}:
            return self._extract_markdown_content(file_path)
        elif file_suffix == ".json":
            return self._extract_json_content(file_path)
        elif file_suffix == ".txt":
            return self._extract_txt_content(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_suffix}")

    def _extract_pdf_content(self, file_path: Path) -> str:
        """Extract text content from a PDF file."""
        try:
            reader = PdfReader(str(file_path))
            text_parts = []

            for page_num, page in enumerate(reader.pages, 1):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
                except Exception as e:
                    self.logger.warning(
                        f"Error extracting text from page {page_num} of {file_path.name}: {e}"
                    )
                    continue

            return "\n\n".join(text_parts)
        except Exception as e:
            self.logger.error(f"Error reading PDF {file_path}: {e}")
            raise

    def _extract_html_content(self, file_path: Path) -> str:
        """Extract text content from an HTML file."""
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                html_content = f.read()

            soup = BeautifulSoup(html_content, "lxml")
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()

            # Get text content
            text = soup.get_text(separator="\n", strip=True)
            return text
        except Exception as e:
            self.logger.error(f"Error reading HTML {file_path}: {e}")
            raise

    def _extract_markdown_content(self, file_path: Path) -> str:
        """Extract text content from a Markdown file."""
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                markdown_content = f.read()

            # Convert markdown to HTML then extract text
            html = markdown.markdown(markdown_content)
            soup = BeautifulSoup(html, "html.parser")
            text = soup.get_text(separator="\n", strip=True)

            return text
        except Exception as e:
            self.logger.error(f"Error reading Markdown {file_path}: {e}")
            raise

    def _extract_json_content(self, file_path: Path) -> str:
        """Extract text content from a JSON file."""
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                data = json.load(f)

            # Convert JSON to string representation
            # If it's a dict/list, try to extract meaningful text
            if isinstance(data, dict):
                # Try common fields that might contain text
                text_fields = ["content", "text", "body", "description", "summary", "abstract"]
                for field in text_fields:
                    if field in data and isinstance(data[field], str):
                        return data[field]

                # Otherwise, convert to formatted JSON string
                return json.dumps(data, indent=2, ensure_ascii=False)
            elif isinstance(data, list):
                # Join list items if they're strings
                if data and isinstance(data[0], str):
                    return "\n".join(data)
                return json.dumps(data, indent=2, ensure_ascii=False)
            else:
                return str(data)

        except json.JSONDecodeError as e:
            self.logger.error(f"Invalid JSON in {file_path}: {e}")
            raise
        except Exception as e:
            self.logger.error(f"Error reading JSON {file_path}: {e}")
            raise

    def _extract_txt_content(self, file_path: Path) -> str:
        """Extract text content from a text file."""
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        except Exception as e:
            self.logger.error(f"Error reading text file {file_path}: {e}")
            raise

    def _extract_metadata(self, file_path: Path, file_suffix: str) -> dict:
        """Extract metadata from a file."""
        stat = file_path.stat()
        file_type = file_suffix.lstrip(".").upper()

        metadata = {
            "filename": file_path.name,
            "source": str(file_path),
            "type": file_type,
            "date": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            "size": stat.st_size,
        }

        # Add format-specific metadata
        if file_suffix == ".pdf":
            try:
                reader = PdfReader(str(file_path))
                if reader.metadata:
                    metadata["pdf_metadata"] = {
                        k: str(v) if v else None
                        for k, v in reader.metadata.items()
                    }
                metadata["page_count"] = len(reader.pages)
            except Exception as e:
                self.logger.warning(f"Could not extract PDF metadata: {e}")

        return metadata

    def _try_alternative_encodings(
        self, file_path: Path, file_suffix: str
    ) -> Optional[Document]:
        """Try to load a file with alternative encodings."""
        encodings = ["latin-1", "cp1252", "iso-8859-1", "utf-16"]

        for encoding in encodings:
            try:
                self.logger.info(f"Trying encoding {encoding} for {file_path}")

                if file_suffix == ".txt":
                    with open(file_path, "r", encoding=encoding, errors="replace") as f:
                        content = f.read()
                elif file_suffix in {".html", ".htm"}:
                    with open(file_path, "r", encoding=encoding, errors="replace") as f:
                        html_content = f.read()
                    soup = BeautifulSoup(html_content, "lxml")
                    for script in soup(["script", "style"]):
                        script.decompose()
                    content = soup.get_text(separator="\n", strip=True)
                elif file_suffix in {".md", ".markdown"}:
                    with open(file_path, "r", encoding=encoding, errors="replace") as f:
                        markdown_content = f.read()
                    html = markdown.markdown(markdown_content)
                    soup = BeautifulSoup(html, "html.parser")
                    content = soup.get_text(separator="\n", strip=True)
                else:
                    # For other formats, skip encoding retry
                    return None

                if content and content.strip():
                    metadata = self._extract_metadata(file_path, file_suffix)
                    metadata["encoding"] = encoding
                    document = Document(content=content, metadata=metadata)
                    self.logger.info(
                        f"Successfully loaded {file_path} with encoding {encoding}"
                    )
                    return document

            except Exception as e:
                self.logger.debug(f"Encoding {encoding} failed: {e}")
                continue

        self.logger.error(f"Could not load {file_path} with any encoding")
        return None
