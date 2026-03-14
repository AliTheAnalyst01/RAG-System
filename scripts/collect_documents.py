#!/usr/bin/env python3
"""
Data Collection Script for RAG System

Collects diverse documents from multiple sources:
1. Python documentation (20 HTML pages)
2. ArXiv papers (30 PDFs from cs.AI category)
3. Wikipedia articles (30 JSON)
4. GitHub markdown files (20+ from popular repos)

Usage:
    python scripts/collect_documents.py
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urljoin, urlparse

import arxiv
import requests
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("data_collection.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# Base paths
BASE_DIR = Path(__file__).parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
MANIFEST_PATH = DATA_RAW_DIR / "manifest.json"

# Create directories
for subdir in ["python_docs", "arxiv_papers", "wikipedia", "github_markdown"]:
    (DATA_RAW_DIR / subdir).mkdir(parents=True, exist_ok=True)

# Constants
PYTHON_DOC_BASE_URL = "https://docs.python.org/3/"
PYTHON_DOC_PAGES = [
    "tutorial/index.html",
    "tutorial/introduction.html",
    "tutorial/interpreter.html",
    "tutorial/controlflow.html",
    "tutorial/datastructures.html",
    "tutorial/modules.html",
    "tutorial/classes.html",
    "tutorial/errors.html",
    "library/functions.html",
    "library/stdtypes.html",
    "library/os.html",
    "library/sys.html",
    "library/json.html",
    "library/re.html",
    "library/datetime.html",
    "library/collections.html",
    "library/itertools.html",
    "howto/urllib2.html",
    "howto/regex.html",
    "whatsnew/3.12.html",
]

REQUEST_TIMEOUT = 30
RETRY_DELAY = 2
MAX_RETRIES = 3


class DocumentCollector:
    """Main class for collecting documents from various sources."""

    def __init__(self):
        self.manifest: Dict[str, List[Dict]] = {
            "python_docs": [],
            "arxiv_papers": [],
            "wikipedia": [],
            "github_markdown": [],
            "metadata": {
                "total_documents": 0,
                "collection_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        }
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
        )

    def _download_file(
        self, url: str, filepath: Path, desc: str = "Downloading"
    ) -> bool:
        """Download a file with retry logic and progress bar."""
        for attempt in range(MAX_RETRIES):
            try:
                response = self.session.get(url, timeout=REQUEST_TIMEOUT, stream=True)
                response.raise_for_status()

                total_size = int(response.headers.get("content-length", 0))
                with open(filepath, "wb") as f:
                    if total_size == 0:
                        f.write(response.content)
                    else:
                        with tqdm(
                            total=total_size,
                            unit="B",
                            unit_scale=True,
                            desc=desc,
                            leave=False,
                        ) as pbar:
                            for chunk in response.iter_content(chunk_size=8192):
                                if chunk:
                                    f.write(chunk)
                                    pbar.update(len(chunk))

                return True
            except requests.exceptions.RequestException as e:
                logger.warning(f"Attempt {attempt + 1}/{MAX_RETRIES} failed for {url}: {e}")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY * (attempt + 1))
                else:
                    logger.error(f"Failed to download {url} after {MAX_RETRIES} attempts")
                    return False
        return False

    def collect_python_docs(self, num_pages: int = 20) -> int:
        """Collect Python documentation HTML pages."""
        logger.info(f"Collecting {num_pages} Python documentation pages...")
        collected = 0
        pages_to_collect = PYTHON_DOC_PAGES[:num_pages]

        for page_path in tqdm(pages_to_collect, desc="Python docs"):
            url = urljoin(PYTHON_DOC_BASE_URL, page_path)
            filename = page_path.replace("/", "_")
            filepath = DATA_RAW_DIR / "python_docs" / filename

            if self._download_file(url, filepath, desc=f"Downloading {filename}"):
                self.manifest["python_docs"].append(
                    {
                        "filename": filename,
                        "url": url,
                        "source": "python_docs",
                        "filepath": str(filepath.relative_to(BASE_DIR)),
                    }
                )
                collected += 1
            else:
                logger.error(f"Failed to collect {url}")

        logger.info(f"Collected {collected}/{num_pages} Python documentation pages")
        return collected

    def collect_arxiv_papers(self, num_papers: int = 30, category: str = "cs.AI") -> int:
        """Collect ArXiv papers from specified category."""
        logger.info(f"Collecting {num_papers} ArXiv papers from {category}...")
        collected = 0

        try:
            # Search for papers in the category
            search = arxiv.Search(
                query=f"cat:{category}",
                max_results=num_papers * 2,  # Get more in case some fail
                sort_by=arxiv.SortCriterion.SubmittedDate,
                sort_order=arxiv.SortOrder.Descending,
            )

            papers = list(search.results())
            logger.info(f"Found {len(papers)} papers, downloading {num_papers}...")

            for paper in tqdm(papers[:num_papers], desc="ArXiv papers"):
                try:
                    # Download PDF
                    pdf_filename = f"{paper.entry_id.split('/')[-1]}.pdf"
                    filepath = DATA_RAW_DIR / "arxiv_papers" / pdf_filename

                    if self._download_file(
                        paper.pdf_url, filepath, desc=f"Downloading {pdf_filename}"
                    ):
                        self.manifest["arxiv_papers"].append(
                            {
                                "filename": pdf_filename,
                                "title": paper.title,
                                "authors": [str(author) for author in paper.authors],
                                "arxiv_id": paper.entry_id,
                                "published": str(paper.published),
                                "summary": paper.summary[:200] + "...",
                                "pdf_url": paper.pdf_url,
                                "source": "arxiv",
                                "filepath": str(filepath.relative_to(BASE_DIR)),
                            }
                        )
                        collected += 1
                    else:
                        logger.warning(f"Failed to download {paper.title}")

                    # Rate limiting
                    time.sleep(1)
                except Exception as e:
                    logger.error(f"Error processing paper {paper.title}: {e}")
                    continue

        except Exception as e:
            logger.error(f"Error collecting ArXiv papers: {e}")

        logger.info(f"Collected {collected}/{num_papers} ArXiv papers")
        return collected

    def collect_wikipedia_articles(self, num_articles: int = 30) -> int:
        """Collect Wikipedia articles using Wikipedia API."""
        logger.info(f"Collecting {num_articles} Wikipedia articles...")
        collected = 0

        # Popular Python/AI related topics
        topics = [
            "Python (programming language)",
            "Artificial intelligence",
            "Machine learning",
            "Deep learning",
            "Natural language processing",
            "Neural network",
            "Transformer (machine learning model)",
            "Large language model",
            "Retrieval-augmented generation",
            "Vector database",
            "Embedding (machine learning)",
            "Tokenization (computational linguistics)",
            "API",
            "REST",
            "FastAPI",
            "LangChain",
            "OpenAI",
            "Data structure",
            "Algorithm",
            "Database",
            "SQL",
            "NoSQL",
            "Redis",
            "Elasticsearch",
            "Weaviate",
            "Chroma (database)",
            "Pinecone",
            "Pandas (software)",
            "NumPy",
            "TensorFlow",
            "PyTorch",
            "Scikit-learn",
            "Jupyter Notebook",
            "Git",
            "GitHub",
        ]

        topics_to_collect = topics[:num_articles]

        for topic in tqdm(topics_to_collect, desc="Wikipedia articles"):
            try:
                # Use Wikipedia API
                api_url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + topic.replace(
                    " ", "_"
                )
                response = self.session.get(api_url, timeout=REQUEST_TIMEOUT)
                response.raise_for_status()
                data = response.json()

                # Get full article content
                article_url = f"https://en.wikipedia.org/api/rest_v1/page/html/{topic.replace(' ', '_')}"
                article_response = self.session.get(article_url, timeout=REQUEST_TIMEOUT)
                article_response.raise_for_status()

                # Save as JSON
                filename = topic.replace(" ", "_").replace("(", "").replace(")", "") + ".json"
                filename = "".join(c for c in filename if c.isalnum() or c in ("_", "-", "."))
                filepath = DATA_RAW_DIR / "wikipedia" / filename

                article_data = {
                    "title": data.get("title", topic),
                    "extract": data.get("extract", ""),
                    "content": article_response.text,
                    "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
                }

                with open(filepath, "w", encoding="utf-8") as f:
                    json.dump(article_data, f, indent=2, ensure_ascii=False)

                self.manifest["wikipedia"].append(
                    {
                        "filename": filename,
                        "title": article_data["title"],
                        "url": article_data["url"],
                        "source": "wikipedia",
                        "filepath": str(filepath.relative_to(BASE_DIR)),
                    }
                )
                collected += 1

                # Rate limiting
                time.sleep(0.5)
            except Exception as e:
                logger.warning(f"Failed to collect Wikipedia article '{topic}': {e}")
                continue

        logger.info(f"Collected {collected}/{num_articles} Wikipedia articles")
        return collected

    def collect_github_markdown(self, num_files: int = 25) -> int:
        """Collect markdown files from GitHub repositories."""
        logger.info(f"Collecting {num_files} GitHub markdown files...")
        collected = 0

        # Repository configurations: (owner, repo, paths)
        repos = [
            ("tiangolo", "fastapi", ["README.md", "docs/en/docs/index.md", "docs/en/docs/features.md"]),
            (
                "langchain-ai",
                "langchain",
                [
                    "README.md",
                    "docs/docs/get_started/introduction.md",
                    "docs/docs/get_started/quickstart.md",
                ],
            ),
            ("microsoft", "semantic-kernel", ["README.md"]),
            ("openai", "openai-python", ["README.md"]),
        ]

        files_collected = 0
        target_files = num_files

        for owner, repo, paths in repos:
            if files_collected >= target_files:
                break

            for path in paths:
                if files_collected >= target_files:
                    break

                try:
                    # Get file content from GitHub API
                    api_url = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}"
                    response = self.session.get(api_url, timeout=REQUEST_TIMEOUT)
                    response.raise_for_status()
                    file_data = response.json()

                    if file_data.get("type") != "file":
                        continue

                    # Download file content
                    download_url = file_data["download_url"]
                    filename = f"{owner}_{repo}_{Path(path).name}"
                    filepath = DATA_RAW_DIR / "github_markdown" / filename

                    if self._download_file(
                        download_url, filepath, desc=f"Downloading {filename}"
                    ):
                        self.manifest["github_markdown"].append(
                            {
                                "filename": filename,
                                "repo": f"{owner}/{repo}",
                                "path": path,
                                "url": file_data.get("html_url", ""),
                                "source": "github",
                                "filepath": str(filepath.relative_to(BASE_DIR)),
                            }
                        )
                        collected += 1
                        files_collected += 1

                    # Rate limiting for GitHub API
                    time.sleep(0.5)

                except Exception as e:
                    logger.warning(f"Failed to collect {owner}/{repo}/{path}: {e}")
                    continue

        # Collect more README files from popular repos
        popular_repos = [
            ("pytorch", "pytorch"),
            ("tensorflow", "tensorflow"),
            ("scikit-learn", "scikit-learn"),
            ("pandas-dev", "pandas"),
            ("numpy", "numpy"),
            ("python", "cpython"),
            ("psf", "requests"),
            ("jupyter", "notebook"),
        ]

        for owner, repo in popular_repos:
            if files_collected >= target_files:
                break

            try:
                api_url = f"https://api.github.com/repos/{owner}/{repo}/readme"
                response = self.session.get(api_url, timeout=REQUEST_TIMEOUT)
                response.raise_for_status()
                file_data = response.json()

                download_url = file_data["download_url"]
                filename = f"{owner}_{repo}_README.md"
                filepath = DATA_RAW_DIR / "github_markdown" / filename

                if self._download_file(
                    download_url, filepath, desc=f"Downloading {filename}"
                ):
                    self.manifest["github_markdown"].append(
                        {
                            "filename": filename,
                            "repo": f"{owner}/{repo}",
                            "path": "README.md",
                            "url": file_data.get("html_url", ""),
                            "source": "github",
                            "filepath": str(filepath.relative_to(BASE_DIR)),
                        }
                    )
                    collected += 1
                    files_collected += 1

                time.sleep(0.5)
            except Exception as e:
                logger.warning(f"Failed to collect {owner}/{repo}/README.md: {e}")
                continue

        logger.info(f"Collected {collected} GitHub markdown files")
        return collected

    def save_manifest(self):
        """Save the manifest.json file."""
        # Calculate totals
        self.manifest["metadata"]["total_documents"] = (
            len(self.manifest["python_docs"])
            + len(self.manifest["arxiv_papers"])
            + len(self.manifest["wikipedia"])
            + len(self.manifest["github_markdown"])
        )

        with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
            json.dump(self.manifest, f, indent=2, ensure_ascii=False)

        logger.info(f"Manifest saved to {MANIFEST_PATH}")
        logger.info(f"Total documents collected: {self.manifest['metadata']['total_documents']}")

    def run(self):
        """Run the complete collection process."""
        logger.info("Starting document collection...")
        start_time = time.time()

        try:
            # Collect from all sources
            self.collect_python_docs(num_pages=20)
            self.collect_arxiv_papers(num_papers=30, category="cs.AI")
            self.collect_wikipedia_articles(num_articles=30)
            self.collect_github_markdown(num_files=25)

            # Save manifest
            self.save_manifest()

            elapsed_time = time.time() - start_time
            logger.info(f"Collection completed in {elapsed_time:.2f} seconds")
            logger.info(
                f"Total documents: {self.manifest['metadata']['total_documents']}"
            )

        except KeyboardInterrupt:
            logger.warning("Collection interrupted by user")
            self.save_manifest()
        except Exception as e:
            logger.error(f"Error during collection: {e}", exc_info=True)
            self.save_manifest()
            raise


def main():
    """Main entry point."""
    collector = DocumentCollector()
    collector.run()


if __name__ == "__main__":
    main()
