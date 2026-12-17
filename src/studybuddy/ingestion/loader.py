from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document


SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


@dataclass
class IngestionIssue:
    path: str
    message: str


@dataclass
class IngestionReport:
    documents: list[Document] = field(default_factory=list)
    issues: list[IngestionIssue] = field(default_factory=list)


def normalize_text(text: str) -> str:
    """Perform conservative text normalization."""
    return text.replace("\x00", "").replace("\r\n", "\n").strip()


def make_document_id(
    relative_path: str,
    checksum: str,
    page_number: int | None = None,
) -> str:
    """Create a deterministic identifier for a document or PDF page."""
    identity = f"{relative_path}:{checksum}:{page_number}"
    return sha256(identity.encode("utf-8")).hexdigest()


def load_documents(data_dir: str | Path) -> IngestionReport:
    """
    Load supported files into LangChain Documents.

    PDFs produce one Document per non-empty page.
    Markdown and TXT files produce one Document per non-empty file.

    File-level errors are collected rather than stopping the entire run.
    """
    root = Path(data_dir).resolve()

    if not root.exists():
        raise FileNotFoundError(f"Data directory does not exist: {root}")

    if not root.is_dir():
        raise NotADirectoryError(f"Expected a directory: {root}")

    report = IngestionReport()

    files = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for path in files:
        relative_path = path.relative_to(root).as_posix()

        try:
            raw_bytes = path.read_bytes()
            checksum = sha256(raw_bytes).hexdigest()
            extension = path.suffix.lower().lstrip(".")

            base_metadata = {
                "source": relative_path,
                "file_name": path.name,
                "file_type": extension,
                "checksum": checksum,
            }

            if extension == "pdf":
                reader = PdfReader(BytesIO(raw_bytes))

                for page_index, page in enumerate(reader.pages):
                    text = normalize_text(page.extract_text() or "")

                    if not text:
                        report.issues.append(
                            IngestionIssue(
                                path=f"{relative_path}#page={page_index + 1}",
                                message="Skipped empty or non-extractable PDF page",
                            )
                        )
                        continue

                    page_number = page_index + 1

                    metadata = {
                        **base_metadata,
                        "page_number": page_number,
                        "document_id": make_document_id(
                            relative_path, checksum, page_number
                        ),
                    }

                    report.documents.append(
                        Document(page_content=text, metadata=metadata)
                    )

            else:
                text = raw_bytes.decode("utf-8-sig")
                text = normalize_text(text)

                if not text:
                    report.issues.append(
                        IngestionIssue(
                            path=relative_path,
                            message="Skipped empty document",
                        )
                    )
                    continue

                metadata = {
                    **base_metadata,
                    "document_id": make_document_id(
                        relative_path, checksum
                    ),
                }

                report.documents.append(
                    Document(page_content=text, metadata=metadata)
                )

        except Exception as exc:
            report.issues.append(
                IngestionIssue(
                    path=relative_path,
                    message=f"{type(exc).__name__}: {exc}",
                )
            )

    return report
