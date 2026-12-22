"""Load -> validate -> clean -> deduplicate -> LlamaIndex Documents."""
import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from llama_index.core import Document
from pypdf import PdfReader

from app.core.config import BASE_DIR
from app.schemas.models import FaqRecord

RAW_DIR = BASE_DIR / "data" / "raw"
DISHTV_JSON = RAW_DIR / "dishtv_knowledge_base.json"
DISHTV_SUPPLEMENT = RAW_DIR / "dishtv_supplement.json"  # added after the 41 provided FAQs
DISHTV_TXT = RAW_DIR / "dishtv_knowledge_base.txt"
TECHCHEFZ_PDF = RAW_DIR / "techchefz_chatbot_content.pdf"
TECHCHEFZ_TXT = BASE_DIR / "data" / "processed" / "techchefz_knowledge_base.txt"
TECHCHEFZ_SOURCE_NAME = "TechChefz Digital __ Chatbot Content.docx.pdf"

# Everything from this heading onwards is a list of unanswered sample questions.
STOP_HEADING = "Questions that can be answered using the above content"

# (line that starts the section in the PDF, section title). Order matters.
SECTIONS = [
    ("About TechChefz Digital", "Company Overview"),
    ("Our Mission, Vision", "Mission, Vision and Values"),
    ("Our History", "Company History"),
    ("Our Core Services", "Core Services and Solutions"),
    ("6. AI & Automation Solutions", "AI and Automation Services"),
    ("7. Adobe Experience Manager", "AEM, Cloud, E-Commerce and UX Design Services"),
    ("TechChefz Digital Solution Accelerators", "Solution Accelerators"),
    ("Our Tech stack", "Technology Stack"),
    ("Our Case Studies", "Case Study: Global Universities"),
    ("2. Housing Finance", "Case Study: Housing Finance and Banking"),
    ("3. Global Automotive", "Case Study: Global Automotive Brand"),
    ("Our Leadership Team", "Leadership Team"),
    ("Global Presence", "Headquarters, Office Locations and Global Presence"),
    ("Careers & Hiring", "Careers and Hiring"),
    ("Contact us", "Contact Information and Social Media"),
    ("Sales & Business Inquiries", "Sales and Business Inquiries"),
]


@dataclass
class LoadResult:
    documents: list[Document]
    files: list[str] = field(default_factory=list)
    pdf_pages: int = 0
    valid_records: int = 0
    duplicates_removed: int = 0


def clean_text(text: str) -> str:
    """Normalise Unicode and whitespace. Numbers, links, ₹ and headings survive."""
    text = unicodedata.normalize("NFC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Co")  # icon glyphs
    text = text.replace(" ", " ").replace("\U0001f30d", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def content_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).casefold().encode("utf-8")).hexdigest()


def _make_document(doc_id: str, text: str, metadata: dict, embed_keys: set[str]) -> Document:
    """Only `embed_keys` are added to the text that gets embedded or sent to the LLM."""
    hidden = [key for key in metadata if key not in embed_keys]
    return Document(
        id_=doc_id, text=text, metadata=metadata,
        excluded_embed_metadata_keys=hidden, excluded_llm_metadata_keys=list(hidden),
    )


def load_dishtv(*paths: Path) -> LoadResult:
    paths = paths or (DISHTV_JSON, DISHTV_SUPPLEMENT)
    records = [(path, FaqRecord.model_validate(row))
               for path in paths for row in json.loads(path.read_text("utf-8"))]
    seen_ids: set[str] = set()
    seen_content: set[str] = set()
    documents, duplicates = [], 0

    for path, record in records:
        question, answer = clean_text(record.question), clean_text(record.answer)
        text = f"Question: {question}\nAnswer: {answer}"
        digest = content_hash(text)
        if digest in seen_content:
            duplicates += 1
            continue
        if record.id in seen_ids:
            raise ValueError(f"Two different records share the id {record.id}")
        seen_ids.add(record.id)
        seen_content.add(digest)
        metadata = {
            "knowledge_base": "dishtv",
            "record_id": record.id,
            "category": record.category,
            "topic": f"DishTV {record.category} help",
            "question": question,
            "answer": answer,
            "source_url": str(record.source_url),
            "source_type": record.source_type,
            "extracted_on": record.extracted_on.isoformat(),
            "requires_live_verification": record.requires_live_verification,
            "source_file": path.name,
        }
        documents.append(_make_document(record.id, text, metadata, {"topic"}))

    return LoadResult(documents, [p.name for p in paths], 0, len(records), duplicates)


def _starts_new_line(line: str) -> bool:
    return bool(re.match(
        r"^(●|○|\d{1,2}\. |\d{4}$|Link:|Email:|Phone|Location:|Industry:|Platform:|"
        r"Technologies Used:|Services Provided:|Overview:|How it works:|Impact:|"
        r"Goals|Challenges:|Solutions:|Business Impact:|\(|https?:|[A-Z][\w.]*: https?:)", line))


def _unwrap(lines: list[str]) -> list[str]:
    """The PDF breaks sentences across lines; join them back together."""
    result: list[str] = []
    previous_raw = ""
    for line in lines:
        wrapped = (
            result and len(previous_raw) >= 70 and not _starts_new_line(line)
            and not previous_raw.endswith((".", ":", "!", "?"))
        )
        if wrapped:
            result[-1] += " " + line
        else:
            result.append(line)
        previous_raw = line
    return result


def extract_techchefz(pdf_path: Path = TECHCHEFZ_PDF) -> tuple[list[dict], int, int]:
    """Read every page and split the content into titled sections with page numbers."""
    pages = PdfReader(pdf_path).pages
    tagged: list[tuple[int, str]] = []
    stopped = False
    for number, page in enumerate(pages, start=1):
        text = page.extract_text() or ""
        # Icon bullets in the sales-process list become normal dashes.
        text = re.sub(r"(?m)^\s*[-\U000f0000-\U0010fffd]+\s*(?=\w.* – )", "- ", text)
        # Two addresses are run together in the PDF layout.
        text = text.replace("+91 7428835009 India New Delhi", "+91 7428835009\nIndia New Delhi")
        for line in clean_text(text).splitlines():
            stopped = stopped or line.startswith(STOP_HEADING)
            if not stopped:
                tagged.append((number, line))

    starts, position = [], 0
    for marker, title in SECTIONS:
        index = next((i for i in range(position, len(tagged))
                      if tagged[i][1].startswith(marker)), None)
        if index is None:
            raise ValueError(f"Section '{marker}' not found. Has the PDF changed?")
        starts.append((index, title))
        position = index + 1
    if starts[0][0] != 0:
        raise ValueError("Text before the first section would be lost.")

    sections, seen, duplicates = [], set(), 0
    for number, (start, title) in enumerate(starts):
        end = starts[number + 1][0] if number + 1 < len(starts) else len(tagged)
        body = []
        for line in _unwrap([line for _, line in tagged[start:end]]):
            # Only long paragraphs are deduplicated: short labels such as
            # "Platform: Web, Responsive" repeat legitimately in each case study.
            if len(line) >= 80:
                digest = content_hash(line)
                if digest in seen:
                    duplicates += 1
                    continue
                seen.add(digest)
            body.append(line)
        sections.append({
            "title": title,
            "page_start": tagged[start][0],
            "page_end": tagged[end - 1][0],
            "text": "\n".join(body),
        })
    return sections, len(pages), duplicates


def write_techchefz_txt(sections: list[dict], path: Path = TECHCHEFZ_TXT) -> None:
    blocks = [
        f"=== SECTION: {s['title']} | PAGES: {s['page_start']}-{s['page_end']} | "
        f"SOURCE: {TECHCHEFZ_SOURCE_NAME} ===\n{s['text']}"
        for s in sections
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def load_techchefz_txt(path: Path = TECHCHEFZ_TXT) -> list[Document]:
    pattern = re.compile(r"^=== SECTION: (.+?) \| PAGES: (\d+)-(\d+) \| SOURCE: (.+?) ===$", re.M)
    parts = pattern.split(path.read_text("utf-8"))[1:]
    documents = []
    for title, first, last, source, body in zip(*(parts[i::5] for i in range(5))):
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        metadata = {
            "knowledge_base": "techchefz",
            "section": f"TechChefz Digital - {title}",
            "page_start": int(first),
            "page_end": int(last),
            "source_file": source,
        }
        documents.append(
            _make_document(f"techchefz-{slug}", body.strip(), metadata, {"section"}))
    return documents


def load_techchefz(pdf_path: Path = TECHCHEFZ_PDF, txt_path: Path = TECHCHEFZ_TXT) -> LoadResult:
    sections, page_count, duplicates = extract_techchefz(pdf_path)
    write_techchefz_txt(sections, txt_path)
    return LoadResult(load_techchefz_txt(txt_path), [pdf_path.name, txt_path.name],
                      page_count, 0, duplicates)


LOADERS = {"dishtv": load_dishtv, "techchefz": load_techchefz}
