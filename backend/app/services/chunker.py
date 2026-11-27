import re
from typing import List, Dict, Any, Optional


class SemanticChunker:
    """
    Chunks academic paper sections into semantically cohesive passages
    with metadata, target token sizes (500-1000 tokens / approx 400-750 words),
    configured sliding overlap, and strict max_word_size enforcement.
    """

    def __init__(
        self,
        target_word_size: int = 500,
        overlap_word_size: int = 75,
        max_word_size: Optional[int] = None,
    ):
        if target_word_size <= 0:
            raise ValueError("target_word_size must be positive")
        self.target_word_size = target_word_size
        self.max_word_size = max_word_size if max_word_size is not None else target_word_size
        if self.max_word_size <= 0:
            raise ValueError("max_word_size must be positive")
        self.overlap_word_size = max(0, overlap_word_size)

    def _split_oversized_words(self, words: List[str]) -> List[List[str]]:
        """
        Splits a word list exceeding max_word_size into overlapping windows
        where every window has length <= self.max_word_size.
        """
        if len(words) <= self.max_word_size:
            return [words] if words else []

        effective_overlap = min(self.overlap_word_size, max(0, self.max_word_size - 1))
        step = max(1, self.max_word_size - effective_overlap)
        windows: List[List[str]] = []
        start = 0
        while start < len(words):
            end = min(start + self.max_word_size, len(words))
            windows.append(words[start:end])
            if end >= len(words):
                break
            start += step
        return windows

    def chunk_paper(self, parsed_paper: Dict[str, Any], paper_id: str) -> List[Dict[str, Any]]:
        """
        Takes the output of PDFParser and chunks all sections.
        Guarantees every emitted chunk satisfies len(chunk["text"].split()) <= self.max_word_size.
        Returns a list of chunk dicts ready for embedding and database storage.
        """
        chunks: List[Dict[str, Any]] = []
        chunk_idx = 0

        title = parsed_paper.get("title", "")
        authors = parsed_paper.get("authors", [])
        year = parsed_paper.get("year", None)
        field = parsed_paper.get("field", None)
        sections = parsed_paper.get("sections", [])

        # If no structured sections were identified, treat pages as fallback
        if not sections and "pages" in parsed_paper:
            sections = [
                {
                    "section_title": f"Page {p['page']}",
                    "page_start": p["page"],
                    "page_end": p["page"],
                    "content": p["text"]
                }
                for p in parsed_paper["pages"] if p["text"].strip()
            ]

        pack_limit = min(self.target_word_size, self.max_word_size)

        for sec in sections:
            sec_title = sec.get("section_title", "General")
            sec_content = sec.get("content", "")
            page_start = sec.get("page_start", 1)
            page_end = sec.get("page_end", page_start)

            if not sec_content.strip():
                continue

            # Split section content into paragraphs, then bounded word units
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", sec_content) if p.strip()]
            units: List[List[str]] = []

            for para in paragraphs:
                para_words = para.split()
                if not para_words:
                    continue
                if len(para_words) > pack_limit:
                    sentences = re.split(r"(?<=[.!?])\s+", para)
                    for sent in sentences:
                        sent_words = sent.split()
                        if not sent_words:
                            continue
                        if len(sent_words) > self.max_word_size:
                            units.extend(self._split_oversized_words(sent_words))
                        else:
                            units.append(sent_words)
                else:
                    units.append(para_words)

            current_chunk_words: List[str] = []

            for unit_words in units:
                # unit_words is guaranteed <= self.max_word_size
                if current_chunk_words and len(current_chunk_words) + len(unit_words) > pack_limit:
                    chunk_text = " ".join(current_chunk_words)
                    chunks.append(self._create_chunk_dict(
                        chunk_idx=chunk_idx,
                        paper_id=paper_id,
                        title=title,
                        authors=authors,
                        year=year,
                        field=field,
                        section=sec_title,
                        page_start=page_start,
                        page_end=page_end,
                        text=chunk_text
                    ))
                    chunk_idx += 1

                    # Preserve overlap while strictly respecting max_word_size
                    max_allowed_overlap = max(0, self.max_word_size - len(unit_words))
                    overlap_len = min(self.overlap_word_size, max_allowed_overlap)
                    overlap_tail = current_chunk_words[-overlap_len:] if overlap_len > 0 else []
                    current_chunk_words = overlap_tail + unit_words
                else:
                    current_chunk_words.extend(unit_words)

            # Flush remaining words in section
            if current_chunk_words:
                for window in self._split_oversized_words(current_chunk_words):
                    chunks.append(self._create_chunk_dict(
                        chunk_idx=chunk_idx,
                        paper_id=paper_id,
                        title=title,
                        authors=authors,
                        year=year,
                        field=field,
                        section=sec_title,
                        page_start=page_start,
                        page_end=page_end,
                        text=" ".join(window)
                    ))
                    chunk_idx += 1

        return chunks

    def _create_chunk_dict(
        self,
        chunk_idx: int,
        paper_id: str,
        title: str,
        authors: List[str],
        year: Optional[int],
        section: str,
        page_start: int,
        page_end: int,
        text: str,
        field: Optional[str] = None,
    ) -> Dict[str, Any]:
        estimated_tokens = int(len(text.split()) * 1.3)
        return {
            "chunk_index": chunk_idx,
            "paper_id": paper_id,
            "paper_title": title,
            "authors": authors,
            "year": year,
            "field": field,
            "section": section,
            "page_start": page_start,
            "page_end": page_end,
            "token_count": estimated_tokens,
            "text": text
        }
