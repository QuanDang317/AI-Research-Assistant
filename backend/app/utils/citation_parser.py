import re
from typing import List, Dict, Any, Optional, Tuple


class CitationParser:
    """
    Parses and verifies scientific paper citations from LLM generated responses,
    mapping each citation deterministically back to the grounded source chunk.
    """

    GENERIC_STOPWORDS = {
        "the", "and", "for", "with", "from", "using", "based", "deep",
        "learning", "neural", "network", "networks", "model", "models",
        "study", "paper", "analysis", "approach", "method", "methods",
        "system", "systems", "data", "via", "into", "over", "under",
        "towards", "review", "survey",
        # Common short function words
        "a", "an", "as", "at", "by", "in", "is", "it", "of", "on", "or", "to",
    }

    _PAGE_PATTERN = re.compile(r"\b(?:p\.|page|trang)\s*(\d+)\b", re.IGNORECASE)
    _CHUNK_INDEX_PATTERN = re.compile(r"\bchunk\s*(\d+)\b", re.IGNORECASE)
    _BRACKET_PATTERN = re.compile(r"\[([^\[\]]+)\]")
    _CITATION_HINT_PATTERN = re.compile(
        r"(?:,|\b(?:p\.|page|trang)\s*\d+\b|\b(?:paper|chunk|section|sec\.|ref|source|et\s+al\.?)\b|\b(?:19[89]\d|20[0-3]\d)\b)",
        re.IGNORECASE,
    )

    @classmethod
    def _normalize_text(cls, text: str) -> str:
        cleaned = re.sub(r"[^\w\s]", " ", text.lower())
        return re.sub(r"\s+", " ", cleaned).strip()

    @classmethod
    def _significant_tokens(cls, text: str) -> set:
        norm = cls._normalize_text(text)
        return {
            tok for tok in norm.split()
            if tok and tok not in cls.GENERIC_STOPWORDS and len(tok) >= 2
        }

    @classmethod
    def _looks_like_citation(cls, raw_citation: str) -> bool:
        stripped = raw_citation.strip()
        if not stripped:
            return False
        lower = stripped.lower()
        if lower.startswith("http") or lower.startswith("image"):
            return False
        return bool(cls._CITATION_HINT_PATTERN.search(stripped))

    @classmethod
    def extract_citations_detailed(
        cls,
        text: str,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Extracts bracketed citations from text, verifies them against retrieved_chunks,
        and separates verified citations from unresolved citation-like strings.
        Never fabricates or auto-assigns citations when none match.
        """
        verified_citations: List[Dict[str, Any]] = []
        unresolved_citations: List[str] = []
        seen_keys = set()
        seen_unresolved = set()

        for match in cls._BRACKET_PATTERN.finditer(text or ""):
            # Skip markdown links like [label](https://...)
            if match.end() < len(text) and text[match.end()] == "(":
                continue

            raw_citation = match.group(1).strip()
            if not raw_citation:
                continue
            raw_lower = raw_citation.lower()
            if raw_lower.startswith("http") or raw_lower.startswith("image"):
                continue

            matched = cls._match_chunk_to_citation_with_page(raw_citation, retrieved_chunks)
            if matched is not None:
                matched_chunk, explicit_page = matched
                chunk_id = str(matched_chunk.get("id") or matched_chunk.get("chunk_id") or "")
                paper_id = str(matched_chunk.get("paper_id") or "")
                page_start = matched_chunk.get("page_start")
                page_end = matched_chunk.get("page_end")
                section = matched_chunk.get("section")
                resolved_page = explicit_page if explicit_page is not None else page_start

                dedup_key = (paper_id, chunk_id or (resolved_page, section))
                if dedup_key not in seen_keys:
                    seen_keys.add(dedup_key)
                    rerank_score = matched_chunk.get("rerank_score")
                    rrf_score = matched_chunk.get("rrf_score")
                    relevance_score = rerank_score if rerank_score is not None else rrf_score
                    verified_citations.append({
                        "chunk_id": chunk_id,
                        "paper_id": paper_id,
                        "paper_title": matched_chunk.get("paper_title") or "",
                        "section": section,
                        "page": resolved_page,
                        "page_start": page_start,
                        "page_end": page_end,
                        "chunk_text": matched_chunk.get("text", ""),
                        "relevance_score": relevance_score,
                        "verified": True,
                    })
            elif cls._looks_like_citation(raw_citation):
                if raw_citation not in seen_unresolved:
                    seen_unresolved.add(raw_citation)
                    unresolved_citations.append(raw_citation)

        return {
            "verified_citations": verified_citations,
            "unresolved_citations": unresolved_citations,
        }

    @classmethod
    def extract_citations(
        cls,
        text: str,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Backwards-compatible entrypoint returning only verified citations.
        """
        return cls.extract_citations_detailed(text, retrieved_chunks)["verified_citations"]

    @classmethod
    def _match_chunk_to_citation(
        cls,
        raw_citation: str,
        chunks: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        matched = cls._match_chunk_to_citation_with_page(raw_citation, chunks)
        return matched[0] if matched is not None else None

    @classmethod
    def _match_chunk_to_citation_with_page(
        cls,
        raw_citation: str,
        chunks: List[Dict[str, Any]],
    ) -> Optional[Tuple[Dict[str, Any], Optional[int]]]:
        """
        Deterministically matches citation text against retrieved chunks using
        hard page-range validation, normalized title token scoring, section matching,
        and explicit chunk references. Rejects ambiguous or weak matches.
        """
        if not raw_citation or not chunks:
            return None

        cit_lower = raw_citation.lower()
        cit_norm = cls._normalize_text(raw_citation)

        page_match = cls._PAGE_PATTERN.search(raw_citation)
        explicit_page: Optional[int] = int(page_match.group(1)) if page_match else None

        chunk_match = cls._CHUNK_INDEX_PATTERN.search(raw_citation)
        explicit_chunk_num: Optional[int] = int(chunk_match.group(1)) if chunk_match else None

        # Remove explicit page/chunk markers before extracting title-like tokens
        cit_without_markers = cls._PAGE_PATTERN.sub(" ", raw_citation)
        cit_without_markers = cls._CHUNK_INDEX_PATTERN.sub(" ", cit_without_markers)
        cit_sig_tokens = cls._significant_tokens(cit_without_markers)

        scored_candidates: List[Tuple[float, int, Dict[str, Any]]] = []

        for idx, chunk in enumerate(chunks, start=1):
            p_start = chunk.get("page_start")
            p_end = chunk.get("page_end")
            effective_end = p_end if p_end is not None else p_start

            # Hard page range validation when citation specifies a page number
            if explicit_page is not None:
                if p_start is None or effective_end is None or not (p_start <= explicit_page <= effective_end):
                    continue

            title = (chunk.get("paper_title") or "").strip()
            title_norm = cls._normalize_text(title)
            title_sig_tokens = cls._significant_tokens(title)

            exact_title_match = bool(
                title_norm and len(title_norm) >= 4 and (title_norm in cit_norm or title.lower() in cit_lower)
            )
            matched_tokens = title_sig_tokens & cit_sig_tokens
            overlap_ratio = (len(matched_tokens) / len(title_sig_tokens)) if title_sig_tokens else 0.0
            has_distinctive_token = any(len(tok) >= 5 for tok in matched_tokens)
            valid_token_overlap = bool(
                matched_tokens
                and (
                    overlap_ratio >= 0.5
                    or len(matched_tokens) >= 2
                    or (has_distinctive_token and overlap_ratio >= 0.25)
                )
            )

            title_score = 0.0
            if exact_title_match:
                title_score = 10.0 + len(matched_tokens) * 0.5
            elif valid_token_overlap:
                title_score = len(matched_tokens) * 1.5 + overlap_ratio * 4.0

            section = (chunk.get("section") or "").strip()
            sec_norm = cls._normalize_text(section)
            sec_matched = bool(
                sec_norm and len(sec_norm) >= 3 and (sec_norm in cit_norm or section.lower() in cit_lower)
            )
            page_matched = explicit_page is not None

            cid = str(chunk.get("id") or chunk.get("chunk_id") or "").strip().lower()
            chunk_id_matched = bool(cid and len(cid) >= 6 and cid in cit_lower)
            chunk_num_matched = explicit_chunk_num is not None and explicit_chunk_num == idx
            chunk_ref_matched = chunk_id_matched or chunk_num_matched

            # If citation provides non-section title tokens that have zero match with this chunk's title,
            # do not falsely match solely on page/section overlap.
            sec_sig_tokens = cls._significant_tokens(section) if sec_matched else set()
            non_section_cit_tokens = cit_sig_tokens - sec_sig_tokens
            if non_section_cit_tokens and title_score == 0.0 and not chunk_ref_matched:
                continue

            has_anchor = (title_score > 0.0) or chunk_ref_matched or (sec_matched and page_matched)
            if not has_anchor:
                continue

            total_score = (
                title_score
                + (2.0 if sec_matched else 0.0)
                + (4.0 if page_matched else 0.0)
                + (6.0 if chunk_ref_matched else 0.0)
            )
            scored_candidates.append((total_score, idx, chunk))

        if not scored_candidates:
            return None

        scored_candidates.sort(key=lambda item: (-item[0], item[1]))
        best_score, _, best_chunk = scored_candidates[0]

        if best_score < 4.0:
            return None

        # Reject ambiguous near-ties only across different (paper_id, normalized_section);
        # within the same paper & section, deterministically select the top-ranked chunk.
        best_identity = (
            str(best_chunk.get("paper_id") or ""),
            cls._normalize_text(best_chunk.get("section") or ""),
        )
        for score, _, cand_chunk in scored_candidates[1:]:
            if best_score - score >= 0.5:
                break
            cand_identity = (
                str(cand_chunk.get("paper_id") or ""),
                cls._normalize_text(cand_chunk.get("section") or ""),
            )
            if cand_identity != best_identity:
                return None

        return best_chunk, explicit_page
