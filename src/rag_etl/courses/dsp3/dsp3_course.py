from __future__ import annotations

import logging
from rag_etl.courses import BaseCourse
from rag_etl.extractors import BaseExtractor, MOOCExtractor
from rag_etl.transformers import (
    BaseTransformer,
    PDFToMarkdownTransformer,
    SplitPagesTransformer,
    ExtractZipTransformer,
    SplitExercisesTransformer,
    JupyterToMarkdownTransformer,
)

from rag_etl.loaders import BaseLoader, ContentMetadataLoader

import rag_etl.utils.mime_types as mt

from rag_etl.config import CONFIG


class DSP3Course(BaseCourse):
    """
    Course-specific pipeline for DSP3.

    Unlike DSP1 and DSP2, the export of this MOOC holds no videos, so the
    course has no video tag, no video transformer, and no need to link
    videos back into the MOOC.
    """

    course_info = {
        "course_title": "Digital Signal Processing 3: Applications",
        "course_id": "DSP3",
        "academic_course": "2025-2026",
        "semester": 2,
        "admin_info_link": "",
        "coursebook_link": "",
        # The export declares no language, its content is in English
        "course_language": "en",
    }

    tag_metadata = {
        "MOOC_QUIZ": {
            "type": "practice",
            "subtype": "quiz",
            "one_chunk_per_page": False,
            "one_chunk_per_doc": True,
            "pdf_to_markdown": False,
            "split_exercises": False,
            "is_video": False,
            "is_gemini_processed_video": False,
            "processing_method": None,
            "model": None,
        },
    }

    course_path = f"{CONFIG['BASE_PATH']}/{course_info['course_id']}"
    output_path = f"{course_path}/output"

    mooc_base_path = f"{course_path}/mooc"

    mime_types = mt.DEFAULT_MIME_TYPES

    @property
    def pdf_to_markdown_type_subtypes(self) -> list[tuple[str, str]]:
        return [
            (self.tag_metadata[tag].get("type"), self.tag_metadata[tag].get("subtype"))
            for tag in self.tag_metadata
            if self.tag_metadata[tag].get("pdf_to_markdown")
        ]

    @property
    def split_exercises_type_subtypes(self) -> list[tuple[str, str]]:
        return [
            (self.tag_metadata[tag].get("type"), self.tag_metadata[tag].get("subtype"))
            for tag in self.tag_metadata
            if self.tag_metadata[tag].get("split_exercises")
        ]

    @property
    def extractors(self) -> list[BaseExtractor]:
        """Single MOOC extractor."""
        return [
            MOOCExtractor(
                mooc_base_path=self.mooc_base_path,
                tag_metadata=self.tag_metadata,
                mime_types=self.mime_types,
                # Seven chapters, all of them material and no preamble or exam.
                # A week is a chapter, so Modules 3 and 4, each split in two
                # parts, span two weeks each: weeks 1 to 7
                first_week_chapter=1,
                week_count=7,
                language=self.course_info["course_language"],
            ),
        ]

    @property
    def transformers(self) -> list[BaseTransformer]:
        """Documents into Markdown."""
        return [
            ExtractZipTransformer(cache=self.course_code),
            JupyterToMarkdownTransformer(cache=self.course_code),
            PDFToMarkdownTransformer(type_subtypes=self.pdf_to_markdown_type_subtypes, cache=self.course_code),
            SplitPagesTransformer(type_subtypes=self.page_split_type_subtypes, cache=self.course_code),
            SplitExercisesTransformer(type_subtypes=self.split_exercises_type_subtypes, cache=self.course_code),
        ]

    @property
    def loaders(self) -> list[BaseLoader]:
        """Writes output/content and output/metadata."""
        return [ContentMetadataLoader(course_path=self.course_path, course_info=self.course_info)]


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] [%(filename)s:%(lineno)d] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    course = BaseCourse.from_code("DSP3")
    course.run()
