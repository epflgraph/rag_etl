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
    VideoToFramesTransformer,
    ImageToMarkdownTransformer,
    MergeSlideTranscriptTransformer,
)

from rag_etl.loaders import BaseLoader, ContentMetadataLoader

import rag_etl.utils.mime_types as mt

from rag_etl.config import CONFIG


class DSP1Course(BaseCourse):
    """
    Course-specific pipeline for DSP1.
    """

    course_info = {
        "course_title": "Digital Signal Processing 1: Basic Concepts and Algorithms",
        "course_id": "DSP1",
        "academic_course": "2025-2026",
        "semester": 2,
        "admin_info_link": "",
        "coursebook_link": "",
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
        "EXERCISES": {
            "type": "practice",
            "subtype": "exercise",
            "one_chunk_per_page": False,
            "one_chunk_per_doc": True,
            "pdf_to_markdown": True,
            "split_exercises": True,
            "is_video": False,
            "is_gemini_processed_video": False,
            "processing_method": None,
            "model": None,
        },
        "EXERCISES_SOLUTIONS": {
            "type": "practice",
            "subtype": "exercise",
            "one_chunk_per_page": False,
            "one_chunk_per_doc": True,
            "pdf_to_markdown": True,
            "split_exercises": True,
            "is_video": False,
            "is_gemini_processed_video": False,
            "processing_method": None,
            "model": None,
            "is_solution": True,
        },
        "MOOC_VIDEO": {
            "type": "theory",
            "subtype": "video_lecture",
            "one_chunk_per_page": False,
            "one_chunk_per_doc": True,
            "pdf_to_markdown": False,
            "split_exercises": False,
            "is_video": True,
            "is_gemini_processed_video": False,
            "processing_method": None,
            "model": None,
        },
    }

    course_path = f"{CONFIG['BASE_PATH']}/{course_info['course_id']}"
    output_path = f"{course_path}/output"

    mooc_base_path = f"{course_path}/mooc"

    # Address of the published MOOC, as in
    # "https://courseware.epfl.ch/learning/course/course-v1:<ORG>+<COURSE>+<RUN>/home".

    mooc_course_url = "https://courseware.epfl.ch/learning/course/course-v1:EPFL+DSP1+01/home"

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
                mime_types=(self.mime_types + [mt.MP4, mt.JSON]),
                # Six chapters: a preamble, Modules 1.1 to 1.4 as weeks 1 to 4,
                # and a final exam, which belongs to no week
                first_week_chapter=2,
                week_count=4,
                language=self.course_info["course_language"],
                course_url=self.mooc_course_url,
                external_mooc_only=True,
            ),
        ]

    @property
    def transformers(self) -> list[BaseTransformer]:
        """Documents into Markdown, then videos into one Markdown slide each with its transcript."""
        return [
            ExtractZipTransformer(cache=self.course_code),
            JupyterToMarkdownTransformer(cache=self.course_code),
            PDFToMarkdownTransformer(type_subtypes=self.pdf_to_markdown_type_subtypes, cache=self.course_code),
            SplitPagesTransformer(type_subtypes=self.page_split_type_subtypes, cache=self.course_code),
            SplitExercisesTransformer(type_subtypes=self.split_exercises_type_subtypes, cache=self.course_code),
            # Slide changes from GraphAI, one frame per slide cut with ffmpeg
            VideoToFramesTransformer(
                cache=self.course_code,
                language=self.course_info["course_language"],
            ),
            # Each frame read by the RCP vision model
            ImageToMarkdownTransformer(cache=self.course_code),
            # The subtitles spoken over each slide appended to it
            MergeSlideTranscriptTransformer(cache=self.course_code),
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

    course = BaseCourse.from_code("DSP1")
    course.run()
