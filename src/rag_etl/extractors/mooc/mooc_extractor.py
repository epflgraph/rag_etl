from pathlib import Path

from rag_etl.resources import MOOCResource
from rag_etl.extractors import BaseExtractor

import rag_etl.utils.mime_types as mt
from rag_etl.extractors.mooc.course_parser import CourseParser
from rag_etl.extractors.mooc.utils import (
    UntaggedDocuments,
    asset_base_url_from_course_url,
    unit_base_url_from_course_url,
)


class MOOCExtractor(BaseExtractor):
    """
    Extractor for retrieving course materials from an exported MOOC.
    """

    def __init__(
        self,
        mooc_base_path: str,
        tag_metadata: dict | None = None,
        mime_types: list[str] | None = None,
        language: str | None = None,
        include_untagged_documents: bool = False,
        theory_tag: str | None = None,
        theory_slides_tag: str | None = None,
        untagged_extensions: tuple[str, ...] = (".pdf", ".txt", ".zip"),
        course_url: str | None = None,
        first_week_chapter: int | None = None,
        week_count: int | None = None,
        external_mooc_only: bool = False,
    ) -> None:
        # Both tags are needed to file an untagged document, so a course that
        # asks for them without saying where they go is refused here rather
        # than silently indexing everything as one kind
        if include_untagged_documents and not (theory_tag and theory_slides_tag):
            raise ValueError("include_untagged_documents needs both theory_tag and theory_slides_tag")

        self.untagged_documents = UntaggedDocuments(
            include=include_untagged_documents,
            theory_tag=theory_tag,
            theory_slides_tag=theory_slides_tag,
            extensions=untagged_extensions,
        )

        # An export does not always reveal where its files are published. The
        # address of the course does, since its files live on the same host
        # under the same key, so that is what a course states
        if course_url:
            self.asset_base_url = asset_base_url_from_course_url(course_url)
        else:
            self.asset_base_url = None

        # Students of an external MOOC reach its videos through the MOOC
        # alone, so a video links to the unit that holds it rather than to
        # Mediaspace. Building that link needs the published course key, which
        # only the course address gives, so a course asking for it without
        # stating that address is refused here
        if external_mooc_only:
            if not course_url:
                raise ValueError("external_mooc_only needs course_url to link videos to their MOOC unit")
            self.unit_base_url = unit_base_url_from_course_url(course_url)
            if not self.unit_base_url:
                raise ValueError(f"external_mooc_only needs a course key in course_url, got '{course_url}'")
        else:
            self.unit_base_url = None

        # Which chapter opens week one, and how many weeks follow it. The
        # chapters before and after those carry no week
        self.first_week_chapter = first_week_chapter
        self.week_count = week_count

        self.mooc_base_path = mooc_base_path
        self.tag_metadata = tag_metadata
        # Selects which of the subtitle tracks shipped with the export is kept
        # for each video. Accepts a name ("French") or a code ("fr").
        self.language = language
        if mime_types is None:
            self.mime_types = mt.DEFAULT_MIME_TYPES
        else:
            self.mime_types = mime_types

    def extract(self) -> list[MOOCResource]:
        """
        Extract resources for this MOOC.
        """

        course_parser = CourseParser()
        return course_parser.parse(
            course_path=self.mooc_base_path,
            tag_metadata=self.tag_metadata,
            language=self.language,
            untagged_documents=self.untagged_documents,
            asset_base_url=self.asset_base_url,
            unit_base_url=self.unit_base_url,
            first_week_chapter=self.first_week_chapter,
            week_count=self.week_count,
        )
