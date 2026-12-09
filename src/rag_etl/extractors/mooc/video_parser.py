from lxml.etree import _Element
from pathlib import Path

import json
import logging

from rag_etl.resources.mooc_resource import MOOCResource
from rag_etl.extractors.mooc.utils import load_root_elem_from_mooc_xml
from rag_etl.utils.kaltura import extract_entry_id_from_url
import rag_etl.utils.mime_types as mt

logger = logging.getLogger(__name__)


class VideoParser:
    """
    Video Parser for MOOCs.
    """

    def find_transcript(self, root_video: _Element, course_path: str, language: str | None) -> str | None:
        """
        Return the path of the video's subtitle file in the MOOC export.

        The video descriptor names its transcripts as a JSON map of language
        code to file name, e.g. {"en": "<uuid>-en.srt", "fr": "<uuid>-fr.srt"},
        and the files themselves live in the export's static folder.
        """

        raw = root_video.get("transcripts")
        if not raw:
            return None

        try:
            transcripts = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning(f"Could not parse transcripts attribute: '{raw}'")
            return None

        if not transcripts:
            return None

        file_name = transcripts.get(language)

        if not file_name:
            logger.debug(f"No {language} transcript among {sorted(transcripts)}, skipping subtitles for this video")
            return None

        transcript_path = Path(course_path) / "static" / file_name
        if not transcript_path.exists():
            logger.warning(f"Transcript {transcript_path} named by the descriptor does not exist")
            return None

        return str(transcript_path)

    def parse(
        self,
        course_path: str,
        elem_vertical: _Element,
        vertical_display_name: str,
        tag_metadata: dict,
        language: str | None = None,
        week: int | None = None,
        mooc_page_url: str | None = None,
    ) -> MOOCResource | None:
        """Parse a MOOC video"""

        video_url_name = elem_vertical.get("url_name")

        video_filename = video_url_name + ".xml"
        video_xml_path = Path(course_path) / "video" / video_filename

        root_video = load_root_elem_from_mooc_xml(video_xml_path)
        if root_video is None:
            return None

        try:
            video_title = root_video.get("display_name")
        except Exception:
            video_title = ""

        # Only videos hosted on SWITCH/Kaltura are processed: the slides are cut
        # from the Kaltura entry, so a video without one (YouTube, an edX-hosted
        # file) has nothing to feed the video chain and is skipped here.
        # A descriptor may list several sources, so the first that names an
        # entry wins rather than whichever happens to come last
        video_url = ""
        entry_id = None
        for elem in root_video:
            if elem.tag != "source":
                continue
            source_url = elem.get("src", "")
            entry_id = extract_entry_id_from_url(source_url)
            if entry_id:
                video_url = source_url
                break

        if not entry_id:
            logger.warning(f"Skipping video '{video_title}' ({video_url_name}): no SWITCH/Kaltura source")
            return None

        srt_path = self.find_transcript(root_video, course_path, language)

        tag_name = "MOOC_VIDEO"
        tag_dict = tag_metadata.get(tag_name)

        # Unlike quizzes, videos are never optional: a course running the video
        # chain without this tag would silently produce nothing, so it is told
        # what is missing instead
        if tag_dict is None:
            raise ValueError(f"The course declares no {tag_name} tag, so its MOOC videos cannot be classified")

        mooc_resource_title = vertical_display_name + " - " + video_title

        # The week is inherited by every slide cut from this video, while the
        # numbering itself is not: a slide is identified by its timestamp.
        # url stays the stream the video is read from; the page students are
        # sent to travels apart in mooc_page_url
        return MOOCResource(
            source="mooc",
            title=mooc_resource_title,
            url=video_url,
            mooc_page_url=mooc_page_url,
            path=str(video_xml_path),
            mime_type=mt.MP4,
            is_video=True,
            is_gemini_processed_video=tag_dict.get("is_gemini_processed_video", False),
            srt_path=srt_path,
            week=week,
            entry_id=entry_id,
            tag=tag_name,
            type=tag_dict.get("type"),
            subtype=tag_dict.get("subtype"),
            processing_method=tag_dict.get("processing_method"),
            model=tag_dict.get("model"),
            vertical=vertical_display_name,
        )
