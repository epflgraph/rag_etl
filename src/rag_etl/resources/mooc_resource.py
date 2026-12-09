from __future__ import annotations

from dataclasses import dataclass

from rag_etl.resources.base_resource import BaseResource


@dataclass
class MOOCResource(BaseResource):
    source = "mooc"

    chapter: str | None = None
    sequential: str | None = None
    vertical: str | None = None
    tag: str | None = None

    # Kaltura entry backing a MOOC video, parsed from its <source src="...">.
    # Lets video resources from MOOC and Mediaspace present the same handle.
    entry_id: str | None = None

    # Page of the published MOOC a video is shown on, set only when the course
    # is an external MOOC whose students cannot open Mediaspace. Once set, it
    # is the link a video's derived resources carry instead of a Mediaspace
    # one, while url keeps the stream the video is read from
    mooc_page_url: str | None = None
