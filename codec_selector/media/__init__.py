"""Media indexing and conservative decode-alignment primitives."""

from .packet_rap_index import (
    CandidateSpan,
    PacketRAPIndex,
    load_or_build_packet_rap_index,
)
from .cv_reader_segment import (
    ConservativeSegmentUnavailable,
    CvReaderSegmentBatch,
    decode_h264_cv_reader_segments,
)
from .cv_reader_production import (
    CvReaderProductionBatch,
    cv_reader_fast_build_id,
    decode_h264_cv_reader_production,
    h264_cv_reader_capabilities,
    hevc_cv_reader_capabilities,
)
from .target_alignment import (
    TargetAlignmentIndex,
    TargetAlignmentSet,
    load_or_build_target_alignments,
)
from codec_selector.contracts import FrameRef
from .sparse_decode import (
    DecodePlan,
    DecodeSpan,
    PixelBatch,
    decode_h264_pixels,
    plan_h264_decode,
)

__all__ = [
    "FrameRef",
    "ConservativeSegmentUnavailable",
    "CvReaderProductionBatch",
    "CvReaderSegmentBatch",
    "CandidateSpan",
    "DecodePlan",
    "DecodeSpan",
    "PacketRAPIndex",
    "PixelBatch",
    "TargetAlignmentIndex",
    "TargetAlignmentSet",
    "load_or_build_packet_rap_index",
    "load_or_build_target_alignments",
    "decode_h264_pixels",
    "decode_h264_cv_reader_production",
    "decode_h264_cv_reader_segments",
    "cv_reader_fast_build_id",
    "h264_cv_reader_capabilities",
    "hevc_cv_reader_capabilities",
    "plan_h264_decode",
]
