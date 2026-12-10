"""Cacheable H.264 packet and random-access-point sidecar index."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple


PACKET_RAP_SCHEMA_VERSION = 1
_FINGERPRINT_SAMPLE_BYTES = 64 * 1024


@dataclass(frozen=True)
class CandidateSpan:
    """One packet span beginning at a key/RAP candidate."""

    candidate_gop_id: int
    start_packet: int
    end_packet: int
    random_access_type: str


@dataclass(frozen=True)
class PacketRAPIndex:
    """Lightweight packet metadata; not an exact frame dependency graph."""

    schema_version: int
    source_fingerprint: str
    source_size: int
    source_mtime_ns: int
    video_stream_ordinal: int
    stream_index: int
    codec_name: str
    time_base_num: int
    time_base_den: int
    ffprobe_build_id: str
    nal_length_size: int
    packet_ordinal: Tuple[int, ...]
    packet_pts: Tuple[Optional[int], ...]
    packet_dts: Tuple[Optional[int], ...]
    packet_duration: Tuple[Optional[int], ...]
    packet_pos: Tuple[Optional[int], ...]
    packet_size: Tuple[Optional[int], ...]
    key_flag: Tuple[bool, ...]
    random_access_type: Tuple[str, ...]
    candidate_gop_id: Tuple[int, ...]
    candidate_span_start_packet: Tuple[int, ...]
    candidate_span_end_packet: Tuple[int, ...]

    def validate(self) -> None:
        if int(self.schema_version) != PACKET_RAP_SCHEMA_VERSION:
            raise ValueError(f"unsupported PacketRAPIndex schema: {self.schema_version}")
        if self.codec_name != "h264":
            raise ValueError(f"PacketRAPIndex v1 only supports H.264, got {self.codec_name!r}")
        if self.time_base_den <= 0:
            raise ValueError("PacketRAPIndex time base denominator must be positive")
        if self.video_stream_ordinal < 0 or self.stream_index < 0:
            raise ValueError("PacketRAPIndex stream identifiers must be non-negative")
        columns: Sequence[Sequence[Any]] = (
            self.packet_ordinal,
            self.packet_pts,
            self.packet_dts,
            self.packet_duration,
            self.packet_pos,
            self.packet_size,
            self.key_flag,
            self.random_access_type,
            self.candidate_gop_id,
            self.candidate_span_start_packet,
            self.candidate_span_end_packet,
        )
        lengths = {len(column) for column in columns}
        if len(lengths) != 1 or not lengths or next(iter(lengths)) <= 0:
            raise ValueError(f"PacketRAPIndex column length mismatch: {sorted(lengths)}")
        count = len(self.packet_ordinal)
        if self.packet_ordinal != tuple(range(count)):
            raise ValueError("PacketRAPIndex packet ordinals must be dense and ordered")
        for ordinal, (start, end, gop_id) in enumerate(zip(
            self.candidate_span_start_packet,
            self.candidate_span_end_packet,
            self.candidate_gop_id,
        )):
            if not (0 <= int(start) <= ordinal <= int(end) < count):
                raise ValueError(f"invalid candidate span for packet {ordinal}: {start}..{end}")
            if int(gop_id) < 0:
                raise ValueError(f"invalid candidate GOP id for packet {ordinal}: {gop_id}")
        for access_type in self.random_access_type:
            if access_type not in {"none", "idr", "candidate", "unknown"}:
                raise ValueError(f"invalid H.264 random access type: {access_type!r}")

    @property
    def packet_count(self) -> int:
        return len(self.packet_ordinal)

    @property
    def time_base(self) -> Fraction:
        return Fraction(int(self.time_base_num), int(self.time_base_den))

    def candidate_spans(self) -> Tuple[CandidateSpan, ...]:
        spans = []
        seen = set()
        for ordinal, gop_id in enumerate(self.candidate_gop_id):
            if int(gop_id) in seen:
                continue
            seen.add(int(gop_id))
            start = int(self.candidate_span_start_packet[ordinal])
            spans.append(CandidateSpan(
                candidate_gop_id=int(gop_id),
                start_packet=start,
                end_packet=int(self.candidate_span_end_packet[ordinal]),
                random_access_type=str(self.random_access_type[start]),
            ))
        return tuple(spans)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PacketRAPIndex":
        tuple_fields = {
            "packet_ordinal",
            "packet_pts",
            "packet_dts",
            "packet_duration",
            "packet_pos",
            "packet_size",
            "key_flag",
            "random_access_type",
            "candidate_gop_id",
            "candidate_span_start_packet",
            "candidate_span_end_packet",
        }
        values = dict(payload)
        for name in tuple_fields:
            values[name] = tuple(values.get(name, ()))
        index = cls(**values)
        index.validate()
        return index


def _optional_int(value: Any) -> Optional[int]:
    if value is None or str(value).strip().upper() in {"", "N/A"}:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _run_json(command: Sequence[str]) -> Dict[str, Any]:
    proc = subprocess.run(
        list(command),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"command failed: {' '.join(command)}")
    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid ffprobe JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("ffprobe JSON root must be an object")
    return payload


def ffprobe_build_id(ffprobe_bin: str = "ffprobe") -> str:
    proc = subprocess.run(
        [str(ffprobe_bin), "-version"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "ffprobe -version failed")
    version_output = proc.stdout.strip()
    first_line = (version_output.splitlines() or [""])[0].strip()
    digest = hashlib.sha256(version_output.encode("utf-8")).hexdigest()
    return f"{first_line} [version-output-sha256={digest}]"


def source_fingerprint(video_path: Path) -> Tuple[str, int, int]:
    """Return a fast sampled fingerprint suitable for warm-cache validation."""

    path = Path(video_path)
    stat = path.stat()
    size = int(stat.st_size)
    offsets = [0]
    if size > _FINGERPRINT_SAMPLE_BYTES:
        offsets.append(max(0, (size // 2) - (_FINGERPRINT_SAMPLE_BYTES // 2)))
        offsets.append(max(0, size - _FINGERPRINT_SAMPLE_BYTES))
    digest = hashlib.sha256()
    digest.update(f"sampled-v1:{size}:{int(stat.st_mtime_ns)}".encode("utf-8"))
    with path.open("rb") as handle:
        for offset in dict.fromkeys(offsets):
            handle.seek(int(offset))
            chunk = handle.read(_FINGERPRINT_SAMPLE_BYTES)
            digest.update(int(offset).to_bytes(8, "big", signed=False))
            digest.update(chunk)
    return f"sampled-v1:{digest.hexdigest()}", size, int(stat.st_mtime_ns)


def _parse_time_base(value: Any) -> Tuple[int, int]:
    try:
        fraction = Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"invalid video time base: {value!r}") from exc
    if fraction.denominator <= 0:
        raise ValueError(f"invalid video time base: {value!r}")
    return int(fraction.numerator), int(fraction.denominator)


def _annex_b_nal_types(data: bytes) -> Tuple[int, ...]:
    starts = []
    i = 0
    while i + 3 <= len(data):
        if data[i:i + 3] == b"\x00\x00\x01":
            starts.append(i + 3)
            i += 3
        elif i + 4 <= len(data) and data[i:i + 4] == b"\x00\x00\x00\x01":
            starts.append(i + 4)
            i += 4
        else:
            i += 1
    return tuple(int(data[start] & 0x1F) for start in starts if start < len(data))


def _length_prefixed_nal_types(data: bytes, length_size: int) -> Tuple[int, ...]:
    types = []
    offset = 0
    size_bytes = int(length_size)
    if size_bytes not in {1, 2, 3, 4}:
        return ()
    while offset + size_bytes <= len(data):
        nal_size = int.from_bytes(data[offset:offset + size_bytes], "big", signed=False)
        offset += size_bytes
        if nal_size <= 0 or offset + nal_size > len(data):
            return ()
        types.append(int(data[offset] & 0x1F))
        offset += nal_size
    return tuple(types) if offset == len(data) else ()


def _h264_nal_types(data: bytes, length_size: int) -> Tuple[int, ...]:
    annex_b = _annex_b_nal_types(data)
    if annex_b:
        return annex_b
    candidates: Iterable[int] = dict.fromkeys((int(length_size), 4, 2, 1))
    for size_bytes in candidates:
        parsed = _length_prefixed_nal_types(data, int(size_bytes))
        if parsed:
            return parsed
    return ()


def _classify_key_packets(
    video_path: Path,
    packet_pos: Sequence[Optional[int]],
    packet_size: Sequence[Optional[int]],
    key_flags: Sequence[bool],
    nal_length_size: int,
) -> Tuple[str, ...]:
    access_types = ["none"] * len(key_flags)
    with Path(video_path).open("rb") as handle:
        for ordinal, is_key in enumerate(key_flags):
            if not bool(is_key):
                continue
            pos = packet_pos[ordinal]
            size = packet_size[ordinal]
            if pos is None or size is None or int(pos) < 0 or int(size) <= 0:
                access_types[ordinal] = "candidate"
                continue
            handle.seek(int(pos))
            data = handle.read(int(size))
            nal_types = _h264_nal_types(data, int(nal_length_size))
            access_types[ordinal] = "idr" if 5 in nal_types else "candidate"
    return tuple(access_types)


def _candidate_columns(
    key_flags: Sequence[bool],
    access_types: Sequence[str],
) -> Tuple[Tuple[str, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    packet_count = len(key_flags)
    starts = [index for index, value in enumerate(key_flags) if bool(value)]
    synthetic_stream_start = not starts or starts[0] != 0
    if synthetic_stream_start:
        starts.insert(0, 0)
    normalized_access = list(access_types)
    if synthetic_stream_start and normalized_access[0] == "none":
        normalized_access[0] = "unknown"

    gop_ids = [0] * packet_count
    span_starts = [0] * packet_count
    span_ends = [packet_count - 1] * packet_count
    for gop_id, start in enumerate(starts):
        end = int(starts[gop_id + 1] - 1) if gop_id + 1 < len(starts) else packet_count - 1
        for ordinal in range(int(start), int(end) + 1):
            gop_ids[ordinal] = int(gop_id)
            span_starts[ordinal] = int(start)
            span_ends[ordinal] = int(end)
    return tuple(normalized_access), tuple(gop_ids), tuple(span_starts), tuple(span_ends)


def build_packet_rap_index(
    video_path: Path,
    video_stream_ordinal: int = 0,
    ffprobe_bin: str = "ffprobe",
) -> PacketRAPIndex:
    path = Path(video_path)
    fingerprint, size, mtime_ns = source_fingerprint(path)
    build_id = ffprobe_build_id(ffprobe_bin)
    stream_payload = _run_json([
        str(ffprobe_bin), "-v", "error", "-select_streams", f"v:{int(video_stream_ordinal)}",
        "-show_entries", "stream=index,codec_name,time_base,nal_length_size",
        "-show_streams", "-of", "json", str(path),
    ])
    streams = stream_payload.get("streams")
    if not isinstance(streams, list) or not streams or not isinstance(streams[0], dict):
        raise ValueError(f"video stream {video_stream_ordinal} not found: {path}")
    stream = streams[0]
    codec_name = str(stream.get("codec_name", "")).lower().strip()
    if codec_name != "h264":
        raise ValueError(f"PacketRAPIndex v1 only supports H.264, got {codec_name or 'unknown'}")
    time_base_num, time_base_den = _parse_time_base(stream.get("time_base"))
    nal_length_size = int(_optional_int(stream.get("nal_length_size")) or 4)

    packet_payload = _run_json([
        str(ffprobe_bin), "-v", "error", "-select_streams", f"v:{int(video_stream_ordinal)}",
        "-show_entries", "packet=pts,dts,duration,pos,size,flags",
        "-show_packets", "-of", "json", str(path),
    ])
    raw_packets = packet_payload.get("packets")
    if not isinstance(raw_packets, list) or not raw_packets:
        raise ValueError(f"no video packets found: {path}")
    packets = [packet for packet in raw_packets if isinstance(packet, dict)]
    packet_pts = tuple(_optional_int(packet.get("pts")) for packet in packets)
    packet_dts = tuple(_optional_int(packet.get("dts")) for packet in packets)
    packet_duration = tuple(_optional_int(packet.get("duration")) for packet in packets)
    packet_pos = tuple(_optional_int(packet.get("pos")) for packet in packets)
    packet_size = tuple(_optional_int(packet.get("size")) for packet in packets)
    key_flags = tuple("K" in str(packet.get("flags", "")) for packet in packets)
    access_types = _classify_key_packets(
        path,
        packet_pos=packet_pos,
        packet_size=packet_size,
        key_flags=key_flags,
        nal_length_size=nal_length_size,
    )
    access_types, gop_ids, span_starts, span_ends = _candidate_columns(key_flags, access_types)
    index = PacketRAPIndex(
        schema_version=PACKET_RAP_SCHEMA_VERSION,
        source_fingerprint=fingerprint,
        source_size=size,
        source_mtime_ns=mtime_ns,
        video_stream_ordinal=int(video_stream_ordinal),
        stream_index=int(stream.get("index", video_stream_ordinal)),
        codec_name=codec_name,
        time_base_num=time_base_num,
        time_base_den=time_base_den,
        ffprobe_build_id=build_id,
        nal_length_size=nal_length_size,
        packet_ordinal=tuple(range(len(packets))),
        packet_pts=packet_pts,
        packet_dts=packet_dts,
        packet_duration=packet_duration,
        packet_pos=packet_pos,
        packet_size=packet_size,
        key_flag=key_flags,
        random_access_type=access_types,
        candidate_gop_id=gop_ids,
        candidate_span_start_packet=span_starts,
        candidate_span_end_packet=span_ends,
    )
    index.validate()
    return index


def _cache_path(
    cache_dir: Path,
    video_path: Path,
    source_fingerprint_value: str,
    video_stream_ordinal: int,
    build_id: str,
) -> Path:
    key = json.dumps({
        "schema": PACKET_RAP_SCHEMA_VERSION,
        "source": source_fingerprint_value,
        "video_stream_ordinal": int(video_stream_ordinal),
        "ffprobe": build_id,
    }, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    stem = "".join(character if character.isalnum() or character in "-_" else "_" for character in video_path.stem)
    return Path(cache_dir) / f"{stem}.packet_rap_v{PACKET_RAP_SCHEMA_VERSION}.{digest}.json.gz"


def _write_gzip_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8") as output:
            json.dump(payload, output, sort_keys=True, separators=(",", ":"))
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_gzip_json(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("PacketRAP sidecar root must be an object")
    return payload


def load_or_build_packet_rap_index(
    video_path: Path,
    cache_dir: Path,
    video_stream_ordinal: int = 0,
    ffprobe_bin: str = "ffprobe",
) -> Tuple[PacketRAPIndex, Dict[str, Any]]:
    """Load a validated sidecar or rebuild it atomically inside cache_dir."""

    started = time.perf_counter()
    path = Path(video_path)
    fingerprint, size, mtime_ns = source_fingerprint(path)
    fingerprint_elapsed = time.perf_counter() - started
    build_id = ffprobe_build_id(ffprobe_bin)
    sidecar = _cache_path(cache_dir, path, fingerprint, int(video_stream_ordinal), build_id)
    miss_reason: Optional[str] = None
    load_started = time.perf_counter()
    if sidecar.exists():
        try:
            index = PacketRAPIndex.from_dict(_read_gzip_json(sidecar))
            if index.source_fingerprint != fingerprint:
                raise ValueError("source fingerprint mismatch")
            if (index.source_size, index.source_mtime_ns) != (size, mtime_ns):
                raise ValueError("source stat mismatch")
            if index.ffprobe_build_id != build_id:
                raise ValueError("ffprobe build mismatch")
            if index.video_stream_ordinal != int(video_stream_ordinal):
                raise ValueError("video stream ordinal mismatch")
            return index, {
                "cache_status": "hit",
                "sidecar_path": str(sidecar),
                "fingerprint_sec": float(fingerprint_elapsed),
                "sidecar_load_validate_sec": float(time.perf_counter() - load_started),
                "cold_build_sec": 0.0,
                "miss_reason": None,
            }
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            miss_reason = f"invalid_sidecar:{type(exc).__name__}:{exc}"
    else:
        miss_reason = "not_found"

    load_validate_elapsed = time.perf_counter() - load_started
    build_started = time.perf_counter()
    index = build_packet_rap_index(
        path,
        video_stream_ordinal=int(video_stream_ordinal),
        ffprobe_bin=ffprobe_bin,
    )
    _write_gzip_json(sidecar, index.to_dict())
    return index, {
        "cache_status": "miss",
        "sidecar_path": str(sidecar),
        "fingerprint_sec": float(fingerprint_elapsed),
        "sidecar_load_validate_sec": float(load_validate_elapsed),
        "cold_build_sec": float(time.perf_counter() - build_started),
        "miss_reason": miss_reason,
    }
