"""Metadata-only selection plan shared by codec-aware strategies.

The plan deliberately contains no decoded RGB arrays.  ``FrameRef`` keeps the
legacy frame id for compatibility while also retaining the sampled-frame
ordinal used to materialize pixels without another ambiguous lookup.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from codec_selector.contracts import FrameRef


@dataclass(frozen=True)
class PatchRef:
    """One output patch and the frame required to materialize it."""

    frame: Optional[FrameRef]
    source_frame_id_compat: int
    patch_y: int
    patch_x: int
    role: str
    is_filler: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_padding(self) -> bool:
        return self.frame is None


@dataclass(frozen=True)
class CanvasPlan:
    """Ordered patch references for one canvas."""

    name: str
    patches: Tuple[PatchRef, ...]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SelectionGroupPlan:
    """A strategy group and its ordered canvases."""

    group_index: int
    frame_ids: Tuple[int, ...]
    canvases: Tuple[CanvasPlan, ...]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SelectionPlan:
    """Serializable, metadata-only output of a selection strategy."""

    strategy: str
    requirements: Dict[str, Any]
    groups: Tuple[SelectionGroupPlan, ...]
    version: int = 1
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def validate(self, patches_per_canvas: Optional[int] = None) -> None:
        seen_group_indices = set()
        for group in self.groups:
            if group.group_index in seen_group_indices:
                raise ValueError(f"duplicate selection-plan group index: {group.group_index}")
            seen_group_indices.add(group.group_index)
            if not group.frame_ids:
                raise ValueError(f"selection-plan group {group.group_index} has no frames")
            for canvas in group.canvases:
                if patches_per_canvas is not None and len(canvas.patches) != int(patches_per_canvas):
                    raise ValueError(
                        f"canvas {canvas.name!r} has {len(canvas.patches)} patches; "
                        f"expected {int(patches_per_canvas)}"
                    )
                for patch in canvas.patches:
                    if patch.is_padding:
                        if (patch.source_frame_id_compat, patch.patch_y, patch.patch_x) != (-1, -1, -1):
                            raise ValueError("padding patch must use the legacy [-1, -1, -1] source position")
                        continue
                    assert patch.frame is not None
                    if (
                        patch.frame.sample_index is None
                        or patch.frame.sample_index < 0
                    ):
                        raise ValueError("materialized frame sample_index must be non-negative")

    def required_pixel_frames(self) -> Tuple[FrameRef, ...]:
        """Return required RGB frames once, preserving first-use order."""

        out: List[FrameRef] = []
        seen = set()
        for patch in self.iter_patches():
            if patch.frame is None:
                continue
            key = (int(patch.frame.sample_index), int(patch.frame.frame_id_compat))
            if key in seen:
                continue
            seen.add(key)
            out.append(patch.frame)
        return tuple(out)

    def iter_patches(self) -> Iterable[PatchRef]:
        for group in self.groups:
            for canvas in group.canvases:
                yield from canvas.patches

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        for group_index, group in enumerate(self.groups):
            for canvas_index, canvas in enumerate(group.canvases):
                for patch_index, patch in enumerate(canvas.patches):
                    value["groups"][group_index]["canvases"][canvas_index]["patches"][
                        patch_index
                    ]["frame"] = (
                        None
                        if patch.frame is None
                        else patch.frame.to_plan_dict()
                    )
        return value
