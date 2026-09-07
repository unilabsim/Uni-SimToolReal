"""Cold-path materialization of complete SimToolReal MJCF tool variants."""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .tool_catalog import ToolSpec


@dataclass(frozen=True)
class MaterializedToolScenes:
    model_files: tuple[str, ...]
    cleanup: tempfile.TemporaryDirectory[str]


def _fmt(values: tuple[float, ...]) -> str:
    return " ".join(f"{float(value):.17g}" for value in values)


def _tool_body(spec: ToolSpec) -> str:
    geoms: list[str] = []
    if spec.collision_shape == "capsule":
        radius, half_length, _ = spec.handle_size
        quat = "0.7071067811865476 0 -0.7071067811865476 0"
        geoms.append(
            f'<geom name="object_handle_cyl_visual" type="cylinder" size="{_fmt((radius, half_length))}" '
            'quat="0.7071067811865476 0 -0.7071067811865476 0" '
            'contype="0" conaffinity="0" density="0" friction="1.0 0.005 0.0001" '
            'rgba="0.55 0.27 0.07 1"/>'
        )
        geoms.append(
            f'<geom name="object_handle_cyl" type="capsule" size="{_fmt((radius, half_length))}" '
            f'quat="{quat}" friction="1.0 0.005 0.0001" density="0"/>'
        )
    else:
        geoms.append(
            f'<geom name="object_handle" type="box" size="{_fmt(spec.handle_size)}" '
            'friction="1.0 0.005 0.0001" density="0" rgba="0.55 0.27 0.07 1"/>'
        )
    if spec.head_size != (0.0, 0.0, 0.0):
        geoms.append(
            f'<geom name="object_head" type="box" size="{_fmt(spec.head_size)}" '
            f'pos="{_fmt(spec.head_pos)}" friction="1.0 0.005 0.0001" density="0" '
            'rgba="0.5 0.5 0.5 1"/>'
        )
    return (
        '<body name="object"><freejoint name="object_joint"/>'
        + "".join(geoms)
        + f'<inertial pos="{_fmt(spec.com)}" mass="{spec.mass:.17g}" '
        f'diaginertia="{_fmt(spec.diaginertia)}"/></body>'
    )


def _rewrite_relative_meshdirs(xml: str, *, base_dir: Path) -> str:
    """Resolve compiler mesh directories before copying an included XML.

    MuJoCo resolves a relative ``meshdir`` in an included model against the
    generated top-level XML.  Generated tool scenes live in a temporary
    directory, while the robot XML and its downloaded meshes remain under the
    source asset tree.  Materializing the include and making its meshdir
    absolute keeps that relationship intact without touching the source tree.
    """

    def replace(match: re.Match[str]) -> str:
        meshdir = match.group(3)
        if Path(meshdir).is_absolute():
            return match.group(0)
        resolved = (base_dir / meshdir).resolve()
        return f"{match.group(1)}{match.group(2)}{resolved}{match.group(2)}"

    return re.sub(
        r'(<compiler\b[^>]*?\bmeshdir\s*=\s*)(["\'])([^"\']+)(?:\2)',
        replace,
        xml,
    )


def _materialize_include(match: re.Match[str], *, source: Path, cleanup_dir: Path) -> str:
    """Copy one XML include to the temporary scene directory.

    A regular file (rather than a symlink) is intentional: MuJoCo's include
    and compiler path handling can resolve a symlinked include against the
    source path, defeating the temporary asset layout.
    """

    include_name = match.group(3)
    include_source = Path(include_name)
    if not include_source.is_absolute():
        include_source = source.parent / include_source
    include_source = include_source.resolve()
    if not include_source.is_file():
        # Keep the original include so MuJoCo reports its usual missing-file
        # diagnostic at compilation time.
        return match.group(0)

    # Keep copied includes at the temporary root.  The current robot scene uses
    # a basename include; using the basename here also prevents ``../`` paths
    # from escaping the temporary directory.
    relative_name = Path(include_name).name
    target = cleanup_dir / relative_name
    target.write_text(
        _rewrite_relative_meshdirs(
            include_source.read_text(encoding="utf-8"),
            base_dir=include_source.parent,
        ),
        encoding="utf-8",
    )
    return f"{match.group(1)}{match.group(2)}{target}{match.group(4)}"


def materialize_tool_scenes(
    common_scene_file: str,
    tools: Sequence[ToolSpec],
    *,
    temp_root: str | Path | None = None,
) -> MaterializedToolScenes:
    """Write one complete scene per immutable tool specification.

    Files are created in a temporary directory. XML includes are copied there
    and their relative mesh directories are resolved against the source asset
    tree before MuJoCo compilation; only this cold path reads the XML.
    """
    source = Path(common_scene_file)
    text = source.read_text(encoding="utf-8")
    if "</worldbody>" not in text:
        raise ValueError(f"Common scene has no worldbody: {source}")
    cleanup = tempfile.TemporaryDirectory(
        prefix="simtoolreal_tools_",
        dir=str(temp_root) if temp_root is not None else None,
    )
    for asset_dir_name in ("assets", "meshes"):
        asset_link = Path(cleanup.name) / asset_dir_name
        source_asset_dir = source.parent / asset_dir_name
        if source_asset_dir.exists():
            asset_link.symlink_to(source_asset_dir, target_is_directory=True)
    text = re.sub(
        r'(<include\s+file=)(["\'])([^"\']+)(\2)',
        lambda match: _materialize_include(
            match,
            source=source,
            cleanup_dir=Path(cleanup.name),
        ),
        text,
    )
    model_files: list[str] = []
    try:
        for index, spec in enumerate(tools):
            generated = text.replace("</worldbody>", f"{_tool_body(spec)}</worldbody>", 1)
            path = Path(cleanup.name) / f"tool_{index:04d}.xml"
            path.write_text(generated, encoding="utf-8")
            model_files.append(str(path))
    except Exception:
        cleanup.cleanup()
        raise
    return MaterializedToolScenes(tuple(model_files), cleanup)


__all__ = ["MaterializedToolScenes", "materialize_tool_scenes"]
