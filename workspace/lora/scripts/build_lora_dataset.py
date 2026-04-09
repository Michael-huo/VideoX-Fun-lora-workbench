#!/usr/bin/env python3
"""Build a minimal LoRA training dataset from rosbag clips.

This script is intentionally small in scope. It targets the current
NCD LoRA training workflow:

- read a JSON config file
- resolve a dataset/sequence from datasets.json
- read image frames from a rosbag topic
- export fixed-length clips to MP4
- emit split metadata and a simple export report

The output metadata matches the current VideoX-Fun training convention:
`file_path`, `text`, `type="video"`.
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


REQUIRED_CONFIG_FIELDS = [
    "dataset_config_json",
    "dataset_name",
    "sequence_name",
    "dataset_root_override",
    "split",
    "output_dir",
    "output_width",
    "output_height",
    "target_num_frames",
    "fps",
    "clips",
]

SUPPORTED_DATASET_NAME = "ncd"
SUPPORTED_FORMAT = "rosbag"
DEFAULT_MP4_CODEC = "mp4v"


class ConfigError(ValueError):
    """Raised when the export config is invalid."""


@dataclass
class ClipSpec:
    clip_id: str
    start_frame: int
    caption: str

    @property
    def file_stem(self) -> str:
        return self.clip_id[:-4] if self.clip_id.endswith(".mp4") else self.clip_id


@dataclass
class DatasetSpec:
    dataset_name: str
    sequence_name: str
    bag_path: Path
    topic: str
    dataset_root: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a minimal VideoX-Fun LoRA dataset from rosbag clips. "
            "This workflow currently supports the NCD LoRA training flow."
        ),
        epilog=(
            "Example:\n"
            "  /usr/bin/python3 workspace/lora/scripts/build_lora_dataset.py \\\n"
            "    --config "
            "workspace/lora/configs/"
            "ncd_rooster_2020-03-10-10-39-18_1_train.json \\\n"
            "    --check-config"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        required=True,
        help=(
            "Path to the JSON config file. "
            "Workspace configs live under workspace/lora/configs/."
        ),
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate the config and resolved bag/topic only, without exporting clips.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"JSON file does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {path}: {exc}") from exc


def validate_clip(clip: Any, index: int) -> ClipSpec:
    if not isinstance(clip, dict):
        raise ConfigError(f"clips[{index}] must be an object.")

    for key in ("clip_id", "start_frame", "caption"):
        if key not in clip:
            raise ConfigError(f"clips[{index}] is missing required field: {key}")

    clip_id = str(clip["clip_id"]).strip()
    if not clip_id:
        raise ConfigError(f"clips[{index}].clip_id must not be empty.")

    try:
        start_frame = int(clip["start_frame"])
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"clips[{index}].start_frame must be an integer.") from exc
    if start_frame < 0:
        raise ConfigError(f"clips[{index}].start_frame must be >= 0.")

    caption = str(clip["caption"]).strip()
    if not caption:
        raise ConfigError(f"clips[{index}].caption must not be empty.")

    return ClipSpec(clip_id=clip_id, start_frame=start_frame, caption=caption)


def load_and_validate_config(config_path: Path) -> Dict[str, Any]:
    config = load_json(config_path)
    if not isinstance(config, dict):
        raise ConfigError("Top-level config must be a JSON object.")

    missing = [field for field in REQUIRED_CONFIG_FIELDS if field not in config]
    if missing:
        raise ConfigError(f"Missing required config field(s): {', '.join(missing)}")

    dataset_name = str(config["dataset_name"]).strip().lower()
    if dataset_name != SUPPORTED_DATASET_NAME:
        raise ConfigError(
            f"This workflow currently supports dataset_name={SUPPORTED_DATASET_NAME!r}, "
            f"got {config['dataset_name']!r}."
        )

    split = str(config["split"]).strip()
    if not split:
        raise ConfigError("split must not be empty.")

    clips = config["clips"]
    if not isinstance(clips, list) or not clips:
        raise ConfigError("clips must be a non-empty list.")

    parsed_clips = [validate_clip(clip, index) for index, clip in enumerate(clips)]
    clip_ids = [clip.clip_id for clip in parsed_clips]
    if len(set(clip_ids)) != len(clip_ids):
        raise ConfigError("clip_id values must be unique within clips.")

    int_fields = ("output_width", "output_height", "target_num_frames", "fps")
    for field in int_fields:
        try:
            config[field] = int(config[field])
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{field} must be an integer.") from exc
        if config[field] <= 0:
            raise ConfigError(f"{field} must be > 0.")

    dataset_root_override = config["dataset_root_override"]
    if dataset_root_override is None:
        dataset_root_override = ""

    config["dataset_name"] = dataset_name
    config["sequence_name"] = str(config["sequence_name"]).strip()
    config["split"] = split
    config["dataset_config_json"] = str(config["dataset_config_json"]).strip()
    config["dataset_root_override"] = str(dataset_root_override).strip()
    config["output_dir"] = str(config["output_dir"]).strip()
    config["clips"] = parsed_clips

    if not config["sequence_name"]:
        raise ConfigError("sequence_name must not be empty.")
    if not config["dataset_config_json"]:
        raise ConfigError("dataset_config_json must not be empty.")
    if not config["output_dir"]:
        raise ConfigError("output_dir must not be empty.")

    return config


def load_dataset_registry(dataset_config_path: Path) -> Dict[str, Any]:
    registry = load_json(dataset_config_path)
    if isinstance(registry, dict) and isinstance(registry.get("datasets"), dict):
        return registry["datasets"]
    if isinstance(registry, dict):
        return registry
    raise ConfigError(
        "datasets.json must be a JSON object or contain a top-level 'datasets' object."
    )


def resolve_existing_path(candidates: Iterable[Path]) -> Optional[Path]:
    for candidate in candidates:
        expanded = candidate.expanduser()
        if expanded.exists():
            return expanded.resolve()
    return None


def resolve_dataset_root(
    dataset_root_override: str,
    dataset_root_value: str,
    dataset_config_path: Path,
) -> Path:
    candidates: List[Path] = []
    if dataset_root_override:
        candidates.append(Path(dataset_root_override))

    if dataset_root_value:
        root_path = Path(dataset_root_value)
        candidates.extend(
            [
                root_path,
                dataset_config_path.parent / root_path,
                dataset_config_path.parent.parent / root_path,
            ]
        )

    resolved = resolve_existing_path(candidates)
    if resolved is None:
        raise ConfigError(
            "Could not resolve dataset root. Checked dataset_root_override and "
            "dataset root candidates derived from datasets.json."
        )
    return resolved


def resolve_sequence_entry(sequences: Any, sequence_name: str) -> Dict[str, Any]:
    if isinstance(sequences, dict):
        try:
            entry = sequences[sequence_name]
        except KeyError as exc:
            raise ConfigError(
                f"sequence_name {sequence_name!r} was not found in datasets.json."
            ) from exc
        if not isinstance(entry, dict):
            raise ConfigError(f"Sequence entry for {sequence_name!r} must be an object.")
        return entry

    if isinstance(sequences, list):
        for entry in sequences:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name") or entry.get("sequence_name") or entry.get("id")
            if name == sequence_name:
                return entry

    raise ConfigError(f"sequence_name {sequence_name!r} was not found in datasets.json.")


def resolve_bag_path(
    dataset_root: Path,
    sequence_entry: Dict[str, Any],
    sequence_name: str,
) -> Path:
    bag_value = (
        sequence_entry.get("bag_path")
        or sequence_entry.get("bag")
        or sequence_entry.get("path")
        or sequence_entry.get("file")
    )
    if not bag_value:
        raise ConfigError(
            f"Sequence {sequence_name!r} does not define a bag file path or name."
        )

    bag_path = Path(str(bag_value))
    if bag_path.is_absolute():
        resolved = bag_path.expanduser()
    else:
        resolved = (dataset_root / bag_path).expanduser()

    if not resolved.exists():
        raise ConfigError(f"Resolved bag path does not exist: {resolved}")
    return resolved.resolve()


def resolve_dataset_spec(config: Dict[str, Any]) -> DatasetSpec:
    dataset_config_path = Path(config["dataset_config_json"]).expanduser().resolve()
    datasets = load_dataset_registry(dataset_config_path)

    try:
        dataset_entry = datasets[config["dataset_name"]]
    except KeyError as exc:
        raise ConfigError(
            f"dataset_name {config['dataset_name']!r} was not found in {dataset_config_path}"
        ) from exc

    if not isinstance(dataset_entry, dict):
        raise ConfigError(
            f"Dataset entry for {config['dataset_name']!r} must be a JSON object."
        )

    dataset_format = str(dataset_entry.get("format", "")).strip().lower()
    if dataset_format != SUPPORTED_FORMAT:
        raise ConfigError(
            f"Dataset format must be {SUPPORTED_FORMAT!r}, got {dataset_format!r}."
        )

    dataset_root_value = str(dataset_entry.get("root", "")).strip()
    dataset_root = resolve_dataset_root(
        dataset_root_override=config["dataset_root_override"],
        dataset_root_value=dataset_root_value,
        dataset_config_path=dataset_config_path,
    )

    sequences = dataset_entry.get("sequences")
    if sequences is None:
        raise ConfigError(f"Dataset {config['dataset_name']!r} does not define sequences.")

    sequence_entry = resolve_sequence_entry(sequences, config["sequence_name"])
    topic = str(sequence_entry.get("topic") or dataset_entry.get("topic") or "").strip()
    if not topic:
        raise ConfigError(
            f"Dataset {config['dataset_name']!r} / sequence {config['sequence_name']!r} "
            "does not define a topic."
        )

    bag_path = resolve_bag_path(dataset_root, sequence_entry, config["sequence_name"])

    return DatasetSpec(
        dataset_name=config["dataset_name"],
        sequence_name=config["sequence_name"],
        bag_path=bag_path,
        topic=topic,
        dataset_root=dataset_root,
    )


def ensure_runtime_dependencies() -> Tuple[Any, Any]:
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV/Numpy import failed. Please run this script with a Python "
            "environment that has VideoX-Fun runtime deps installed. On this machine, "
            "a ROS-enabled interpreter such as '/usr/bin/python3' may be required."
        ) from exc

    try:
        import rosbag  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "rosbag import failed. Please run this script with a ROS-enabled Python "
            "interpreter. Example: '/usr/bin/python3 scripts/dataset/build_lora_dataset.py ...'"
        ) from exc

    return cv2, np, rosbag


def decode_image_message(msg: Any, cv2: Any, np: Any) -> Any:
    encoding = str(getattr(msg, "encoding", "")).lower()
    height = int(msg.height)
    width = int(msg.width)

    if encoding in {"mono8", "8uc1"}:
        frame = np.frombuffer(msg.data, dtype=np.uint8).reshape(height, width)
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    if encoding in {"mono16", "16uc1"}:
        frame = np.frombuffer(msg.data, dtype=np.uint16).reshape(height, width)
        max_value = int(frame.max()) if frame.size else 0
        scale = 255.0 / max(max_value, 1)
        frame_8bit = cv2.convertScaleAbs(frame, alpha=scale)
        return cv2.cvtColor(frame_8bit, cv2.COLOR_GRAY2BGR)

    if encoding == "rgb8":
        frame = np.frombuffer(msg.data, dtype=np.uint8).reshape(height, width, 3)
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    if encoding == "bgr8":
        return np.frombuffer(msg.data, dtype=np.uint8).reshape(height, width, 3)

    raise ValueError(
        f"Unsupported image encoding {encoding!r}. "
        "This workflow supports mono8/mono16/rgb8/bgr8."
    )


def make_clip_output_path(output_dir: Path, split: str, clip: ClipSpec) -> Path:
    return output_dir / split / f"{clip.file_stem}.mp4"


def write_mp4(
    output_path: Path,
    frames: Sequence[Any],
    width: int,
    height: int,
    fps: int,
    cv2: Any,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*DEFAULT_MP4_CODEC),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(
            f"Failed to open VideoWriter for {output_path}. "
            "Please confirm your OpenCV build can write mp4v videos."
        )

    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def collect_clip_frames(
    bag_path: Path,
    topic: str,
    clips: Sequence[ClipSpec],
    target_num_frames: int,
    output_width: int,
    output_height: int,
    cv2: Any,
    np: Any,
    rosbag: Any,
) -> Tuple[Dict[str, List[Any]], int]:
    clip_frames: Dict[str, List[Any]] = {clip.clip_id: [] for clip in clips}
    frame_index = 0
    max_required_frame = max(
        (clip.start_frame + target_num_frames) for clip in clips
    ) if clips else 0

    with rosbag.Bag(str(bag_path), "r") as bag:
        for bag_topic, msg, _ in bag.read_messages(topics=[topic]):
            if frame_index >= max_required_frame:
                break
            if bag_topic != topic:
                continue

            matching_clips = [
                clip
                for clip in clips
                if clip.start_frame <= frame_index < (clip.start_frame + target_num_frames)
            ]
            if matching_clips:
                decoded = decode_image_message(msg, cv2=cv2, np=np)
                resized = cv2.resize(
                    decoded,
                    (output_width, output_height),
                    interpolation=cv2.INTER_AREA,
                )
                for clip in matching_clips:
                    clip_frames[clip.clip_id].append(resized.copy())

            frame_index += 1

    return clip_frames, frame_index


def export_dataset(config: Dict[str, Any], dataset_spec: DatasetSpec) -> Dict[str, Any]:
    cv2, np, rosbag = ensure_runtime_dependencies()
    output_dir = Path(config["output_dir"]).expanduser().resolve()
    split_dir = output_dir / config["split"]
    split_dir.mkdir(parents=True, exist_ok=True)

    with rosbag.Bag(str(dataset_spec.bag_path), "r") as bag:
        topic_info = bag.get_type_and_topic_info().topics.get(dataset_spec.topic)
        if topic_info is None:
            raise RuntimeError(
                f"Topic {dataset_spec.topic!r} was not found in bag {dataset_spec.bag_path}"
            )
        total_topic_frames = int(topic_info.message_count)

    viable_clips: List[ClipSpec] = []
    skipped_clips: List[Dict[str, Any]] = []
    for clip in config["clips"]:
        available = total_topic_frames - clip.start_frame
        if available < config["target_num_frames"]:
            skipped_clips.append(
                {
                    "clip_id": clip.clip_id,
                    "start_frame": clip.start_frame,
                    "requested_num_frames": config["target_num_frames"],
                    "available_num_frames": max(available, 0),
                    "reason": "not_enough_frames",
                }
            )
            continue
        viable_clips.append(clip)

    clip_frames, scanned_frames = collect_clip_frames(
        bag_path=dataset_spec.bag_path,
        topic=dataset_spec.topic,
        clips=viable_clips,
        target_num_frames=config["target_num_frames"],
        output_width=config["output_width"],
        output_height=config["output_height"],
        cv2=cv2,
        np=np,
        rosbag=rosbag,
    )

    metadata_entries: List[Dict[str, Any]] = []
    generated_clips: List[Dict[str, Any]] = []

    for clip in viable_clips:
        frames = clip_frames.get(clip.clip_id, [])
        if len(frames) != config["target_num_frames"]:
            skipped_clips.append(
                {
                    "clip_id": clip.clip_id,
                    "start_frame": clip.start_frame,
                    "requested_num_frames": config["target_num_frames"],
                    "available_num_frames": len(frames),
                    "reason": "frame_collection_incomplete",
                }
            )
            continue

        output_path = make_clip_output_path(output_dir, config["split"], clip)
        write_mp4(
            output_path=output_path,
            frames=frames,
            width=config["output_width"],
            height=config["output_height"],
            fps=config["fps"],
            cv2=cv2,
        )

        relative_file_path = output_path.relative_to(output_dir).as_posix()
        metadata_entries.append(
            {
                "file_path": relative_file_path,
                "text": clip.caption,
                "type": "video",
            }
        )
        generated_clips.append(
            {
                "clip_id": clip.clip_id,
                "file_path": relative_file_path,
                "start_frame": clip.start_frame,
                "num_frames": len(frames),
                "caption": clip.caption,
            }
        )

    metadata_path = output_dir / f"{config['split']}_metadata.json"
    report_path = output_dir / "export_report.json"

    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata_entries, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    report = {
        "dataset_name": dataset_spec.dataset_name,
        "sequence_name": dataset_spec.sequence_name,
        "bag_path": str(dataset_spec.bag_path),
        "topic": dataset_spec.topic,
        "output_dir": str(output_dir),
        "split": config["split"],
        "output_width": config["output_width"],
        "output_height": config["output_height"],
        "target_num_frames": config["target_num_frames"],
        "fps": config["fps"],
        "bag_topic_message_count": total_topic_frames,
        "bag_topic_frames_scanned": scanned_frames,
        "generated_clips": generated_clips,
        "skipped_clips": skipped_clips,
    }
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    return {
        "metadata_path": metadata_path,
        "report_path": report_path,
        "generated_clip_count": len(generated_clips),
        "skipped_clip_count": len(skipped_clips),
        "total_topic_frames": total_topic_frames,
    }


def print_check_summary(config: Dict[str, Any], dataset_spec: DatasetSpec) -> None:
    summary = {
        "status": "ok",
        "dataset_name": dataset_spec.dataset_name,
        "sequence_name": dataset_spec.sequence_name,
        "dataset_config_json": str(Path(config["dataset_config_json"]).expanduser().resolve()),
        "dataset_root_override": config["dataset_root_override"],
        "resolved_dataset_root": str(dataset_spec.dataset_root),
        "bag_path": str(dataset_spec.bag_path),
        "topic": dataset_spec.topic,
        "split": config["split"],
        "output_dir": str(Path(config["output_dir"]).expanduser().resolve()),
        "target_num_frames": config["target_num_frames"],
        "fps": config["fps"],
        "clip_count": len(config["clips"]),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()

    try:
        config = load_and_validate_config(config_path)
        dataset_spec = resolve_dataset_spec(config)
        if args.check_config:
            print_check_summary(config, dataset_spec)
            return 0

        result = export_dataset(config, dataset_spec)
    except (ConfigError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "status": "ok",
                "metadata_path": str(result["metadata_path"]),
                "report_path": str(result["report_path"]),
                "generated_clip_count": result["generated_clip_count"],
                "skipped_clip_count": result["skipped_clip_count"],
                "total_topic_frames": result["total_topic_frames"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
