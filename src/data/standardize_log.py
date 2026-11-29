"""Standardize the coil-winding test log of the experimental stage.

This version is intentionally simple:
- it uses the edited Excel table directly;
- it expects original video names and/or file paths to be already written in the table;
- it does not require video_inventory.py or link_metadata.py for the basic workflow;
- it can run step-by-step in interactive mode.

Usage:
    python src/data/standardize_log.py \
        --input data/metadata/test_log_raw.xlsx \
        --sheet T1 \
        --output data/metadata/test_log_standardized.csv \
        --plan-output data/metadata/test_plan_reference.csv \
        --interactive

Then extract keyframes directly from the standardized log:
    python src/data/extract_keyframes.py \
        --metadata data/metadata/test_log_standardized.csv \
        --output-root data/frames/selected_keyframes \
        --frames-per-video 7
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import re
import sys
from typing import Any

import pandas as pd
import yaml

CAMERA_CONFIG = Path("config/camera_config.yaml")


def default_wire_diameter_mm(config_path: Path = CAMERA_CONFIG) -> float:
    """Wire diameter d_D from config/camera_config.yaml (thesis: d_D = 0.2 mm).

    Single source of truth for d_D; the Excel column header "Wire size 0.9 mm" is not used.
    """
    try:
        return float(yaml.safe_load(config_path.read_text(encoding="utf-8"))["wire_diameter_mm"])
    except (OSError, KeyError, TypeError, ValueError):
        return 0.2


RAW_COLUMNS = {
    "test": "Тест",
    "camera_distance": "Відстань до камери",
    "camera_angle": "Кут розташування камери відносно котушки",
    "measured_distance": "Фактична відстань",
    "zoom": "camera zoom",
    "exposure": "camera exposition",
    "resolution": "camera resolution",
    "fps": "camera FPS",
    "visual_comment": "resolution summury",
    "reference_img": "reference img",
    "standardized_name": "name_reference",
    "original_video_name": "original video name",
    "file_path": "file_path",
    "objective": "Мета",
    "machine_params": "axes.windCoil()",
    "lighting": "світло",
}

STANDARD_COLUMNS = [
    "video_id",
    "raw_test_name",
    "original_video_name",
    "standardized_video_name",
    "video_name",  # compatibility field for older scripts
    "file_path",
    "path_exists",
    "ready_for_keyframes",
    "test_group",
    "test_type",
    "date",
    "camera_device",
    "camera_distance_cm",
    "measured_distance_cm",
    "camera_angle_deg",
    "zoom_factor",
    "focus_locked",
    "exposure_locked",
    "resolution",
    "fps",
    "format",
    "lighting_type",
    "lighting_position",
    "background_type",
    "wire_diameter_mm",
    "objective",
    "machine_parameters_raw",
    "motor_speed_setting",
    "windings",
    "number_of_layers",
    "max_windings_per_layer",
    "counter_torque",
    "reference_frame_available",
    "visual_quality",
    "blur_level",
    "glare_level",
    "contrast_level",
    "visual_comment",
    "crop_status",
    "processing_status",
]

# These columns can be safely inherited by repeated takes when the row contains only
# video filename/path and machine parameters.
FORWARD_FILL_RAW_COLUMNS = [
    RAW_COLUMNS["camera_distance"],
    RAW_COLUMNS["camera_angle"],
    RAW_COLUMNS["measured_distance"],
    RAW_COLUMNS["zoom"],
    RAW_COLUMNS["exposure"],
    RAW_COLUMNS["resolution"],
    RAW_COLUMNS["fps"],
    RAW_COLUMNS["lighting"],
]


def pause_if_needed(interactive: bool, message: str = "Press Enter to continue, or type q to stop: ") -> None:
    if not interactive:
        return
    value = input(message).strip().lower()
    if value in {"q", "quit", "exit", "stop"}:
        print("Stopped by user.")
        sys.exit(0)


def clean_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def clean_path(value: Any) -> str:
    return clean_text(value).strip().strip('"').strip("'")


def parse_number(value: Any) -> str:
    text = clean_text(value).replace(",", ".")
    if not text or text.lower() in {"unknown", "not_recorded", "best distance", "best angle", "best light"}:
        return ""
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return match.group(0) if match else ""


def parse_measured_distance(value: Any, fallback_camera_distance: str) -> str:
    num = parse_number(value)
    if not num:
        return fallback_camera_distance
    try:
        val = float(num)
    except ValueError:
        return fallback_camera_distance
    if val > 1000:  # Excel serial-date value, not a distance in cm
        return fallback_camera_distance
    return num


def parse_yes_no_from_fixed(value: Any) -> str:
    text = clean_text(value).lower()
    if text in {"fixed", "lock", "locked", "yes", "true", "1"}:
        return "yes"
    if text in {"no", "false", "0"}:
        return "no"
    return text or "unknown"


def normalize_video_id(raw_test_name: str, row_index: int) -> str:
    """Raw names such as 'D1_T2_15cm' or 'T02 15cm' become 'T02_15cm_001'.

    The day prefix of the raw lab log (D1_, D01_) is dropped: all recordings
    belong to one experimental stage.
    """
    raw = clean_text(raw_test_name)
    if not raw:
        return f"UNKNOWN_{row_index + 1:03d}"

    text = raw.strip().replace(" ", "_")
    text = re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_")
    text = re.sub(r"^D0?\d_", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^T(\d)(?=_)", r"T0\1", text, flags=re.IGNORECASE)
    text = re.sub(r"^t", "T", text)

    if re.match(r"^T\d", text) and not re.search(r"_\d{3}$", text):
        text = f"{text}_001"
    if text.lower() == "image":
        text = "image_001"
    if text.lower().startswith("video"):
        text = "video_001"

    return text


def infer_test_type(raw_test_name: str, original_video_name: str) -> str:
    name = clean_text(raw_test_name).lower()
    video_name = clean_text(original_video_name).lower()
    if "image" in name or video_name.endswith((".heic", ".jpg", ".jpeg", ".png")):
        return "static_image"
    if "video" in name:
        return "baseline_video"
    match = re.search(r"(?:^|_)t(\d+)", name)
    if match:
        test_no = int(match.group(1))
        if 2 <= test_no <= 5:
            return "distance_test"
        if test_no in (6, 7):
            return "angle_light_test"
        if test_no == 8:
            return "zoom_light_test"
    return "unknown"


def classify_quality(comment: Any) -> tuple[str, str]:
    c = clean_text(comment).lower()
    if "blured" in c or "blurred" in c or "розмит" in c:
        return "bad", "high"
    if c:
        return "usable", "unknown"
    return "usable", "unknown"


def parse_machine_params(text: Any) -> dict[str, str]:
    raw = clean_text(text)
    out = {
        "motor_speed_setting": "",
        "windings": "",
        "number_of_layers": "",
        "max_windings_per_layer": "",
        "counter_torque": "",
    }
    if not raw:
        return out

    patterns = {
        "motor_speed_setting": r"\bspeed\s*=\s*([^\n\r]+)",
        "windings": r"\bwindings\s*=\s*([^\n\r]+)",
        "number_of_layers": r"number\s+of\s+layers\s*=\s*([^\n\r]+)",
        "max_windings_per_layer": r"max\.\s*windings\s*per\s*layer\s*=\s*([^\n\r]+)",
        "counter_torque": r"countertorque\s*=\s*([^\n\r]+)",
    }
    for key, pattern in patterns.items():
        m = re.search(pattern, raw, flags=re.IGNORECASE)
        if m:
            out[key] = clean_text(m.group(1))
    return out


def format_from_video_name(name: str) -> str:
    return Path(clean_text(name)).suffix.lower().replace(".", "")


def resolve_file_path(file_path: Any, original_video_name: str, video_root: Path | None) -> str:
    """Return a path to the video that exists on this machine, if possible.

    Paths written in the Excel table may be absolute paths from another computer
    (e.g. the author's Mac). If such a path does not exist here, the file is
    searched by its name under ``video_root``.
    """
    fp = clean_path(file_path)
    if fp and Path(fp).exists():
        return fp
    name = clean_text(original_video_name) or (Path(fp).name if fp else "")
    if video_root is not None and name:
        matches = sorted(video_root.rglob(name))
        if matches:
            return str(matches[0])
    return fp


def to_project_relative(file_path: str, project_root: Path) -> str:
    """Store paths relative to the project root so the CSV is portable."""
    if not file_path:
        return ""
    try:
        return Path(file_path).resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return file_path


def path_exists(file_path: str) -> str:
    if not file_path:
        return "no"
    return "yes" if Path(file_path).exists() else "no"


def read_input(path: Path, sheet: str) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input format: {path.suffix}")


def split_actual_and_plan(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_col = RAW_COLUMNS["test"]
    if test_col not in df.columns:
        raise ValueError(f"Column '{test_col}' was not found. Check the sheet name and header row.")
    names = df[test_col].apply(clean_text)
    actual_mask = names.str.match(r"^D\d{1,2}[_\s]", na=False)
    plan_mask = names.str.match(r"^T\d{2}[_\s]", na=False)
    return df[actual_mask].copy(), df[plan_mask].copy()


def inherit_setup_values(actual: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill setup fields for repeated takes within the same test block."""
    actual = actual.copy()
    for col in FORWARD_FILL_RAW_COLUMNS:
        if col in actual.columns:
            actual[col] = actual[col].ffill()
    return actual


def standardize(
    input_path: Path,
    sheet: str,
    output_path: Path,
    plan_output_path: Path,
    video_root: Path | None = None,
    interactive: bool = False,
    wire_diameter_mm: float | None = None,
) -> pd.DataFrame:
    if wire_diameter_mm is None:
        wire_diameter_mm = default_wire_diameter_mm()
    print(f"Reading: {input_path}")
    raw = read_input(input_path, sheet)
    print(f"Sheet: {sheet}; rows: {len(raw)}; columns: {len(raw.columns)}")
    print("Detected columns:")
    print(" | ".join([str(c) for c in raw.columns]))
    pause_if_needed(interactive)

    actual, plan = split_actual_and_plan(raw)
    actual = inherit_setup_values(actual)

    print(f"Actual experiment rows: {len(actual)}")
    print(f"Plan reference rows: {len(plan)}")
    print("Actual tests:")
    for name in actual[RAW_COLUMNS["test"]].apply(clean_text).tolist():
        print(f"  - {name}")
    pause_if_needed(interactive)

    rows: list[dict[str, Any]] = []
    today = datetime.now().strftime("%Y-%m-%d")

    for i, row in actual.reset_index(drop=True).iterrows():
        raw_test = clean_text(row.get(RAW_COLUMNS["test"], ""))
        original_video_name = clean_text(row.get(RAW_COLUMNS["original_video_name"], ""))
        file_path = resolve_file_path(row.get(RAW_COLUMNS["file_path"], ""), original_video_name, video_root)

        camera_distance = parse_number(row.get(RAW_COLUMNS["camera_distance"], ""))
        measured_distance = parse_measured_distance(row.get(RAW_COLUMNS["measured_distance"], ""), camera_distance)
        quality, blur = classify_quality(row.get(RAW_COLUMNS["visual_comment"], ""))
        machine = parse_machine_params(row.get(RAW_COLUMNS["machine_params"], ""))
        exists = path_exists(file_path)
        file_path = to_project_relative(file_path, Path.cwd())

        video_id = normalize_video_id(raw_test, i)
        std_name = clean_text(row.get(RAW_COLUMNS["standardized_name"], "")) or video_id

        out = {
            "video_id": video_id,
            "raw_test_name": raw_test,
            "original_video_name": original_video_name,
            "standardized_video_name": std_name,
            "video_name": original_video_name,
            "file_path": file_path,
            "path_exists": exists,
            "ready_for_keyframes": "yes" if exists == "yes" and original_video_name else "no",
            "test_group": "experiments",
            "test_type": infer_test_type(raw_test, original_video_name),
            "date": today,
            "camera_device": "iPhone 15",
            "camera_distance_cm": camera_distance,
            "measured_distance_cm": measured_distance,
            "camera_angle_deg": parse_number(row.get(RAW_COLUMNS["camera_angle"], "")),
            "zoom_factor": parse_number(row.get(RAW_COLUMNS["zoom"], "")),
            "focus_locked": "unknown",
            "exposure_locked": parse_yes_no_from_fixed(row.get(RAW_COLUMNS["exposure"], "")),
            "resolution": clean_text(row.get(RAW_COLUMNS["resolution"], "")).strip(),
            "fps": parse_number(row.get(RAW_COLUMNS["fps"], "")),
            "format": format_from_video_name(original_video_name),
            "lighting_type": clean_text(row.get(RAW_COLUMNS["lighting"], "")),
            "lighting_position": "",
            "background_type": "unknown",
            "wire_diameter_mm": f"{wire_diameter_mm:g}",
            "objective": clean_text(row.get(RAW_COLUMNS["objective"], "")),
            "machine_parameters_raw": clean_text(row.get(RAW_COLUMNS["machine_params"], "")),
            "reference_frame_available": clean_text(row.get(RAW_COLUMNS["reference_img"], "")) or "unknown",
            "visual_quality": quality,
            "blur_level": blur,
            "glare_level": "unknown",
            "contrast_level": "unknown",
            "visual_comment": clean_text(row.get(RAW_COLUMNS["visual_comment"], "")),
            "crop_status": "not_cropped",
            "processing_status": "pending",
        }
        out.update(machine)
        rows.append(out)

    standardized = pd.DataFrame(rows, columns=STANDARD_COLUMNS)

    preview_cols = [
        "video_id", "raw_test_name", "original_video_name", "file_path",
        "camera_distance_cm", "measured_distance_cm", "camera_angle_deg",
        "zoom_factor", "fps", "motor_speed_setting", "path_exists", "ready_for_keyframes",
    ]
    print("Preview of standardized rows:")
    print(standardized[preview_cols].to_string(index=False))
    pause_if_needed(interactive)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plan_output_path.parent.mkdir(parents=True, exist_ok=True)
    standardized.to_csv(output_path, index=False, encoding="utf-8-sig")
    plan.to_csv(plan_output_path, index=False, encoding="utf-8-sig")

    print(f"Saved standardized log: {output_path}")
    print(f"Saved plan reference: {plan_output_path}")
    print(f"Rows saved: {len(standardized)}")
    print(f"Ready for keyframes: {(standardized['ready_for_keyframes'] == 'yes').sum()}/{len(standardized)}")
    return standardized


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--sheet", default="T1")
    parser.add_argument("--output", default=Path("data/metadata/test_log_standardized.csv"), type=Path)
    parser.add_argument("--plan-output", default=Path("data/metadata/test_plan_reference.csv"), type=Path)
    parser.add_argument("--video-root", default=None, type=Path, help="Optional root folder for searching videos if file_path is empty.")
    parser.add_argument("--interactive", action="store_true", help="Pause after each major step and continue with Enter.")
    parser.add_argument("--wire-diameter-mm", type=float, default=None,
                        help="d_D, mm. Default: wire_diameter_mm from config/camera_config.yaml (0.2).")
    args = parser.parse_args()

    standardize(args.input, args.sheet, args.output, args.plan_output, args.video_root, args.interactive,
                args.wire_diameter_mm)


if __name__ == "__main__":
    main()
