"""src/catalog.py

Course/Material discovery
-------------------------

Goal:
- Discover what *courses* and *materials* are available in the local dataset.

Supported layouts:

current layout
    data/raw/           # PDF / notes / code (optionally grouped in subfolders)
    data/index/         # extracted JSON + manifest.json
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class CourseInfo:
    course_id: str
    path: str
    materials: List[str]


def _safe_relpath(path: str, start: str) -> str:
    try:
        return os.path.relpath(path, start)
    except Exception:
        return path


def discover_courses(
    data_dir: str = "data",
    courses_subdir: str = "courses",
    fallback_index: str = "slides_index.json",
) -> Dict[str, CourseInfo]:
    """Return a dict course_id -> CourseInfo."""

    courses_dir = os.path.join(data_dir, courses_subdir)

    courses: Dict[str, CourseInfo] = {}

    # ------------------------------------------------------------------
    # 1) data/courses/<COURSE_ID>/... (scaled layout)
    # ------------------------------------------------------------------
    if os.path.isdir(courses_dir):
        # Each subfolder is a course.
        for name in sorted(os.listdir(courses_dir)):
            course_path = os.path.join(courses_dir, name)
            if not os.path.isdir(course_path):
                continue

            materials: List[str] = []
            for root, _, files in os.walk(course_path):
                for f in files:
                    if f.lower().endswith((".pdf", ".txt", ".md", ".py", ".ipynb", ".json")):
                        materials.append(_safe_relpath(os.path.join(root, f), course_path))

            courses[name] = CourseInfo(course_id=name, path=course_path, materials=sorted(materials))

    # ------------------------------------------------------------------
    # 2) data/raw + data/index/manifest.json (new layout)
    # ------------------------------------------------------------------

    raw_dir = os.path.join(data_dir, "raw")
    index_dir = os.path.join(data_dir, "index")
    manifest_path = os.path.join(index_dir, "manifest.json")

    if not courses and os.path.isdir(raw_dir):
        manifest = None
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
            except Exception:
                manifest = None

        # Top-level subfolders under data/raw are treated as courses.
        top_level_dirs = [
            d
            for d in sorted(os.listdir(raw_dir))
            if os.path.isdir(os.path.join(raw_dir, d))
        ]

        def _collect_materials(root_path: str) -> List[str]:
            mats: List[str] = []
            for r, _, files in os.walk(root_path):
                for f in files:
                    if f.lower().endswith((".pdf", ".txt", ".md", ".py", ".ipynb", ".json")):
                        mats.append(_safe_relpath(os.path.join(r, f), data_dir))
            return sorted(mats)

        if top_level_dirs:
            for d in top_level_dirs:
                course_path = os.path.join(raw_dir, d)
                materials = _collect_materials(course_path)

                # Add manifest + extracted json paths (if present) for display.
                if os.path.exists(manifest_path):
                    materials.insert(0, _safe_relpath(manifest_path, data_dir))
                if manifest and isinstance(manifest.get("files"), dict):
                    prefix = f"{d}/"
                    for rel, meta in manifest["files"].items():
                        if rel.startswith(prefix):
                            idx = meta.get("index_json")
                            if idx:
                                materials.append(_safe_relpath(idx, data_dir))
                    materials = sorted(set(materials))

                courses[d] = CourseInfo(course_id=d, path=course_path, materials=materials)

        else:
            # No subfolders in data/raw: treat the whole raw folder as one course.
            materials = _collect_materials(raw_dir)
            if os.path.exists(manifest_path):
                materials.insert(0, _safe_relpath(manifest_path, data_dir))
            if manifest and isinstance(manifest.get("files"), dict):
                for meta in manifest["files"].values():
                    idx = meta.get("index_json")
                    if idx:
                        materials.append(_safe_relpath(idx, data_dir))
                materials = sorted(set(materials))

            courses["RAW"] = CourseInfo(course_id="RAW", path=raw_dir, materials=materials)

    fallback_path = os.path.join(data_dir, fallback_index)
    if not courses and os.path.exists(fallback_path):
        courses["LLM-LAB1"] = CourseInfo(
            course_id="LLM-LAB1",
            path=data_dir,
            materials=[fallback_index, "slides/LLM-LAB1.pdf"],
        )

    return courses
