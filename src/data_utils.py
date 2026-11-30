"""Dataset discovery, exploratory summaries, and leakage checks for KOA radiographs."""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

KL_GRADE_LABELS: dict[int, str] = {
    0: "Grade 0 (Healthy)",
    1: "Grade 1 (Doubtful)",
    2: "Grade 2 (Minimal)",
    3: "Grade 3 (Moderate)",
    4: "Grade 4 (Severe)",
}

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
)

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass(frozen=True)
class DatasetSummary:
    """Container for dataset count tables and image/pixel statistics."""

    counts_table: pd.DataFrame
    percentages_table: pd.DataFrame
    formatted_counts_table: pd.DataFrame
    image_stats_table: pd.DataFrame


def _has_expected_structure(
    candidate: Path,
    required_splits: tuple[str, ...],
    expected_classes: tuple[str, ...],
) -> bool:
    """Return True if candidate contains all split directories with class subfolders."""
    if not candidate.is_dir():
        return False
    for split in required_splits:
        split_dir = candidate / split
        if not split_dir.is_dir():
            return False
        for cls_name in expected_classes:
            if not (split_dir / cls_name).is_dir():
                return False
    return True


def discover_dataset_root(
    base_dir: str | Path = "data",
    required_splits: tuple[str, ...] = ("train", "val", "test"),
    expected_classes: tuple[str, ...] = ("0", "1", "2", "3", "4"),
) -> Path:
    """Auto-detect the root directory containing train/val/test and 0-4 subfolders.

    Searches ``base_dir`` first and then performs a breadth-first traversal of
    subdirectories so nested Kaggle archive extractions are resolved automatically.
    """
    base_path = Path(base_dir).resolve()
    if not base_path.exists():
        raise FileNotFoundError(
            f"Base data directory does not exist: {base_path}. "
            "Place the extracted Kaggle KOA dataset inside 'data/'."
        )

    queue: deque[Path] = deque([base_path])
    while queue:
        current = queue.popleft()
        if _has_expected_structure(current, required_splits, expected_classes):
            return current
        subdirs = sorted(
            (p for p in current.iterdir() if p.is_dir() and not p.name.startswith(".")),
            key=lambda p: p.name.lower(),
        )
        queue.extend(subdirs)

    raise FileNotFoundError(
        f"Could not locate splits {required_splits} with class folders "
        f"{expected_classes} anywhere inside {base_path}."
    )


def collect_dataset_records(
    dataset_root: str | Path,
    splits: tuple[str, ...] = ("train", "val", "test"),
    expected_classes: tuple[str, ...] = ("0", "1", "2", "3", "4"),
) -> pd.DataFrame:
    """Index all radiograph image files across splits and KL grades into a DataFrame."""
    root = Path(dataset_root)
    records: list[dict[str, Any]] = []

    for split in splits:
        split_dir = root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Expected split directory not found: {split_dir}")
        for cls_name in expected_classes:
            cls_dir = split_dir / cls_name
            if not cls_dir.is_dir():
                raise FileNotFoundError(f"Expected class directory not found: {cls_dir}")
            grade = int(cls_name)
            files = sorted(
                (
                    p
                    for p in cls_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                ),
                key=lambda p: p.name.lower(),
            )
            for file_path in files:
                records.append(
                    {
                        "split": split,
                        "grade": grade,
                        "grade_label": KL_GRADE_LABELS.get(grade, f"Grade {grade}"),
                        "filename": file_path.name,
                        "path": str(file_path),
                    }
                )

    df = pd.DataFrame.from_records(records)
    if df.empty:
        raise ValueError(f"No valid image files found under {root}")
    return df


def compute_dataset_summary(
    records_df: pd.DataFrame,
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> DatasetSummary:
    """Compute exact split/grade counts, dimensions, colour modes, and pixel stats."""
    grades = sorted(records_df["grade"].unique().tolist())

    counts_ct = pd.crosstab(records_df["split"], records_df["grade"])
    counts_ct = counts_ct.reindex(index=list(splits), columns=grades, fill_value=0)
    counts_ct.columns = [f"Grade {g}" for g in grades]
    counts_ct["Total"] = counts_ct.sum(axis=1)

    total_row = counts_ct.sum(axis=0).to_frame().T
    total_row.index = ["Total"]
    counts_table = pd.concat([counts_ct, total_row], axis=0)
    counts_table.index.name = "Split"

    # Within-split percentage table
    grade_cols = [f"Grade {g}" for g in grades]
    pct_table = counts_table[grade_cols].div(counts_table["Total"], axis=0) * 100.0
    pct_table["Total"] = 100.0

    formatted_df = pd.DataFrame(index=counts_table.index, columns=counts_table.columns)
    for col in grade_cols:
        formatted_df[col] = [
            f"{int(cnt):,} ({pct:.1f}%)"
            for cnt, pct in zip(counts_table[col], pct_table[col])
        ]
    overall_total = int(counts_table.loc["Total", "Total"])
    formatted_df["Total"] = [
        f"{int(cnt):,} ({(cnt / overall_total) * 100.0:.1f}%)"
        for cnt in counts_table["Total"]
    ]

    # Exact per-split image dimension, colour mode, and pixel intensity statistics
    split_accum: dict[str, dict[str, Any]] = {
        s: {
            "count": 0,
            "dims": set(),
            "modes": set(),
            "sum_px": 0.0,
            "sum_sq_px": 0.0,
            "num_px": 0,
            "min_px": 255,
            "max_px": 0,
        }
        for s in splits
    }

    for row in records_df.itertuples(index=False):
        acc = split_accum[row.split]
        with Image.open(row.path) as img:
            acc["count"] += 1
            acc["dims"].add(img.size)  # (width, height)
            acc["modes"].add(img.mode)
            arr = np.asarray(img, dtype=np.float64)
        acc["sum_px"] += float(arr.sum())
        acc["sum_sq_px"] += float(np.square(arr).sum())
        acc["num_px"] += int(arr.size)
        acc["min_px"] = min(acc["min_px"], int(arr.min()))
        acc["max_px"] = max(acc["max_px"], int(arr.max()))

    stats_rows: list[dict[str, Any]] = []
    overall_dims: set[tuple[int, int]] = set()
    overall_modes: set[str] = set()
    overall_count = 0
    overall_sum = 0.0
    overall_sum_sq = 0.0
    overall_num_px = 0
    overall_min = 255
    overall_max = 0

    for s in splits:
        acc = split_accum[s]
        mean_val = acc["sum_px"] / acc["num_px"]
        var_val = max(0.0, (acc["sum_sq_px"] / acc["num_px"]) - (mean_val**2))
        std_val = float(np.sqrt(var_val))
        dims_str = ", ".join(f"{w}x{h}" for w, h in sorted(acc["dims"]))
        modes_str = ", ".join(sorted(acc["modes"]))
        stats_rows.append(
            {
                "Split": s,
                "Images": acc["count"],
                "Dimensions (WxH)": dims_str,
                "Colour Mode": modes_str,
                "Pixel Mean": round(mean_val, 2),
                "Pixel Std": round(std_val, 2),
                "Pixel Min": acc["min_px"],
                "Pixel Max": acc["max_px"],
            }
        )
        overall_dims.update(acc["dims"])
        overall_modes.update(acc["modes"])
        overall_count += acc["count"]
        overall_sum += acc["sum_px"]
        overall_sum_sq += acc["sum_sq_px"]
        overall_num_px += acc["num_px"]
        overall_min = min(overall_min, acc["min_px"])
        overall_max = max(overall_max, acc["max_px"])

    ov_mean = overall_sum / overall_num_px
    ov_std = float(np.sqrt(max(0.0, (overall_sum_sq / overall_num_px) - (ov_mean**2))))
    stats_rows.append(
        {
            "Split": "Overall",
            "Images": overall_count,
            "Dimensions (WxH)": ", ".join(f"{w}x{h}" for w, h in sorted(overall_dims)),
            "Colour Mode": ", ".join(sorted(overall_modes)),
            "Pixel Mean": round(ov_mean, 2),
            "Pixel Std": round(ov_std, 2),
            "Pixel Min": overall_min,
            "Pixel Max": overall_max,
        }
    )

    image_stats_table = pd.DataFrame(stats_rows).set_index("Split")
    return DatasetSummary(
        counts_table=counts_table,
        percentages_table=pct_table,
        formatted_counts_table=formatted_df,
        image_stats_table=image_stats_table,
    )


def _compute_md5(file_path: str | Path, chunk_size: int = 65536) -> str:
    """Compute hex MD5 digest for an image file."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def _phash_to_uint64(phash_obj: imagehash.ImageHash) -> np.uint64:
    """Convert an 8x8 ImageHash boolean matrix to a 64-bit unsigned integer."""
    bits = np.asarray(phash_obj.hash, dtype=np.uint8).ravel()
    if bits.size != 64:
        raise ValueError(f"Expected 64-bit perceptual hash, got {bits.size} bits.")
    packed = np.packbits(bits)
    return np.uint64(int.from_bytes(packed.tobytes(), byteorder="big"))


def _pairwise_hamming_cross_split(
    hashes_a: np.ndarray,
    hashes_b: np.ndarray,
    threshold: int,
) -> list[tuple[int, int, int]]:
    """Find (idx_a, idx_b, distance) pairs where Hamming distance <= threshold."""
    matches: list[tuple[int, int, int]] = []
    if hashes_a.size == 0 or hashes_b.size == 0:
        return matches

    # Process in chunks to keep memory bounded even on larger splits.
    chunk_size = 512
    for start in range(0, len(hashes_a), chunk_size):
        chunk = hashes_a[start : start + chunk_size]
        xor_vals = np.bitwise_xor(chunk[:, None], hashes_b[None, :])
        xor_bytes = xor_vals.view(np.uint8).reshape(len(chunk), len(hashes_b), 8)
        dists = _POPCOUNT_LUT[xor_bytes].sum(axis=2)
        rows, cols = np.where(dists <= threshold)
        for r, c in zip(rows.tolist(), cols.tolist()):
            matches.append((start + r, c, int(dists[r, c])))
    return matches


def check_duplicates_and_leakage(
    records_df: pd.DataFrame,
    phash_threshold: int = 4,
    hash_size: int = 8,
) -> dict[str, Any]:
    """Audit train/val/test splits for exact MD5 and perceptual (pHash) duplicates.

    Parameters
    ----------
    records_df:
        DataFrame returned by ``collect_dataset_records``.
    phash_threshold:
        Maximum Hamming distance (inclusive) to flag cross-split near-duplicates.
        Exact perceptual matches correspond to distance 0.
    hash_size:
        Hash grid size passed to ``imagehash.phash`` (default 8 -> 64-bit hash).
    """
    md5_list: list[str] = []
    phash_str_list: list[str] = []
    phash_u64_list: list[np.uint64] = []

    for file_path in records_df["path"]:
        md5_list.append(_compute_md5(file_path))
        with Image.open(file_path) as img:
            ph = imagehash.phash(img.convert("L"), hash_size=hash_size)
        phash_str_list.append(str(ph))
        phash_u64_list.append(_phash_to_uint64(ph))

    hashed_df = records_df.copy()
    hashed_df["md5"] = md5_list
    hashed_df["phash"] = phash_str_list
    hashed_df["phash_u64"] = phash_u64_list

    # 1. MD5 exact duplicates (cross-split and within-split)
    md5_split_counts = hashed_df.groupby("md5")["split"].nunique()
    leaked_md5_keys = set(md5_split_counts[md5_split_counts > 1].index)
    cross_split_md5_df = hashed_df[hashed_df["md5"].isin(leaked_md5_keys)].sort_values(
        ["md5", "split", "filename"]
    )

    md5_within_dups = hashed_df[
        hashed_df.duplicated(subset=["split", "md5"], keep=False)
    ].sort_values(["split", "md5", "filename"])

    # 2. Perceptual hash exact matches (Hamming distance == 0)
    phash_split_counts = hashed_df.groupby("phash")["split"].nunique()
    leaked_phash_keys = set(phash_split_counts[phash_split_counts > 1].index)
    cross_split_phash_exact_df = hashed_df[
        hashed_df["phash"].isin(leaked_phash_keys)
    ].sort_values(["phash", "split", "filename"])

    phash_within_dups = hashed_df[
        hashed_df.duplicated(subset=["split", "phash"], keep=False)
    ].sort_values(["split", "phash", "filename"])

    # 3. Cross-split near-duplicate pHash pairs (Hamming distance <= phash_threshold)
    split_names = sorted(hashed_df["split"].unique().tolist())
    near_pair_rows: list[dict[str, Any]] = []
    for i, split_a in enumerate(split_names):
        df_a = hashed_df[hashed_df["split"] == split_a].reset_index(drop=True)
        hashes_a = df_a["phash_u64"].to_numpy(dtype=np.uint64)
        for split_b in split_names[i + 1 :]:
            df_b = hashed_df[hashed_df["split"] == split_b].reset_index(drop=True)
            hashes_b = df_b["phash_u64"].to_numpy(dtype=np.uint64)
            for idx_a, idx_b, dist in _pairwise_hamming_cross_split(
                hashes_a, hashes_b, threshold=phash_threshold
            ):
                row_a = df_a.iloc[idx_a]
                row_b = df_b.iloc[idx_b]
                near_pair_rows.append(
                    {
                        "split_a": split_a,
                        "grade_a": int(row_a["grade"]),
                        "file_a": row_a["filename"],
                        "split_b": split_b,
                        "grade_b": int(row_b["grade"]),
                        "file_b": row_b["filename"],
                        "phash_a": row_a["phash"],
                        "phash_b": row_b["phash"],
                        "hamming_distance": dist,
                    }
                )

    cross_split_phash_pairs_df = pd.DataFrame(near_pair_rows)

    n_cross_md5_groups = len(leaked_md5_keys)
    n_cross_phash_exact_groups = len(leaked_phash_keys)
    n_cross_phash_near_pairs = len(cross_split_phash_pairs_df)
    n_within_md5_groups = (
        int(md5_within_dups.groupby(["split", "md5"]).ngroups)
        if not md5_within_dups.empty
        else 0
    )
    n_within_phash_groups = (
        int(phash_within_dups.groupby(["split", "phash"]).ngroups)
        if not phash_within_dups.empty
        else 0
    )

    summary_table = pd.DataFrame(
        [
            {
                "Check": "Cross-split exact duplicates (MD5)",
                "Unique Hashes / Pairs Flagged": n_cross_md5_groups,
                "Images Involved": len(cross_split_md5_df),
                "Status": "PASS (No Leakage)" if n_cross_md5_groups == 0 else "LEAKAGE DETECTED",
            },
            {
                "Check": "Cross-split exact perceptual matches (pHash dist = 0)",
                "Unique Hashes / Pairs Flagged": n_cross_phash_exact_groups,
                "Images Involved": len(cross_split_phash_exact_df),
                "Status": (
                    "PASS (No Leakage)"
                    if n_cross_phash_exact_groups == 0
                    else "LEAKAGE DETECTED"
                ),
            },
            {
                "Check": f"Cross-split near-duplicate pairs (pHash dist <= {phash_threshold})",
                "Unique Hashes / Pairs Flagged": n_cross_phash_near_pairs,
                "Images Involved": n_cross_phash_near_pairs * 2,
                "Status": (
                    "PASS (None Flagged)"
                    if n_cross_phash_near_pairs == 0
                    else "REVIEW FLAGGED PAIRS"
                ),
            },
            {
                "Check": "Within-split exact duplicates (MD5)",
                "Unique Hashes / Pairs Flagged": n_within_md5_groups,
                "Images Involved": len(md5_within_dups),
                "Status": "PASS" if n_within_md5_groups == 0 else "DUPLICATES FOUND",
            },
            {
                "Check": "Within-split exact perceptual matches (pHash dist = 0)",
                "Unique Hashes / Pairs Flagged": n_within_phash_groups,
                "Images Involved": len(phash_within_dups),
                "Status": "PASS" if n_within_phash_groups == 0 else "DUPLICATES FOUND",
            },
        ]
    )

    return {
        "summary_table": summary_table,
        "hashed_records": hashed_df.drop(columns=["phash_u64"]),
        "cross_split_md5_df": cross_split_md5_df.drop(columns=["phash_u64"], errors="ignore"),
        "cross_split_phash_exact_df": cross_split_phash_exact_df.drop(
            columns=["phash_u64"], errors="ignore"
        ),
        "cross_split_phash_pairs_df": cross_split_phash_pairs_df,
        "within_split_md5_df": md5_within_dups.drop(columns=["phash_u64"], errors="ignore"),
        "within_split_phash_df": phash_within_dups.drop(columns=["phash_u64"], errors="ignore"),
    }


def extract_patient_id(filename: str) -> str:
    """Extract the leading numeric OAI patient ID prefix from a radiograph filename."""
    stem = Path(str(filename)).stem
    digits: list[str] = []
    for ch in stem:
        if ch.isdigit():
            digits.append(ch)
        else:
            break
    return "".join(digits) if digits else stem[:7]


def verify_cross_split_patient_overlap(pairs_df: pd.DataFrame) -> dict[str, Any]:
    """Programmatically verify patient ID overlap across all flagged pHash pairs."""
    if pairs_df.empty:
        return {
            "total_pairs": 0,
            "same_patient_pairs": 0,
            "overlap_pct": 0.0,
            "distinct_patient_pairs": 0,
            "flagged_same_patient_df": pairs_df.copy(),
        }

    checked_df = pairs_df.copy()
    checked_df["patient_a"] = checked_df["file_a"].map(extract_patient_id)
    checked_df["patient_b"] = checked_df["file_b"].map(extract_patient_id)
    checked_df["same_patient"] = checked_df["patient_a"] == checked_df["patient_b"]
    same_df = checked_df[checked_df["same_patient"]].copy()

    total = len(checked_df)
    n_same = len(same_df)
    return {
        "total_pairs": total,
        "same_patient_pairs": n_same,
        "overlap_pct": (n_same / total) * 100.0,
        "distinct_patient_pairs": total - n_same,
        "flagged_same_patient_df": same_df,
    }
