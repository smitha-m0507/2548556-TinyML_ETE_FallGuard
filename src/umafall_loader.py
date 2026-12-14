"""Loader for the UMAFall CSV files in this project."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterable, Optional, Union

import pandas as pd


LOGGER = logging.getLogger(__name__)

COLUMN_NAMES = [
    "timestamp",
    "sample_number",
    "x_axis",
    "y_axis",
    "z_axis",
    "sensor_type",
    "sensor_id",
]


def read_umafall_metadata(csv_path: Union[str, Path]) -> Dict[str, str]:
    """Read text metadata lines that begin with '%'."""
    path = Path(csv_path)
    metadata: Dict[str, str] = {}

    with path.open("r", encoding="utf-8", errors="replace") as csv_file:
        for line in csv_file:
            stripped_line = line.strip()
            if not stripped_line.startswith("%"):
                continue

            text = stripped_line.lstrip("%").strip()
            if ":" not in text:
                continue

            key, value = text.split(":", 1)
            key = key.strip()
            value = value.strip()
            if key and value:
                metadata[key] = value

    return metadata


def load_umafall_csv(
    csv_path: Union[str, Path],
    sensor_types: Optional[Iterable[int]] = None,
    sensor_ids: Optional[Iterable[int]] = None,
    strict: bool = False,
) -> pd.DataFrame:
    """Load verified numeric rows from one UMAFall CSV file.

    The loader does not assume that the timestamp is in milliseconds or seconds.
    Timestamp values are preserved exactly as numeric values.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"UMAFall CSV not found: {path}")

    numeric_rows = []
    invalid_row_numbers = []

    with path.open("r", encoding="utf-8-sig", errors="replace") as csv_file:
        for line_number, line in enumerate(csv_file, start=1):
            stripped_line = line.strip()
            if not stripped_line or stripped_line.startswith("%"):
                continue

            fields = [field.strip() for field in stripped_line.split(";")]
            while fields and not fields[-1]:
                fields.pop()
            if len(fields) != 7:
                invalid_row_numbers.append(line_number)
                continue

            try:
                numeric_rows.append(
                    [
                        float(fields[0]),
                        int(float(fields[1])),
                        float(fields[2]),
                        float(fields[3]),
                        float(fields[4]),
                        int(float(fields[5])),
                        int(float(fields[6]))
                    ]
                )
            except ValueError:
                invalid_row_numbers.append(line_number)

    if invalid_row_numbers:
        if strict:
            line_numbers = ", ".join(map(str, invalid_row_numbers[:5]))
            raise ValueError(
                f"Found {len(invalid_row_numbers)} malformed data row(s) in "
                f"{path}; first line numbers: {line_numbers}"
            )
        LOGGER.warning(
            "Skipped %d malformed data row(s) in %s",
            len(invalid_row_numbers),
            path,
        )

    if not numeric_rows:
        raise ValueError(f"No valid UMAFall numeric rows found in {path}")

    data = pd.DataFrame(numeric_rows, columns=COLUMN_NAMES)

    if sensor_types is not None:
        allowed_types = set(sensor_types)
        data = data[data["sensor_type"].isin(allowed_types)]

    if sensor_ids is not None:
        allowed_ids = set(sensor_ids)
        data = data[data["sensor_id"].isin(allowed_ids)]

    if data.empty:
        raise ValueError(f"No rows remain after applying sensor filters: {path}")

    data.insert(0, "source_file", path.name)
    LOGGER.debug("Loaded %d rows from %s", len(data), path)
    return data


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    sample_file = (
        Path(__file__).resolve().parents[1]
        / "dataset"
        / "raw"
        / "UMAFall_Dataset"
        / "UMAFall_Subject_01_ADL_Aplausing_1_2017-04-14_23-38-23.csv"
    )
    data = load_umafall_csv(sample_file, sensor_types=[0])
    print(data.head())
    print(f"Rows loaded: {len(data)}")
    print(f"Sensor IDs: {sorted(data['sensor_id'].unique())}")


if __name__ == "__main__":
    main()
