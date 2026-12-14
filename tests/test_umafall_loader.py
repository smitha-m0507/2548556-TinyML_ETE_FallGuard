import tempfile
import unittest
from pathlib import Path

from src.umafall_loader import (
    COLUMN_NAMES,
    load_umafall_csv,
    read_umafall_metadata,
)


class UMAFallLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.temp_directory.name) / "sample.csv"
        self.csv_path.write_text(
            "% Name: Test Subject\n"
            "% Type of Movement: ADL\n"
            "% Type of Movement: FALSE\n"
            "102;1;-0.1387;0.8868;0.3310;0;0\n"
            "103;2;1.1000;1.2000;1.3000;1;2\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temp_directory.cleanup()

    def test_loader_uses_actual_seven_column_schema(self) -> None:
        data = load_umafall_csv(self.csv_path)

        self.assertEqual(list(data.columns), ["source_file"] + COLUMN_NAMES)
        self.assertEqual(len(data), 2)
        self.assertEqual(data.iloc[0]["timestamp"], 102.0)
        self.assertEqual(data.iloc[1]["sensor_id"], 2)

    def test_sensor_type_filter(self) -> None:
        data = load_umafall_csv(self.csv_path, sensor_types=[0])

        self.assertEqual(len(data), 1)
        self.assertEqual(data.iloc[0]["sensor_type"], 0)

    def test_sensor_id_filter(self) -> None:
        data = load_umafall_csv(self.csv_path, sensor_ids=[2])

        self.assertEqual(len(data), 1)
        self.assertEqual(data.iloc[0]["sensor_id"], 2)

    def test_loader_accepts_trailing_empty_columns(self) -> None:
        self.csv_path.write_text(
            "% Name: Test Subject\n"
            "102;1;-0.1387;0.8868;0.3310;0;0;;;;\n",
            encoding="utf-8",
        )

        data = load_umafall_csv(self.csv_path, strict=True)

        self.assertEqual(len(data), 1)
        self.assertEqual(data.iloc[0]["sensor_id"], 0)

    def test_strict_loader_rejects_malformed_rows(self) -> None:
        self.csv_path.write_text(
            "% Name: Test Subject\n"
            "102;1;not-a-number;0.8868;0.3310;0;0\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "malformed data row"):
            load_umafall_csv(self.csv_path, strict=True)

    def test_metadata_reader(self) -> None:
        metadata = read_umafall_metadata(self.csv_path)

        self.assertEqual(metadata["Name"], "Test Subject")
        self.assertIn("Type of Movement", metadata)

    def test_missing_file_has_clear_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_umafall_csv(Path(self.temp_directory.name) / "missing.csv")


if __name__ == "__main__":
    unittest.main()
