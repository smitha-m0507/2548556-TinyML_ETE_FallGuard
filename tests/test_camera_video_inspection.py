import json
import tempfile
import unittest
from pathlib import Path

from src.camera.video_inspection import (
    ADL_DIRECTORY,
    FALL_DIRECTORY,
    discover_videos,
    inspect_all_videos,
)


class CameraVideoInspectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = inspect_all_videos(ADL_DIRECTORY, FALL_DIRECTORY)

    def test_actual_dataset_counts_and_formats(self) -> None:
        self.assertEqual(self.audit["video_count"], 11)
        self.assertEqual(self.audit["folder_counts"], {"ADL": 8, "FALL": 3})
        self.assertEqual(self.audit["format_counts"], {".mp4": 11})

    def test_all_existing_videos_are_readable(self) -> None:
        self.assertEqual(self.audit["unreadable_videos"], [])
        self.assertEqual(self.audit["frame_count_mismatches"], [])
        for video in self.audit["videos"]:
            self.assertTrue(video["readable"])
            self.assertGreater(video["decoded_frame_count"], 0)
            self.assertGreater(video["duration_seconds"], 0.0)

    def test_metadata_is_consistent_across_all_videos(self) -> None:
        self.assertEqual(len(self.audit["fps_values"]), 1)
        self.assertAlmostEqual(self.audit["fps_values"][0], 29.97, places=2)
        self.assertEqual(
            self.audit["dimensions"],
            [{"width": 854, "height": 480}],
        )
        self.assertEqual(self.audit["duplicate_video_groups"], [])

    def test_discovery_does_not_include_missing_extension_or_folder(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adl = root / "adl"
            fall = root / "fall"
            adl.mkdir()
            fall.mkdir()
            (adl / "not-a-video.txt").write_text("text", encoding="utf-8")

            records = discover_videos(adl, fall)

        self.assertEqual(records, [])


if __name__ == "__main__":
    unittest.main()
