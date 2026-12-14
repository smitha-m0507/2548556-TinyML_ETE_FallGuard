import unittest

import numpy as np

from src.preprocess_umafall import (
    normalize_splits,
    resample_recording,
    split_by_participant,
)


class UMAFallPreprocessingTests(unittest.TestCase):
    def test_resampling_handles_duplicate_timestamps(self) -> None:
        timestamps = np.array([0.0, 0.0, 1.0, 2.0])
        values = np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 2.0, 2.0],
                [4.0, 4.0, 4.0],
                [6.0, 6.0, 6.0],
            ]
        )

        sequence = resample_recording(timestamps, values, target_length=3)

        self.assertEqual(sequence.shape, (3, 3))
        np.testing.assert_allclose(sequence[:, 0], [1.0, 4.0, 6.0])

    def test_resampling_rejects_non_finite_data(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            resample_recording(
                np.array([0.0, 1.0]),
                np.array([[0.0, 0.0, 0.0], [np.nan, 1.0, 2.0]]),
                target_length=3,
            )

    def test_split_keeps_participants_disjoint_and_labels_present(self) -> None:
        participant_ids = []
        labels = []
        for participant_number in range(12):
            participant_id = f"Subject_{participant_number:02d}"
            participant_ids.extend([participant_id, participant_id])
            labels.extend([0, participant_number % 2])

        splits = split_by_participant(participant_ids, labels)
        participant_sets = {
            name: {participant_ids[index] for index in indices}
            for name, indices in splits.items()
        }

        self.assertFalse(participant_sets["train"] & participant_sets["validation"])
        self.assertFalse(participant_sets["train"] & participant_sets["test"])
        self.assertFalse(participant_sets["validation"] & participant_sets["test"])
        for indices in splits.values():
            self.assertEqual(set(np.asarray(labels)[indices]), {0, 1})

    def test_normalization_uses_training_values_only(self) -> None:
        training = np.array([[[0.0, 2.0, 4.0]], [[2.0, 4.0, 8.0]]])
        validation = np.array([[[100.0, 100.0, 100.0]]])
        test = np.array([[[-100.0, -100.0, -100.0]]])

        normalized_training, others, mean, standard_deviation = normalize_splits(
            training,
            {"validation": validation, "test": test},
        )

        np.testing.assert_allclose(mean, [1.0, 3.0, 6.0])
        np.testing.assert_allclose(normalized_training.mean(axis=(0, 1)), 0.0)
        self.assertGreater(float(others["validation"].mean()), 0.0)
        self.assertLess(float(others["test"].mean()), 0.0)
        self.assertEqual(standard_deviation.shape, (3,))


if __name__ == "__main__":
    unittest.main()
