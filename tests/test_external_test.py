"""Logic-only tests for the external paired test sets."""

import unittest

from scripts.build_external_test import (
    COMBINATIONS,
    SNR_SCHEDULE,
    combo_for,
    qt_source_record,
    window_starts,
)


class ExternalTestProtocolTest(unittest.TestCase):
    def test_28_views_form_complete_balanced_grid(self):
        cases = [(combo_for(clean, view), SNR_SCHEDULE[view])
                 for clean in range(7) for view in range(4)]
        self.assertEqual(len(cases), 28)
        self.assertEqual(len(set(cases)), 28)
        self.assertEqual({combo for combo, _ in cases}, set(COMBINATIONS))

    def test_qt_source_record_is_parsed_for_deduplication(self):
        self.assertEqual(
            qt_source_record(["Produced by xform from record 100, beginning at 0:00"], "sel100"),
            "100")
        self.assertEqual(qt_source_record([], "sel30"), "sel30")

    def test_window_positions_are_fixed_and_in_range(self):
        self.assertEqual(window_starts(10000, 500, 10.0, False), [2500])
        starts = window_starts(225000, 250, 10.0, True)
        self.assertEqual(len(starts), 3)
        self.assertEqual(len(set(starts)), 3)
        for start in starts:
            self.assertGreaterEqual(start, 0)
            self.assertLessEqual(start + 2500, 225000)


if __name__ == "__main__":
    unittest.main()