import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from homr.model import MultiStaff, Staff, StaffPoint
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.staff_parsing import (
    _blank_after_bass_clef,
    _blank_after_merged_bass_clef,
    _ensure_same_number_of_staffs,
    _get_number_of_voices,
    _mark_unprinted_meter,
)
from homr.transformer.vocabulary import EncodedSymbol


def make_staff(number: int, is_grandstaff: bool = False) -> Staff:
    y_points = [10 * i + 100 * float(number) for i in range(5)]
    staff = Staff([StaffPoint(0.0, y_points, 0)])
    staff.is_grandstaff = is_grandstaff
    return staff


def make_row(number: int, is_grandstaff: bool = False) -> MultiStaff:
    return MultiStaff([make_staff(number, is_grandstaff)], [])


def _layouts(result: list[MultiStaff]) -> list[list[bool]]:
    return [[s.is_grandstaff for s in row.staffs] for row in result]


class TestStaffParsing(unittest.TestCase):
    def test_bass_clef_prefix_requires_blank_readable_interlines(self) -> None:
        prefix = np.full((32, 72), 190, dtype=np.uint8)
        prefix[2:6, 22:26] = 70
        prefix[2:14, 32:41] = 70
        prefix[18:22, 25:37] = 70
        prefix[2:6, 43:47] = 70
        prefix[10:14, 43:47] = 70
        self.assertTrue(_blank_after_bass_clef(prefix, 10))

        printed = prefix.copy()
        printed[2:14, 51:55] = 65
        printed[10:14, 51:59] = 65
        printed[18:30, 54:59] = 65
        printed[23:29, 50:54] = 65
        self.assertFalse(_blank_after_bass_clef(printed, 10))
        # Faint residual ink still makes the result inconclusive.
        faint = prefix.copy()
        faint[18:22, 53:58] = 150
        self.assertFalse(_blank_after_bass_clef(faint, 10))
        leading_ink = prefix.copy()
        leading_ink[10:14, 8:16] = 60
        leading_ink[18:22, 8:16] = 60
        self.assertFalse(_blank_after_bass_clef(leading_ink, 10))
        self.assertFalse(_blank_after_bass_clef(prefix[:, 42:], 10))
        dotless = prefix.copy()
        dotless[10:14, 43:47] = 190
        self.assertFalse(_blank_after_bass_clef(dotless, 10))

    def test_fragmented_bass_clef_requires_a_complete_opening_divider_pair(self) -> None:
        prefix = np.full((32, 132), 190, dtype=np.uint8)
        prefix[:, 32:44] = 70
        prefix[:, 47:54] = 70
        prefix[2:6, 60:70] = 70
        prefix[4:6, 72:73] = 70
        prefix[2:6, 82:90] = 70
        prefix[10:14, 82:94] = 70
        prefix[18:22, 74:86] = 70
        prefix[2:6, 98:103] = 70
        prefix[10:14, 97:104] = 70
        prefix[10:14, 95:96] = 145
        prefix[26:30, 20:23] = 145
        self.assertTrue(_blank_after_bass_clef(prefix, 13))

        for row in (2, 10, 18, 26):
            with self.subTest(staff_space=row):
                printed = prefix.copy()
                printed[row : row + 4, 110:115] = 65
                self.assertFalse(_blank_after_bass_clef(printed, 13))
        faint = prefix.copy()
        faint[18:22, 110:113] = 151
        self.assertFalse(_blank_after_bass_clef(faint, 13))

        self.assertFalse(_blank_after_bass_clef(prefix[:, 39:], 13))
        self.assertFalse(_blank_after_bass_clef(prefix[:, 46:], 13))
        self.assertFalse(_blank_after_bass_clef(prefix[:, 97:], 13))
        stems_or_lyrics = prefix.copy()
        stems_or_lyrics[:18, 32:44] = 190
        stems_or_lyrics[22:, 47:54] = 190
        self.assertFalse(_blank_after_bass_clef(stems_or_lyrics, 13))

    def test_merged_bass_dots_require_clear_context_and_reject_faint_ink(self) -> None:
        import cv2

        unit, limit = 14.325, 175
        prefix = np.full((32, 193), 190, dtype=np.uint8)
        prefix[:, 80:104] = 50
        prefix[2:6, 107:118] = 60
        prefix[2:6, 127:139] = 60
        prefix[2:6, 142:150] = 60
        prefix[10:14, 110:117] = 60
        prefix[10:14, 127:150] = 60
        prefix[10:12, 138:142] = 120
        prefix[12:14, 138:142] = 160
        prefix[18:22, 118:136] = 60
        self.assertTrue(_blank_after_merged_bass_clef(prefix, unit, limit))
        self.assertFalse(_blank_after_merged_bass_clef(prefix[:, :limit], unit, limit))
        for row in (2, 10, 18, 26):
            for x in (151, 158, 166, 172, 174):
                with self.subTest(row=row, x=x):
                    marked = prefix.copy()
                    marked[row : row + 4, x : min(x + 3, limit)] -= 20
                    self.assertFalse(_blank_after_merged_bass_clef(marked, unit, limit))
        for x in (151, 155, 160, 165):
            with self.subTest(printed_meter_x=x):
                mask = np.zeros_like(prefix)
                cv2.putText(mask, "6", (x, 13), cv2.FONT_HERSHEY_SIMPLEX, .38, 255, 1, cv2.LINE_AA)
                cv2.putText(mask, "4", (x, 29), cv2.FONT_HERSHEY_SIMPLEX, .38, 255, 1, cv2.LINE_AA)
                marked = np.clip(prefix.astype(float) - mask.astype(float) * 40 / 255, 0, 255).astype(np.uint8)
                self.assertFalse(_blank_after_merged_bass_clef(marked, unit, limit))
        # Missing one of the two local minima is uncertain, as is a clipped clef.
        dotless = prefix.copy()
        dotless[2:6, 142:150] = 190
        self.assertFalse(_blank_after_merged_bass_clef(dotless, unit, limit))
        self.assertFalse(_blank_after_merged_bass_clef(prefix[:, 85:], unit, limit - 85))

    def test_bass_opening_without_proven_absence_stays_ambiguous(self) -> None:
        image = np.zeros((32, 32), dtype=np.uint8)
        for ending in ([EncodedSymbol("note_4", "C3")], [EncodedSymbol("rest_4")], []):
            with self.subTest(ending=ending):
                time = EncodedSymbol("timeSignature/4")
                symbols = [EncodedSymbol("clef_F4"), time, *ending]
                with patch("homr.staff_parsing._bass_staff_prefix", return_value=None):
                    _mark_unprinted_meter(make_staff(1), image, symbols)
                self.assertTrue(time.ambiguous_time_signature)
                self.assertFalse(time.unprinted_time_signature)

        time = EncodedSymbol("timeSignature/4")
        symbols = [time, EncodedSymbol("note_4", "C3")]
        _mark_unprinted_meter(make_staff(1), image, symbols)
        self.assertTrue(time.ambiguous_time_signature)

        time = EncodedSymbol("timeSignature/4")
        symbols = [EncodedSymbol("clef_G2"), time, EncodedSymbol("note_4", "C4")]
        _mark_unprinted_meter(make_staff(1), image, symbols)
        self.assertFalse(time.ambiguous_time_signature)

    def test_visible_stacked_numerals_do_not_become_proven_absent(self) -> None:
        import cv2

        unit, limit = 14.325, 175
        prefix = np.full((32, 193), 190, dtype=np.uint8)
        prefix[:, 80:104] = 50
        prefix[2:6, 107:118] = 60
        prefix[2:6, 127:139] = 60
        prefix[2:6, 142:150] = 60
        prefix[10:14, 110:117] = 60
        prefix[10:14, 127:150] = 60
        prefix[10:12, 138:142] = 120
        prefix[12:14, 138:142] = 160
        prefix[18:22, 118:136] = 60
        mask = np.zeros_like(prefix)
        cv2.putText(mask, "6", (158, 13), cv2.FONT_HERSHEY_SIMPLEX, .38, 255, 1, cv2.LINE_AA)
        cv2.putText(mask, "4", (158, 29), cv2.FONT_HERSHEY_SIMPLEX, .38, 255, 1, cv2.LINE_AA)
        printed = np.clip(prefix.astype(float) - mask.astype(float) * 40 / 255, 0, 255).astype(np.uint8)
        time = EncodedSymbol("timeSignature/4")
        from types import SimpleNamespace
        staff = SimpleNamespace(average_unit_size=unit)
        symbols = [EncodedSymbol("clef_F4"), time, EncodedSymbol("note_4", "C3")]
        with patch("homr.staff_parsing._bass_staff_prefix", side_effect=[printed[:, :limit], printed]):
            _mark_unprinted_meter(staff, np.zeros((32, 193), dtype=np.uint8), symbols)
        self.assertTrue(time.ambiguous_time_signature)
        self.assertFalse(time.unprinted_time_signature)

    def test_ambiguous_marker_preserves_candidate_and_notation(self) -> None:
        time = EncodedSymbol("timeSignature/4")
        staff = [EncodedSymbol("clef_F4"), time, EncodedSymbol("note_4", "C3"), EncodedSymbol("barline")]
        original = generate_xml(XmlGeneratorArguments(), [staff], "")
        time.ambiguous_time_signature = True
        marked = generate_xml(XmlGeneratorArguments(), [staff], "")
        meter = marked.find(".//time[@time-origin='ambiguous']")
        assert meter is not None
        self.assertEqual(meter.findtext("beat-type"), "4")
        del meter.attrib["time-origin"]
        self.assertEqual(ET.tostring(original), ET.tostring(marked))

    def test_raster_evidence_only_adds_meter_provenance(self) -> None:
        time = EncodedSymbol("timeSignature/4")
        staff = [
            EncodedSymbol("clef_F4"), time, EncodedSymbol("note_4", "C3"), EncodedSymbol("barline")
        ]
        without_evidence = generate_xml(XmlGeneratorArguments(), [staff], "")
        time.unprinted_time_signature = True
        with_evidence = generate_xml(XmlGeneratorArguments(), [staff], "")
        meter = with_evidence.find(".//time[@time-origin='unprinted']")
        assert meter is not None
        del meter.attrib["time-origin"]
        self.assertEqual(ET.tostring(with_evidence), ET.tostring(without_evidence))

    def test_ensure_same_number_of_staffs_already_uniform(self) -> None:
        staffs = [make_row(i, is_grandstaff=True) for i in range(4)]

        result = _ensure_same_number_of_staffs(staffs)

        self.assertEqual([[True]] * 4, _layouts(result))
        self.assertEqual(1, _get_number_of_voices(result))

    def test_ensure_same_number_of_staffs_merges_repeating_pattern(self) -> None:
        # A solo staff followed by a piano grand staff, repeated for every system,
        # as in a vocal score with piano accompaniment.
        staffs = []
        for i in range(0, 12, 3):
            staffs.append(make_row(i))
            staffs.append(make_row(i + 1, is_grandstaff=True))

        result = _ensure_same_number_of_staffs(staffs)

        self.assertEqual([[False, True]] * 4, _layouts(result))
        self.assertEqual(2, _get_number_of_voices(result))

    def test_ensure_same_number_of_staffs_merges_repeating_pattern_grand_staff_first(self) -> None:
        # Same pattern, but the piano grand staff comes first in every system
        # instead of the solo staff, e.g. an instrumental introduction before
        # the voice enters for the rest of the piece.
        staffs = []
        for i in range(0, 12, 3):
            staffs.append(make_row(i, is_grandstaff=True))
            staffs.append(make_row(i + 1))

        result = _ensure_same_number_of_staffs(staffs)

        self.assertEqual([[True, False]] * 4, _layouts(result))

    def test_ensure_same_number_of_staffs_absorbs_inconsistently_pre_merged_row(self) -> None:
        # A solo-staff-plus-grand-staff pair that an earlier detection step
        # (staffs sharing a bar line) happened to merge into one row, while
        # the same kind of pair elsewhere on the page stayed as two separate
        # rows -- purely because of how cleanly a bar line lined up, not
        # because the underlying layout differs. The pre-merged row must be
        # recognized as fitting the repeating pattern, not trimmed away as an
        # outlier just because its row shape looks different from the rest.
        pre_merged = MultiStaff([make_staff(0), make_staff(1, is_grandstaff=True)], [])
        staffs = [pre_merged]
        for i in range(2, 8, 2):
            staffs.append(make_row(i))
            staffs.append(make_row(i + 1, is_grandstaff=True))

        result = _ensure_same_number_of_staffs(staffs)

        self.assertEqual([[False, True]] * 4, _layouts(result))

    def test_ensure_same_number_of_staffs_drops_leading_outlier(self) -> None:
        # A single system at the very top that doesn't match the otherwise
        # fully uniform rest of the page (e.g. the worst-detected staff).
        staffs = [make_row(0)] + [make_row(i, is_grandstaff=True) for i in range(1, 5)]

        result = _ensure_same_number_of_staffs(staffs)

        self.assertEqual([[True]] * 4, _layouts(result))

    def test_ensure_same_number_of_staffs_drops_trailing_outlier(self) -> None:
        staffs = [make_row(i, is_grandstaff=True) for i in range(4)] + [make_row(4)]

        result = _ensure_same_number_of_staffs(staffs)

        self.assertEqual([[True]] * 4, _layouts(result))

    def test_ensure_same_number_of_staffs_falls_back_to_break_apart(self) -> None:
        # No consistent per-system layout and no clean repeating pattern at
        # any period/trim: the only safe option left is to treat every raw
        # staff as its own system, including exploding rows that an earlier
        # step had bundled together.
        staffs = [
            MultiStaff([make_staff(0), make_staff(1, is_grandstaff=True)], []),
            MultiStaff([make_staff(2, is_grandstaff=True)], []),
            MultiStaff([make_staff(3), make_staff(4)], []),
            MultiStaff([make_staff(5)], []),
            MultiStaff([make_staff(6, is_grandstaff=True)], []),
        ]

        result = _ensure_same_number_of_staffs(staffs)

        self.assertEqual(
            [[False], [True], [True], [False], [False], [False], [True]], _layouts(result)
        )
        for row in result:
            self.assertEqual(1, len(row.staffs))
