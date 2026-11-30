import math

import cv2
import numpy as np

from homr import constants
from homr.debug import Debug
from homr.image_utils import crop_image_and_return_new_top
from homr.model import MultiStaff, Staff
from homr.simple_logging import eprint
from homr.staff_dewarping import StaffDewarping, dewarp_staff_image
from homr.staff_parsing_tromr import parse_staff_tromr
from homr.staff_regions import StaffRegions
from homr.transformer.configs import Config, default_config
from homr.transformer.vocabulary import EncodedSymbol, remove_duplicated_symbols
from homr.type_definitions import NDArray


def _flatten_staffs(staffs: list[MultiStaff]) -> list[Staff]:
    return [s for multi_staff in staffs for s in multi_staff.staffs]


def _regroup_by_period(
    flat_staffs: list[Staff], period: int, front_trim: int, back_trim: int
) -> list[MultiStaff]:
    core = flat_staffs[front_trim : len(flat_staffs) - back_trim]
    return [MultiStaff(core[i : i + period], []) for i in range(0, len(core), period)]


def _find_periodic_core(flat_staffs: list[Staff]) -> tuple[int, int, int] | None:
    """
    Find a repeating sequence of staff layouts among individual staffs, e.g.
    a solo staff followed by a piano grand staff (2 staffs), repeated for
    every system in a vocal score with piano accompaniment.

    We work on the flattened sequence of raw staffs rather than on the
    MultiStaff rows produced upstream, because that upstream grouping is
    itself only a heuristic (staffs sharing a bar line or clef get merged
    into one row) and can be inconsistent across a page: the same kind of
    solo-staff-plus-grand-staff pair might end up pre-merged into one row for
    one system and left as two separate rows for another, purely because of
    how cleanly a bar line lined up. Searching row-by-row would then see two
    different "shapes" for what is structurally the same repeating pattern.
    Working on individual staffs sidesteps that inconsistency entirely.

    A system right at the start or end of the page can break the pattern on
    its own without invalidating it: an introduction or coda system with a
    genuinely different layout, or simply the most poorly detected staff on
    the page. We therefore allow trimming up to one period's worth of staffs
    from either edge before requiring the remainder to tile exactly. We
    never trim from the middle of the page: a mismatch there is a detection
    problem to fix upstream, not something to paper over here.

    Returns (period, front_trim, back_trim) for the smallest total trim and,
    among ties, the smallest period -- so an already-uniform page (period 1,
    no trim) is always preferred when it fits, and we never discard more of
    the page than necessary. Returns None if no repeating core of at least
    two full cycles can be found.
    """
    layout = [s.is_grandstaff for s in flat_staffs]
    n = len(layout)
    best: tuple[int, int, int, int] | None = None
    for period in range(1, n // 2 + 1):
        for front_trim in range(period + 1):
            for back_trim in range(period + 1):
                core = layout[front_trim : n - back_trim]
                if len(core) < 2 * period or len(core) % period != 0:
                    continue
                rows = [tuple(core[i : i + period]) for i in range(0, len(core), period)]
                if not all(row == rows[0] for row in rows):
                    continue
                candidate = (front_trim + back_trim, period, front_trim, back_trim)
                if best is None or candidate[:2] < best[:2]:
                    best = candidate
    if best is None:
        return None
    _, period, front_trim, back_trim = best
    return period, front_trim, back_trim


def _ensure_same_number_of_staffs(staffs: list[MultiStaff]) -> list[MultiStaff]:
    """
    If every system already has the same number of *more than one* staff, trust that
    directly rather than re-deriving it via _find_periodic_core. That function's signature
    is each flat staff's is_grandstaff flag, which is a fine way to tell "solo staff" from
    "piano grand staff" apart when the two are pre-merged inconsistently across the page
    (see its own docstring) - but it carries zero information when a page has N genuinely
    independent, same-type staffs per system and none of them are a grand staff (e.g. a
    string quartet): the flattened signature is then a constant sequence, which trivially -
    and wrongly - satisfies period=1, collapsing all N voices into one. Checking uniformity
    upfront on the untouched, already-correct per-system grouping sidesteps that degenerate
    case entirely.

    Restricted to row length > 1: a page where every row is already a single raw staff
    (nothing grouped yet, e.g. a solo-plus-piano page where no bar line happened to
    pre-merge any pair) is *also* uniform by this same measure, but there _find_periodic_
    core is exactly what's needed to discover the real, larger repeating pattern from
    scratch - that's the case this function was originally written for, and it is never
    already uniform at a row length above 1.
    """
    row_lengths = {len(multi_staff.staffs) for multi_staff in staffs}
    if len(row_lengths) == 1 and next(iter(row_lengths)) > 1:
        return staffs
    flat_staffs = _flatten_staffs(staffs)
    core = _find_periodic_core(flat_staffs)
    if core is not None:
        period, front_trim, back_trim = core
        if front_trim > 0:
            eprint(
                f"Removing the first {front_trim} staff(s), as they don't fit "
                "the staff layout the rest of the page repeats"
            )
        if back_trim > 0:
            eprint(
                f"Removing the last {back_trim} staff(s), as they don't fit "
                "the staff layout the rest of the page repeats"
            )
        if period > 1:
            eprint(
                "Systems repeat every",
                period,
                "staffs with a different layout each time, combining them into one row",
            )
        return _regroup_by_period(flat_staffs, period, front_trim, back_trim)
    result: list[MultiStaff] = []
    for staff in staffs:
        result.extend(staff.break_apart())
    return sorted(result, key=lambda s: s.staffs[0].min_y)


def _get_number_of_voices(staffs: list[MultiStaff]) -> int:
    return len(staffs[0].staffs)


tr_omr_max_height = default_config.max_height
tr_omr_max_width = default_config.max_width


def get_tr_omr_canvas_size(
    image_shape: tuple[int, ...], margin_top: int = 0, margin_bottom: int = 0
) -> NDArray:
    tr_omr_max_height_with_margin = tr_omr_max_height - margin_top - margin_bottom
    tr_omr_ratio = float(tr_omr_max_height_with_margin) / tr_omr_max_width
    height, width = image_shape[:2]

    # Calculate the new size such that it fits exactly into the
    # tr_omr_max_height and tr_omr_max_width
    # while maintaining the aspect ratio of height and width.

    if height / width > tr_omr_ratio:
        # The height is the limiting factor.
        new_shape = [
            int(width / height * tr_omr_max_height_with_margin),
            tr_omr_max_height_with_margin,
        ]
    else:
        # The width is the limiting factor.
        new_shape = [tr_omr_max_width, int(height / width * tr_omr_max_width)]
    return np.array(new_shape)


def center_image_on_canvas(
    image: NDArray, canvas_size: NDArray, margin_top: int = 0, margin_bottom: int = 0
) -> NDArray:
    is_grayscale = image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1)

    resized = cv2.resize(image, canvas_size)  # type: ignore

    if is_grayscale:
        new_image = np.full(
            (tr_omr_max_height, tr_omr_max_width),
            255,
            dtype=np.uint8,
        )
    else:
        new_image = np.full(
            (tr_omr_max_height, tr_omr_max_width, 3),
            255,
            dtype=np.uint8,
        )

    x_offset = 0
    tr_omr_max_height_with_margin = tr_omr_max_height - margin_top - margin_bottom
    y_offset = (tr_omr_max_height_with_margin - resized.shape[0]) // 2 + margin_top

    new_image[
        y_offset : y_offset + resized.shape[0],
        x_offset : x_offset + resized.shape[1],
    ] = resized

    return new_image


def add_image_into_tr_omr_canvas(image: NDArray) -> NDArray:
    new_shape = get_tr_omr_canvas_size(image.shape)
    new_image = center_image_on_canvas(image, new_shape)
    return new_image


def remove_black_contours_at_edges_of_image(gray: NDArray, unit_size: float) -> NDArray:
    _, thresh = cv2.threshold(gray, 97, 255, cv2.THRESH_BINARY)
    thresh = 255 - thresh
    contours, _hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    threshold = constants.black_spot_removal_threshold(unit_size)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < threshold or h < threshold:
            continue
        is_at_edge_of_image = x == 0 or y == 0 or x + w == gray.shape[1] or y + h == gray.shape[0]
        if not is_at_edge_of_image:
            continue
        average_gray_intensity = 127
        is_mostly_dark = np.mean(thresh[y : y + h, x : x + w]) < average_gray_intensity
        if is_mostly_dark:
            continue
        gray[y : y + h, x : x + w] = 255
    return gray


def _calculate_region(staff: Staff, regions: StaffRegions) -> NDArray:
    x_min = staff.min_x - 2 * staff.average_unit_size
    x_max = staff.max_x + 2 * staff.average_unit_size
    y_min = max(
        staff.min_y - 4 * staff.average_unit_size,
        regions.get_start_of_closest_staff_above(staff.min_y),
    )
    y_max = min(
        staff.max_y + 4 * staff.average_unit_size,
        regions.get_start_of_closest_staff_below(staff.max_y),
    )
    return np.array([int(x_min), int(y_min), int(x_max), int(y_max)])


def prepare_staff_image(
    debug: Debug, index: int, staff: Staff, staff_image: NDArray, regions: StaffRegions
) -> tuple[NDArray, Staff]:
    region = _calculate_region(staff, regions)
    image_dimensions = get_tr_omr_canvas_size(
        (int(region[3] - region[1]), int(region[2] - region[0]))
    )
    scaling_factor = image_dimensions[1] / (region[3] - region[1])
    staff_image = cv2.resize(
        staff_image,
        (int(staff_image.shape[1] * scaling_factor), int(staff_image.shape[0] * scaling_factor)),
    )
    region = np.round(region * scaling_factor)
    eprint("Dewarping staff", index)
    region_step1 = np.array(region) + np.array([-10, -50, 10, 50])
    staff_image, top_left = crop_image_and_return_new_top(staff_image, *region_step1)
    region_step2 = np.array(region) - np.array([*top_left, *top_left])
    top_left = top_left / scaling_factor
    staff = _dewarp_staff(staff, None, top_left, scaling_factor)
    dewarp = dewarp_staff_image(staff_image, staff, index, debug)
    staff_image = dewarp.dewarp(staff_image)
    staff_image, top_left = crop_image_and_return_new_top(staff_image, *region_step2)
    scaling_factor = 1

    eprint("Dewarping staff", index, "done")

    staff_image = remove_black_contours_at_edges_of_image(staff_image, staff.average_unit_size)
    staff_image = center_image_on_canvas(staff_image, image_dimensions)
    debug.write_image_with_fixed_suffix(f"_staff-{index}_input.jpg", staff_image)
    if debug.debug:
        transformed_staff = _dewarp_staff(staff, dewarp, top_left, scaling_factor)
        transformed_staff_image = staff_image.copy()
        for symbol in transformed_staff.symbols:
            center = symbol.center
            cv2.circle(transformed_staff_image, (int(center[0]), int(center[1])), 5, (0, 0, 255))
            cv2.putText(
                transformed_staff_image,
                type(symbol).__name__,
                (int(center[0]), int(center[1])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                (0, 0, 255),
                1,
            )
        debug.write_image_with_fixed_suffix(
            f"_staff-{index}_debug_annotated.jpg", transformed_staff_image
        )
    return staff_image, staff


def _dewarp_staff(
    staff: Staff, dewarp: StaffDewarping | None, region: NDArray, scaling: float
) -> Staff:
    """
    Applies the same transformation on the staff coordinates as we did on the image.
    """

    def transform_coordinates(point: tuple[float, float]) -> tuple[float, float]:
        x, y = point
        x -= region[0]
        y -= region[1]
        if dewarp is not None:
            x, y = dewarp.dewarp_point((x, y))
        x = x * scaling
        y = y * scaling
        return x, y

    return staff.transform_coordinates(transform_coordinates)


def _column_runs(ink: NDArray, left: int, right: int) -> list[tuple[int, int]]:
    columns = np.count_nonzero(ink[:, left:right], axis=0) >= 2
    edges = np.flatnonzero(np.diff(np.pad(columns.astype(np.int8), 1))) + left
    return [(int(start), int(stop)) for start, stop in zip(edges[::2], edges[1::2])]


def _has_opening_divider_pair(ink: NDArray, runs: list[tuple[int, int]], unit: float) -> bool:
    if len(runs) != 2:
        return False
    (first_start, first_end), (second_start, _) = runs
    if first_start == 0 or not .15 * unit <= second_start - first_end <= .45 * unit:
        return False
    return all(
        .3 * unit <= end - start <= unit
        and np.count_nonzero(np.all(ink[:, start:end], axis=0)) >= .2 * unit
        for start, end in runs
    )


def _blank_after_bass_clef(prefix: NDArray, unit: float) -> bool:
    """Require a unique bass-clef body and dot pair before a clear note gap.

    The patch uses staff-aligned grayscale samples. Four central rows per
    space avoid removing strokes from a prospective meter alongside staff rules.
    """
    ink = prefix < 128
    upper, lower = ink[2:6], ink[10:14]
    dots_above = _column_runs(upper, 0, prefix.shape[1])
    dots_below = _column_runs(lower, 0, prefix.shape[1])
    pairs = []
    for a, b in dots_above:
        for c, d in dots_below:
            if not all(.22 * unit <= width <= .7 * unit for width in (b - a, d - c)):
                continue
            if abs(a + b - c - d) > .5 * unit:
                continue
            left, right = min(a, c), max(b, d)
            note_gap = prefix.shape[1] - right + 1
            if right - left - 1 > .7 * unit or not 1.4 * unit <= note_gap <= 5 * unit:
                continue
            arc_left = max(0, left - round(3.5 * unit))
            arc_right = left - round(.18 * unit)
            arcs = [
                (start, stop)
                for start, stop in _column_runs(lower, arc_left, arc_right)
                if .65 * unit <= stop - start <= 1.5 * unit
                and .12 * unit <= left - stop + 1 <= .7 * unit
            ]
            if len(arcs) != 1:
                continue
            start, stop = arcs[0]
            if not np.any(prefix[18:22, max(0, start - round(.7 * unit)) : start + 1] < 110):
                continue
            if not np.any(prefix[2:6, start:stop] < 110):
                continue
            if not np.any(prefix[2:6, a:b] < 110) or not np.any(prefix[10:14, c:d] < 110):
                continue
            bands = np.concatenate([ink[row : row + 4] for row in (2, 10, 18, 26)])
            runs = _column_runs(bands, 0, left)
            body_index = next(
                (i for i, (begin, end) in enumerate(runs) if begin <= start and stop <= end), None
            )
            if body_index is None:
                continue
            body = runs[body_index]
            # Sampling between the staff rules can split the clef's curve.
            # Rejoin only short breaks after a complete, nearby divider pair.
            fragments = runs[2 : body_index + 1]
            fragmented_body = (
                len(fragments) > 1
                and _has_opening_divider_pair(ink, runs[:2], unit)
                and not any(
                    np.any(np.all(ink[:, begin:end], axis=0)) for begin, end in fragments
                )
                and all(
                    0 < right[0] - left[1] <= .2 * unit
                    for left, right in zip(fragments, fragments[1:])
                )
            )
            if fragmented_body:
                body = (fragments[0][0], body[1])
            if not 1.2 * unit <= body[1] - body[0] <= 3.1 * unit:
                continue
            dividers = [run for run in runs if run[1] <= body[0]]
            if not all(
                finish - begin <= unit
                and np.all(np.count_nonzero(bands[:, begin:finish], axis=1) > 0)
                for begin, finish in dividers
            ):
                continue
            if dividers and body[0] - dividers[-1][1] > unit:
                continue
            first_ink = dividers[-1][1] + 1 if dividers else 0
            # Inspect the complete unclaimed interline region, allowing one pixel
            # for antialiasing around the clef and an opening bar or bracket.
            background = np.concatenate(
                [prefix[row : row + 4] for row in (2, 10, 18, 26)]
            )
            leading = background[:, first_ink : body[0] - 1]
            faint_edge = leading < 158
            # A single faint row between touching divider/clef edges is
            # antialiasing, provided the entire gap is less than half a space.
            touching_edges = bool(dividers) and leading.shape[1] < .5 * unit
            if np.any(faint_edge) and (
                not touching_edges or np.any(leading < 128)
                or np.count_nonzero(np.any(faint_edge, axis=1)) > 1
            ):
                continue
            before_dots = background[:, body[1] + 1 : left - 1]
            # A narrow, faint transition into the two dot bands can be a clef
            # edge. The lower bands and the entire post-dot gap must stay clear.
            if np.any(before_dots < 158) and (
                not fragmented_body or before_dots.shape[1] > .15 * unit
                or np.any(before_dots[:8] < 128)
            ):
                continue
            if np.any(background[8:, body[1] + 1 : right] < 158):
                continue
            if np.any(background[:, right + 1 :] < 158):
                continue
            pairs.append(right)
    return len(pairs) == 1


def _blank_after_merged_bass_clef(prefix: NDArray, unit: float, limit: int) -> bool:
    """Recognize merged bass dots only when the following gap is readable.

    The last staff space beyond ``limit`` supplies background context; it is
    not treated as proof of a blank gap. Geometry is in staff spaces. The
    grayscale checks deliberately decline marginal or locally uneven images.
    """
    if limit < 7 or limit >= prefix.shape[1]:
        return False
    ink = prefix < 128
    bands = np.concatenate([ink[row : row + 4] for row in (2, 10, 18, 26)])
    runs = [(a, b) for a, b in _column_runs(bands, 0, limit) if b - a >= .2 * unit]
    if len(runs) != 2:
        return False
    (divider_left, divider_right), (body_left, body_right) = runs
    if not (
        divider_left > 0
        and .8 * unit <= divider_right - divider_left <= 2 * unit
        and .1 * unit <= body_left - divider_right <= .4 * unit
        and 2 * unit <= body_right - body_left <= 3.3 * unit
        and np.any(np.all(ink[:, divider_left:divider_right], axis=0))
        and 1.4 * unit <= limit - body_right + 1 <= 5 * unit
    ):
        return False
    upper = _column_runs(ink[2:6], body_left, body_right)
    if len(upper) < 2:
        return False
    a, b = upper[-1]
    if b != body_right or not .22 * unit <= b - a <= .7 * unit:
        return False
    dot = (a + b) // 2
    if dot - round(.45 * unit) < body_left:
        return False
    for row in (2, 10):
        profile = prefix[row : row + 4].mean(axis=0)
        trough = profile[max(a, dot - 1) : min(b, dot + 2)].mean()
        saddle = profile[dot - round(.45 * unit) : dot - round(.25 * unit)].mean()
        # Dots need a dark center and a visible separation from the clef body.
        if trough >= 110 or saddle - trough < 15:
            return False
        if np.any(np.diff(profile[body_right : body_right + 4]) < -1):
            return False
    for row in (2, 10, 18, 26):
        profile = prefix[row : row + 4].mean(axis=0).astype(np.float32)
        kernel = np.ones((1, max(3, round(unit)) | 1), np.uint8)
        paper = cv2.morphologyEx(profile.reshape(1, -1), cv2.MORPH_CLOSE, kernel)[0]
        # An 11-level local dip, or a 9-level dip spanning .2 spaces,
        # is possible faint notation, not evidence of blank paper.
        deviations = paper - profile
        if np.any(np.diff(profile[limit - 7 : limit]) < -6):
            return False
        for threshold, width in ((9, max(3, round(.2 * unit))), (11, 1)):
            bad = deviations[body_right:limit] >= threshold
            edges = np.flatnonzero(np.diff(np.pad(bad.astype(np.int8), 1)))
            if any(end - start >= width for start, end in zip(edges[::2], edges[1::2])):
                return False
    return True


def _bass_staff_prefix(staff: Staff, image: NDArray, extra_unit: float = 0) -> NDArray | None:
    if staff.is_grandstaff or len(staff.grid) < 2 or len(staff.grid[0].y) != 5:
        return None
    notes = staff.get_notes()
    unit = staff.average_unit_size
    if not notes or not math.isfinite(unit) or unit < 5:
        return None
    note = min(notes, key=lambda item: item.center[0])
    left = math.ceil(staff.grid[0].x)
    right = round(note.center[0] - note.box.size[0] / 2 + (extra_unit - .25) * unit)
    if not (0 < left < right < image.shape[1] and 4 * unit <= right - left <= 18 * unit):
        return None
    x = np.arange(left, right)
    grid_x = [point.x for point in staff.grid]
    lines = np.array([point.y for point in staff.grid])
    staff_y = np.array([np.interp(x, grid_x, line) for line in lines.T])
    # Sample eight rows per staff space, interpolating between the detected rules.
    y = np.round(
        np.concatenate(
            [np.linspace(top, bottom, 8, endpoint=False) for top, bottom in zip(staff_y, staff_y[1:])]
        )
    ).astype(int)
    if np.any(y < 1) or np.any(y >= image.shape[0] - 1):
        return None
    prefix = image[y, x]
    return cv2.cvtColor(prefix, cv2.COLOR_BGR2GRAY) if prefix.ndim == 3 else prefix


def _mark_unprinted_meter(staff: Staff, image: NDArray, symbols: list[EncodedSymbol]) -> None:
    # The transformer identifies a denominator but derives the numerator from
    # durations. Until raster evidence proves absence, this opening is uncertain.
    first_event = next((i for i, s in enumerate(symbols) if s.rhythm.startswith(("note_", "rest_"))), len(symbols))
    prefix = symbols[:first_event]
    clefs = [s for s in prefix if s.rhythm.startswith("clef_")]
    # An omitted clef cannot establish another staff type or optical evidence.
    if len(clefs) > 1 or (clefs and clefs[0].rhythm != "clef_F4"):
        return
    time = [s for s in prefix if s.rhythm.startswith("timeSignature/")]
    if len(time) != 1:
        return
    time[0].ambiguous_time_signature = True
    # The blank scan requires a note boundary and a simple, complete prefix.
    if not prefix or prefix[0].rhythm != "clef_F4" or first_event == len(symbols) or not symbols[first_event].rhythm.startswith("note_") or any(
        not s.rhythm.startswith(("keySignature_", "timeSignature/")) for s in prefix[1:]
    ):
        return
    staff_prefix = _bass_staff_prefix(staff, image)
    if staff_prefix is not None:
        absent = _blank_after_bass_clef(staff_prefix, staff.average_unit_size)
        if not absent:
            extended = _bass_staff_prefix(staff, image, extra_unit=1.25)
            absent = extended is not None and _blank_after_merged_bass_clef(
                extended, staff.average_unit_size, staff_prefix.shape[1]
            )
        if absent:
            time[0].ambiguous_time_signature = False
            time[0].unprinted_time_signature = True


def parse_staff_image(
    debug: Debug, index: int, staff: Staff, image: NDArray, regions: StaffRegions, config: Config
) -> list[EncodedSymbol]:
    staff_image, transformed_staff = prepare_staff_image(
        debug, index, staff, image, regions=regions
    )
    eprint("Running TrOmr inference on staff image", index)
    result = parse_staff_tromr(staff_image=staff_image, staff=transformed_staff, config=config)
    _mark_unprinted_meter(staff, image, result)
    if debug.debug:
        result_image = staff_image.copy()
        for i, symbol in enumerate(result):
            center = symbol.coordinates
            if center is None or symbol.rhythm.startswith("chord"):
                continue
            if math.isnan(center[0]) or math.isnan(center[1]):
                continue
            center_int = (int(center[0]), int(center[1]))
            cv2.circle(result_image, center_int, 5, color=(0, 0, 255), thickness=2)
            cv2.putText(
                result_image,
                str(i) + ": " + symbol.rhythm,
                (center_int[0], center_int[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                (0, 0, 255),
                1,
            )

        debug.write_image_with_fixed_suffix(f"_staff-{index}_output.jpg", result_image)
    return result


def parse_staffs(
    debug: Debug, staffs: list[MultiStaff], image: NDArray, config: Config, selected_staff: int = -1
) -> list[list[EncodedSymbol]]:
    """
    Dewarps each staff and then runs it through an algorithm which extracts
    the rhythm and pitch information.
    """
    staffs = _ensure_same_number_of_staffs(staffs)
    # For simplicity we call every staff in a multi staff a voice,
    # even if it's part of a grand staff.
    number_of_voices = _get_number_of_voices(staffs)
    i = 0
    voices = []
    regions = StaffRegions(staffs)
    for voice in range(number_of_voices):
        staffs_for_voice = [staff.staffs[voice] for staff in staffs]
        result_for_voice = []
        for staff_index, staff in enumerate(staffs_for_voice):
            if selected_staff >= 0 and staff_index != selected_staff:
                eprint("Ignoring staff due to selected_staff argument", i)
                i += 1
                continue
            result_staff = parse_staff_image(debug, i, staff, image, regions, config)
            if len(result_staff) == 0:
                eprint("Skipping empty staff", i)
                i += 1
                continue
            result_staff.append(EncodedSymbol("newline"))
            result_for_voice.extend(result_staff)
            i += 1

        voices.append(remove_duplicated_symbols(result_for_voice))
    return voices
