"""
Geographic areas, shared by the extraction (extract_points.area) and the filters (filter.area).

An area is given as
  - a name of NAMED_AREAS,
  - a box [North, West, South, East] in degrees, longitudes from -180 to 180,
  - (filter.area only) a mapping {include: [name or box, ...], exclude: [name or box, ...]}:
    stations inside any of the include boxes and outside all the exclude boxes.
Anything else is an error: an area is never ignored.
"""

# [North, West, South, East]
NAMED_AREAS = {
    'europe': [68, -15, 27, 50],
    'france': [51.5, -5.5, 42.0, 8.5],
    'nh_extratropics': [90, -180, 20, 180],
    'tropics': [20, -180, -20, 180],
    # Both of the above in one extraction, to be separated with filter.area
    'nh_extratropics_tropics': [90, -180, -20, 180],
    'north_america': [85, -158, 10, -50],
    'asia': [75, 50, 10, 150],
}


def is_box(area):
    """True for a list [North, West, South, East] of numbers."""
    return (isinstance(area, (list, tuple)) and len(area) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in area))


def bounding_box(area):
    """[North, West, South, East] of an area name or box; None for no area."""
    if area is None:
        return None
    if isinstance(area, str):
        if area not in NAMED_AREAS:
            raise ValueError(f"Unknown area '{area}'. Known areas: {', '.join(NAMED_AREAS)}; "
                             f"or give a box [North, West, South, East].")
        return list(NAMED_AREAS[area])
    if is_box(area):
        north, west, south, east = area
        if north <= south or west >= east or not (-180 <= west and east <= 180):
            raise ValueError(f"Invalid box {area}: expected [North, West, South, East] with North > South, "
                             f"West < East and longitudes from -180 to 180.")
        return list(area)
    raise ValueError(f"Invalid area {area!r}: expected a name ({', '.join(NAMED_AREAS)}) or a box "
                     f"[North, West, South, East].")


def include_exclude(area):
    """(boxes to include, boxes to exclude) of a filter.area specification."""
    if isinstance(area, dict):
        unknown = set(area) - {'include', 'exclude'}
        if unknown or not area.get('include'):
            raise ValueError(f"Invalid filter.area {area}: expected include (at least one area) and exclude.")
        return ([bounding_box(a) for a in area['include']], [bounding_box(a) for a in area.get('exclude') or []])
    return [bounding_box(area)], []


def as_list(area):
    """The areas of extract_points.area: a list of names or boxes is several regions, processed
    one after the other; a name or a single box [North, West, South, East] is one region."""
    if isinstance(area, (list, tuple)) and not is_box(area):
        for a in area:
            bounding_box(a)
        return list(area) or [None]
    bounding_box(area)
    return [area]


def area_label(area):
    """Short name of an area for folder names."""
    if area is None:
        return 'global'
    if isinstance(area, str):
        return area
    return 'box_' + '_'.join(f"{v:g}" for v in area).replace('-', 'm').replace('.', 'p')


def contains(outer, inner):
    """True when all the include boxes of `inner` are inside a box of `outer`."""
    outer_boxes, _ = include_exclude(outer)
    inner_boxes, _ = include_exclude(inner)
    return all(any(b[0] <= c[0] and b[1] >= c[1] and b[2] >= c[2] and b[3] <= c[3] for c in outer_boxes)
               for b in inner_boxes)
