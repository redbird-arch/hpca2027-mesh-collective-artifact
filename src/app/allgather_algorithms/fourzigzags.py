from typing import Dict, List, Set, Tuple
from collections import Counter, defaultdict
import math
import os




def _row_zigzag(rows: int, cols: int, start_col: int) -> List[int]:
    path: List[int] = []
    go_right = start_col == 0
    for row in range(rows):
        col_iter = range(cols) if go_right else range(cols - 1, -1, -1)
        for col in col_iter:
            path.append(row * cols + col)
        go_right = not go_right
    return path


def _col_zigzag(rows: int, cols: int, start_row: int) -> List[int]:
    path: List[int] = []
    go_down = start_row == 0
    for col in range(cols):
        row_iter = range(rows) if go_down else range(rows - 1, -1, -1)
        for row in row_iter:
            path.append(row * cols + col)
        go_down = not go_down
    return path


def build_z_xr(rows: int, cols: int) -> List[int]:
    """Row-wise zigzag starting at TL, first row moving right."""
    return _row_zigzag(rows, cols, start_col=0)


def build_z_xl(rows: int, cols: int) -> List[int]:
    """Row-wise zigzag starting at TR, first row moving left."""
    return _row_zigzag(rows, cols, start_col=cols - 1)


def build_z_yu(rows: int, cols: int) -> List[int]:
    """Column-wise zigzag starting at BL, first column moving up."""
    return _col_zigzag(rows, cols, start_row=rows - 1)


def build_z_yd(rows: int, cols: int) -> List[int]:
    """Column-wise zigzag starting at TL, first column moving down."""
    return _col_zigzag(rows, cols, start_row=0)


_ZIGZAG_BUILDERS = {
    "Z_XR": build_z_xr,
    "Z_XL": build_z_xl,
    "Z_YU": build_z_yu,
    "Z_YD": build_z_yd,
}


def build_standalone_chunks(rows: int, cols: int) -> Dict[str, int]:
    """Chunk ratio for standalone AG or standalone reversed-RS.

    This is the Four-Lines corner-bottleneck split:

        row-family : col-family = (rows - 1) : (cols - 1)

    It balances AG corner input links and, by reversal, RS corner output
    links when each collective is considered alone.
    """
    basic_chunks = math.gcd(rows - 1, cols - 1)
    return {
        "Z_XR": (rows - 1) // basic_chunks,
        "Z_XL": (rows - 1) // basic_chunks,
        "Z_YU": (cols - 1) // basic_chunks,
        "Z_YD": (cols - 1) // basic_chunks,
    }


def build_merged_chunks(rows: int, cols: int) -> Dict[str, int]:
    """Chunk ratio for a merged AG + reversed-RS stage.

    In a merged stage, AG and RS are independent collectives sharing the
    same physical links. Because RS is the reverse of AG, equal per-line
    data cancels the position-dependent directional skew and balances
    the 3-zigzag connector bottlenecks:

        Z_XR = Z_XL = Z_YU = Z_YD

    The returned values are ratios, so one chunk per line is sufficient.
    """
    return {
        "Z_XR": 1,
        "Z_XL": 1,
        "Z_YU": 1,
        "Z_YD": 1,
    }


def build_chunks(rows: int, cols: int, strategy: str = "standalone") -> Dict[str, int]:
    if strategy == "standalone":
        return build_standalone_chunks(rows, cols)
    if strategy == "merged":
        return build_merged_chunks(rows, cols)
    raise ValueError(f"unknown chunk strategy: {strategy!r}")


def build_zigzag_events(z_line: List[int]) -> List[List[Tuple[int, int]]]:

    events: List[List[Tuple[int, int]]] = []
    last = len(z_line) - 1
    for src_idx in range(len(z_line)):
        if src_idx > 0:
            left_events: List[Tuple[int, int]] = []
            for k in range(src_idx, 0, -1):
                left_events.append((z_line[k], z_line[k - 1]))
            events.append(left_events)
        if src_idx < last:
            right_events: List[Tuple[int, int]] = []
            for k in range(src_idx, last):
                right_events.append((z_line[k], z_line[k + 1]))
            events.append(right_events)
    return events


def build_fourzigzags_events(
    rows: int, cols: int, op: str = "allgather", chunk_strategy: str = "standalone",
) -> Dict[Tuple[str, str, int], List[List[Tuple[int, int]]]]:
    """Build per-chunk propagation events keyed by (op_tag, name, chunk_idx).

    `op` is "allgather" (default) or "reducescatter". For reducescatter every
    chain is reversed: `[(b, a) for (a, b) in reversed(chain)]`.

    `chunk_strategy` is:

      - "standalone": row/column ratio `(rows - 1):(cols - 1)`, optimal for
        standalone AG input corners or standalone reversed-RS output corners.
      - "merged": equal row/column ratio, optimal for a same-stage AG plus
        reversed-RS merge with equal AG/RS data volume.
    """
    if op not in ("allgather", "reducescatter"):
        raise ValueError(f"unknown op: {op!r}")
    op_tag = "ag" if op == "allgather" else "rs"

    events_dict: Dict[Tuple[str, str, int], List[List[Tuple[int, int]]]] = {}
    for name, chunk_num in build_chunks(rows, cols, strategy=chunk_strategy).items():
        z_line = _ZIGZAG_BUILDERS[name](rows, cols)
        line_events = build_zigzag_events(z_line)
        if op_tag == "rs":
            line_events = [[(b, a) for (a, b) in reversed(sub)] for sub in line_events]
        for chunk_idx in range(chunk_num):
            events_dict[(op_tag, name, chunk_idx)] = [list(sub) for sub in line_events]
    return events_dict


def build_merged_ag_rs_events(
    rows: int,
    cols: int,
) -> Dict[Tuple[str, str, int], List[List[Tuple[int, int]]]]:
    """Build a balanced merged stage containing independent AG and RS tasks."""
    ag = build_fourzigzags_events(
        rows,
        cols,
        op="allgather",
        chunk_strategy="merged",
    )
    rs = build_fourzigzags_events(
        rows,
        cols,
        op="reducescatter",
        chunk_strategy="merged",
    )
    return {**ag, **rs}


def build_combined_ag_rs_events(
    rows: int,
    cols: int,
    chunk_strategy: str = "merged",
) -> Dict[Tuple[str, str, int], List[List[Tuple[int, int]]]]:
    """Build independent AG and RS tasks for one shared scheduling stage."""
    ag = build_fourzigzags_events(
        rows,
        cols,
        op="allgather",
        chunk_strategy=chunk_strategy,
    )
    rs = build_fourzigzags_events(
        rows,
        cols,
        op="reducescatter",
        chunk_strategy=chunk_strategy,
    )
    return {**ag, **rs}


def build_2dmesh_links(rows: int, cols: int) -> List[Tuple[int, int]]:

    links: List[Tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            node = r * cols + c
            if c + 1 < cols:
                right = node + 1
                links.append((node, right))
                links.append((right, node))
            if r + 1 < rows:
                down = node + cols
                links.append((node, down))
                links.append((down, node))
    return links


def schedule_events(
    events_dict: Dict[Tuple[str, str, int], List[List[Tuple[int, int]]]],
    links: List[Tuple[int, int]],
) -> Dict[Tuple[int, int], Dict[int, Tuple[str, str, int, int, int]]]:
    """Greedy length-priority scheduler over uniform-cost timeslots.

    Each inner list in `events_dict` is a chain that advances head-first, one
    event per timeslot. Per timeslot, a directed link hosts at most one event;
    when chains contend for the same link, the chain with more remaining
    events wins. Ties resolve first by smaller next-hop demand, then by
    stable insertion order. Returns a mapping
    `link -> {timeslot: (op_tag, name, chunk_idx, chain_idx, src_node)}`,
    where src_node is the chain's data anchor: chain[0][0] for AG,
    chain[-1][1] for RS.
    """
    link_set = set(links)
    chains: List[Tuple[Tuple[str, str, int, int, int], List[Tuple[int, int]]]] = []
    for (op_tag, name, chunk_idx), sublists in events_dict.items():
        for chain_idx, sub in enumerate(sublists):
            for hop in sub:
                if hop not in link_set:
                    raise ValueError(
                        f"Event {hop} in chain {(op_tag, name, chunk_idx, chain_idx)} "
                        f"is not a directed link in the mesh."
                    )
            if sub:
                src_node = sub[0][0] if op_tag == "ag" else sub[-1][1]
                chains.append(((op_tag, name, chunk_idx, chain_idx, src_node), list(sub)))

    schedule: Dict[Tuple[int, int], Dict[int, Tuple[str, str, int, int, int]]] = {ln: {} for ln in links}
    timeslot = 0
    while any(remaining for _, remaining in chains):
        active = [c for c in chains if c[1]]
        head_count = Counter(c[1][0] for c in active)
        active.sort(
            key=lambda c: (
                -len(c[1]),
                head_count[c[1][1]] if len(c[1]) >= 2 else 0,
            )
        )
        used_links: Set[Tuple[int, int]] = set()
        for owner, remaining in active:
            head = remaining[0]
            if head in used_links:
                continue
            schedule[head][timeslot] = owner
            used_links.add(head)
            remaining.pop(0)
        timeslot += 1

    return schedule


def schedule_total_timeslots(
    schedule: Dict[Tuple[int, int], Dict[int, Tuple[str, str, int, int, int]]],
) -> int:
    total_ts = 0
    for slots in schedule.values():
        if slots:
            total_ts = max(total_ts, max(slots.keys()) + 1)
    return total_ts


def schedule_allgather_events_backward(
    events_dict: Dict[Tuple[str, str, int], List[List[Tuple[int, int]]]],
    links: List[Tuple[int, int]],
) -> Dict[Tuple[int, int], Dict[int, Tuple[str, str, int, int, int]]]:
    """Schedule AG from the corner-input side, then mirror back to AG time.

    The generated AG chains stay unchanged. For scheduling only, every chain is
    viewed backward with reversed directed links. The existing greedy scheduler
    is applied to that backward view, then timestamps and links are mirrored
    back so the returned schedule is a normal forward AG schedule.
    """
    src_nodes: Dict[Tuple[str, str, int, int], int] = {}
    backward_events: Dict[Tuple[str, str, int], List[List[Tuple[int, int]]]] = {}

    for (op_tag, name, chunk_idx), sublists in events_dict.items():
        if op_tag != "ag":
            raise ValueError(
                "schedule_allgather_events_backward expects only allgather events"
            )

        backward_sublists: List[List[Tuple[int, int]]] = []
        for chain_idx, sub in enumerate(sublists):
            if sub:
                src_nodes[(op_tag, name, chunk_idx, chain_idx)] = sub[0][0]
            backward_sublists.append([(b, a) for (a, b) in reversed(sub)])

        backward_events[(op_tag, name, chunk_idx)] = backward_sublists

    backward_schedule = schedule_events(backward_events, links)
    total_ts = schedule_total_timeslots(backward_schedule)
    schedule: Dict[Tuple[int, int], Dict[int, Tuple[str, str, int, int, int]]] = {
        ln: {} for ln in links
    }

    for (u, v), slots in backward_schedule.items():
        forward_link = (v, u)
        for reverse_time, owner in slots.items():
            op_tag, name, chunk_idx, chain_idx, _src_node = owner
            forward_time = total_ts - 1 - reverse_time
            src_node = src_nodes[(op_tag, name, chunk_idx, chain_idx)]
            schedule[forward_link][forward_time] = (
                op_tag,
                name,
                chunk_idx,
                chain_idx,
                src_node,
            )

    return schedule


def schedule_standalone_collective_events(
    events_dict: Dict[Tuple[str, str, int], List[List[Tuple[int, int]]]],
    links: List[Tuple[int, int]],
) -> Dict[Tuple[int, int], Dict[int, Tuple[str, str, int, int, int]]]:
    """Schedule one standalone collective with the bottleneck-side greedy view."""
    op_tags = {op_tag for op_tag, _name, _chunk_idx in events_dict}
    if op_tags == {"ag"}:
        return schedule_allgather_events_backward(events_dict, links)
    if op_tags == {"rs"}:
        return schedule_events(events_dict, links)
    raise ValueError(
        "schedule_standalone_collective_events expects only AG or only RS events"
    )


def build_line_link_colors(
    events_dict: Dict[Tuple[str, str, int], List[List[Tuple[int, int]]]],
    links: List[Tuple[int, int]],
) -> Tuple[Dict[Tuple[Tuple[int, int], str], int], int]:
    """Color each line occurrence on a directed link by local slot offset."""
    link_set = set(links)
    link_lines: Dict[Tuple[int, int], Set[str]] = {link: set() for link in links}

    for (_op_tag, name, _chunk_idx), sublists in events_dict.items():
        for sub in sublists:
            for hop in sub:
                if hop not in link_set:
                    raise ValueError(f"Event {hop} is not a directed link in the mesh.")
                link_lines[hop].add(name)

    max_colors = max((len(names) for names in link_lines.values()), default=0)
    colors: Dict[Tuple[Tuple[int, int], str], int] = {}
    for link, names in link_lines.items():
        for color, name in enumerate(sorted(names)):
            colors[(link, name)] = color

    return colors, max_colors


def schedule_merged_ag_rs_events_colored(
    events_dict: Dict[Tuple[str, str, int], List[List[Tuple[int, int]]]],
    links: List[Tuple[int, int]],
) -> Dict[Tuple[int, int], Dict[int, Tuple[str, str, int, int, int]]]:
    """Schedule equal-line merged AG+RS by line-local greedy plus link coloring.

    In the balanced merged mode, AG and reversed-RS make each zigzag contribute
    the same number of events to every directed link it uses. Each line can
    therefore be scheduled locally in `mn` slots. Global time is then:

        global_t = local_t * max_line_sharing + color(link, line)

    where the colors are distinct for all lines sharing the same directed link.
    For the four zigzags on a 2D mesh, `max_line_sharing` is 3, so the three
    contributors on each connector bottleneck occupy consecutive slots.
    """
    op_tags = {op_tag for op_tag, _name, _chunk_idx in events_dict}
    if op_tags != {"ag", "rs"}:
        raise ValueError(
            "schedule_merged_ag_rs_events_colored expects combined AG and RS events"
        )

    colors, color_count = build_line_link_colors(events_dict, links)
    if color_count == 0:
        return {ln: {} for ln in links}

    schedule: Dict[Tuple[int, int], Dict[int, Tuple[str, str, int, int, int]]] = {
        ln: {} for ln in links
    }
    line_names = sorted({name for _op_tag, name, _chunk_idx in events_dict})

    for line_name in line_names:
        line_events = {
            key: sublists
            for key, sublists in events_dict.items()
            if key[1] == line_name
        }
        line_schedule = schedule_events(line_events, links)

        for link, slots in line_schedule.items():
            for local_time, owner in slots.items():
                _op_tag, name, _chunk_idx, _chain_idx, _src_node = owner
                global_time = local_time * color_count + colors[(link, name)]
                if global_time in schedule[link]:
                    raise ValueError(
                        f"Schedule conflict on {link} at {global_time}: "
                        f"{schedule[link][global_time]} vs {owner}"
                    )
                schedule[link][global_time] = owner

    return schedule


def build_corner_bottleneck_links(
    rows: int,
    cols: int,
    op: str,
) -> List[Tuple[int, int]]:
    """Return AG corner input links or RS corner output links."""
    if op not in ("allgather", "reducescatter"):
        raise ValueError(f"unknown op: {op!r}")

    mn = rows * cols
    corners = (0, cols - 1, mn - cols, mn - 1)
    links: List[Tuple[int, int]] = []

    for node in corners:
        row, col = divmod(node, cols)
        neighbors: List[int] = []
        if col > 0:
            neighbors.append(node - 1)
        if col + 1 < cols:
            neighbors.append(node + 1)
        if row > 0:
            neighbors.append(node - cols)
        if row + 1 < rows:
            neighbors.append(node + cols)

        for neighbor in neighbors:
            if op == "allgather":
                links.append((neighbor, node))
            else:
                links.append((node, neighbor))

    return links


def link_bubbles(slots: Dict[int, Tuple[str, str, int, int, int]]) -> List[int]:
    if not slots:
        return []
    used = set(slots)
    return [t for t in range(min(used), max(used) + 1) if t not in used]


def bottleneck_load_lower_bound(rows: int, cols: int) -> int:
    return (rows * cols - 1) * (rows + cols - 2) // math.gcd(rows - 1, cols - 1)


def validate_chain_order(
    events_dict: Dict[Tuple[str, str, int], List[List[Tuple[int, int]]]],
    schedule: Dict[Tuple[int, int], Dict[int, Tuple[str, str, int, int, int]]],
) -> List[str]:
    scheduled: Dict[
        Tuple[str, str, int, int],
        List[Tuple[int, Tuple[int, int]]],
    ] = defaultdict(list)
    for link, slots in schedule.items():
        for timeslot, owner in slots.items():
            op_tag, name, chunk_idx, chain_idx, _src_node = owner
            scheduled[(op_tag, name, chunk_idx, chain_idx)].append((timeslot, link))

    errors: List[str] = []
    for (op_tag, name, chunk_idx), sublists in events_dict.items():
        for chain_idx, expected in enumerate(sublists):
            actual = [
                link
                for _timeslot, link in sorted(
                    scheduled[(op_tag, name, chunk_idx, chain_idx)]
                )
            ]
            if actual != expected:
                errors.append(
                    f"{(op_tag, name, chunk_idx, chain_idx)} order mismatch"
                )
    return errors


def validate_standalone_bottlenecks(
    rows: int,
    cols: int,
    op: str,
    events_dict: Dict[Tuple[str, str, int], List[List[Tuple[int, int]]]],
    schedule: Dict[Tuple[int, int], Dict[int, Tuple[str, str, int, int, int]]],
) -> Dict[str, object]:
    bottleneck_links = build_corner_bottleneck_links(rows, cols, op)
    bubbled_links = {
        link: bubbles
        for link in bottleneck_links
        for bubbles in [link_bubbles(schedule[link])]
        if bubbles
    }
    expected_ts = bottleneck_load_lower_bound(rows, cols)
    total_ts = schedule_total_timeslots(schedule)
    chain_errors = validate_chain_order(events_dict, schedule)

    return {
        "expected_ts": expected_ts,
        "total_ts": total_ts,
        "bottleneck_links": bottleneck_links,
        "bubbled_links": bubbled_links,
        "chain_errors": chain_errors,
        "ok": (
            total_ts == expected_ts
            and not bubbled_links
            and not chain_errors
        ),
    }


def event_link_loads(
    events_dict: Dict[Tuple[str, str, int], List[List[Tuple[int, int]]]],
    links: List[Tuple[int, int]],
) -> Dict[Tuple[int, int], int]:
    link_set = set(links)
    loads: Dict[Tuple[int, int], int] = {link: 0 for link in links}
    for owner, sublists in events_dict.items():
        for chain_idx, sub in enumerate(sublists):
            for hop in sub:
                if hop not in link_set:
                    raise ValueError(
                        f"Event {hop} in chain {(*owner, chain_idx)} "
                        f"is not a directed link in the mesh."
                    )
                loads[hop] += 1
    return loads


def validate_merged_bottlenecks(
    events_dict: Dict[Tuple[str, str, int], List[List[Tuple[int, int]]]],
    links: List[Tuple[int, int]],
    schedule: Dict[Tuple[int, int], Dict[int, Tuple[str, str, int, int, int]]],
) -> Dict[str, object]:
    loads = event_link_loads(events_dict, links)
    expected_ts = max(loads.values(), default=0)
    bottleneck_links = [
        link for link, load in loads.items()
        if load == expected_ts and load > 0
    ]
    bubbled_links = {
        link: bubbles
        for link in bottleneck_links
        for bubbles in [link_bubbles(schedule[link])]
        if bubbles
    }
    total_ts = schedule_total_timeslots(schedule)
    chain_errors = validate_chain_order(events_dict, schedule)

    return {
        "expected_ts": expected_ts,
        "total_ts": total_ts,
        "bottleneck_links": bottleneck_links,
        "bubbled_links": bubbled_links,
        "chain_errors": chain_errors,
        "ok": (
            total_ts == expected_ts
            and not bubbled_links
            and not chain_errors
        ),
    }


_LINE_COLORS = {
    "Z_XR": "#c98a86",
    "Z_XL": "#d4b483",
    "Z_YU": "#8aa6c1",
    "Z_YD": "#9bb091",
}

def visualize_schedule(
    schedule: Dict[Tuple[int, int], Dict[int, Tuple[str, str, int, int, int]]],
    links: List[Tuple[int, int]],
    output_path: str = "./pic/schedule.svg",
) -> None:
    """Render the schedule as an SVG grid: x = timeslot, y = link.

    Cells filled with the line's color; centered number is the chunk_idx.
    All `links` rows are shown even if unused. Output dir is created if needed.
    """
    text_color = "#2c3e50"
    grid_color = "#dcdcdc"
    cell_w, cell_h = 30, 24
    margin_l, margin_t, margin_b = 80, 30, 70

    total_ts = 0
    for slots in schedule.values():
        if slots:
            total_ts = max(total_ts, max(slots.keys()) + 1)

    grid_w = total_ts * cell_w
    grid_h = len(links) * cell_h
    svg_w = margin_l + grid_w + 20
    svg_h = margin_t + grid_h + margin_b

    parts: List[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w}" height="{svg_h}" '
        f'viewBox="0 0 {svg_w} {svg_h}" font-family="sans-serif" font-size="11">'
    )
    parts.append(
        '<defs>'
        '<pattern id="hatch" patternUnits="userSpaceOnUse" '
        'width="6" height="6" patternTransform="rotate(45)">'
        '<line x1="0" y1="0" x2="0" y2="6" stroke="#2c3e50" '
        'stroke-width="1.2" stroke-opacity="0.55"/>'
        '</pattern>'
        '</defs>'
    )
    parts.append(f'<rect width="{svg_w}" height="{svg_h}" fill="white"/>')

    for t in range(total_ts):
        cx = margin_l + t * cell_w + cell_w / 2
        parts.append(
            f'<text x="{cx}" y="{margin_t - 8}" text-anchor="middle" '
            f'fill="{text_color}">{t}</text>'
        )

    for r, link in enumerate(links):
        cy = margin_t + r * cell_h + cell_h / 2 + 4
        parts.append(
            f'<text x="{margin_l - 6}" y="{cy}" text-anchor="end" '
            f'fill="{text_color}">{link[0]}-&gt;{link[1]}</text>'
        )

    for r in range(len(links) + 1):
        y = margin_t + r * cell_h
        parts.append(
            f'<line x1="{margin_l}" y1="{y}" x2="{margin_l + grid_w}" y2="{y}" '
            f'stroke="{grid_color}" stroke-width="1"/>'
        )
    for t in range(total_ts + 1):
        x = margin_l + t * cell_w
        parts.append(
            f'<line x1="{x}" y1="{margin_t}" x2="{x}" y2="{margin_t + grid_h}" '
            f'stroke="{grid_color}" stroke-width="1"/>'
        )

    for r, link in enumerate(links):
        slots = schedule.get(link, {})
        for t, owner in slots.items():
            op_tag, name, chunk_idx, _chain_idx, src_node = owner
            color = _LINE_COLORS.get(name, "#cccccc")
            x = margin_l + t * cell_w
            y = margin_t + r * cell_h
            parts.append(
                f'<rect x="{x + 1}" y="{y + 1}" width="{cell_w - 2}" '
                f'height="{cell_h - 2}" fill="{color}" rx="3" ry="3"/>'
            )
            if op_tag == "rs":
                parts.append(
                    f'<rect x="{x + 1}" y="{y + 1}" width="{cell_w - 2}" '
                    f'height="{cell_h - 2}" fill="url(#hatch)" rx="3" ry="3"/>'
                )
            parts.append(
                f'<text x="{x + cell_w / 2}" y="{y + 11}" '
                f'text-anchor="middle" fill="{text_color}" font-weight="700" '
                f'font-size="10">{src_node}</text>'
            )
            parts.append(
                f'<text x="{x + cell_w / 2}" y="{y + 21}" '
                f'text-anchor="middle" fill="{text_color}" fill-opacity="0.6" '
                f'font-size="8">{chunk_idx}</text>'
            )

    legend_y = margin_t + grid_h + 18
    legend_x = margin_l
    for name in ("Z_XR", "Z_XL", "Z_YU", "Z_YD"):
        parts.append(
            f'<rect x="{legend_x}" y="{legend_y}" width="14" height="14" '
            f'fill="{_LINE_COLORS[name]}" rx="2" ry="2"/>'
        )
        parts.append(
            f'<text x="{legend_x + 20}" y="{legend_y + 11}" '
            f'fill="{text_color}">{name}</text>'
        )
        legend_x += 65
    legend_x += 10
    parts.append(
        f'<rect x="{legend_x}" y="{legend_y}" width="14" height="14" '
        f'fill="#cccccc" rx="2" ry="2"/>'
    )
    parts.append(
        f'<text x="{legend_x + 20}" y="{legend_y + 11}" '
        f'fill="{text_color}">AG</text>'
    )
    legend_x += 55
    parts.append(
        f'<rect x="{legend_x}" y="{legend_y}" width="14" height="14" '
        f'fill="#cccccc" rx="2" ry="2"/>'
    )
    parts.append(
        f'<rect x="{legend_x}" y="{legend_y}" width="14" height="14" '
        f'fill="url(#hatch)" rx="2" ry="2"/>'
    )
    parts.append(
        f'<text x="{legend_x + 20}" y="{legend_y + 11}" '
        f'fill="{text_color}">RS</text>'
    )
    legend_x += 58
    parts.append(
        f'<rect x="{legend_x}" y="{legend_y - 5}" width="30" height="24" '
        f'fill="white" stroke="{grid_color}" rx="2" ry="2"/>'
    )
    parts.append(
        f'<text x="{legend_x + 15}" y="{legend_y + 6}" '
        f'text-anchor="middle" fill="{text_color}" font-weight="700" '
        f'font-size="10">src</text>'
    )
    parts.append(
        f'<text x="{legend_x + 15}" y="{legend_y + 16}" '
        f'text-anchor="middle" fill="{text_color}" fill-opacity="0.6" '
        f'font-size="8">ck</text>'
    )
    parts.append(
        f'<text x="{legend_x + 38}" y="{legend_y + 5}" '
        f'fill="{text_color}">source node</text>'
    )
    parts.append(
        f'<text x="{legend_x + 38}" y="{legend_y + 16}" '
        f'fill="{text_color}" fill-opacity="0.75">chunk index</text>'
    )

    parts.append("</svg>")

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(parts))


def save_schedule_svg(
    rows: int,
    cols: int,
    mode: str,
    schedule: Dict[Tuple[int, int], Dict[int, Tuple[str, str, int, int, int]]],
    links: List[Tuple[int, int]],
) -> str:
    output_dir = os.path.join(os.path.dirname(__file__), "pic")
    output_path = os.path.join(output_dir, f"{rows}x{cols}_{mode}_schedule.svg")
    visualize_schedule(schedule, links, output_path=output_path)
    return output_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="fourzigzags validation runner")
    parser.add_argument(
        "--svg", action="store_true",
        help="Save schedule SVGs to app/allgather_algorithms/pic/ "
             "(standalone AG/RS and merged AR).",
    )
    args = parser.parse_args()

    cases = (
        (
            "ag",
            "allgather",
            lambda rows, cols: build_fourzigzags_events(
                rows,
                cols,
                op="allgather",
                chunk_strategy="standalone",
            ),
        ),
        (
            "rs",
            "reducescatter",
            lambda rows, cols: build_fourzigzags_events(
                rows,
                cols,
                op="reducescatter",
                chunk_strategy="standalone",
            ),
        ),
    )

    failures: List[Tuple[int, int, str, Dict[str, object]]] = []
    write_svgs = args.svg

    print(
        "| shape | mode | ok | total_ts | expected_ts | "
        "bottleneck_links | bubbled_links | chain_errors |"
    )
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")

    for rows in range(2, 9):
        for cols in range(2, 9):
            links = build_2dmesh_links(rows, cols)
            for mode, op, build_events in cases:
                events_dict = build_events(rows, cols)
                schedule = schedule_standalone_collective_events(events_dict, links)
                if write_svgs:
                    save_schedule_svg(rows, cols, mode, schedule, links)
                report = validate_standalone_bottlenecks(
                    rows,
                    cols,
                    op,
                    events_dict,
                    schedule,
                )
                bubbled_links = report["bubbled_links"]
                chain_errors = report["chain_errors"]
                ok = "yes" if report["ok"] else "NO"

                print(
                    f"| {rows}x{cols} | {mode} | {ok} | "
                    f"{report['total_ts']} | "
                    f"{report['expected_ts']} | "
                    f"{len(report['bottleneck_links'])} | "
                    f"{len(bubbled_links)} | "
                    f"{len(chain_errors)} |"
                )

                if not report["ok"]:
                    failures.append((rows, cols, mode, report))

    if failures:
        print()
        print(f"Standalone schedule failures: {len(failures)}")
        for rows, cols, mode, report in failures:
            bubbled_links = report["bubbled_links"]
            print(
                f"- {rows}x{cols} {mode}: "
                f"total_ts={report['total_ts']}, "
                f"expected_ts={report['expected_ts']}, "
                f"bubbled_links={len(bubbled_links)}, "
                f"chain_errors={len(report['chain_errors'])}"
            )
        raise SystemExit(1)

    print()
    print("| shape | mode | ok | total_ts | expected_ts | bottleneck_links | bubbled_links | chain_errors |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")

    merged_failures: List[Tuple[int, int, Dict[str, object]]] = []
    for rows in range(2, 9):
        for cols in range(2, 9):
            links = build_2dmesh_links(rows, cols)
            events_dict = build_combined_ag_rs_events(
                rows,
                cols,
                chunk_strategy="merged",
            )
            schedule = schedule_merged_ag_rs_events_colored(events_dict, links)
            if write_svgs:
                save_schedule_svg(rows, cols, "ar", schedule, links)
            report = validate_merged_bottlenecks(events_dict, links, schedule)
            bubbled_links = report["bubbled_links"]
            chain_errors = report["chain_errors"]
            ok = "yes" if report["ok"] else "NO"

            print(
                f"| {rows}x{cols} | ar | {ok} | "
                f"{report['total_ts']} | "
                f"{report['expected_ts']} | "
                f"{len(report['bottleneck_links'])} | "
                f"{len(bubbled_links)} | "
                f"{len(chain_errors)} |"
            )

            if not report["ok"]:
                merged_failures.append((rows, cols, report))

    if merged_failures:
        print()
        print(f"Merged schedule failures: {len(merged_failures)}")
        for rows, cols, report in merged_failures:
            bubbled_links = report["bubbled_links"]
            print(
                f"- {rows}x{cols}: "
                f"total_ts={report['total_ts']}, "
                f"expected_ts={report['expected_ts']}, "
                f"bubbled_links={len(bubbled_links)}, "
                f"chain_errors={len(report['chain_errors'])}"
            )
        raise SystemExit(1)
