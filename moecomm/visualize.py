"""Dependency-free SVG export for experiment artifacts."""

import html
import os

from .config import SIMULATION_MARKER


COLORS = {
    "DeepEP": "#44536a",
    "NVLS": "#a7a7a7",
    "FasterMoE": "#f9e9bc",
    "Tutel": "#f5cf61",
    "CCFuser": "#efb184",
    "COMET": "#ec7c30",
    "DualPipe": "#bc520d",
    "DySHARP-Basic": "#f28b28",
    "DySHARP-COMET": "#6ba84f",
    "Fusion-Only": "#873c0c",
    "DySHARP": "#3b70bf",
    "Dispatch": "#ed7d31",
    "GEMM-1": "#f4cf65",
    "GEMM-2": "#e0b33f",
    "Combine": "#5b9bd5",
}


def _escape(value):
    return html.escape(str(value), quote=True)


def _write(path, lines):
    parent = os.path.dirname(path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent)
    with open(path, "w") as handle:
        handle.write("\n".join(lines) + "\n")


def grouped_bar_svg(path, title, categories, series, values, y_max=None,
                    y_label="Speedup"):
    width, height = 1280, 560
    left, right, top, bottom = 90, 25, 90, 105
    plot_w = width - left - right
    plot_h = height - top - bottom
    maximum = max(values[(category, item)]
                  for category in categories for item in series)
    y_max = float(y_max or max(1.0, maximum * 1.12))
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' %
        (width, height, width, height),
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="%d" y="34" text-anchor="middle" font-family="sans-serif" font-size="24" font-weight="bold">%s</text>' %
        (width // 2, _escape(title)),
    ]
    for tick in range(6):
        value = y_max * tick / 5.0
        y = top + plot_h - plot_h * value / y_max
        lines.append('<line x1="%d" y1="%.2f" x2="%d" y2="%.2f" stroke="#dddddd"/>' %
                     (left, y, width - right, y))
        lines.append('<text x="%d" y="%.2f" text-anchor="end" font-family="sans-serif" font-size="14">%.1f</text>' %
                     (left - 8, y + 5, value))
    group_w = plot_w / float(len(categories))
    bar_w = group_w * 0.80 / len(series)
    for category_index, category in enumerate(categories):
        base_x = left + category_index * group_w + group_w * 0.10
        for series_index, item in enumerate(series):
            value = float(values[(category, item)])
            bar_h = plot_h * value / y_max
            x = base_x + series_index * bar_w
            y = top + plot_h - bar_h
            lines.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="%s" stroke="#222" stroke-width="1"/>' %
                         (x, y, max(1.0, bar_w - 1), bar_h,
                          COLORS.get(item, "#777777")))
        lines.append('<text x="%.2f" y="%d" text-anchor="middle" font-family="sans-serif" font-size="14">%s</text>' %
                     (left + (category_index + 0.5) * group_w,
                      top + plot_h + 24, _escape(category)))
    lines.extend([
        '<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#111" stroke-width="2"/>' %
        (left, top + plot_h, width - right, top + plot_h),
        '<text transform="translate(24,%d) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="17">%s</text>' %
        (top + plot_h // 2, _escape(y_label)),
    ])
    legend_x, legend_y = left, 58
    for index, item in enumerate(series):
        x = legend_x + index * (plot_w / max(1, len(series)))
        lines.append('<rect x="%.2f" y="47" width="16" height="12" fill="%s" stroke="#222"/>' %
                     (x, COLORS.get(item, "#777")))
        lines.append('<text x="%.2f" y="58" font-family="sans-serif" font-size="13">%s</text>' %
                     (x + 21, _escape(item)))
    lines.append('<text x="%d" y="%d" text-anchor="end" fill="#888" font-family="monospace" font-size="12">%s</text>' %
                 (width - right, height - 12, SIMULATION_MARKER))
    lines.append('</svg>')
    _write(path, lines)


def line_svg(path, title, rows, x_field, y_field, x_label, y_label):
    width, height = 1120, 580
    left, right, top, bottom = 90, 30, 90, 90
    plot_w, plot_h = width - left - right, height - top - bottom
    series_names = []
    grouped = {}
    for row in rows:
        name = "%s/%s" % (row.get("model", ""), row["method"])
        if name not in grouped:
            grouped[name] = []
            series_names.append(name)
        grouped[name].append((float(row[x_field]), float(row[y_field])))
    xs = sorted(set(point[0] for points in grouped.values() for point in points))
    y_max = max(point[1] for points in grouped.values() for point in points) * 1.12
    x_min, x_max = min(xs), max(xs)
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' %
        (width, height, width, height),
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="%d" y="34" text-anchor="middle" font-family="sans-serif" font-size="24" font-weight="bold">%s</text>' %
        (width // 2, _escape(title)),
    ]
    for tick in range(6):
        value = y_max * tick / 5.0
        y = top + plot_h - plot_h * value / y_max
        lines.append('<line x1="%d" y1="%.2f" x2="%d" y2="%.2f" stroke="#ddd"/>' %
                     (left, y, width - right, y))
        lines.append('<text x="%d" y="%.2f" text-anchor="end" font-family="sans-serif" font-size="13">%.2f</text>' %
                     (left - 7, y + 4, value))
    for value in xs:
        x = left + (value - x_min) / max(1.0e-12, x_max - x_min) * plot_w
        lines.append('<text x="%.2f" y="%d" text-anchor="middle" font-family="sans-serif" font-size="13">%g</text>' %
                     (x, top + plot_h + 22, value))
    method_dash = {"S": "", "M": "6,4", "L": "2,3"}
    for index, name in enumerate(series_names):
        model, method = name.split("/", 1)
        points = sorted(grouped[name])
        coords = []
        for x_value, y_value in points:
            x = left + (x_value - x_min) / max(1.0e-12, x_max - x_min) * plot_w
            y = top + plot_h - y_value / y_max * plot_h
            coords.append((x, y))
        color = COLORS.get(method, "#777")
        dash = method_dash.get(model, "")
        lines.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="3" stroke-dasharray="%s"/>' %
                     (" ".join("%.2f,%.2f" % point for point in coords),
                      color, dash))
        for x, y in coords:
            lines.append('<circle cx="%.2f" cy="%.2f" r="4" fill="%s"/>' %
                         (x, y, color))
        legend_x = left + (index % 3) * 260
        legend_y = 52 + (index // 3) * 19
        lines.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="3" stroke-dasharray="%s"/>' %
                     (legend_x, legend_y, legend_x + 24, legend_y,
                      color, dash))
        lines.append('<text x="%d" y="%d" font-family="sans-serif" font-size="12">%s</text>' %
                     (legend_x + 30, legend_y + 4, _escape(name)))
    lines.extend([
        '<text x="%d" y="%d" text-anchor="middle" font-family="sans-serif" font-size="17">%s</text>' %
        (left + plot_w // 2, height - 35, _escape(x_label)),
        '<text transform="translate(23,%d) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="17">%s</text>' %
        (top + plot_h // 2, _escape(y_label)),
        '<text x="%d" y="%d" text-anchor="end" fill="#888" font-family="monospace" font-size="12">%s</text>' %
        (width - right, height - 12, SIMULATION_MARKER),
        '</svg>',
    ])
    _write(path, lines)


def timeline_svg(path, title, events):
    width, height = 1280, 480
    left, right, top, bottom = 120, 30, 70, 55
    stages = ["Dispatch", "GEMM-1", "GEMM-2", "Combine"]
    plot_w = width - left - right
    row_h = (height - top - bottom) / len(stages)
    maximum = max(event["end_us"] for event in events)
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' %
        (width, height, width, height),
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="%d" y="32" text-anchor="middle" font-family="sans-serif" font-size="23" font-weight="bold">%s</text>' %
        (width // 2, _escape(title)),
    ]
    for index, stage in enumerate(stages):
        y = top + index * row_h
        lines.append('<text x="%d" y="%.2f" text-anchor="end" font-family="sans-serif" font-size="16">%s</text>' %
                     (left - 10, y + row_h * 0.60, stage))
        lines.append('<line x1="%d" y1="%.2f" x2="%d" y2="%.2f" stroke="#eee"/>' %
                     (left, y + row_h, width - right, y + row_h))
    for event in events:
        stage = event["stage"]
        if stage not in stages:
            continue
        row = stages.index(stage)
        x = left + event["start_us"] / maximum * plot_w
        end_x = left + event["end_us"] / maximum * plot_w
        y = top + row * row_h + 12 + (int(event.get("tile") or 0) % 4) * 10
        lines.append('<rect x="%.2f" y="%.2f" width="%.2f" height="8" rx="2" fill="%s"><title>tile %s: %.3f–%.3f us</title></rect>' %
                     (x, y, max(1.0, end_x - x), COLORS[stage],
                      _escape(event.get("tile")), event["start_us"],
                      event["end_us"]))
    lines.extend([
        '<text x="%d" y="%d" text-anchor="middle" font-family="sans-serif" font-size="16">Time (us), makespan %.3f</text>' %
        (left + plot_w // 2, height - 24, maximum),
        '<text x="%d" y="%d" text-anchor="end" fill="#888" font-family="monospace" font-size="12">%s</text>' %
        (width - right, height - 8, SIMULATION_MARKER),
        '</svg>',
    ])
    _write(path, lines)


def export_figures(output_dir, results, sensitivity):
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)
    indexed = dict(((row["model"], row["topk"], row["method"]), row)
                   for row in results)
    categories = ["%s-%d" % (model, topk)
                  for model in ("S", "M", "L")
                  for topk in (8, 16, 32)]
    bar_methods = ("DeepEP", "NVLS", "FasterMoE", "Tutel", "CCFuser",
                   "COMET", "DySHARP")
    moe_values = {}
    e2e_values = {}
    for category in categories:
        model, topk_text = category.split("-")
        topk = int(topk_text)
        deep = indexed[(model, topk, "DeepEP")]
        for method in bar_methods:
            row = indexed[(model, topk, method)]
            moe_values[(category, method)] = (
                deep["moe_time_us"] / row["moe_time_us"]
            )
            e2e_values[(category, method)] = (
                deep["end_to_end_time_us"] /
                row["end_to_end_time_us"]
            )
    grouped_bar_svg(
        os.path.join(output_dir, "main_moe_speedup.svg"),
        "MoE layer performance", categories, bar_methods, moe_values,
        y_max=3.1, y_label="Speedup over DeepEP",
    )
    grouped_bar_svg(
        os.path.join(output_dir, "main_end_to_end_speedup.svg"),
        "End-to-end training performance", categories, bar_methods,
        e2e_values, y_max=3.1, y_label="Speedup over DeepEP",
    )
    ablation_methods = (
        "DeepEP", "COMET", "DySHARP-Basic", "DySHARP-COMET",
        "Fusion-Only", "DySHARP",
    )
    ablation_values = {}
    for category in categories:
        model, topk_text = category.split("-")
        topk = int(topk_text)
        deep = indexed[(model, topk, "DeepEP")]
        for method in ablation_methods:
            ablation_values[(category, method)] = (
                deep["moe_time_us"] /
                indexed[(model, topk, method)]["moe_time_us"]
            )
    grouped_bar_svg(
        os.path.join(output_dir, "ablation_speedup.svg"),
        "DySHARP mechanism ablation", categories, ablation_methods,
        ablation_values, y_max=3.1, y_label="Speedup over DeepEP",
    )
    utilization_methods = (
        "DySHARP-Basic", "DySHARP-COMET", "DySHARP"
    )
    utilization_values = {}
    for category in categories:
        model, topk_text = category.split("-")
        topk = int(topk_text)
        for method in utilization_methods:
            utilization_values[(category, method)] = (
                indexed[(model, topk, method)]["bandwidth_utilization"] * 100
            )
    grouped_bar_svg(
        os.path.join(output_dir, "bandwidth_utilization.svg"),
        "Bidirectional bandwidth utilization", categories,
        utilization_methods, utilization_values, y_max=100,
        y_label="Bandwidth utilization (%)",
    )
    traffic_methods = ("DeepEP", "NVLS", "DySHARP")
    traffic_values = {}
    for category in categories:
        model, topk_text = category.split("-")
        topk = int(topk_text)
        for method in traffic_methods:
            traffic_values[(category, method)] = indexed[
                (model, topk, method)
            ]["traffic"]["traffic_ratio_to_deepep"]
    grouped_bar_svg(
        os.path.join(output_dir, "traffic_ratio.svg"),
        "Interconnect traffic volume", categories, traffic_methods,
        traffic_values, y_max=4.5, y_label="Traffic normalized to DeepEP",
    )
    line_svg(
        os.path.join(output_dir, "sequence_sensitivity.svg"),
        "Sequence-length sensitivity", sensitivity["sequence"],
        "sequence_length", "normalized_runtime", "Sequence length",
        "Normalized runtime",
    )
    line_svg(
        os.path.join(output_dir, "gpu_scaling.svg"),
        "Logical-GPU scaling", sensitivity["gpu"],
        "logical_gpus", "normalized_performance", "Logical GPUs",
        "Normalized performance",
    )
    line_svg(
        os.path.join(output_dir, "training_distribution.svg"),
        "Training routing-distribution sensitivity",
        sensitivity["training_distribution"], "std", "normalized_runtime",
        "Standard deviation", "Normalized runtime",
    )
    line_svg(
        os.path.join(output_dir, "inference_distribution.svg"),
        "Inference power-law sensitivity",
        sensitivity["inference_distribution"], "alpha",
        "normalized_runtime", "Power-law alpha", "Normalized runtime",
    )
    timeline_svg(
        os.path.join(output_dir, "timeline_L8_DySHARP.svg"),
        "L-8 token-centric unified timeline",
        indexed[("L", 8, "DySHARP")]["timeline"],
    )
    return sorted(os.listdir(output_dir))
