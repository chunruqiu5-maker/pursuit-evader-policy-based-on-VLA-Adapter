#!/usr/bin/env python3
import argparse
import csv
import os

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def read_metrics(path):
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({key: float(value) for key, value in row.items()})
    return rows


def finite_values(values):
    out = []
    for value in values:
        if value == value and value not in (float("inf"), float("-inf")):
            out.append(value)
    return out


def polyline(points, color):
    encoded = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline points="{encoded}" fill="none" stroke="{color}" stroke-width="2"/>'


def write_svg(rows, out_path):
    width, height = 1100, 900
    margin_left, margin_right = 80, 30
    panel_h = 180
    gap = 30
    x_values = [row["step"] for row in rows]
    x_min, x_max = min(x_values), max(x_values)
    if x_min == x_max:
        x_max = x_min + 1

    def sx(x):
        return margin_left + (x - x_min) / (x_max - x_min) * (width - margin_left - margin_right)

    panels = [
        ("Reward", [("reward", "#235789"), ("best_reward", "#c1292e")]),
        ("Captures", [("capture_count", "#2a9d8f")]),
        ("Distance", [("dist_min", "#6a4c93"), ("dist_mean", "#ff9f1c")]),
        ("Capture Window", [("capture_window_mean", "#386641"), ("capture_window_std", "#bc6c25")]),
    ]

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="550" y="35" text-anchor="middle" font-family="sans-serif" font-size="22">Teacher Policy Training Metrics</text>',
    ]
    for idx, (title, series) in enumerate(panels):
        top = 60 + idx * (panel_h + gap)
        bottom = top + panel_h
        values = []
        for key, _ in series:
            values.extend(finite_values([row[key] for row in rows]))
        y_min, y_max = (min(values), max(values)) if values else (0.0, 1.0)
        if y_min == y_max:
            y_min -= 1.0
            y_max += 1.0

        def sy(y):
            if y != y:
                return None
            return bottom - (y - y_min) / (y_max - y_min) * (panel_h - 25)

        svg.extend([
            f'<text x="20" y="{top + 20}" font-family="sans-serif" font-size="15">{title}</text>',
            f'<line x1="{margin_left}" y1="{bottom}" x2="{width - margin_right}" y2="{bottom}" stroke="#ddd"/>',
            f'<line x1="{margin_left}" y1="{top}" x2="{margin_left}" y2="{bottom}" stroke="#ddd"/>',
            f'<text x="{margin_left - 8}" y="{top + 12}" text-anchor="end" font-family="sans-serif" font-size="11">{y_max:.2f}</text>',
            f'<text x="{margin_left - 8}" y="{bottom}" text-anchor="end" font-family="sans-serif" font-size="11">{y_min:.2f}</text>',
        ])
        for key, color in series:
            pts = []
            for row in rows:
                y = sy(row[key])
                if y is not None:
                    pts.append((sx(row["step"]), y))
            if len(pts) >= 2:
                svg.append(polyline(pts, color))
            svg.append(f'<text x="{width - margin_right - 150}" y="{top + 18 + 16 * series.index((key, color))}" font-family="sans-serif" font-size="12" fill="{color}">{key}</text>')
    svg.append("</svg>")
    with open(out_path, "w") as f:
        f.write("\n".join(svg))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics_csv")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    out_path = args.out or os.path.join(os.path.dirname(args.metrics_csv), "training_metrics.png")
    rows = read_metrics(args.metrics_csv)
    if not rows:
        raise SystemExit(f"No metrics found in {args.metrics_csv}")

    if plt is None:
        if out_path.lower().endswith(".png"):
            out_path = os.path.splitext(out_path)[0] + ".svg"
        write_svg(rows, out_path)
        print(out_path)
        return

    fig, axes = plt.subplots(4, 1, figsize=(12, 13), sharex=True)
    x = [row["step"] for row in rows]

    axes[0].plot(x, [row["reward"] for row in rows], label="reward", color="#235789")
    axes[0].plot(x, [row["best_reward"] for row in rows], label="best_reward", color="#c1292e", alpha=0.75)
    axes[0].set_ylabel("Reward")
    axes[0].legend(loc="best")
    axes[0].grid(alpha=0.25)

    width = max(1, int((max(x) - min(x)) / max(len(x), 1) * 0.65)) if len(x) > 1 else 1
    axes[1].bar(x, [row["capture_count"] for row in rows], width=width, color="#2a9d8f")
    axes[1].set_ylabel("Captures")
    axes[1].grid(alpha=0.25)

    axes[2].plot(x, [row["dist_min"] for row in rows], label="dist_min", color="#6a4c93")
    axes[2].plot(x, [row["dist_mean"] for row in rows], label="dist_mean", color="#ff9f1c", alpha=0.8)
    axes[2].set_ylabel("Distance")
    axes[2].legend(loc="best")
    axes[2].grid(alpha=0.25)

    axes[3].plot(x, [row["capture_window_mean"] for row in rows], label="capture_window_mean", color="#386641")
    axes[3].plot(x, [row["capture_window_std"] for row in rows], label="capture_window_std", color="#bc6c25", alpha=0.8)
    axes[3].set_ylabel("Capture Window")
    axes[3].set_xlabel("Step")
    axes[3].legend(loc="best")
    axes[3].grid(alpha=0.25)

    fig.suptitle("Teacher Policy Training Metrics", fontsize=15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    print(out_path)


if __name__ == "__main__":
    main()
