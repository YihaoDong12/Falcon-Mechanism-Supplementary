"""Build the periodic-L6 evidence and three-view mechanism videos.

The script reads only the archived phasewise tables and the independently
replayed mechanism arrays.  It writes web-ready MP4/JPEG files plus editable
SVG end frames.  Run from the repository root, for example:

    py public/reproducibility/l6_extension/code/build_l6_videos.py

Use ``--source-npz`` once when importing a fuller replay archive.  A compact
copy is then stored with the public reproducibility package.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.lines import Line2D
import numpy as np


# Nature-style output contract: sans-serif text remains editable in SVG.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"


INK = "#182932"
MUTED = "#71828A"
GRID = "#DDE5E7"
BLUE = "#176E87"
BLUE_2 = "#4B7DA5"
CORAL = "#D95B43"
TEAL = "#2A9D8F"
GOLD = "#C99932"
PALE_BLUE = "#DCECF1"
MECHANISM = "#34464F"
CONSTRUCTION = "#A7B2B7"
WHITE = "#FFFFFF"

NODE_NAMES = tuple(chr(ord("A") + i) for i in range(26))
IDX = {name: i for i, name in enumerate(NODE_NAMES)}
MECHANISM_LINKS = (
    ("A", "B"), ("B", "C"), ("A", "C"), ("A", "D"), ("C", "D"),
    ("D", "G"), ("G", "A"), ("E", "F"), ("F", "G"), ("F", "H"),
    ("H", "K"), ("K", "L"), ("L", "F"), ("H", "I"), ("I", "J"),
    ("J", "K"), ("K", "M"), ("M", "N"), ("N", "L"), ("N", "W"),
    ("M", "O"), ("O", "P"), ("P", "Q"),
)
CONSTRUCTION_LINKS = (("J", "O"),)
EXTENSION_LINKS = (("W", "S"), ("W", "T"), ("W", "U"))
L6_LINK = ("F", "L")
EXCLUDED_NODES = {"R", "V", "X", "Y", "Z"}
DISPLAY_QO_MM = 30.0


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def numeric(rows: list[dict[str, str]], name: str) -> np.ndarray:
    return np.asarray([float(row[name]) for row in rows], dtype=float)


def publication_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "axes.linewidth": 1.0,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "savefig.facecolor": WHITE,
        }
    )


def style_axis(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, color=MUTED, labelpad=8)
    ax.set_ylabel(ylabel, color=MUTED, labelpad=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.9)
    ax.tick_params(colors=MUTED, width=0.8)
    ax.spines["left"].set_color("#AAB7BC")
    ax.spines["bottom"].set_color("#AAB7BC")


def reveal_fraction(frame: int, frame_count: int) -> float:
    raw = frame / max(frame_count - 1, 1)
    return float(np.clip((raw - 0.055) / 0.83, 0.0, 1.0))


def save_animation(
    fig: plt.Figure,
    update,
    frames: int,
    fps: int,
    mp4_path: Path,
    poster_path: Path,
    svg_path: Path,
    ffmpeg_path: Path,
    bitrate: int,
    poster_frame: int,
) -> None:
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    poster_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    update(poster_frame)
    fig.savefig(poster_path, dpi=150, pil_kwargs={"quality": 92})
    fig.savefig(svg_path, format="svg")
    animation = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=False)
    plt.rcParams["animation.ffmpeg_path"] = str(ffmpeg_path)
    writer = FFMpegWriter(
        fps=fps,
        codec="libx264",
        bitrate=bitrate,
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    animation.save(mp4_path, writer=writer, dpi=150)
    plt.close(fig)


def build_curve_video(
    root: Path,
    media_dir: Path,
    figure_dir: Path,
    ffmpeg_path: Path,
    fps: int,
) -> None:
    result_dir = root / "public" / "reproducibility" / "l6_extension" / "results"
    screening = read_csv(result_dir / "link_screening_comparison.csv")[:5]
    history = read_csv(result_dir / "formal_best_history.csv")
    phasewise = read_csv(result_dir / "phasewise_replay.csv")

    labels = [row["rod"] for row in screening]
    screen_y = numeric(screening, "combined_rmse_mm")
    hist_x = numeric(history, "formal_evaluation")
    hist_y = numeric(history, "best_score_mm")
    phase = numeric(phasewise, "phase_fraction")
    tip_error = numeric(phasewise, "tip_error_mm")
    wrist_error = numeric(phasewise, "wrist_error_mm")
    coupled_error = np.sqrt(0.5 * (tip_error**2 + wrist_error**2))
    l6 = numeric(phasewise, "L6_mm")

    publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.2), dpi=150)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.10, top=0.83, wspace=0.26, hspace=0.42)
    fig.text(0.075, 0.94, "PERIODIC-L6 EXTENSION", color=TEAL, fontsize=11, fontweight="bold")
    fig.text(0.075, 0.895, "Evidence unfolds with the archived optimization and phase record", color=INK, fontsize=22, fontweight="bold")
    phase_text = fig.text(0.975, 0.94, "", ha="right", color=BLUE, fontsize=12, fontweight="bold")

    ax_screen, ax_hist, ax_error, ax_l6 = axes.flat
    x_screen = np.arange(len(labels), dtype=float)
    style_axis(ax_screen, "a  Equal-budget periodic-link screen", "Added periodic link", "Coupled RMSE (mm)")
    ax_screen.set_xticks(x_screen, labels)
    pad = max(float(np.ptp(screen_y)) * 0.9, 0.35)
    ax_screen.set_ylim(float(np.min(screen_y) - pad), float(np.max(screen_y) + pad))
    ax_screen.plot(x_screen, screen_y, color=GRID, linewidth=2.0, zorder=1)
    screen_line, = ax_screen.plot([], [], color=TEAL, linewidth=3.0, marker="o", markersize=8, zorder=3)
    screen_value = ax_screen.text(0.98, 0.93, "", transform=ax_screen.transAxes, ha="right", va="top", color=TEAL, fontweight="bold")

    style_axis(ax_hist, "b  Best formal objective", "Formal evaluation", "Objective (mm)")
    ax_hist.set_xlim(float(hist_x.min()), float(hist_x.max()))
    ax_hist.set_ylim(float(hist_y.min() - 0.12), float(hist_y.max() + 0.12))
    ax_hist.plot(hist_x, hist_y, color=PALE_BLUE, linewidth=2.0, drawstyle="steps-post")
    hist_line, = ax_hist.plot([], [], color=BLUE, linewidth=2.7, drawstyle="steps-post")
    hist_dot, = ax_hist.plot([], [], "o", color=CORAL, markersize=7)

    style_axis(ax_error, "c  Phase-resolved endpoint mismatch", "Normalized phase, t/T", "Distance (mm)")
    ax_error.set_xlim(0, 1)
    ax_error.set_ylim(0, float(max(tip_error.max(), wrist_error.max(), coupled_error.max()) * 1.08))
    for values, color in ((tip_error, CORAL), (wrist_error, BLUE_2), (coupled_error, TEAL)):
        ax_error.plot(phase, values, color=color, linewidth=1.2, alpha=0.16)
    tip_line, = ax_error.plot([], [], color=CORAL, linewidth=2.4, label="Wingtip")
    wrist_line, = ax_error.plot([], [], color=BLUE_2, linewidth=2.4, label="Wrist")
    coupled_line, = ax_error.plot([], [], color=TEAL, linewidth=2.8, label="Coupled")
    ax_error.legend(loc="upper center", ncol=3, frameon=False)

    style_axis(ax_l6, "d  Optimized periodic length law", "Normalized phase, t/T", "L6 (mm)")
    ax_l6.set_xlim(0, 1)
    l6_pad = max(float(np.ptp(l6)) * 0.22, 0.08)
    ax_l6.set_ylim(float(l6.min() - l6_pad), float(l6.max() + l6_pad))
    ax_l6.plot(phase, l6, color="#E5D9BE", linewidth=2.0)
    l6_line, = ax_l6.plot([], [], color=GOLD, linewidth=3.0)
    l6_dot, = ax_l6.plot([], [], "o", color=CORAL, markersize=7)
    ax_l6.text(0.98, 0.08, f"Stroke  {np.ptp(l6):.2f} mm", transform=ax_l6.transAxes, ha="right", color=GOLD, fontweight="bold")

    frame_count = fps * 17

    def update(frame: int) -> Iterable[object]:
        u = reveal_fraction(frame, frame_count)
        n_screen = max(1, min(len(x_screen), int(np.ceil(u * len(x_screen)))))
        n_hist = max(1, min(len(hist_x), int(np.ceil(u * len(hist_x)))))
        n_phase = max(1, min(len(phase), int(np.ceil(u * len(phase)))))
        screen_line.set_data(x_screen[:n_screen], screen_y[:n_screen])
        screen_value.set_text(f"{labels[n_screen - 1]}  {screen_y[n_screen - 1]:.2f} mm")
        hist_line.set_data(hist_x[:n_hist], hist_y[:n_hist])
        hist_dot.set_data([hist_x[n_hist - 1]], [hist_y[n_hist - 1]])
        tip_line.set_data(phase[:n_phase], tip_error[:n_phase])
        wrist_line.set_data(phase[:n_phase], wrist_error[:n_phase])
        coupled_line.set_data(phase[:n_phase], coupled_error[:n_phase])
        l6_line.set_data(phase[:n_phase], l6[:n_phase])
        l6_dot.set_data([phase[n_phase - 1]], [l6[n_phase - 1]])
        phase_text.set_text(f"REVEALED  {100 * u:05.1f}%")
        return screen_line, screen_value, hist_line, hist_dot, tip_line, wrist_line, coupled_line, l6_line, l6_dot, phase_text

    save_animation(
        fig,
        update,
        frame_count,
        fps,
        media_dir / "l6-curves-evolution.mp4",
        media_dir / "l6-curves-evolution.jpg",
        figure_dir / "l6-curves-evolution.svg",
        ffmpeg_path,
        bitrate=4200,
        poster_frame=frame_count - 1,
    )


def normalize_replay_archive(source: Path, destination: Path) -> dict[str, np.ndarray]:
    with np.load(source, allow_pickle=True) as archive:
        required = ("nodes", "tip", "wrist", "target_tip", "target_wrist", "l6_values")
        missing = [name for name in required if name not in archive.files]
        if missing:
            raise ValueError(f"Replay archive is missing: {', '.join(missing)}")
        arrays = {name: np.asarray(archive[name]) for name in required}
    if arrays["nodes"].shape != (76, 26, 3):
        raise ValueError(f"Unexpected node array shape: {arrays['nodes'].shape}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        **arrays,
        node_names=np.asarray(NODE_NAMES),
        mechanism_links=np.asarray(MECHANISM_LINKS),
        construction_links=np.asarray(CONSTRUCTION_LINKS),
        extension_links=np.asarray(EXTENSION_LINKS),
    )
    return arrays


def padded_limits(values: np.ndarray, padding: float = 0.07) -> tuple[float, float]:
    lo = float(np.nanmin(values))
    hi = float(np.nanmax(values))
    span = max(hi - lo, 1.0)
    return lo - padding * span, hi + padding * span


def compact_wrist_display_geometry(
    source_nodes: np.ndarray,
    qo_mm: float = DISPLAY_QO_MM,
) -> np.ndarray:
    """Move only the displayed O/P/S/T nodes closer to Q.

    The optimized mechanism, wrist/wingtip paths, and archived replay arrays are
    not changed.  O-P-Q remains collinear with OP=PQ, so QO=30 mm implies
    QP=OP=15 mm.  S and T are then reconstructed on the W-O and W-P rays using
    the archived W-U extension length.
    """
    nodes = np.asarray(source_nodes, dtype=float).copy()
    half_qo = 0.5 * float(qo_mm)
    for frame in range(len(nodes)):
        q = nodes[frame, IDX["Q"]]
        w = nodes[frame, IDX["W"]]
        q_to_o = nodes[frame, IDX["O"]] - q
        norm_qo = float(np.linalg.norm(q_to_o))
        if norm_qo <= 1e-12:
            raise ValueError("Cannot compact display geometry because Q and O coincide.")
        spine = q_to_o / norm_qo
        o = q + float(qo_mm) * spine
        p = q + half_qo * spine
        extension_length = float(np.linalg.norm(nodes[frame, IDX["U"]] - w))

        def ray_endpoint(guide: np.ndarray) -> np.ndarray:
            direction = guide - w
            length = float(np.linalg.norm(direction))
            if length <= 1e-12:
                raise ValueError("Cannot construct a display ray through W.")
            return w + extension_length * direction / length

        nodes[frame, IDX["O"]] = o
        nodes[frame, IDX["P"]] = p
        nodes[frame, IDX["S"]] = ray_endpoint(o)
        nodes[frame, IDX["T"]] = ray_endpoint(p)
    return nodes


def build_mechanism_video(
    arrays: dict[str, np.ndarray],
    media_dir: Path,
    figure_dir: Path,
    ffmpeg_path: Path,
    fps: int,
) -> None:
    archived_nodes = np.asarray(arrays["nodes"], dtype=float)
    nodes = compact_wrist_display_geometry(archived_nodes)
    generated_tip = np.asarray(arrays["tip"], dtype=float)
    generated_wrist = np.asarray(arrays["wrist"], dtype=float)
    target_tip = np.asarray(arrays["target_tip"], dtype=float)
    target_wrist = np.asarray(arrays["target_wrist"], dtype=float)
    l6_values = np.asarray(arrays["l6_values"], dtype=float)
    phase = np.linspace(0.0, 1.0, len(nodes), endpoint=False)

    publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 7.2), dpi=150)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.13, top=0.78, wspace=0.23)
    fig.text(0.055, 0.94, "PERIODIC-L6 MECHANISM", color=TEAL, fontsize=11, fontweight="bold")
    fig.text(0.055, 0.895, "Slow-motion orthographic replay with paired target and generated paths", color=INK, fontsize=22, fontweight="bold")
    phase_text = fig.text(0.985, 0.94, "", ha="right", color=BLUE, fontsize=12, fontweight="bold")
    l6_text = fig.text(0.985, 0.895, "", ha="right", color=GOLD, fontsize=12, fontweight="bold")
    fig.text(
        0.985,
        0.855,
        "DISPLAY GEOMETRY  ·  QO 30 mm  ·  QP = OP 15 mm",
        ha="right",
        color=MUTED,
        fontsize=9.5,
        fontweight="bold",
    )

    projections = (
        (0, 2, "FRONT VIEW", "x (mm)", "z (mm)"),
        (1, 2, "SIDE VIEW", "y (mm)", "z (mm)"),
        (0, 1, "TOP VIEW", "x (mm)", "y (mm)"),
    )
    active_indices = [IDX[name] for name in NODE_NAMES if name not in EXCLUDED_NODES]
    artists: list[dict[str, object]] = []

    for ax, (horizontal, vertical, title, xlabel, ylabel) in zip(axes, projections):
        style_axis(ax, title, xlabel, ylabel)
        ax.set_aspect("equal", adjustable="box")
        context = np.concatenate(
            [
                nodes[:, active_indices][:, :, [horizontal, vertical]].reshape(-1, 2),
                generated_tip[:, [horizontal, vertical]],
                generated_wrist[:, [horizontal, vertical]],
                target_tip[:, [horizontal, vertical]],
                target_wrist[:, [horizontal, vertical]],
            ],
            axis=0,
        )
        ax.set_xlim(*padded_limits(context[:, 0]))
        ax.set_ylim(*padded_limits(context[:, 1]))
        ax.plot(target_tip[:, horizontal], target_tip[:, vertical], color=CORAL, linestyle=(0, (5, 4)), linewidth=1.5, alpha=0.22)
        ax.plot(target_wrist[:, horizontal], target_wrist[:, vertical], color=BLUE_2, linestyle=(0, (5, 4)), linewidth=1.5, alpha=0.22)
        ax.plot(generated_tip[:, horizontal], generated_tip[:, vertical], color=CORAL, linewidth=1.4, alpha=0.16)
        ax.plot(generated_wrist[:, horizontal], generated_wrist[:, vertical], color=BLUE_2, linewidth=1.4, alpha=0.16)

        regular_lines = []
        l6_line = None
        for start, end in MECHANISM_LINKS:
            if (start, end) == L6_LINK or (end, start) == L6_LINK:
                line, = ax.plot([], [], color=GOLD, linewidth=4.0, solid_capstyle="round", zorder=4)
                l6_line = (line, IDX[start], IDX[end])
            else:
                line, = ax.plot([], [], color=MECHANISM, linewidth=2.1, solid_capstyle="round", zorder=3)
                regular_lines.append((line, IDX[start], IDX[end]))
        construction_lines = []
        for start, end in CONSTRUCTION_LINKS:
            line, = ax.plot([], [], color=CONSTRUCTION, linewidth=1.2, linestyle="--", zorder=2)
            construction_lines.append((line, IDX[start], IDX[end]))
        extension_lines = []
        for start, end in EXTENSION_LINKS:
            line, = ax.plot([], [], color=TEAL, linewidth=2.2, solid_capstyle="round", zorder=3)
            extension_lines.append((line, IDX[start], IDX[end]))
        joints, = ax.plot([], [], "o", color=WHITE, markeredgecolor=MECHANISM, markeredgewidth=1.0, markersize=4.5, zorder=5)
        target_tip_line, = ax.plot([], [], color=CORAL, linestyle=(0, (5, 4)), linewidth=2.6, zorder=6)
        target_wrist_line, = ax.plot([], [], color=BLUE_2, linestyle=(0, (5, 4)), linewidth=2.6, zorder=6)
        generated_tip_line, = ax.plot([], [], color=CORAL, linewidth=3.0, zorder=7)
        generated_wrist_line, = ax.plot([], [], color=BLUE_2, linewidth=3.0, zorder=7)
        generated_tip_dot, = ax.plot([], [], "o", color=CORAL, markeredgecolor=WHITE, markeredgewidth=1.2, markersize=8, zorder=8)
        generated_wrist_dot, = ax.plot([], [], "o", color=BLUE_2, markeredgecolor=WHITE, markeredgewidth=1.2, markersize=8, zorder=8)
        artists.append(
            {
                "h": horizontal,
                "v": vertical,
                "regular": regular_lines,
                "l6": l6_line,
                "construction": construction_lines,
                "extension": extension_lines,
                "joints": joints,
                "target_tip": target_tip_line,
                "target_wrist": target_wrist_line,
                "generated_tip": generated_tip_line,
                "generated_wrist": generated_wrist_line,
                "generated_tip_dot": generated_tip_dot,
                "generated_wrist_dot": generated_wrist_dot,
            }
        )

    legend_handles = [
        Line2D([0], [0], color=CORAL, linewidth=3.0, label="Generated wingtip"),
        Line2D([0], [0], color=CORAL, linewidth=2.5, linestyle=(0, (5, 4)), label="Target wingtip"),
        Line2D([0], [0], color=BLUE_2, linewidth=3.0, label="Generated wrist"),
        Line2D([0], [0], color=BLUE_2, linewidth=2.5, linestyle=(0, (5, 4)), label="Target wrist"),
        Line2D([0], [0], color=GOLD, linewidth=4.0, label="Periodic L6"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.52, 0.035), ncol=5, frameon=False)

    frame_count = fps * 24

    def interpolated(frame: int) -> tuple[int, int, float]:
        position = (frame / frame_count) * len(nodes)
        lower = int(np.floor(position)) % len(nodes)
        upper = (lower + 1) % len(nodes)
        return lower, upper, float(position - np.floor(position))

    def update(frame: int) -> Iterable[object]:
        lower, upper, alpha = interpolated(frame)
        current_nodes = (1.0 - alpha) * nodes[lower] + alpha * nodes[upper]
        current_tip = (1.0 - alpha) * generated_tip[lower] + alpha * generated_tip[upper]
        current_wrist = (1.0 - alpha) * generated_wrist[lower] + alpha * generated_wrist[upper]
        trace_end = lower + 1
        updated: list[object] = []
        for bundle in artists:
            h = int(bundle["h"])
            v = int(bundle["v"])
            for line, start, end in bundle["regular"]:
                line.set_data([current_nodes[start, h], current_nodes[end, h]], [current_nodes[start, v], current_nodes[end, v]])
                updated.append(line)
            l6_line, start, end = bundle["l6"]
            l6_line.set_data([current_nodes[start, h], current_nodes[end, h]], [current_nodes[start, v], current_nodes[end, v]])
            updated.append(l6_line)
            for group_name in ("construction", "extension"):
                for line, start, end in bundle[group_name]:
                    line.set_data([current_nodes[start, h], current_nodes[end, h]], [current_nodes[start, v], current_nodes[end, v]])
                    updated.append(line)
            active = current_nodes[active_indices]
            bundle["joints"].set_data(active[:, h], active[:, v])
            bundle["target_tip"].set_data(target_tip[:trace_end, h], target_tip[:trace_end, v])
            bundle["target_wrist"].set_data(target_wrist[:trace_end, h], target_wrist[:trace_end, v])
            bundle["generated_tip"].set_data(generated_tip[:trace_end, h], generated_tip[:trace_end, v])
            bundle["generated_wrist"].set_data(generated_wrist[:trace_end, h], generated_wrist[:trace_end, v])
            bundle["generated_tip_dot"].set_data([current_tip[h]], [current_tip[v]])
            bundle["generated_wrist_dot"].set_data([current_wrist[h]], [current_wrist[v]])
            updated.extend(
                [
                    bundle["joints"], bundle["target_tip"], bundle["target_wrist"],
                    bundle["generated_tip"], bundle["generated_wrist"],
                    bundle["generated_tip_dot"], bundle["generated_wrist_dot"],
                ]
            )
        current_phase = ((1.0 - alpha) * phase[lower] + alpha * (phase[upper] if upper else 1.0)) % 1.0
        current_l6 = (1.0 - alpha) * l6_values[lower] + alpha * l6_values[upper]
        phase_text.set_text(f"PHASE  {360 * current_phase:05.1f}°")
        l6_text.set_text(f"L6  {current_l6:.2f} mm")
        updated.extend([phase_text, l6_text])
        return updated

    save_animation(
        fig,
        update,
        frame_count,
        fps,
        media_dir / "l6-mechanism-three-view.mp4",
        media_dir / "l6-mechanism-three-view.jpg",
        figure_dir / "l6-mechanism-three-view.svg",
        ffmpeg_path,
        bitrate=5000,
        poster_frame=int(frame_count * 0.34),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    script_path = Path(__file__).resolve()
    repository = script_path.parents[4]
    public_archive = repository / "public" / "reproducibility" / "l6_extension" / "results" / "l6_mechanism_replay.npz"
    parser.add_argument("--source-npz", type=Path, default=public_archive)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--only", choices=("all", "curves", "mechanism"), default="all")
    parser.add_argument(
        "--ffmpeg",
        type=Path,
        default=repository / "node_modules" / "ffmpeg-static" / "ffmpeg.exe",
    )
    args = parser.parse_args()
    if not args.source_npz.exists():
        raise FileNotFoundError(
            f"Replay arrays not found at {args.source_npz}. Supply the original replay with --source-npz."
        )
    if not args.ffmpeg.exists():
        raise FileNotFoundError(f"FFmpeg not found at {args.ffmpeg}")

    media_dir = repository / "public" / "media" / "web"
    figure_dir = repository / "public" / "reproducibility" / "l6_extension" / "figures"
    arrays = normalize_replay_archive(args.source_npz.resolve(), public_archive)
    if args.only in {"all", "curves"}:
        build_curve_video(repository, media_dir, figure_dir, args.ffmpeg.resolve(), args.fps)
    if args.only in {"all", "mechanism"}:
        build_mechanism_video(arrays, media_dir, figure_dir, args.ffmpeg.resolve(), args.fps)


if __name__ == "__main__":
    main()
