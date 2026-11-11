#!/usr/bin/env python3
"""Draw the Earshot localization pipeline architecture diagram.

Generates:
  - docs/figures/pipeline_diagram.svg (vector)
  - docs/figures/pipeline_diagram.png (raster)
  - docs/figures/pipeline_diagram_data.json (underlying diagram structure)
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

REPO_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = REPO_ROOT / "docs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def draw_pipeline():
    fig, ax = plt.subplots(figsize=(14, 8), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")

    # Pipeline stages data model
    diagram_data = {
        "title": "Earshot Acoustic Localization Pipeline Architecture",
        "stages": [
            {
                "id": "inputs",
                "title": "Inputs",
                "items": [
                    "Outdoor audio (mono, 8-48 kHz)",
                    "ADS-B traffic (.parquet day archive)",
                    "Search box [lat, lon, r] & start window [t0, t1]",
                ],
                "box": [0.6, 2.2, 2.4, 3.6],
                "color": "#E8F0FE",
                "border": "#1A73E8",
            },
            {
                "id": "stage1",
                "title": "Stage 1: Acoustic Maps",
                "items": [
                    "Whitened spectrogram W(f, t)",
                    "Doppler curve map Z(t, tau)",
                    "Jet loudness envelope L(t)",
                ],
                "box": [3.4, 4.4, 2.3, 3.2],
                "color": "#FEF7E0",
                "border": "#F9AB00",
            },
            {
                "id": "stage2",
                "title": "Stage 2: Shortlist Proxy",
                "items": [
                    "Coarse flight screening",
                    "15 Doppler curve templates",
                    "Top 100 candidate cells (500m / 10s)",
                ],
                "box": [3.4, 0.4, 2.3, 3.2],
                "color": "#FEF7E0",
                "border": "#F9AB00",
            },
            {
                "id": "stage3",
                "title": "Stage 3: Full Score & Probe",
                "items": [
                    "5x5 spatial probe around candidates",
                    "Tonal spatial contrast LR (Laplace dt)",
                    "Jet point-process Poisson LR",
                    "Self-calibrated chance rates",
                ],
                "box": [6.2, 2.0, 2.5, 4.0],
                "color": "#E6F4EA",
                "border": "#137333",
            },
            {
                "id": "stage4",
                "title": "Stage 4: Local Search",
                "items": [
                    "Continuous Nelder-Mead simplex",
                    "Joint optimization of (x, y, start)",
                    "Sub-100m spatial convergence",
                ],
                "box": [9.1, 2.2, 2.2, 3.6],
                "color": "#FCE8E6",
                "border": "#C5221F",
            },
            {
                "id": "stage5",
                "title": "Stage 5: Statistical Verdict",
                "items": [
                    "Hypothesis union bound: p = N exp(-s)",
                    "Score threshold s > 20.1",
                    "Lead margin: s1 - s2 >= ln 19",
                    "Verdicts: found / ambiguous / no_match",
                ],
                "box": [11.7, 2.0, 2.0, 4.0],
                "color": "#F3E8FD",
                "border": "#8430CE",
            },
        ],
        "arrows": [
            {"from": [3.0, 4.5], "to": [3.4, 5.8], "label": "audio"},
            {"from": [3.0, 3.5], "to": [3.4, 2.0], "label": "ADS-B + box"},
            {"from": [5.7, 5.8], "to": [6.2, 4.8], "label": "maps"},
            {"from": [5.7, 2.0], "to": [6.2, 3.2], "label": "top cells"},
            {"from": [8.7, 4.0], "to": [9.1, 4.0], "label": "top 10"},
            {"from": [11.3, 4.0], "to": [11.7, 4.0], "label": "winner"},
        ],
    }

    # Render Title
    ax.text(
        7.0,
        7.7,
        "Earshot: Passive Acoustic Aircraft Localization Pipeline",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        color="#202124",
    )
    ax.text(
        7.0,
        7.35,
        "End-to-end workflow from uncalibrated audio and ADS-B archives to proven coordinates",
        ha="center",
        va="center",
        fontsize=11,
        color="#5F6368",
    )

    # Render Stage Boxes
    for stg in diagram_data["stages"]:
        x, y, w, h = stg["box"]
        # Rounded rectangle
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.1,rounding_size=0.15",
            facecolor=stg["color"],
            edgecolor=stg["border"],
            linewidth=2,
            zorder=2,
        )
        ax.add_patch(rect)

        # Stage Header
        ax.text(
            x + w / 2.0,
            y + h - 0.35,
            stg["title"],
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color="#202124",
            zorder=3,
        )

        # Items
        line_y = y + h - 0.8
        for item in stg["items"]:
            # bullet point
            ax.plot(x + 0.15, line_y, marker="o", markersize=3.5, color=stg["border"], zorder=3)
            ax.text(
                x + 0.28,
                line_y,
                item,
                ha="left",
                va="center",
                fontsize=8.5,
                color="#3C4043",
                zorder=3,
                wrap=True,
            )
            line_y -= 0.55 if len(stg["items"]) > 3 else 0.65

    # Render Arrows
    for arr in diagram_data["arrows"]:
        fx, fy = arr["from"]
        tx, ty = arr["to"]
        ax.annotate(
            "",
            xy=(tx, ty),
            xytext=(fx, fy),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#5F6368",
                lw=1.8,
                mutation_scale=15,
                shrinkA=2,
                shrinkB=2,
            ),
            zorder=4,
        )
        # Optional arrow label
        if "label" in arr:
            mx, my = (fx + tx) / 2.0, (fy + ty) / 2.0 + 0.15
            ax.text(
                mx,
                my,
                arr["label"],
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="medium",
                color="#5F6368",
                bbox=dict(boxstyle="square,pad=0.1", fc="#FFFFFF", ec="none", alpha=0.8),
                zorder=5,
            )

    plt.tight_layout()
    svg_path = FIGURES_DIR / "pipeline_diagram.svg"
    png_path = FIGURES_DIR / "pipeline_diagram.png"
    json_path = FIGURES_DIR / "pipeline_diagram_data.json"

    plt.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close()

    json_path.write_text(json.dumps(diagram_data, indent=2))
    print(f"Generated pipeline diagram: {svg_path} and {png_path}")


if __name__ == "__main__":
    draw_pipeline()
