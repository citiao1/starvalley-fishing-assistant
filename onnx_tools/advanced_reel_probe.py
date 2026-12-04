"""Offline advanced-reeling vision and virtual button plan. Never sends input."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np


from fishing_assistant.advanced_reel import (
    AdvancedReelVision, Observation, VirtualReelController, ReelColorStabilizer, normalized, icon_mask,
)
from fishing_assistant.rod_tail import load_rod_templates


def reference_templates(video: Path, times):
    cap = cv2.VideoCapture(str(video))
    templates = []
    try:
        for stamp in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, stamp * 1000)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot read reference frame at {stamp}s")
            patch = normalized(frame)[628:704, 1188:1257]
            mask = icon_mask(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
            if float(np.std(mask)) < 1:
                raise ValueError("Reference icon template has no structure")
            templates.append(mask)
    finally:
        cap.release()
    return templates


def annotate(frame, observation, state):
    f = normalized(frame)
    if observation.line_region:
        x,y,u,v=observation.line_region
        cv2.rectangle(f,(x,y),(u,v),(255,200,60),1)
    if observation.tip:cv2.circle(f,observation.tip,5,(200,70,255),2)
    cv2.rectangle(f, (1160, 600), (1275, 713), (0, 200, 255), 2)
    if observation.line:
        x1, y1, x2, y2 = observation.display_line or observation.line
        cv2.line(f, (x1, y1), (x2, y2), (0, 255, 0), 3)
    if observation.region:
        x1, y1, x2, y2 = observation.region
        cv2.rectangle(f, (x1,y1), (x2,y2), (0,220,255), 2)
    cv2.rectangle(f, (10, 10), (990, 69), (15, 20, 25), -1)
    label = f"{observation.color.upper()} | {observation.source} | VIRTUAL {state.upper()}"
    cv2.putText(f, label, (24, 48), cv2.FONT_HERSHEY_SIMPLEX, .85, (255, 255, 255), 2)
    # The recording contains a UID. It is unnecessary for reviewing detection.
    cv2.rectangle(f, (1140, 705), (1279, 719), (15, 20, 25), -1)
    return f


def analyze(video, vision, output, target="hybrid", color_policy="three_color"):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        raise ValueError("Video has no usable frame rate")
    stride = max(1, round(fps / 30))
    controller = VirtualReelController(startup_hold_seconds=1.2)
    stabilizer = ReelColorStabilizer()
    vision.fusion.reset()
    rows, representatives, costs = [], {}, []
    index = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            index += 1
            if index % stride:
                continue
            stamp = index / fps
            started = time.perf_counter()
            obs = vision.detect(frame,target=target,captured_at=stamp,color_policy=color_policy)
            if color_policy=="three_color":obs=stabilizer.update(obs,stamp)
            elapsed = (time.perf_counter() - started) * 1000
            if obs.advanced:
                costs.append(elapsed)
            events = controller.step(obs, stamp)
            rows.append(dict(frame=index, seconds=stamp, advanced=obs.advanced,
                             color=obs.color if obs.advanced else "inactive",
                             icon_score=obs.icon_score, line_length=obs.line_length,
                             source=obs.source, rod_score=obs.rod_confidence,
                             tracking=obs.tracking_state,line_region=obs.line_region,
                             rod_color=obs.rod_color, line_color=obs.line_color,
                             virtual_state=controller.state, virtual_held=controller.held,
                             virtual_events="|".join(events), processing_ms=elapsed))
            if obs.color in {"white", "yellow", "safe", "red"}:
                previous = representatives.get(obs.color)
                if previous is None or obs.line_length > previous[0]:
                    representatives[obs.color] = (obs.line_length, stamp,
                                                  annotate(frame, obs, controller.state))
    finally:
        cap.release()
        final_events = controller.stop()
    if index + 1 < total - 2:
        raise ValueError("Video decoding stopped before the expected end")
    stem = video.stem
    with (output / f"{stem}.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    runs = []
    step = stride / fps
    for row in rows:
        if not runs or runs[-1]["color"] != row["color"]:
            runs.append(dict(color=row["color"], start=row["seconds"], end=row["seconds"] + step))
        else:
            runs[-1]["end"] = row["seconds"] + step
    for color, (_, stamp, frame) in representatives.items():
        cv2.putText(frame, f"{stamp:.3f}s", (1050, 45), cv2.FONT_HERSHEY_SIMPLEX,
                    .8, (0, 255, 255), 2)
        cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(
            output / f"{stem}_{color}.jpg")
    active = [row for row in rows if row["advanced"]]
    return dict(video=str(video), source_fps=fps, decoded_frames=index + 1,
                analyzed_frames=len(rows), analysis_fps=fps / stride,
                advanced_window=[active[0]["seconds"], active[-1]["seconds"] + step] if active else None,
                color_runs=runs, virtual_tap_presses=sum(
                    row["virtual_state"] == "tap" and "left_down" in row["virtual_events"] for row in rows),
                final_release_events=final_events, final_held=controller.held,
                processing_ms=dict(zip(("p50", "p95"), map(float, np.percentile(costs, [50, 95]))))
                if costs else {}, live_input_sent=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-video", required=True, type=Path)
    parser.add_argument("--reference-times", nargs="+", type=float,
                        default=[8.6, 9.5, 10.2, 10.9, 11.5, 12.5])
    parser.add_argument("--video", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target", choices=("hybrid", "line"), default="hybrid")
    parser.add_argument("--color-policy",choices=("red_only","three_color"),default="three_color")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory; existing results are preserved")
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    templates = reference_templates(args.reference_video, args.reference_times)
    vision = AdvancedReelVision(templates, rod_templates=load_rod_templates(
        Path(__file__).resolve().parents[1] / "templates"))
    report = dict(reference_video=str(args.reference_video),
                  reference_times=args.reference_times,
                  policy="entry=fixed 1.2s hold once per round, independent of color; red_only=default hold, confirmed red tap; stale/inactive release",
                  color_policy=args.color_policy,
                  tap_interval_seconds=.100, pulse_seconds=.030,
                  target=args.target,
                  note="Calibrated on supplied recordings; timings are virtual, not observed human inputs.",
                  videos=[])
    for video in args.video:
        row = analyze(video, vision, args.output, args.target,args.color_policy)
        report["videos"].append(row)
        print(json.dumps({k: row[k] for k in ("video", "advanced_window", "virtual_tap_presses", "processing_ms")},
                         ensure_ascii=False), flush=True)
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
