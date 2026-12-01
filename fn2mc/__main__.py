"""Launch the desktop editor or convert a video from a terminal."""

import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(prog="fn2mc")
    parser.add_argument("video", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, help="Run a conversion without opening the editor")
    parser.add_argument("--start", type=float, default=0.)
    parser.add_argument("--end", type=float)
    parser.add_argument("--model", choices=("Heavy", "Full", "Lite"), default="Heavy")
    parser.add_argument("--device", choices=("Auto", "CPU", "GPU"), default="Auto")
    parser.add_argument("--fps", type=int, choices=(0, 15, 20, 30, 60), default=30, help="0 preserves every decoded frame")
    parser.add_argument("--people", type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument("--subject", type=float, nargs=2, metavar=("X", "Y"), help="Normalized torso center at the first trim frame")
    parser.add_argument("--no-root-motion", action="store_true")
    parser.add_argument("--no-ground", action="store_true")
    parser.add_argument("--no-foot-lock", action="store_true")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--speed", type=float, default=1.)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--tolerance", type=float, default=.5)
    parser.add_argument("--transition", type=float, default=0.)
    args = parser.parse_args()
    if args.out:
        if not args.video:
            parser.error("--out requires a source video")
        from .capture import CaptureSettings
        from .formats import export
        from .pipeline import process
        from .retarget import MotionSettings
        from .video import video_info

        try:
            video = video_info(args.video)
            _, motion = process(
                video, args.start, args.end if args.end is not None else video.duration,
                CaptureSettings(args.model, args.device, args.fps, args.people,
                                anchor=tuple(args.subject) if args.subject else None),
                MotionSettings(root_motion=not args.no_root_motion, ground=not args.no_ground,
                               foot_lock=not args.no_foot_lock),
                lambda _, message: print(message, file=sys.stderr, flush=True))
            args.out.parent.mkdir(parents=True, exist_ok=True)
            meta = export(motion, args.out, step=args.step, speed=args.speed, tolerance=args.tolerance,
                          loop=args.loop, blend=args.transition)
            for time, note in motion.warnings:
                print(f"{time:7.3f} s  {note}", file=sys.stderr)
            print(f"{args.out.resolve()} | {meta['ticks']:g} ticks | official parser accepted")
            return 0
        except (ValueError, RuntimeError, OSError) as error:
            print(error, file=sys.stderr)
            return 1
    from .window import launch

    return launch(args.video)


if __name__ == "__main__":
    sys.exit(main())
