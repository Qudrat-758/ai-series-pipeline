"""Build the video from everything that is ready: no GPU, no network.

  python tools/render.py demo           whole episode -> output/demo/demo.mp4 + demo.srt
  python tools/render.py demo S01       only these scenes -> output/demo/demo_S01.mp4

Works at any stage: shots without a picture are shown as grey cards with their description, lines without a voice sound
as blips. So the timing of a new storyboard can be checked in a minute, before any GPU time is spent.
"""
import shutil
import sys

import build
import motion
from common import Project

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    pr, scenes = Project(sys.argv[1]), sys.argv[2:] or None
    build.audio(pr, scenes)
    tag = "_".join(scenes) if scenes else "all"
    motion.video(pr, scenes, tag)
    out = motion.join(pr, tag)
    shutil.copy2(build.srt(pr, scenes), out.with_suffix(".srt"))
    build.check(pr, scenes)
