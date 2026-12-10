# mathreels

Math reels where two graphs tell the story.

**Watch:** https://thepeeps191.github.io/mathreels/

## nobody notices the last time

Two halves of the heart equation draw together, repeated every 2 units:

    y = |u|^(2/3) + sqrt(1 - u^2) + e
    y = |u|^(2/3) - sqrt(1 - u^2) - e
    u = x - 2*round(x/2),   e = max(0, x - 1) / 18

The first heart closes completely. Each one after it opens wider.

## Rebuild it

The song is not included. Put your own copy at `assets/wdta_full.mp3`
(Charlie Puth feat. Selena Gomez, "We Don't Talk Anymore"). `src/audio.py` cuts from `START` seconds;
adjust it if your copy has a different lead-in. Needs Python 3.12 and ffmpeg.

    python -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python src/audio.py
    .venv/bin/python src/reel.py --render

The music in the video belongs to its owners.
