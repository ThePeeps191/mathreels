"""Cut the song window and give the dying "anymore" echoes a real reverb tail (no dead air)."""
import os, subprocess
import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = lambda *p: os.path.join(ROOT, *p)
SR, START, DUR = 48000, 196.12, 26.2
os.makedirs(A("assets"), exist_ok=True)

raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(START), "-t", str(DUR), "-i", A("assets", "wdta_full.mp3"),
                      "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
x = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)
x = np.pad(x, ((0, int(DUR * SR) - len(x)), (0, 0))) if len(x) < DUR * SR else x[: int(DUR * SR)]
t = np.arange(len(x)) / SR

# lift each dying "anymore" to a level a phone speaker can still carry
ECHO = [20.95, 21.56, 22.16, 22.74, 23.32]
TARGET = [-20.5, -23.0, -25.5, -27.0, -28.5]      # dBFS RMS over each echo
db = lambda a, b: 20 * np.log10(np.sqrt((x[int(a * SR): int(b * SR)] ** 2).mean()) + 1e-9)
gains = [float(np.clip(tg - db(e, e + 0.45), 0, 34)) for e, tg in zip(ECHO, TARGET)]
print("echo gains dB:", [round(g, 1) for g in gains])
knots_t = [0, 20.72] + [e + 0.08 for e in ECHO] + [DUR]
knots_g = [0, 0] + gains + [gains[-1]]
x = x * (10 ** (np.interp(t, knots_t, knots_g) / 20))[:, None]

# reverb: send only the echo section (after the band has cut) into a long soft room
send = x * ((t > 20.75) & (t < 23.7))[:, None] * np.clip((t - 20.75) / 0.2, 0, 1)[:, None]
rng = np.random.default_rng(3)
n_ir = int(5.0 * SR)
ti = np.arange(n_ir) / SR
ir = rng.standard_normal((n_ir, 2)) * np.exp(-ti * (6.9 / 5.2))[:, None]
ir *= np.clip(ti / 0.03, 0, 1)[:, None]
ir = sosfilt(butter(2, [220, 4200], "bandpass", fs=SR, output="sos"), ir, axis=0)
ir /= np.sqrt((ir ** 2).sum(axis=0))
wet = np.stack([fftconvolve(send[:, c], ir[:, c])[: len(x)] for c in range(2)], axis=1)
y = x + 0.8 * wet

# soft limiter, headroom for re-encoding, edges
y = np.where(np.abs(y) > 0.85, np.sign(y) * (0.85 + 0.12 * np.tanh((np.abs(y) - 0.85) / 0.12)), y)
y *= 0.82
y *= np.clip(t / 0.012, 0, 1)[:, None]
y *= np.clip((DUR - t) / 0.9, 0, 1)[:, None]

subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-",
                "-c:a", "pcm_s16le", A("assets", "clip.wav")], input=y.astype(np.float32).tobytes(), check=True)
for a in (20.9, 21.5, 22.1, 22.7, 23.3, 23.9, 24.5, 25.0):
    s = y[int(a * SR): int((a + 0.4) * SR)]
    print(f"{a:5.1f}s rms {20*np.log10(np.sqrt((s**2).mean())+1e-9):6.1f} dB")
