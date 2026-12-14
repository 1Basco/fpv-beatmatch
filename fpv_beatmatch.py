#!/usr/bin/env python3
"""fpv_beatmatch: acha músicas (e o ponto de corte) que casam com as manobras de um voo FPV.

Lê o gyro/acelerômetro que a GoPro grava no MP4 (trilha GPMF "gpmd"), detecta as
manobras (início/fim de flip, roll, snap, punch-out) e, pra cada música, procura o
alinhamento em que mais manobras caem em cima de um evento musical:

  * beat   - batidas (tempo da música)
  * onset  - qualquer ataque: batida, nota da melodia, vocal, snare...
  * both   - os dois (default)

Busca dois tipos de trecho:
  * longo  (--dur, default 60 s): sync espalhado, tipo "40% das manobras na batida"
  * curto  (--short, default 10% do tempo de voo): sync apertado num pedaço só

O ranking é por z-score: quantas manobras acertaram vs. quantas acertariam por
acaso naquele trecho da música (músicas densas têm acaso alto, então não ganham
de graça).

Uso:
  python fpv_beatmatch.py "voos/GOPR0001.MP4"
  python fpv_beatmatch.py "voos" --events beat --preview 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d, median_filter

FPS = 50                 # taxa das curvas (frames de 20 ms)
SR = 22050
HOP = SR // FPS          # 441 amostras de áudio por frame
CACHE_VERSION = "v3"
AUDIO_EXT = {".mp3", ".m4a", ".flac", ".wav", ".ogg", ".opus", ".aac"}
HIT_BLUR = 2.0           # frames de suavização da curva de manobra
ACTIVE_DEG_S = 30        # giro mediano acima disso = em voo
MIN_ACTIVE = 0.9         # fração mínima da janela que precisa ser voo
MOVE_PCT = 85            # manobra = pico acima desse percentil da curva (em voo)
MOVE_GAP = 0.3           # s mínimos entre manobras
MIN_MOVES = 6            # janela com menos manobras que isso não conta


# --------------------------------------------------------------------------- util

def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True,
                          encoding="utf-8", errors="replace").stdout


def ts(sec: float) -> str:
    m, s = divmod(max(sec, 0.0), 60)
    return f"{int(m)}:{s:05.2f}"


def znorm(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-12 else x * 0


def transient(x: np.ndarray, win_s: float = 0.5) -> np.ndarray:
    """Tira o nível lento e fica só com o que sobe acima dele (ataques)."""
    base = gaussian_filter1d(x, win_s * FPS)
    return np.maximum(x - base, 0)


# --------------------------------------------------------------------------- GPMF

_NP_TYPE = {"b": ">i1", "B": ">u1", "s": ">i2", "S": ">u2", "l": ">i4",
            "L": ">u4", "f": ">f4", "d": ">f8", "j": ">i8", "J": ">u8"}


def _klv(buf: bytes, off: int, end: int):
    while off + 8 <= end:
        key = buf[off:off + 4]
        typ = chr(buf[off + 4])
        size = buf[off + 5]
        rep = struct.unpack(">H", buf[off + 6:off + 8])[0]
        n = size * rep
        yield key, typ, size, rep, off + 8
        off += 8 + ((n + 3) & ~3)


def _parse_payload(buf: bytes, want=(b"GYRO", b"ACCL")) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k1, _, s1, r1, d1 in _klv(buf, 0, len(buf)):
        if k1 != b"DEVC":
            continue
        for k2, _, s2, r2, d2 in _klv(buf, d1, d1 + s1 * r1):
            if k2 != b"STRM":
                continue
            scal = np.array([1.0])
            for k3, t3, s3, r3, d3 in _klv(buf, d2, d2 + s2 * r2):
                if t3 not in _NP_TYPE:
                    continue
                arr = np.frombuffer(buf[d3:d3 + s3 * r3], dtype=_NP_TYPE[t3]).astype(float)
                if k3 == b"SCAL":
                    scal = arr
                elif k3 in want:
                    ncomp = s3 // np.dtype(_NP_TYPE[t3]).itemsize
                    out[k3.decode()] = arr.reshape(r3, ncomp) / scal
    return out


def _gpmd_index(path: Path) -> int:
    for line in run(["ffprobe", "-v", "error", "-show_entries",
                     "stream=index,codec_tag_string", "-of", "csv=p=0", str(path)]).splitlines():
        idx, tag = line.split(",")[:2]
        if tag.strip() == "gpmd":
            return int(idx)
    raise RuntimeError(f"{path.name}: sem trilha de telemetria GPMF (gpmd)")


def video_duration(path: Path) -> float:
    return float(run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                      "stream=duration", "-of", "csv=p=0", str(path)]).strip())


def read_imu(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{'GYRO': (t, xyz rad/s), 'ACCL': (t, xyz m/s²)} com tempo relativo ao vídeo."""
    idx = _gpmd_index(path)
    pk = json.loads(run(["ffprobe", "-v", "error", "-select_streams", str(idx), "-show_entries",
                         "packet=pts_time,duration_time,pos,size", "-of", "json", str(path)]))["packets"]
    acc: dict[str, list] = {}
    with open(path, "rb") as f:
        for p in pk:
            f.seek(int(p["pos"]))
            data = _parse_payload(f.read(int(p["size"])))
            t0, dt = float(p["pts_time"]), float(p["duration_time"])
            for key, xyz in data.items():
                t = t0 + dt * np.arange(len(xyz)) / len(xyz)
                acc.setdefault(key, []).append((t, xyz))
    return {k: (np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v]))
            for k, v in acc.items()}


# --------------------------------------------------------------------------- voo

CHAPTER_RE = re.compile(r"^(GOPR|G[PXH]\d\d)(\d{4})\.MP4$", re.I)


@dataclass
class Flight:
    name: str
    parts: list[tuple[Path, float, float]]   # (arquivo, início na timeline do voo, duração)
    hits: np.ndarray                          # curva de "força de manobra"
    speed: np.ndarray                         # rad/s
    active: np.ndarray                        # bool: drone voando (não parado/na mão)
    moves: np.ndarray                         # frames das manobras detectadas

    @property
    def duration(self) -> float:
        return len(self.hits) / FPS


def chapters_of(first: Path) -> list[Path]:
    m = CHAPTER_RE.match(first.name)
    if not m:
        return [first]
    # GOPR0501 -> GP010501, GP020501...   |   GX010501 -> GX020501...
    tag, num = m.group(1).upper(), m.group(2)
    prefix, start = ("GP", 1) if tag == "GOPR" else (tag[:2], int(tag[2:]) + 1)
    found = [first]
    for c in range(start, 100):
        nxt = first.with_name(f"{prefix}{c:02d}{num}{first.suffix}")
        if not nxt.exists():
            break
        found.append(nxt)
    return found


def load_flight(first: Path, single=False) -> Flight:
    parts, gyro_t, gyro, acc_t, acc = [], [], [], [], []
    offset = 0.0
    for p in ([first] if single else chapters_of(first)):
        dur = video_duration(p)
        imu = read_imu(p)
        if "GYRO" not in imu:
            raise RuntimeError(f"{p.name}: telemetria sem GYRO")
        gyro_t.append(imu["GYRO"][0] + offset); gyro.append(imu["GYRO"][1])
        if "ACCL" in imu:
            acc_t.append(imu["ACCL"][0] + offset); acc.append(imu["ACCL"][1])
        parts.append((p, offset, dur))
        offset += dur

    grid = np.arange(0, offset, 1 / FPS)

    def resample(t_list, x_list, cutoff=8.0):
        t, x = np.concatenate(t_list), np.concatenate(x_list)
        fs = (len(t) - 1) / (t[-1] - t[0])
        b, a = signal.butter(2, cutoff / (fs / 2))
        x = signal.filtfilt(b, a, x, axis=0)          # tira vibração de hélice
        return np.stack([np.interp(grid, t, x[:, k]) for k in range(x.shape[1])], 1)

    g = resample(gyro_t, gyro)
    speed = np.linalg.norm(g, axis=1)                                   # rad/s
    ang_acc = np.linalg.norm(np.gradient(g, 1 / FPS, axis=0), axis=1)   # rad/s²
    hits = znorm(transient(np.log1p(ang_acc)))
    if acc:
        a = resample(acc_t, acc)
        jerk = np.linalg.norm(np.gradient(a, 1 / FPS, axis=0), axis=1)  # punch-outs / pancadas
        hits = hits + 0.5 * znorm(transient(np.log1p(jerk)))
    hits = gaussian_filter1d(hits, HIT_BLUR)
    # parado no chão fica ~1°/s, GoPro na mão ~15°/s, voando >40°/s
    active = median_filter(np.degrees(speed), size=3 * FPS + 1) > ACTIVE_DEG_S
    moves = np.array([], int)
    if active.any():
        thr = np.percentile(hits[active], MOVE_PCT)
        moves, _ = signal.find_peaks(hits, height=thr, distance=int(MOVE_GAP * FPS))
        moves = moves[active[moves]]
    return Flight(first.stem, parts, hits, speed, active, moves)


# --------------------------------------------------------------------------- música

@dataclass
class Song:
    path: Path
    n_frames: int
    beats: np.ndarray      # frames
    onsets: np.ndarray     # frames
    tempo: float

    @property
    def duration(self) -> float:
        return self.n_frames / FPS

    def events(self, kind: str) -> np.ndarray:
        if kind == "beat":
            return self.beats
        if kind == "onset":
            return self.onsets
        return np.union1d(self.beats, self.onsets)


def decode_audio(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
                          "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype="<f4")


def load_song(path: Path, cache_dir: Path) -> Song:
    st = path.stat()
    key = hashlib.sha1(f"{CACHE_VERSION}|{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()
    cf = cache_dir / f"{key}.npz"
    if cf.exists():
        z = np.load(cf)
        return Song(path, int(z["n"]), z["beats"], z["onsets"], float(z["tempo"]))

    import librosa
    y = decode_audio(path)
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    tempo, beats = librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=HOP)
    onsets = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP)
    tempo = float(np.atleast_1d(tempo)[0])
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cf, n=round(len(y) / HOP), beats=np.asarray(beats), onsets=np.asarray(onsets), tempo=tempo)
    return Song(path, round(len(y) / HOP), np.asarray(beats), np.asarray(onsets), tempo)


# --------------------------------------------------------------------------- casamento

@dataclass
class Match:
    song: Song
    z: float               # quanto o acerto passou do acaso (desvios-padrão)
    hits: int              # manobras que caíram num evento musical
    moves: int             # manobras no trecho
    chance: float          # fração de acerto esperada por acaso nesse trecho da música
    video_start: float
    song_start: float
    dur: float

    @property
    def rate(self) -> float:
        return self.hits / self.moves if self.moves else 0.0


def _search(moves: np.ndarray, active: np.ndarray, cover: np.ndarray, m: int):
    """Melhor janela de m frames (começando numa manobra) x ponto da música.

    k(ss) = nº de manobras da janela que caem em `cover` com a música começando em ss.
    Calculado por FFT: correlação do trem de impulsos das manobras com `cover`.
    """
    S, V = len(cover), len(active)
    L = S - m + 1
    if L < 1 or len(moves) < MIN_MOVES:
        return None
    nfft = 1 << int(np.ceil(np.log2(S + m)))
    Cf = np.fft.rfft(cover.astype(float), nfft)
    cc = np.concatenate([[0], np.cumsum(cover)])
    p = (cc[m:m + L] - cc[:L]) / m                       # chance de acerto em cada ss
    musical = p >= 0.6 * cover.mean()                    # fora: intro/break/silêncio
    if not musical.any():
        return None
    p = np.clip(p, 1e-3, 1 - 1e-3)
    ac = np.concatenate([[0], np.cumsum(active)])
    jend = np.searchsorted(moves, moves + m)
    best = None
    for i, vs in enumerate(moves):
        n = jend[i] - i
        if n < MIN_MOVES or vs + m > V or (ac[vs + m] - ac[vs]) < MIN_ACTIVE * m:
            continue
        imp = np.zeros(m)
        imp[moves[i:jend[i]] - vs] = 1
        k = np.rint(np.fft.irfft(Cf * np.fft.rfft(imp[::-1], nfft), nfft)[m - 1:m - 1 + L])
        z = np.where(musical, (k - n * p) / np.sqrt(n * p * (1 - p)), -np.inf)
        j = int(np.argmax(z))
        if best is None or z[j] > best[0]:
            best = (float(z[j]), int(vs), j, int(k[j]), int(n), float(p[j]))
    return best


def best_match(fl: Flight, song: Song, v0: int, v1: int, dur: int, kind: str, tol: int) -> Match | None:
    active = fl.active[v0:v1]
    moves = fl.moves[(fl.moves >= v0) & (fl.moves < v1)] - v0
    m = min(dur, len(active), song.n_frames)
    if m < 5 * FPS:
        return None
    cover = np.zeros(song.n_frames, bool)
    for e in song.events(kind):
        cover[max(0, e - tol):e + tol + 1] = True
    r = _search(moves, active, cover, m)
    if r is None:
        return None
    z, vs, ss, k, n, p = r
    return Match(song, z, k, n, p, (v0 + vs) / FPS, ss / FPS, m / FPS)


# --------------------------------------------------------------------------- preview

def render_preview(fl: Flight, mt: Match, out: Path) -> None:
    """Corta o trecho do voo com a música no ponto certo (540p, rápido) pra conferir no olho."""
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = [(p, off, d) for p, off, d in fl.parts
             if off < mt.video_start + mt.dur and off + d > mt.video_start]
    if len(parts) == 1:
        p, off, _ = parts[0]
        vin = ["-ss", f"{mt.video_start - off:.3f}", "-t", f"{mt.dur:.3f}", "-i", str(p)]
    else:
        lst = out.with_suffix(".txt")
        lst.write_text("".join(f"file '{p.as_posix()}'\n" for p, _, _ in parts), encoding="utf-8")
        vin = ["-f", "concat", "-safe", "0", "-ss", f"{mt.video_start - parts[0][1]:.3f}",
               "-t", f"{mt.dur:.3f}", "-i", str(lst)]
    cmd = ["ffmpeg", "-v", "error", "-y", *vin,
           "-ss", f"{mt.song_start:.3f}", "-t", f"{mt.dur:.3f}", "-i", str(mt.song.path),
           "-map", "0:v:0", "-map", "1:a:0", "-vf", "scale=-2:540", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "26", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out)]
    subprocess.run(cmd, check=True)


# --------------------------------------------------------------------------- main

def find_flights(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    firsts = []
    for p in sorted(target.glob("*.MP4")) + sorted(target.glob("*.mp4")):
        m = CHAPTER_RE.match(p.name)
        if m and (m.group(1).upper() == "GOPR" or m.group(1)[2:] == "01") and p not in firsts:
            firsts.append(p)
    return firsts


def safe(s: str) -> str:
    return re.sub(r'[<>:"/\\|?*\s]+', "_", s).strip("_")[:60] or "musica"


def print_table(title: str, matches: list[Match], top: int) -> None:
    print(f"\n  -- {title} --")
    print(f"  {'#':>2}  {'z':>5}  {'acertos':>13}  {'acaso':>5}  {'bpm':>4}  "
          f"{'vídeo':>17}  {'música desde':>12}  música")
    for i, mt in enumerate(matches[:top], 1):
        hit = f"{mt.hits:>2}/{mt.moves:<2} ({mt.rate:4.0%})"
        print(f"  {i:>2}  {mt.z:5.2f}  {hit:>13}  {mt.chance:5.0%}  {mt.song.tempo:4.0f}  "
              f"{ts(mt.video_start):>8}-{ts(mt.video_start + mt.dur):<8}  {ts(mt.song_start):>12}  {mt.song.path.stem[:50]}")


def match_json(mt: Match) -> dict:
    return {"song": str(mt.song.path), "z": round(mt.z, 3),
            "hits": mt.hits, "moves": mt.moves, "rate": round(mt.rate, 3), "chance": round(mt.chance, 3),
            "tempo": round(mt.song.tempo, 1), "video_start": round(mt.video_start, 3),
            "song_start": round(mt.song_start, 3), "dur": round(mt.dur, 3)}


def playlist(url, cache, limit):
    from urllib.parse import urlparse
    import shutil

    host = urlparse(url).hostname or ""
    if not (host in {"youtu.be", "youtube.com"} or host.endswith(".youtube.com")):
        sys.exit("informe uma URL do YouTube")
    folder = (cache / "youtube").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    cmd = ["yt-dlp"] if shutil.which("yt-dlp") else [sys.executable, "-m", "yt_dlp"]
    cmd += ["--ignore-config", "--yes-playlist", "--ignore-errors", "--no-simulate",
            "-f", "bestaudio/best", "-x", "--audio-format", "m4a", "--windows-filenames",
            "-P", str(folder), "-o", "%(title).100s [%(id)s].%(ext)s",
            "--encoding", "utf-8", "--print", "after_move:filepath"]
    if limit:
        cmd += ["--playlist-end", str(limit)]
    result = subprocess.run(cmd + ["--", url], stdout=subprocess.PIPE, encoding="utf8")
    paths = list(dict.fromkeys(Path(line) for line in result.stdout.splitlines()
                               if Path(line).is_file()))
    if not paths:
        print("playlist sem downloads utilizáveis", file=sys.stderr)
    return paths


def plan(flights, song, cut, kind, tol):
    """Divide a faixa em blocos e procura o melhor offset dentro de regiões disjuntas."""
    size = song.n_frames
    capacity = np.array([stop - start for _, start, stop in flights])
    if size > capacity.sum() or size < len(flights) or not len(song.events(kind)):
        return None
    # Distribui a duração igualmente, respeitando a capacidade de clipes curtos.
    lengths = [0] * len(flights)
    remaining = size
    for i, idx in enumerate(np.argsort(capacity)):
        lengths[idx] = min(int(capacity[idx]), remaining // (len(flights) - i))
        remaining -= lengths[idx]
    blocks = []
    for (fl, start, stop), length in zip(flights, lengths):
        count = min(length, max(1, round(length / (cut * FPS))))
        for j in range(count):
            slack = stop - start - length
            a = start + length*j//count + slack*j//count
            b = start + length*(j+1)//count + slack*(j+1)//count
            duration = length * (j + 1) // count - length * j // count
            blocks.append((j, fl, a, b, duration))
    cover = np.zeros(size, bool)
    for e in song.events(kind):
        cover[max(0, e - tol):e + tol + 1] = True
    pos = 0
    matches = []
    for _, fl, a, b, n in sorted(blocks, key=lambda x: x[0]):
        events = cover[pos:pos+n]
        p = float(np.clip(events.mean(), .001, .999))
        impulses = np.zeros(b-a)
        impulses[fl.moves[(fl.moves >= a) & (fl.moves < b)] - a] = 1
        hits = np.rint(signal.correlate(impulses, events.astype(float), mode="valid"))
        def totals(values):
            cs = np.r_[0, np.cumsum(values)]
            return cs[n:] - cs[:-n]
        moves = totals(impulses)
        active = totals(fl.active[a:b]) / n
        score = (hits - moves*p) / np.sqrt(np.maximum(moves, 1)*p*(1-p))
        score -= 5 * (1 - active)
        best = int(np.argmax(score))
        mt = Match(song, float(score[best]), int(hits[best]), int(moves[best]),
                   p, (a+best)/FPS, pos/FPS, n/FPS)
        matches.append(dict(match_json(mt), video=str(fl.parts[0][0])))
        pos += n
    if not sum(m["hits"] for m in matches):
        return None
    return {"song": str(song.path.resolve()), "score": sum(m["z"]*m["dur"] for m in matches)/song.duration,
            "cuts": matches}


def render_montage(item, out):
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as temp:
        folder = Path(temp)
        manifest = folder / "playlist.txt"
        entries = []
        for i, cut in enumerate(item["cuts"]):
            part = folder / f"{i}.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-ss", str(cut["video_start"]),
                            "-i", cut["video"], "-t", str(cut["dur"]), "-write_tmcd", "0", "-map", "0:v:0",
                            "-vf", "fps=50:start_time=0,tpad=stop_mode=clone:stop_duration=0.1,scale=960:540:force_original_aspect_ratio=decrease,"
                            "pad=960:540:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p",
                            "-c:v", "libx264", "-preset", "veryfast", str(part)], check=True)
            entries.append(f"file {part.name}")
        manifest.write_text(chr(10).join(entries), encoding="ascii")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-i", str(manifest),
                        "-i", item["song"], "-map", "0:v", "-map", "1:a:0", "-c:v", "copy",
                        "-c:a", "aac", str(out)], check=True)


def montage(args, paths, songs, tol, out):
    flights = []
    for path in paths:
        print(f"[voo] {path}", file=sys.stderr)
        try:
            fl = load_flight(path, single=True)
        except Exception as exc:
            sys.exit(f"{path}: {exc}")
        start = round(args.start*FPS)
        stop = int(min(fl.parts[0][2], args.end or fl.duration)*FPS)
        if stop <= start:
            sys.exit(f"{path}: intervalo vazio")
        flights.append((fl, start, stop))
    ranked = [r for song in songs if (r := plan(flights, song, args.cut, args.events, tol))]
    if not ranked:
        sys.exit("Nenhuma faixa coube com acertos. Adicione vídeos ou tente músicas mais curtas.")
    ranked.sort(key=lambda r: r["score"], reverse=True)
    out.mkdir(exist_ok=True, parents=True)
    for item in ranked[:args.top]:
        print(f'{item["score"]:.2f}  {item["song"]}  ({len(item["cuts"])} cortes)')
    report = out / "montage.json"
    report.write_text(json.dumps(ranked, ensure_ascii=False, indent=2), encoding="utf8")
    print(report)
    for i, item in enumerate(ranked[:args.preview], 1):
        render_montage(item, out / f"montage_{i:02d}.mp4")
    from resolve_project import prepare, create
    project = prepare(ranked[0], out)
    if args.resolve:
        create(project)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", nargs="+", type=Path, help="MP4 da GoPro (1º capítulo) ou pasta com os voos")
    ap.add_argument("--music", type=Path, default=None, help="pasta de músicas (default ~/Music)")
    ap.add_argument("--events", choices=["beat", "onset", "both"], default="both",
                    help="em que a manobra tem que cair: batida, qualquer ataque (melodia) ou os dois")
    ap.add_argument("--tol", type=float, default=40, help="tolerância em ms pra contar como acerto (default 40)")
    ap.add_argument("--dur", type=float, default=60, help="trecho longo, em s (default 60)")
    ap.add_argument("--short", type=float, default=None,
                    help="trecho curto, em s (default 10%% do tempo em voo, mínimo 10)")
    ap.add_argument("--start", type=float, default=0, help="ignora o voo antes disso (s)")
    ap.add_argument("--end", type=float, default=None, help="ignora o voo depois disso (s)")
    ap.add_argument("--top", type=int, default=8, help="quantas músicas mostrar por tabela")
    ap.add_argument("--preview", type=int, default=0, help="renderiza o preview das N melhores de cada tabela")
    ap.add_argument("--out", type=Path, default=None, help="pasta de saída (default <pasta do vídeo>/beatmatch)")
    ap.add_argument("--playlist", help="URL da playlist do YouTube")
    ap.add_argument("--limit", type=int, help="limite de itens da playlist")
    ap.add_argument("--montage", action="store_true", help="uma música inteira para todos os clipes")
    ap.add_argument("--cut", type=float, default=10, help="duração aproximada por corte em segundos")
    ap.add_argument("--resolve", action="store_true", help="cria projeto no Resolve aberto (implica --montage)")
    args = ap.parse_args()
    args.montage |= args.resolve
    if args.cut <= 0 or args.top < 1 or (args.limit is not None and args.limit < 1):
        ap.error("use valores positivos para --cut, --top e --limit")
    if args.start < 0 or (args.end is not None and args.end <= args.start):
        ap.error("intervalo de vídeo inválido")
    flights = []
    for target in args.target:
        found = find_flights(target)
        if args.montage and target.is_dir():
            found = sorted(p for p in target.iterdir() if p.suffix.lower() == ".mp4" and p.is_file())
        if not found:
            ap.error(f"nenhum vídeo em {target}")
        flights.extend(p.resolve() for p in found)
    flights = list(dict.fromkeys(flights))
    target = args.target[0]
    out_dir = args.out or (target if target.is_dir() else target.parent) / "beatmatch"

    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")

    cache = Path(__file__).resolve().parent / ".cache"
    songs_paths = []
    if args.music or not args.playlist:
        music = args.music or Path.home() / "Music"
        songs_paths = sorted(p for p in music.rglob("*") if p.suffix.lower() in AUDIO_EXT)
    if args.playlist:
        songs_paths.extend(playlist(args.playlist, cache, args.limit))
    if not songs_paths:
        sys.exit("nenhuma música disponível")
    songs = []
    for i, p in enumerate(songs_paths, 1):
        print(f"\r[música {i}/{len(songs_paths)}] {p.name[:60]:<60}", end="", file=sys.stderr, flush=True)
        try:
            songs.append(load_song(p, cache))
        except Exception as e:  # noqa: BLE001
            print(f"\n  pulei {p.name}: {e}", file=sys.stderr)
    print(file=sys.stderr)

    if not songs:
        sys.exit("nenhuma música decodificada")
    tol = max(1, round(args.tol / 1000 * FPS))
    if args.montage:
        montage(args, flights, songs, tol, out_dir)
        return
    report = []

    for fp in flights:
        print(f"[voo] {fp.name}: lendo telemetria...", file=sys.stderr, flush=True)
        try:
            fl = load_flight(fp)
        except Exception as e:  # noqa: BLE001
            print(f"  pulei: {e}", file=sys.stderr)
            continue
        v0 = int(args.start * FPS)
        v1 = int((args.end if args.end else fl.duration) * FPS)
        air = fl.active[v0:v1].sum() / FPS
        short = args.short or max(10.0, round(0.1 * air))
        n_moves = int(((fl.moves >= v0) & (fl.moves < v1)).sum())

        chap = " + ".join(p.name for p, _, _ in fl.parts)
        print(f"\n=== {chap}  ({ts(fl.duration)}, {ts(air)} em voo, {n_moves} manobras, "
              f"eventos: {args.events}, ±{tol * 1000 // FPS} ms) ===")
        entry = {"flight": [str(p) for p, _, _ in fl.parts], "events": args.events}
        for label, dur in (("longo", args.dur), ("curto", short)):
            ms = [mt for s in songs if (mt := best_match(fl, s, v0, v1, int(dur * FPS), args.events, tol))]
            ms.sort(key=lambda mt: mt.z, reverse=True)
            print_table(f"trecho {label} ({dur:.0f} s)", ms, args.top)
            entry[label] = [match_json(mt) for mt in ms]
            for i, mt in enumerate(ms[:args.preview], 1):
                out = out_dir / f"{fl.name}_{label}{i:02d}_{safe(mt.song.path.stem)}.mp4"
                print(f"  preview -> {out}", file=sys.stderr, flush=True)
                render_preview(fl, mt, out)
        report.append(entry)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "beatmatch.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nrelatório: {out_dir / 'beatmatch.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()
