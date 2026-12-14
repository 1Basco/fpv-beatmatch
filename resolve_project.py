"""Exporta a montagem para o DaVinci Resolve via API local."""
import json
import os
import subprocess
import sys
from datetime import datetime
from fractions import Fraction
from pathlib import Path


def prepare(item, out):
    folder = out.resolve() / datetime.now().strftime("FPV_%Y%m%d_%H%M%S_%f")
    folder.mkdir()
    audio = folder / "soundtrack.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-i", item["song"], "-vn", "-ar", "48000",
                    "-ac", "2", str(audio)], check=True)
    rates = {}
    for cut in item["cuts"]:
        path = cut["video"]
        if path not in rates:
            rate = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                            "-show_entries", "stream=avg_frame_rate",
                                            "-of", "csv=p=0", path], text=True)
            rates[path] = float(Fraction(rate.strip()))
    data = dict(audio=str(audio), rates=rates, cuts=item["cuts"])
    (folder / "timeline.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    # Script independente para o console Python do Resolve.
    script = folder / "build.py"
    code = Path(__file__).read_text(encoding="utf-8-sig").rsplit('if __name__ ==', 1)[0]
    script.write_text(code + f"\ncreate(Path({str(folder)!r}), resolve)\n", encoding="utf8")
    print(f"Console Py3 do Resolve: exec(open({str(script)!r}, encoding='utf8').read())")
    return folder


def connect():
    if sys.platform == "win32":
        root = Path(os.environ["PROGRAMDATA"]) / "Blackmagic Design/DaVinci Resolve/Support/Developer/Scripting"
        sys.path.append(str(root / "Modules"))
        if not os.getenv("RESOLVE_SCRIPT_LIB"):
            # Detecta instalações fora de Program Files pelo processo em execução.
            result = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                                     "(Get-Process Resolve -ErrorAction SilentlyContinue).Path"],
                                    capture_output=True, text=True)
            if result.stdout.strip():
                lib = Path(result.stdout.strip()).with_name("fusionscript.dll")
                if lib.exists():
                    os.environ["RESOLVE_SCRIPT_LIB"] = str(lib)
    try:
        import DaVinciResolveScript
        app = DaVinciResolveScript.scriptapp("Resolve")
    except (ImportError, OSError) as exc:
        sys.exit(f"API do Resolve indisponível ({exc}). Use o comando do console acima.")
    if not app:
        sys.exit("Abra o Resolve e habilite scripting local ou use o console Py3.")
    return app


def create(folder, app=None):
    data = json.loads((folder / "timeline.json").read_text(encoding="utf8"))
    manager = (app or connect()).GetProjectManager()
    name = folder.name
    project = manager.CreateProject(name)
    if not project:
        raise RuntimeError(f"Não consegui criar {name}. Verifique se o projeto já existe.")
    fps = 30
    if not project.SetSetting("timelineFrameRate", str(fps)):
        raise RuntimeError("Falha ao definir 30 fps")
    pool = project.GetMediaPool()
    media = {}
    for path in [*data["rates"], data["audio"]]:
        imported = pool.ImportMedia([path])
        if not imported:
            raise RuntimeError(f"Falha ao importar {path}")
        media[path] = imported[0]
    timeline = pool.CreateEmptyTimeline("FPV Beatmatch")
    origin = timeline.GetStartFrame()
    for cut in data["cuts"]:
        path = cut["video"]
        rate = data["rates"][path]
        start = round(rate * cut["video_start"])
        at = round(fps * cut["song_start"])
        end = round(fps * (cut["song_start"] + cut["dur"]))
        info = dict(mediaPoolItem=media[path], startFrame=start,
                    endFrame=start + max(1, round((end-at)*rate/fps)), mediaType=1,
                    trackIndex=1, recordFrame=origin+at)
        if not pool.AppendToTimeline([info]):
            raise RuntimeError(f"Falha no corte {cut}")
    if not pool.AppendToTimeline([dict(mediaPoolItem=media[data["audio"]], mediaType=2,
                                       trackIndex=1, recordFrame=origin)]):
        raise RuntimeError("Falha ao inserir a música")
    if not manager.SaveProject() or not manager.ExportProject(name, str(folder / "FPV.drp")):
        raise RuntimeError("Falha ao salvar ou exportar projeto")
    print(folder / "FPV.drp")


if __name__ == "__main__":
    create(Path(sys.argv[1]).resolve())
