"""Build S08 mute copies without changing the video stream or original files."""
import argparse
import json
from pathlib import Path
import sys

import imageio_ffmpeg
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "veri/turkce/araclar"))
from susturma_deneyi import checksum, run, video_signature, write_wave


def build(row, output):
    source = PROJECT / row["dosya"]
    if checksum(source) != row["sha256"]:
        raise ValueError(f"Kaynak değişti: {source}")
    ffmpeg = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin"]
    options = ["-map", "0:a:0", "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"]
    audio = np.frombuffer(run([*ffmpeg, "-i", str(source), *options]), dtype="<i2").copy()
    start, end = (ms * 16 for ms in row["aralik_ms"])
    if not 0 <= start < end <= len(audio) or not audio[start:end].any():
        raise ValueError(f"Susturma aralığı doğrulanamadı: {row['klip']}")
    audio[start:end] = 0
    dest = output / f"{row['klip']}.mp4"
    temporary = dest.with_suffix(".tmp.mp4")
    wave = dest.with_suffix(".tmp.wav")
    try:
        write_wave(wave, audio)
        run([*ffmpeg, "-y", "-i", str(source), "-i", str(wave), "-map", "0:v:0",
             "-map", "1:a:0", "-c:v", "copy", "-c:a", "alac", str(temporary)])
        if video_signature(source) != video_signature(temporary):
            raise ValueError(f"Görüntü paketleri değişti: {row['klip']}")
        actual = np.frombuffer(run([*ffmpeg, "-i", str(temporary), *options]), dtype="<i2")
        if not np.array_equal(actual, audio):
            raise ValueError(f"Ses maskesi kayıpsız korunamadı: {row['klip']}")
        temporary.replace(dest)
    finally:
        wave.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)
    return {**row, "orijinal": row["dosya"], "dosya": dest.relative_to(PROJECT).as_posix(),
            "orijinal_sha256": row["sha256"], "sha256": checksum(dest)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    output = PROJECT / "veri/multivsr/pilot_test/s08"
    output.mkdir(parents=True, exist_ok=True)
    source = PROJECT / "raporlar/multivsr/yerel_pilot.json"
    rows = json.loads(source.read_text(encoding="utf-8"))["test"]
    result = [build(row, output) for row in rows]
    report = output / "manifest.json"
    tmp = report.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(report)
    print(f"{len(result)} klipte video ve kayıpsız ses maskesi doğrulandı.")


if __name__ == "__main__":
    main()
