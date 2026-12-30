"""Run the frozen development protocol on the held-out S08 speaker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

import numpy as np

from pilot_dogrula import (PROJECT, CONDITIONS, WORDS, Encoder, checksum, fit_centroids,
                           imageio_ffmpeg, recognized, run, transcribe, variants)

from demo_adapter import select_visual

CLASSES = (*WORDS, None)
METHODS = ("ses", "goruntu", "birlesim")


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def freeze(encoder, rows):
    vectors = []
    for row in rows:
        path = PROJECT / row["dosya"]
        if checksum(path) != row["sha256"]:
            raise ValueError(f"Geliştirme klibi değişti: {path}")
        vectors.append(encoder.feature(path, *row["aralik_ms"]))
    x = np.stack(vectors)
    labels = np.array([r["beklenen"] for r in rows])
    speakers = np.array([r["konusmaci"] for r in rows])
    if len(set(speakers)) != 4 or "S08" in speakers:
        raise ValueError("Dört geliştirme konuşmacısı bekleniyor.")
    confidence = []
    for speaker in sorted(set(speakers)):
        test = speakers == speaker
        centers = fit_centroids(x[~test], labels[~test])
        similarities = x[test] @ centers.T
        valid = np.asarray(WORDS)[similarities.argmax(axis=1)] == labels[test]
        confidence.extend(similarities.max(axis=1)[valid].tolist())
    threshold = float(np.quantile(confidence, 0.10))
    return fit_centroids(x, labels), threshold, len(confidence)


def summarize(rows, condition, method):
    matrix = np.zeros((4, 4), dtype=int)
    for row in rows:
        matrix[CLASSES.index(row["beklenen"]), CLASSES.index(row["tahminler"][condition][method])] += 1
    diagonal = np.diag(matrix)
    denom = matrix.sum(axis=0) + matrix.sum(axis=1)
    return {"dogru": int(diagonal.sum()), "toplam": len(rows),
            "makro_f1": float(np.mean(np.divide(2 * diagonal, denom, out=np.zeros(4), where=denom > 0))),
            "yanlis_alarm": int(matrix[-1, :3].sum()), "hedef_yok_toplam": int(matrix[-1].sum()),
            "karisiklik_matrisi": matrix.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whisper", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    output = PROJECT / "raporlar"
    development = json.loads((output / "Turkce_Pilot_Dogrulama_Yeniden.json").read_text(encoding="utf-8"))["klipler"]
    encoder = Encoder(PROJECT)
    centers, threshold, count = freeze(encoder, development)
    protocol = {"egitim": sorted({r["konusmaci"] for r in development}), "siniflar": CLASSES,
                "esik": threshold, "dogru_gelistirme_tahmin_sayisi": count,
                "esik_kurali": "Geliştirmede konuşmacı dışı doğru görsel tahminlerin maksimum kosinüs skorlarının 10. yüzdeliği.",
                "ses_modeli_sha256": checksum(args.model), "birlesim": "Tek bir hedef sözcük tanınmışsa ses, aksi halde eşikli görüntü."}
    write_json(output / "S08_Sabit_Deney_Protokolu.json", protocol)
    np.savez(output / "S08_Sabit_Gorsel_Baslik.npz", centers=centers, threshold=threshold)
    print(f"Protokol sabitlendi, eşik {threshold:.4f}", flush=True)

    rows = json.loads((output / "S08_Referans_Kontrolu.json").read_text(encoding="utf-8"))
    assert len(rows) == 12 and sum(r["beklenen"] is None for r in rows) == 6
    hashes = {r["sha256"] for r in rows}
    assert len(hashes) == len(rows) and not hashes.intersection(r["sha256"] for r in development)
    for row in rows:
        path = PROJECT / row["dosya"]
        if checksum(path) != row["sha256"]:
            raise ValueError(f"Test klibi değişti: {path}")
        try:
            embedding = encoder.feature(path, *row["aralik_ms"])
            guess, values = select_visual(embedding, centers, threshold)
            row["gorsel_skorlar"] = dict(zip(WORDS, map(float, values)))
            row["gorsel_tahmin"] = guess
        except ValueError as error:
            row["gorsel_hata"] = str(error)
            row["gorsel_tahmin"] = None

    def score_audio(row):
        path = PROJECT / row["dosya"]
        pcm = run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path),
                   "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"])
        samples = np.frombuffer(pcm, dtype="<i2")
        start, end = (ms * 16 for ms in row["aralik_ms"])
        if not 0 <= start < end <= len(samples):
            raise ValueError(f"Geçersiz test aralığı: {path}")
        with tempfile.TemporaryDirectory(prefix="s08-ses-") as directory:
            row["dokumler"] = {condition: transcribe(Path(directory) / f"ses_{i}", audio, args.whisper, args.model)
                               for i, (condition, audio) in enumerate(variants(samples, start, end, row["sha256"]))}
        row["tahminler"] = {}
        for condition, transcript in row["dokumler"].items():
            hits = recognized(transcript)
            audio = hits[0] if len(hits) == 1 else None
            visual = row["gorsel_tahmin"]
            row["tahminler"][condition] = {"ses": audio, "goruntu": visual, "birlesim": audio or visual}
        print(row["klip"], row["tahminler"]["0 dB"], flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(score_audio, rows))
    report = {"protokol": protocol, "klipler": rows,
              "sonuclar": {condition: {method: summarize(rows, condition, method) for method in METHODS}
                           for condition in CONDITIONS}}
    write_json(output / "S08_Son_Test_Sonuclari.json", report)


if __name__ == "__main__":
    main()

