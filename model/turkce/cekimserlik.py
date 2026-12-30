"""Calibrate visual abstention using only development speakers and replay the S08 decisions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as audio_ops
from transformers import Wav2Vec2ForCTC

from demo_adapter import select_visual
from pilot_dogrula import PROJECT, Encoder, WORDS, checksum, fit_centroids, imageio_ffmpeg, run
from son_test import METHODS, summarize, write_json

CONTEXT = {"şurada", "bir", "var", "odanın", "ortasında", "duruyor", "tezgahın",
           "yanında", "çantamda", "buldum", "şey", "az", "önce"}


def context_windows(path, span, aligner, vocabulary):
    pcm = run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
               "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"])
    samples = torch.from_numpy(np.frombuffer(pcm, dtype="<f4").copy()).to(aligner.device)
    with torch.inference_mode():
        wave = (samples - samples.mean()) / samples.std().clamp_min(1e-7)
        scores = aligner(wave[None]).logits[0].log_softmax(-1).cpu()
    maximum, labels = scores.max(dim=1)
    tokens = audio_ops.merge_tokens(labels, maximum, blank=aligner.config.pad_token_id)
    tick = aligner.config.inputs_to_logits_ratio / 16
    words = []
    for bit in tokens:
        char = vocabulary[bit.token]
        if char == "|":
            if words and words[-1]:
                words.append([])
            continue
        if not words:
            words.append([])
        words[-1].append((char, bit.start, bit.end))
    for letters in filter(None, words):
        word = "".join(letter[0] for letter in letters)
        if word not in CONTEXT:
            continue
        start = max(0, round(letters[0][1] * tick) - 40)
        end = min(len(samples) // 16, round(letters[-1][2] * tick) + 40)
        if 120 <= end - start <= 900 and (end + 60 <= span[0] or start >= span[1] + 60):
            yield word, [start, end]


def calibrate(encoder, rows, aligner, vocabulary):
    positives, negatives, skipped = [], [], 0
    for row in rows:
        path = PROJECT / row["dosya"]
        if checksum(path) != row["sha256"]:
            raise ValueError(f"Development clip changed: {path}")
        span = row["aralik_ms"]
        positives.append((row, encoder.feature(path, *span)))
        for word, window in context_windows(path, span, aligner, vocabulary):
            try:
                vector = encoder.feature(path, *window)
            except ValueError:
                skipped += 1
                continue
            negatives.append((row, word, window, vector))
    labels = np.asarray([row["beklenen"] for row, _ in positives])
    speakers = np.asarray([row["konusmaci"] for row, _ in positives])
    features = np.stack([vector for _, vector in positives])
    positive_scores, correct, negative_scores = [], [], []
    for speaker in sorted(set(speakers)):
        held = speakers == speaker
        centers = fit_centroids(features[~held], labels[~held])
        similarity = features[held] @ centers.T
        positive_scores.extend(similarity)
        correct.extend(np.asarray(WORDS)[similarity.argmax(axis=1)] == labels[held])
        negative_scores.extend(vector @ centers.T for row, _, _, vector in negatives if row["konusmaci"] == speaker)

    def top_scores(values):
        ordered = np.sort(np.asarray(values), axis=1)
        return ordered[:, -1], ordered[:, -1] - ordered[:, -2]

    pos, pos_gap = top_scores(positive_scores)
    neg, neg_gap = top_scores(negative_scores)
    # Use fixed search grids and a development-only false-alarm cap.
    candidates = []
    for threshold in np.arange(0.60, 1.001, 0.005):
        for margin in np.arange(0.00, 0.201, 0.005):
            tp = int(np.count_nonzero((pos >= threshold) & (pos_gap >= margin) & correct))
            fp = int(np.count_nonzero((neg >= threshold) & (neg_gap >= margin)))
            if fp / len(neg) <= 0.10:
                candidates.append((tp, -fp, -threshold, -margin))
    tp, reversed_fp, reversed_threshold, reversed_margin = max(candidates)
    return fit_centroids(features, labels), {
        "egitim": sorted(set(speakers)), "esik": -float(reversed_threshold), "fark_esigi": -float(reversed_margin),
        "gelistirme_hedef_sayisi": len(pos), "gelistirme_hedef_dogru": tp,
        "gelistirme_negatif_sayisi": len(neg), "gelistirme_yanlis_alarm": -reversed_fp,
        "islenemeyen_negatif_pencereler": skipped,
        "kalibrasyon": "Konuşmacı dışı geliştirme taraması. Hedef dışı bağlam sözcüklerinde en fazla %10 yanlış alarm altında doğru hedef sayısını en yükseğe çıkar.",
        "gelistirme_negatifleri": [dict(klip=row["klip"], kelime=word, aralik_ms=window)
                                   for row, word, window, _ in negatives]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hizalayici", required=True, type=Path)
    args = parser.parse_args()
    folder = PROJECT / "raporlar"
    development = json.loads((folder / "Turkce_Pilot_Dogrulama_Yeniden.json").read_text(encoding="utf-8"))["klipler"]
    if {row["konusmaci"] for row in development} != {"S01", "S02", "S03", "S04"}:
        raise ValueError("Yalnız S01–S04 geliştirme konuşmacıları kullanılmalı.")
    encoder = Encoder(PROJECT)
    aligner = Wav2Vec2ForCTC.from_pretrained(args.hizalayici, local_files_only=True).to(encoder.device).eval()
    vocabulary = {i: c for c, i in json.loads((args.hizalayici / "vocab.json").read_text(encoding="utf-8")).items()}
    centers, protocol = calibrate(encoder, development, aligner, vocabulary)
    write_json(folder / "Cekimserlik_Gelistirme_Protokolu.json", protocol)
    np.savez(folder / "Cekimser_Gorsel_Baslik.npz", centers=centers, threshold=protocol["esik"],
             margin=protocol["fark_esigi"])
    print({key: value for key, value in protocol.items() if key != "gelistirme_negatifleri"}, flush=True)

    baseline = json.loads((folder / "S08_Son_Test_Sonuclari.json").read_text(encoding="utf-8"))
    rows = baseline["klipler"]
    if {r["sha256"] for r in development} & {r["sha256"] for r in rows}:
        raise ValueError("Test ve geliştirme dosya özetleri çakışıyor.")
    conditions = baseline["sonuclar"]
    for row in rows:
        path = PROJECT / row["dosya"]
        if checksum(path) != row["sha256"]:
            raise ValueError(f"Test klibi değişti: {path}")
        try:
            vector = encoder.feature(path, *row["aralik_ms"])
            visual, values = select_visual(vector, centers, protocol["esik"], protocol["fark_esigi"])
            row["yeni_gorsel_skorlar"] = dict(zip(WORDS, map(float, values)))
        except ValueError:
            visual = None
        row["onceki_tahminler"] = row["tahminler"]
        row["tahminler"] = {}
        for condition, previous in row["onceki_tahminler"].items():
            audio = previous["ses"]
            row["tahminler"][condition] = {"ses": audio, "goruntu": visual, "birlesim": audio or visual}

    comparison = {condition: {method: summarize(rows, condition, method) for method in METHODS}
                  for condition in conditions}
    write_json(folder / "S08_Cekimserlik_Karsilastirmasi.json",
               {"protokol": protocol, "onceki_sonuclar": baseline["sonuclar"],
                "sonuclar": comparison, "klipler": rows})
    with (folder / "S08_Cekimserlik_Karsilastirmasi.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(["Klip", "Referans", "Koşul", "Önceki birleşim", "Yeni birleşim", "Yeni görüntü"])
        for row in rows:
            for condition in conditions:
                guess = row["tahminler"][condition]
                writer.writerow([row["klip"], row["beklenen"] or "hedef yok", condition,
                                 row["onceki_tahminler"][condition]["birlesim"] or "hedef yok",
                                 guess["birlesim"] or "hedef yok", guess["goruntu"] or "hedef yok"])
    print({c: {m: (r["dogru"], r["yanlis_alarm"]) for m, r in scores.items()}
           for c, scores in comparison.items()})


if __name__ == "__main__":
    main()

