
"""Train and evaluate the three-word pilot with one held-out speaker per fold."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from demo_adapter import Encoder, WORDS, fit_centroids


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proje", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--cikti", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    base = args.proje / "veri" / "turkce"
    catalog = json.loads((base / "kayitlar.json").read_text(encoding="utf-8"))
    rows, excluded, vectors = [], [], []
    encoder = Encoder(args.proje)
    for clip in catalog["teslim_alinan_kayitlar"]:
        clip_id, word = clip["klip_id"], clip["hedef_kelime"]
        if word not in WORDS or clip["izin_durumu"] != "doğrulandı":
            continue
        span = clip.get("hedef_araligi_ms") or clip.get("tahmini_hedef_araligi_ms")
        if not span:
            excluded.append({"klip": clip_id, "neden": "Hedef sınırı doğrulama bekliyor."})
            continue
        path = base / clip["dosya"]
        if file_hash(path) != clip["sha256"]:
            raise ValueError(f"Dosya özeti değişti: {clip_id}")
        try:
            vectors.append(encoder.feature(path, *span))
        except ValueError as error:
            excluded.append({"klip": clip_id, "neden": str(error)})
            print(f"{clip_id}: {error}", flush=True)
            continue
        rows.append({"klip": clip_id, "konusmaci": clip["konusmaci_id"], "hedef": word,
                     "aralik_ms": span, "sha256": clip["sha256"]})
        print(f"{clip_id}: özellik çıkarıldı", flush=True)

    x = np.stack(vectors)
    labels = np.array([row["hedef"] for row in rows])
    speakers = np.array([row["konusmaci"] for row in rows])
    if len(set(speakers)) < 2:
        raise ValueError("Konuşmacıya göre test için en az iki konuşmacı gerekli.")
    matrix = np.zeros((len(WORDS), len(WORDS)), dtype=int)
    folds = []
    for speaker in sorted(set(speakers)):
        test = speakers == speaker
        centroids = fit_centroids(x[~test], labels[~test])
        guess = np.array(WORDS)[np.argmax(x[test] @ centroids.T, axis=1)]
        total = int(test.sum())
        correct = int(np.count_nonzero(guess == labels[test]))
        folds.append({"konusmaci": str(speaker), "dogru": correct, "toplam": total,
                      "egitim_klip_sayisi": int((~test).sum())})
        for index, word in zip(np.flatnonzero(test), guess):
            rows[index]["tahmin"] = str(word)
            matrix[WORDS.index(rows[index]["hedef"]), WORDS.index(word)] += 1

    args.cikti.mkdir(parents=True, exist_ok=True)
    centroids = fit_centroids(x, labels)
    temp = args.cikti / "turkce_pilot.tmp.npz"
    np.savez(temp, centroids=centroids)
    temp.replace(args.cikti / "turkce_pilot.npz")
    result = {"hedefler": WORDS, "cihaz": encoder.device, "dogru": int(matrix.trace()),
              "toplam": len(rows), "konusmaci_testleri": folds, "karisiklik_matrisi": matrix.tolist(),
              "klipler": rows, "haric": excluded,
              "yontem": "Auto-AVSR VSR dondurulmuş Conformer. Zaman boyunca ortalama özellik ve normalize sınıf merkezlerine kosinüs yakınlığı. Test konuşmacısı eğitimden ayrı. Demo ağırlıkları bütün uygun kliplerle tekrar eğitildi.",
              "sinir": "Küçük pilot. Otomatik aralıklar yaklaşık. Çıktı üç aday arasındaki seçimdir."}
    report = args.cikti / "konusmaci_testi.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Konuşmacı dışı test: {result['dogru']}/{result['toplam']} | {report}", flush=True)


if __name__ == "__main__":
    main()
