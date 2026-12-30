"""Audit source labels and benchmark Turkish target recovery with held-out speakers."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

import imageio_ffmpeg
import numpy as np

from demo_adapter import Encoder, WORDS, fit_centroids

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "veri/turkce/araclar"))
from klip_kontrol import whisper_review
from susturma_deneyi import checksum, run, transcribe

CONDITIONS = ("temiz", "+10 dB", "0 dB", "-5 dB", "susturulmus")


def normalize(text):
    return re.findall(r"[^\W\d_]+", text.translate(str.maketrans({"I": "ı", "İ": "i"})).lower())


def recognized(text):
    tokens = set(normalize(text))
    return [target for target in WORDS if target in tokens]


def label_status(expected, checks, confirmed_by_speaker):
    if all(check == [expected] for check in checks):
        return "otomatik_uyum"
    if confirmed_by_speaker:
        return "konusmaci_teyidi_var_asr_farkli"
    if [expected] in checks and all(not check or check == [expected] for check in checks):
        return "tek_model_destegi"
    return "dinleme_gerekli"


def timing_status(candidate, proposal):
    if not proposal:
        return "ikinci_model_aralik_vermedi"
    if max(candidate[0], proposal[0]) >= min(candidate[1], proposal[1]):
        return "araliklar_ortusmuyor"
    return "araliklar_ortusuyor"


def variants(samples, start, end, digest):
    yield "temiz", samples
    signal = samples.astype(np.float64)
    level = np.sqrt(np.mean(signal[start:end] ** 2))
    if level == 0:
        raise ValueError("Hedef aralığı sessiz.")
    noise = np.random.default_rng(int(digest[:16], 16)).standard_normal(len(signal))
    noise *= level / np.sqrt(np.mean(noise[start:end] ** 2))
    for snr, variant in zip((10, 0, -5), CONDITIONS[1:4]):
        mixed = signal + noise * 10 ** (-snr / 20)
        mixed *= min(1, 32767 / np.max(np.abs(mixed)))
        yield variant, np.rint(mixed).astype("<i2")
    masked = samples.copy()
    masked[start:end] = 0
    yield "susturulmus", masked


def evaluate_audio(args, clip, history, override=None):
    path = PROJECT / "veri/turkce" / clip["dosya"]
    digest = checksum(path)
    expected = clip["hedef_kelime"]
    if digest != clip["sha256"] or digest != history["sha256"]:
        raise ValueError(f"SHA-256 uyuşmuyor: {path}")
    if path.stem != clip["klip_id"] or path.stem.split("_")[1] != expected:
        raise ValueError(f"Dosya adı ve katalog uyuşmuyor: {path}")

    pcm = run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path),
               "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"])
    samples = np.frombuffer(pcm, dtype="<i2")
    original = history.get("hedef_araligi_ms") or history.get("gorsel_kontrol_araligi_ms")
    candidate = override["aralik_ms"] if override else original
    start, end = (round(ms * 16) for ms in candidate)
    if override and override["sha256"] != digest:
        raise ValueError(f"Düzeltme başka bir dosyaya ait: {path}")
    if not 0 <= start < end <= len(samples) or end - start < 1920:
        raise ValueError(f"Geçersiz hedef penceresi: {path}")

    with tempfile.TemporaryDirectory(prefix="turkce-gurultu-") as work:
        texts = {condition: transcribe(Path(work) / f"ses_{i}", audio, args.whisper, args.model)
                 for i, (condition, audio) in enumerate(variants(samples, start, end, digest))}
    audited = recognized(texts["temiz"])
    independent = None
    independent_span = None
    if args.inceleme_modeli:
        independent, independent_span, _ = whisper_review(pcm, expected, args.whisper, args.inceleme_modeli, dtw_model="small")
    confirmed_by_speaker = (clip.get("hedef_kelime_dogrulamasi") or {}).get("kelime") == expected
    checks = [audited]
    if independent is not None:
        checks.append(recognized(independent))
    verdict = label_status(expected, checks, confirmed_by_speaker)
    return {"klip": path.stem, "konusmaci": clip["konusmaci_id"], "beklenen": expected,
            "sha256": digest, "dosya": str(path.relative_to(PROJECT)), "aralik_ms": candidate,
            "onceki_aralik_ms": original, "aralik_duzeltmesi": override,
            "aralik_kaynagi": (override["yontem"] if override else
                              (history.get("hedef_araligi_kaynagi") if history.get("hedef_araligi_ms")
                               else "gorsel_kontrol_adayi")),
            "temiz_dokum_ikinci_model": independent, "ikinci_model_hedef_araligi_ms": independent_span,
            "konusmaci_teyidi": confirmed_by_speaker, "etiket_kontrolu": verdict,
            "zaman_kontrolu": timing_status(candidate, independent_span), "dokumler": texts}


def scores(rows, condition, method):
    matrix = np.zeros((len(WORDS), len(WORDS) + 1), dtype=int)
    for row in rows:
        guess = row["tahminler"][condition][method]
        matrix[WORDS.index(row["beklenen"]), WORDS.index(guess) if guess else -1] += 1
    tp = np.diag(matrix[:, :-1])
    denom = matrix.sum(axis=1) + matrix[:, :-1].sum(axis=0)
    return {"dogru": int(tp.sum()), "toplam": len(rows), "cekimsiz": int(matrix[:, -1].sum()),
            "makro_f1": float(np.mean(np.divide(2 * tp, denom, where=denom != 0,
                                               out=np.zeros(len(WORDS))))),
            "karisiklik_matrisi": matrix.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whisper", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inceleme-modeli", type=Path)
    parser.add_argument("--aralik-duzeltmeleri", type=Path)
    parser.add_argument("--cikti", type=Path, default=PROJECT / "raporlar/Turkce_Pilot_Dogrulama.json")
    args = parser.parse_args()
    catalog = json.loads((PROJECT / "veri/turkce/kayitlar.json").read_text(encoding="utf-8"))
    control = json.loads((PROJECT / "raporlar/hafta_2_kontrol/klip_kontrolu.json").read_text(encoding="utf-8"))
    history = {row["klip_id"]: row for row in control["kayitlar"]}
    clips = sorted((clip for clip in catalog["teslim_alinan_kayitlar"]
                    if clip["hedef_kelime"] in WORDS and clip["izin_durumu"] == "doğrulandı"),
                   key=lambda clip: clip["klip_id"])
    speakers = {clip["konusmaci_id"] for clip in clips}
    files = {path.resolve() for speaker in speakers
             for path in (PROJECT / "veri/turkce/ham" / speaker).rglob("*.mp4")}
    listed = {(PROJECT / "veri/turkce" / clip["dosya"]).resolve() for clip in clips}
    if listed != files:
        raise ValueError(f"Katalog ve mevcut MP4 listesi farklı: {listed ^ files}")
    if len({clip["sha256"] for clip in clips}) != len(clips):
        raise ValueError("Katalogda aynı dosya özeti birden fazla kez kullanılmış.")

    overrides = (json.loads(args.aralik_duzeltmeleri.read_text(encoding="utf-8"))
                 if args.aralik_duzeltmeleri else {})
    if overrides.keys() - {clip["klip_id"] for clip in clips}:
        raise ValueError("Düzeltme dosyasında pilot dışında klip var.")

    def audit(clip):
        clip_id = clip["klip_id"]
        row = evaluate_audio(args, clip, history[clip_id], overrides.get(clip_id))
        print(row["klip"], row["etiket_kontrolu"], flush=True)
        return row

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(audit, clips))

    encoder = Encoder(PROJECT)
    features = {}
    for row in rows:
        try:
            features[row["klip"]] = encoder.feature(PROJECT / row["dosya"], *row["aralik_ms"])
        except ValueError as error:
            row["gorsel_hata"] = str(error)
    for row in rows:
        train = [item for item in rows if item["konusmaci"] != row["konusmaci"]]
        usable = [item for item in train if item["klip"] in features]
        centroids = fit_centroids(np.stack([features[item["klip"]] for item in usable]),
                                  np.asarray([item["beklenen"] for item in usable]))
        baseline = Counter(item["beklenen"] for item in train).most_common(1)[0][0]
        vector = features.get(row["klip"])
        visual = WORDS[int(np.argmax(centroids @ vector))] if vector is not None else None
        row["tahminler"] = {}
        for condition, transcript in row["dokumler"].items():
            found = recognized(transcript)
            audio = found[0] if len(found) == 1 else None
            row["tahminler"][condition] = {"ses": audio, "goruntu": visual, "birlesim": audio or visual,
                                          "ses_ve_egitim_cogunlugu": audio or baseline}
    methods = ("ses", "goruntu", "birlesim", "ses_ve_egitim_cogunlugu")
    result = {"siniflar": WORDS, "matris_son_sutun": "çekimser", "klip_sayisi": len(rows),
              "etiket_kontrolu": dict(Counter(row["etiket_kontrolu"] for row in rows)),
              "ses_modeli": args.model.name,
              "etiket_capraz_kontrol_modeli": args.inceleme_modeli.name if args.inceleme_modeli else None,
              "bolumleme": "Her turda bir konuşmacı dışarıda. Dosya adı/katalog beklenen etiket.",
              "ses_isleme": "Whisper tüm cümleyi alır. Beyaz gürültü tüm cümleye eklenir; SNR hedef pencerede ayarlanır.",
              "goruntu_isleme": "Auto-AVSR yalnız kayıtlı aday pencereyi alır. Görsel sınıf merkezleri diğer konuşmacılardan.",
              "birlesim": "Tek hedef tanınmışsa ses tahmini, aksi halde görüntü tahmini.",
              "sonuclar": {condition: {method: scores(rows, condition, method) for method in methods}
                           for condition in CONDITIONS},
              "konusmaci_sonuclari_0db": {speaker: {method: scores(
                  [row for row in rows if row["konusmaci"] == speaker], "0 dB", method)
                  for method in methods} for speaker in sorted({row["konusmaci"] for row in rows})},
              "klipler": rows}
    args.cikti.parent.mkdir(parents=True, exist_ok=True)
    temp = args.cikti.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(args.cikti)
    print(args.cikti, flush=True)


if __name__ == "__main__":
    main()

