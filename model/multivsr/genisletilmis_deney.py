"""Expand the Turkish MultiVSR pilot and test abstention on held-out S08 videos."""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import random
import re
from zipfile import ZipFile

from pilot import (
    HERE, OUTPUT, PROJECT, crop_rgb_frames, cv2, decode, fit_decoder, get_tokenizer,
    load_json, models, normalize, np, preload, read_state, save_json, torch,
)

TARGETS = ("masa", "kasa", "kalem")
LABELS = {
    "selam": "selam", "merhaba": "merhaba", "gunaydin": "günaydın",
    "hosgeldiniz": "hoş geldiniz", "ozurdilerim": "özür dilerim",
    "tesekkurederim": "teşekkür ederim",
}


def additional_rows(local):
    by_clip = {row["klip"]: row for split in ("egitim", "dogrulama")
               for row in local[split] if row["birim"] == "sozcuk"}
    table = load_json(PROJECT / "raporlar/Cekimserlik_Gelistirme_Protokolu.json")
    out = {"egitim": [], "dogrulama": []}
    for neg in table["gelistirme_negatifleri"]:
        original = by_clip[neg["klip"]]
        split = "dogrulama" if neg["klip"].startswith("S04_") else "egitim"
        out[split].append({**original, "text": neg["kelime"], "aralik_ms": neg["aralik_ms"],
                           "birim": "baglam_negatifi"})
    return out


def berkol_features(weights, device):
    manifest = load_json(PROJECT / "model/berkol/sonuclar/bolumler.json")
    model = models.build_visual_encoder().to(device).eval()
    state = read_state(weights)
    model.load_state_dict({key.removeprefix("face_encoder."): value for key, value in state.items()
                           if key.startswith("face_encoder.")})
    del state
    rng = random.Random(42)
    result = {"egitim": [], "dogrulama": [], "test_berkol": []}
    with ExitStack() as stack:
        for label, words in LABELS.items():
            archive = stack.enter_context(ZipFile(PROJECT / "veri/berkol/ham" / (label + ".zip")))
            for split, source, total in (("egitim", "train", 10),
                                         ("dogrulama", "dev", 3), ("test_berkol", "test", 3)):
                rows = [row for row in manifest if row["label"] == label and row["split"] == source
                        and 4 <= row["frame_count"] <= 40]
                rng.shuffle(rows)
                for row in rows[:total]:
                    images = []
                    for name in row["files"]:
                        img = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
                        if img is None:
                            raise ValueError(f"Berkol karesi açılamadı: {name}")
                        img = cv2.resize(img, (384, 384), interpolation=cv2.INTER_AREA)
                        images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    try:
                        rgb = crop_rgb_frames(np.stack(images))
                    except ValueError as error:
                        print("Berkol", row["id"], str(error), flush=True)
                        continue
                    with torch.no_grad():
                        feature = model(rgb.to(device)).float().cpu()
                    result[split].append((dict(klip=row["id"], text=words, birim="berkol"), feature))
    print("Berkol", {split: len(rows) for split, rows in result.items()}, flush=True)
    return result


def categories(row):
    return TARGETS.index(row["text"]) + 1 if row["text"] in TARGETS and row["birim"] == "sozcuk" else 0


def vector(feature):
    sequence = feature.float().squeeze(0).transpose(0, 1).unsqueeze(0)
    pooled = torch.nn.functional.adaptive_avg_pool1d(sequence, 3).flatten()
    return torch.nn.functional.normalize(pooled, dim=0)


def fit_gate(rows):
    rows = [(row, feature) for row, feature in rows if row["birim"] != "cumle"]
    x = torch.stack([vector(feature) for _, feature in rows])
    y = torch.tensor([categories(row) for row, _ in rows])
    counts = torch.bincount(y, minlength=4)
    if (counts == 0).any():
        raise ValueError("Her doğrulama sınıfı için eğitim örneği gerekli.")
    torch.manual_seed(42)
    layer = torch.nn.Linear(x.shape[1], 4)
    opt = torch.optim.AdamW(layer.parameters(), lr=.03, weight_decay=.08)
    for _ in range(140):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(layer(x), y, weight=counts.float().reciprocal())
        loss.backward()
        opt.step()
    return layer.eval()


def candidate(text):
    found = set(normalize(text).split()) & set(TARGETS)
    return next(iter(found)) if len(found) == 1 else ""


@torch.no_grad()
def score_gate(layer, feature, word):
    if feature is None or not word:
        return None
    scores = layer(vector(feature))
    index = TARGETS.index(word) + 1
    other = torch.cat((scores[:index], scores[index + 1:]))
    return float(scores[index] - other.max())


def measure(rows, field):
    relevant = [r for r in rows if r["text"] in TARGETS]
    irrelevant = [r for r in rows if r["text"] not in TARGETS]
    return dict(hedef_dogru=sum(r[field] == r["text"] for r in relevant), hedef_sayisi=len(relevant),
                yanlis_alarm=sum(r[field] in TARGETS for r in irrelevant), negatif_sayisi=len(irrelevant),
                tam_kelime=sum(r.get(field + "_metin", r[field]) == r["text"] for r in rows),
                klip_sayisi=len(rows))


def choose_threshold(development):
    scores = sorted({r["skor"] for r in development if r["skor"] is not None})
    thresholds = [None] + scores
    best, threshold = -1, None
    for limit in thresholds:
        for row in development:
            row["esikli"] = accept(row, limit)
        result = measure(development, "esikli")
        correct = result["hedef_dogru"]
        if result["yanlis_alarm"] == 0 and (correct > best or correct == best and limit is not None):
            best, threshold = correct, limit
    return threshold


def accept(row, threshold):
    if threshold is None or row["skor"] is None or row["skor"] < threshold:
        return ""
    return row["yeni"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ozellikler", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = HERE / "weights"
    local = load_json(OUTPUT / "yerel_pilot.json")
    masked = load_json(PROJECT / "veri/multivsr/pilot_test/s08/manifest.json")
    if [(r["klip"], r["orijinal_sha256"]) for r in masked] != [
        (r["klip"], r["sha256"]) for r in local["test"]
    ]:
        raise ValueError("S08 susturma manifesti test bölümüyle uyuşmuyor.")
    features = preload({**additional_rows(local), "test": masked},
                       weights / "feature_extractor.pth", device)
    berkol = berkol_features(weights / "feature_extractor.pth", device)
    if args.ozellikler:
        cached = torch.load(args.ozellikler, weights_only=True, map_location="cpu")
    else:
        cached = preload({split: local[split] for split in ("egitim", "dogrulama")},
                         weights / "feature_extractor.pth", device)
    features["test_berkol"] = berkol["test_berkol"]
    batches = {}
    for split in ("egitim", "dogrulama"):
        if [row for row, _ in cached[split]] != local[split]:
            raise ValueError(f"Önbellek yerel manifest ile uyuşmuyor: {split}")
        batches[split] = [(row, feature) for row, feature in
                          cached[split] + features[split] + berkol[split] if feature is not None]
        print(split, dict(Counter(row["birim"] for row, _ in batches[split])), flush=True)
    gate = fit_gate(batches["egitim"])
    model = models.build_model()
    model.load_state_dict(read_state(weights / "model.pth"))
    model.to(device).eval()
    tokenizer = get_tokenizer(language="tr", task="transcribe")
    adaptation = fit_decoder(model, batches["egitim"], batches["dogrulama"],
                             tokenizer, device, args.epochs)
    torch.save(adaptation, OUTPUT / "turkce_genisletilmis_adapter.pt")
    old = {row["klip"]: row for row in load_json(OUTPUT / "susturma_pilotu.json")["klipler"]
           if row["birim"] == "sozcuk"}
    assembled = {}
    for split, items in (("dogrulama", batches["dogrulama"]), ("test", features["test"]),
                         ("test_berkol", features["test_berkol"])):
        evaluated = []
        for row, feature in items:
            if row["birim"] == "cumle":
                continue
            decoded = normalize(decode(model, feature, tokenizer, device))
            word = candidate(decoded)
            item = {**row, "yeni": word, "yeni_metin": decoded, "skor": score_gate(gate, feature, word),
                    "gorsel_islenebilir": feature is not None}
            if split == "test":
                for key, original in (("resmi", "resmi_model"), ("onceki", "uyarlanmis_model"),
                                      ("whisper", "whisper_susturulmus")):
                    text = normalize(old[row["klip"]][original])
                    item.update({key: candidate(text), key + "_metin": text})
            evaluated.append(item)
        assembled[split] = evaluated
    threshold = choose_threshold(assembled["dogrulama"])
    for rows in assembled.values():
        for row in rows:
            row["esikli"] = accept(row, threshold)
    metrics = {split: {key: measure(rows, key) for key in
                       (("resmi", "onceki", "whisper", "yeni", "esikli") if split == "test"
                        else ("yeni", "esikli"))} for split, rows in assembled.items()}
    print(metrics, flush=True)
    torch.save(gate.state_dict(), OUTPUT / "turkce_kelime_dogrulayici.pt")
    record = {"kalibrasyon_esigi": threshold, "tur": args.epochs, "metrik": metrics,
              "veri": {split: dict(Counter(row["birim"] for row, _ in items))
                       for split, items in batches.items()},
              "egitim_klipleri": [row for row, _ in batches["egitim"]],
              "klipler": assembled}
    save_json(OUTPUT / "genisletilmis_susturma_testi.json", record)


if __name__ == "__main__":
    main()
