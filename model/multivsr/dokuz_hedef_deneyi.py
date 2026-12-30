"""Deney: kabul/ret katmanını 9 hedefle (3 kelime + 6 Berkol ifadesi) eğitip 3 hedefli hâlle karşılaştır.

MultiVSR yeniden eğitilmez; aday metinler kayıtlı 3 hedefli testten okunur.
Yalnız yeni adlı dosyalar yazılır, demonun kullandığı ağırlıklara dokunulmaz.
"""
from collections import Counter
import re

from genisletilmis_deney import LABELS, TARGETS, additional_rows, berkol_features, score_gate, vector
from pilot import HERE, OUTPUT, PROJECT, cv2, load_json, normalize, preload, save_json, torch

NINE = tuple(TARGETS) + tuple(normalize(text) for text in LABELS.values())


def is_target(row):
    return row["birim"] in ("sozcuk", "berkol") and normalize(row["text"]) in NINE


def candidate(text):
    found = [t for t in NINE if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", normalize(text))]
    return found[0] if len(found) == 1 else ""


def fit_gate(rows):
    rows = [(row, f) for row, f in rows if row["birim"] != "cumle"]
    x = torch.stack([vector(f) for _, f in rows])
    y = torch.tensor([NINE.index(normalize(r["text"])) + 1 if is_target(r) else 0 for r, _ in rows])
    counts = torch.bincount(y, minlength=len(NINE) + 1)
    if (counts == 0).any():
        raise ValueError("Her sınıf için eğitim örneği gerekli.")
    print("sınıf başına eğitim örneği", dict(zip(("hedef yok",) + NINE, counts.tolist())))
    torch.manual_seed(42)
    layer = torch.nn.Linear(x.shape[1], len(NINE) + 1)
    opt = torch.optim.AdamW(layer.parameters(), lr=.03, weight_decay=.08)
    for _ in range(140):
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(layer(x), y, weight=counts.float().reciprocal()).backward()
        opt.step()
    return layer.eval()


@torch.no_grad()
def score(layer, feature, word):
    if feature is None or not word:
        return None
    scores = layer(vector(feature))
    index = NINE.index(word) + 1
    return float(scores[index] - torch.cat((scores[:index], scores[index + 1:])).max())


def decide(row, limit):
    return row["aday9"] if limit is not None and row["skor9"] is not None and row["skor9"] >= limit else ""


def measure(rows, field):
    hit = [r for r in rows if is_target(r)]
    miss = [r for r in rows if not is_target(r)]
    return dict(hedef_dogru=sum(r[field] == normalize(r["text"]) for r in hit), hedef_sayisi=len(hit),
                yanlis_alarm=sum(bool(r[field]) for r in miss), negatif_sayisi=len(miss),
                yanlis_kelime=sum(bool(r[field]) and r[field] != normalize(r["text"]) for r in hit))


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = HERE / "weights/feature_extractor.pth"
    local = load_json(OUTPUT / "yerel_pilot.json")
    old = load_json(OUTPUT / "genisletilmis_susturma_testi.json")
    masked = load_json(PROJECT / "veri/multivsr/pilot_test/s08/manifest.json")
    extra = preload({**additional_rows(local), "test": masked}, weights, device)
    base = preload({s: local[s] for s in ("egitim", "dogrulama")}, weights, device)
    berkol = berkol_features(weights, device)
    batches = {s: [(r, f) for r, f in base[s] + extra[s] + berkol[s] if f is not None]
               for s in ("egitim", "dogrulama")}
    gate = fit_gate(batches["egitim"])

    # Sağlama: kayıtlı 3 hedefli katmanın skorları yeniden aynı çıkmalı.
    state = torch.load(OUTPUT / "turkce_kelime_dogrulayici.pt", map_location="cpu", weights_only=True)
    gate3 = torch.nn.Linear(state["weight"].shape[1], state["weight"].shape[0])
    gate3.load_state_dict(state)
    gate3.eval()

    sets = {"dogrulama": batches["dogrulama"], "test": extra["test"], "test_berkol": berkol["test_berkol"]}
    result, drift = {}, 0.0
    for split, items in sets.items():
        stored = {r["klip"]: r for r in old["klipler"][split]}
        items = [(r, f) for r, f in items if r["birim"] != "cumle"]
        rows = []
        for row, feature in items:
            # Aynı klip, bağlam negatifi olarak birden fazla kez geçebilir.
            before = next(r for r in old["klipler"][split]
                          if r["klip"] == row["klip"] and r["text"] == row["text"]
                          and r.get("aralik_ms") == row.get("aralik_ms")) if row["klip"] in stored else None
            if before is None:
                raise ValueError(f"Kayıtlı testte yok: {row['klip']}")
            if before["skor"] is not None:
                drift = max(drift, abs(score_gate(gate3, feature, before["yeni"]) - before["skor"]))
            word = candidate(before["yeni_metin"])
            rows.append({**row, "okunan": before["yeni_metin"], "aday9": word,
                         "skor9": score(gate, feature, word), "karar3": before["esikli"]})
        result[split] = rows

    best, limit = -1, None
    for value in sorted({r["skor9"] for r in result["dogrulama"] if r["skor9"] is not None}):
        for r in result["dogrulama"]:
            r["karar9"] = decide(r, value)
        m = measure(result["dogrulama"], "karar9")
        if m["yanlis_alarm"] == 0 and m["hedef_dogru"] > best:
            best, limit = m["hedef_dogru"], value
    for rows in result.values():
        for r in rows:
            r["karar9"] = decide(r, limit)

    metrics = {s: {"uc_hedef_eski": measure(rows, "karar3"), "dokuz_hedef": measure(rows, "karar9")}
               for s, rows in result.items()}
    print("eski skorlarla en büyük fark", drift, "| eşik", limit)
    for split, value in metrics.items():
        print(split, value)
    for r in result["test"] + result["test_berkol"]:
        print(f"{r['klip']} | gerçek {r['text']} | okunan {r['okunan']} | 3: {r['karar3'] or '-'} | 9: {r['karar9'] or '-'}")
    torch.save(gate.state_dict(), OUTPUT / "deney_dokuz_hedef_dogrulayici.pt")
    save_json(OUTPUT / "deney_dokuz_hedef.json",
              {"esik": limit, "hedefler": NINE, "metrik": metrics, "klipler": result,
               "egitim_sayilari": dict(Counter(r["text"] for r, _ in batches["egitim"] if is_target(r)))})


if __name__ == "__main__":
    main()
