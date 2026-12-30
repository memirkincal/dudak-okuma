"""Decode Turkish speech visually and evaluate a specified target-word interval."""
import argparse
import json
from pathlib import Path

import av
import torch

from genisletilmis_deney import accept, candidate, score_gate
from pilot import HERE, OUTPUT, decode, face_crops, get_tokenizer, load_json, models, normalize, read_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--checkpoints", type=Path, default=HERE / "weights")
    parser.add_argument("--baslangic", type=int)
    parser.add_argument("--bitis", type=int)
    args = parser.parse_args()
    interval_requested = args.baslangic is not None and args.bitis is not None
    if (args.baslangic is None) != (args.bitis is None):
        parser.error("İki zaman sınırı birlikte verilmeli.")
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    visual = models.build_visual_encoder().to(device).eval()
    weights = read_state(args.checkpoints / "feature_extractor.pth")
    visual.load_state_dict({k.removeprefix("face_encoder."): v for k, v in weights.items()
                            if k.startswith("face_encoder.")})
    del weights
    model = models.build_model()
    model.load_state_dict(read_state(args.checkpoints / "model.pth"))
    model.load_state_dict(torch.load(OUTPUT / "turkce_genisletilmis_adapter.pt", map_location="cpu",
                                     weights_only=True), strict=False)
    model.to(device).eval()
    tokenizer = get_tokenizer(language="tr", task="transcribe")
    gate = threshold = None
    if interval_requested:
        state = torch.load(OUTPUT / "turkce_kelime_dogrulayici.pt", map_location="cpu", weights_only=True)
        gate = torch.nn.Linear(state["weight"].shape[1], state["weight"].shape[0])
        gate.load_state_dict(state)
        gate.eval()
        threshold = load_json(OUTPUT / "genisletilmis_susturma_testi.json")["kalibrasyon_esigi"]
    with av.open(str(args.video)) as media:
        if not media.streams.video or not media.duration:
            raise ValueError("Video süresi belirlenemedi.")
        duration_ms = round(media.duration / 1000)
    outputs = []
    first = args.baslangic if args.baslangic is not None else 0
    last = args.bitis if args.bitis is not None else duration_ms
    if not 0 <= first < last <= duration_ms + 1 or last - first < 150:
        raise ValueError("Verilen aralık görüntü süresinin dışında veya çok kısa.")
    for start in range(first, last, 8000):
        end = min(start + 8000, last)
        if end - start < 150:
            continue
        features = None
        try:
            frames = face_crops(args.video, [start, end])
        except ValueError:
            pass
        else:
            with torch.no_grad():
                features = visual(frames.to(device)).float().cpu()
        text = decode(model, features, tokenizer, device, limit=20 if interval_requested else 55)
        output = {"baslangic_ms": start, "bitis_ms": end, "aday": text}
        if gate is not None:
            word = candidate(normalize(text))
            score = score_gate(gate, features, word)
            output["karar"] = accept({"skor": score, "yeni": word}, threshold) or "hedef yok"
        outputs.append(output)
    print(json.dumps({"cihaz": device, "parcalar": outputs}, ensure_ascii=False))


if __name__ == "__main__":
    main()

