"""Run a small speaker-disjoint Turkish adaptation of the official MultiVSR Transformer."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import cv2
import imageio_ffmpeg
import mediapipe as mp
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
OUTPUT = PROJECT / "raporlar" / "multivsr"
sys.path.insert(0, str(HERE / "upstream"))
import models
from tokenizer import get_tokenizer


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def normalize(text):
    text = (text or "").translate(str.maketrans({"I": "ı", "İ": "i"})).lower()
    return " ".join(re.findall(r"[^\W\d_]+", text))


def source_id(row):
    return row["file_path"].split("/", 1)[0]


def prepare():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = PROJECT / "veri/multivsr/metadata"
    groups = {}
    for split, name in (("train", "train_minor"), ("validation", "val_minor"), ("test", "test")):
        with (metadata / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            groups[split] = [r for r in csv.DictReader(stream) if r["language"] == "tr"]
    test_sources = {source_id(r) for r in groups["test"]}
    # Validation is rebuilt from training-only source IDs.
    available = [r for r in groups["train"] if source_id(r) not in test_sources]
    tr, va = [], []
    for row in available:
        bucket = hashlib.sha256(source_id(row).encode()).digest()[0]
        (va if bucket < 26 else tr).append(row)
    for split, rows in (("egitim", tr), ("dogrulama", va), ("resmi_test", groups["test"])):
        with (OUTPUT / f"tr_{split}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(groups["train"][0]))
            writer.writeheader()
            writer.writerows(rows)

    dev = load_json(PROJECT / "raporlar/Turkce_Pilot_Dogrulama_Yeniden.json")["klipler"]
    assert {r["konusmaci"] for r in dev} == {"S01", "S02", "S03", "S04"}
    test = load_json(PROJECT / "raporlar/S08_Son_Test_Sonuclari.json")["klipler"]
    assert {r["klip"].split("_")[0] for r in test} == {"S08"}
    assert not {r["sha256"] for r in dev} & {r["sha256"] for r in test}
    local = {"egitim": [], "dogrulama": [], "test": []}
    for row in dev:
        dest = local["dogrulama" if row["konusmaci"] == "S04" else "egitim"]
        common = {k: row[k] for k in ("klip", "dosya", "sha256", "aralik_ms")}
        dest.append({**common, "text": row["beklenen"], "birim": "sozcuk"})
        full = normalize(row["dokumler"]["temiz"])
        second = normalize(row["temiz_dokum_ikinci_model"])
        if full == second and row["beklenen"] in full.split() and len(full.split()) >= 3:
            dest.append({**common, "aralik_ms": None, "text": full, "birim": "cumle"})
    for row in test:
        common = {k: row[k] for k in ("klip", "dosya", "sha256", "aralik_ms")}
        local["test"].append({**common, "text": row["referans_sozcuk"], "birim": "sozcuk",
                              "whisper_susturulmus": row["dokumler"]["susturulmus"]})
    save_json(OUTPUT / "yerel_pilot.json", local)
    stats = {split: {"pencere": len(rows), "yuz_izi": len({r["file_path"] for r in rows}),
                     "kaynak_video": len({source_id(r) for r in rows})} for split, rows in groups.items()}
    stats["metadata_yeniden_bolumleme"] = {"egitim": len(tr), "dogrulama": len(va)}
    stats["yerel"] = {split: {k: sum(r["birim"] == k for r in rows) for k in ("sozcuk", "cumle")}
                      for split, rows in local.items()}
    save_json(OUTPUT / "veri_envanteri.json", stats)
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    return local


def face_crops(path, span):
    seek = ["-ss", str(span[0] / 1000)] if span else []
    duration = min((span[1] - span[0]) / 1000 + .12, 10) if span else 10
    raw = subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", *seek,
        "-i", str(path), "-t", str(duration), "-an", "-vf",
        "fps=25,scale=384:384:force_original_aspect_ratio=decrease,pad=384:384:(ow-iw)/2:(oh-ih)/2",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], timeout=90)
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 384, 384, 3)
    return crop_rgb_frames(frames)


def crop_rgb_frames(frames):
    if len(frames) < 4:
        raise ValueError("Klip çok kısa.")
    indices, rects = [], []
    with mp.solutions.face_detection.FaceDetection(model_selection=1) as detector:
        for i in range(0, len(frames), 3):
            hits = detector.process(frames[i]).detections or []
            if len(hits) != 1:
                continue
            b = hits[0].location_data.relative_bounding_box
            x, y = b.xmin + b.width / 2, b.ymin + b.height / 2
            s = max(b.width, b.height) / 2
            indices.append(i)
            rects.append(np.array([x, y, s]) * 384)
        if not indices:
            raise ValueError("Tek yüz bulunamadı.")
    if len(indices) < (len(frames) + 2) // 3 * .5:
        raise ValueError("Yüz görünürlüğü yetersiz.")
    x, y, s = map(float, np.median(rects, axis=0))
    left, top, right, bottom = map(round, (x-1.4*s, y-s, x+1.4*s, y+1.8*s))
    corners = np.float32([[left, top], [right, top], [left,bottom]])
    affine = cv2.getAffineTransform(corners, np.float32([[0,0], [160,0], [0,160]]))
    crops = [cv2.warpAffine(frame, affine, (160,160), borderValue=(110,110,110))[32:128,32:128]
             for frame in frames]
    return torch.from_numpy(np.stack(crops)).permute(3,0,1,2)[None].float().div_(255)


def read_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    return {k.removeprefix("module."): value for k, value in state.items()}


def preload(rows, weights, device):
    visual = models.build_visual_encoder().to(device).eval()
    source = read_state(weights)
    visual.load_state_dict({k.removeprefix("face_encoder."): v for k,v in source.items()
                            if k.startswith("face_encoder.")})
    del source
    retained = {}
    for split, items in rows.items():
        retained[split] = []
        for row in items:
            path = PROJECT / row["dosya"]
            with path.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError(f"Kaynak değişti: {path}")
            try:
                cropped = face_crops(path, row["aralik_ms"])
                with torch.no_grad():
                    feature = visual(cropped.to(device)).float().cpu()
            except ValueError as error:
                print(row["klip"], row["birim"], str(error), flush=True)
                retained[split].append((row, None))
            else:
                retained[split].append((row, feature))
        print(f"{split}: {sum(vector is not None for _, vector in retained[split])}/{len(items)} görsel temsil",flush=True)
    return retained


def causal(ids):
    return torch.ones((1, ids.shape[-1], ids.shape[-1]), device=ids.device,
                      dtype=torch.bool).tril()


def fit_decoder(model, data, val, tokenizer, device, epochs):
    selected = ("decoder.layers.11.src_attn.", "decoder.norm.", "generator.proj.bias")
    trainable = [param for name,param in model.named_parameters()
                 if param.requires_grad_(name.startswith(selected)).requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=2e-4)
    prefixes = tokenizer.encode("<|startoftranscript|><|tr|><|transcribe|><|notimestamps|>")
    torch.manual_seed(20261220)
    def loss_of(item):
        row, feature = item
        y = torch.tensor([prefixes + tokenizer.encode(" " + row["text"] + "<|endoftext|>")],
                         dtype=torch.long, device=device)
        tm = causal(y[:, :-1])
        x = feature.to(device)
        sm = torch.ones((1,1,x.shape[1]), dtype=torch.bool, device=device)
        logits = model(x,y[:,:-1],sm,tm)
        return torch.nn.functional.cross_entropy(logits[len(prefixes)-1:], y[0,len(prefixes):])
    best = None
    best_loss = float("inf")
    for epoch in range(epochs):
        model.train()
        losses = []
        for i in torch.randperm(len(data)).tolist():
            optimizer.zero_grad(set_to_none=True)
            loss = loss_of(data[i])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            validation = sum(float(loss_of(item)) for item in val) / len(val)
        print(f"Tur {epoch+1} eğitim kaybı {np.mean(losses):.3f} doğrulama kaybı {validation:.3f}",flush=True)
        if validation < best_loss:
            best_loss = validation
            best = {name: param.detach().cpu().clone() for name,param in model.named_parameters()
                    if param.requires_grad}
    if best is None:
        raise ValueError("Doğrulama kaybı sonlu değil.")
    model.load_state_dict(best, strict=False)
    return best


@torch.no_grad()
def decode(model, feature, tokenizer, device, limit=20):
    if feature is None:
        return ""
    x = feature.to(device)
    mask = torch.ones((1,1,x.shape[1]), dtype=torch.bool, device=device)
    memory, mask = model.encode(x,mask)
    prefix = tokenizer.encode("<|startoftranscript|><|tr|><|transcribe|><|notimestamps|>")
    ids = list(prefix)
    for _ in range(limit):
        y = torch.tensor([ids], device=device)
        idx = int(model.decode(memory,mask,y,causal(y))[-1].argmax())
        if idx == tokenizer.eot:
            break
        ids.append(idx)
    return tokenizer.decode(ids[len(prefix):]).strip()


def external_captions():
    directory = PROJECT / "veri/multivsr/acik_dogrulama"
    video, subtitles = directory / "Wikitongues_TR.webm", directory / "Wikitongues_TR.srt"
    if not video.is_file() or not subtitles.is_file():
        return []
    def milliseconds(stamp):
        h, m, s, fraction = [int(part) for part in re.split("[:,]", stamp)]
        return ((h * 60 + m) * 60 + s) * 1000 + fraction
    with video.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    rows = []
    for block in re.split(r"\n[ \t]*\n", subtitles.read_text(encoding="utf-8-sig").strip()):
        lines = block.splitlines()
        if len(lines) < 3 or " --> " not in lines[1]:
            continue
        start, end = map(milliseconds, lines[1].split(" --> "))
        text = " ".join(lines[2:])
        rows.append(dict(klip=f"acik_{lines[0]}", dosya=str(video.relative_to(PROJECT)),
                         aralik_ms=[start, end], text=text, sha256=digest, birim="cumle"))
        if len(rows) == 5:
            break
    return rows


def errors(reference, transcript):
    reference, transcript = normalize(reference).split(), normalize(transcript).split()
    previous = list(range(len(transcript) + 1))
    for i, a in enumerate(reference, 1):
        current = [i]
        for j, b in enumerate(transcript, 1):
            current.append(min(current[j-1] + 1, previous[j] + 1, previous[j-1] + (a != b)))
        previous = current
    return previous[-1], len(reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints",type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--hazir-ozellikler", type=Path)
    parser.add_argument("--envanter",action="store_true")
    args=parser.parse_args()
    rows=prepare()
    if args.envanter:
        return
    if args.checkpoints is None or args.epochs < 1:
        parser.error("Model dizini ve pozitif tur sayısı gerekli.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    if args.hazir_ozellikler:
        features = torch.load(args.hazir_ozellikler, weights_only=True, map_location="cpu")
        for split in ("egitim", "dogrulama"):
            assert [row for row, _ in features[split]] == rows[split]
    else:
        features = preload({k: rows[k] for k in ("egitim","dogrulama")},args.checkpoints/"feature_extractor.pth",device)
    model=models.build_model()
    model.load_state_dict(read_state(args.checkpoints/"model.pth"))
    model.to(device).eval()
    tokenizer=get_tokenizer(language="tr",task="transcribe")
    valid = {k: [item for item in value if item[1] is not None] for k,value in features.items()}
    if not valid["egitim"] or not valid["dogrulama"]:
        raise ValueError("Eğitim veya doğrulama için görsel özellik bulunamadı.")
    adaptation=fit_decoder(model,valid["egitim"],valid["dogrulama"],tokenizer,device,args.epochs)
    torch.save(adaptation, OUTPUT/"turkce_pilot_adapter.pt")
    del model
    torch.cuda.empty_cache()
    held = preload({"test":rows["test"], "acik":external_captions()},
                   args.checkpoints/"feature_extractor.pth",device)
    test = held["test"] + held["acik"]
    model=models.build_model()
    model.load_state_dict(read_state(args.checkpoints/"model.pth"))
    model.to(device).eval()
    comparison=[]
    for row,feature in test:
        comparison.append({**row,"gorsel_islenebilir": feature is not None,
                           "resmi_model":decode(model,feature,tokenizer,device)})
    model.load_state_dict(adaptation,strict=False)
    for (row,feature), result in zip(test,comparison,strict=True):
        result["uyarlanmis_model"]=decode(model,feature,tokenizer,device)
        print(row["klip"],row["text"],result["resmi_model"],result["uyarlanmis_model"],flush=True)
    metric = {}
    words = [row for row in comparison if row["birim"] == "sozcuk"]
    sentences = [row for row in comparison if row["birim"] == "cumle"]
    for key in ("whisper_susturulmus","resmi_model","uyarlanmis_model"):
        metric[key] = sum(row["text"] in normalize(row[key]).split() for row in words)
    for key in ("resmi_model","uyarlanmis_model"):
        word_errors = [errors(r["text"],r[key]) for r in sentences]
        if word_errors:
            metric["acik_wer_" + key] = sum(a for a, _ in word_errors) / sum(b for _, b in word_errors)
    save_json(OUTPUT/"susturma_pilotu.json",{"test_sozcuk_sayisi":len(words),"acik_cumle_sayisi":len(sentences),
                "icerik_eslesmesi":metric,"klipler":comparison,"egitim_turlari":args.epochs})
    print(metric,flush=True)


if __name__=="__main__":
    main()

