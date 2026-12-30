"""Evaluate an adapted BGRU and a frozen Auto-AVSR visual encoder on one split."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import re
import sys
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from indir import LABELS, ROOT

SEED = 42
FRAMES = 15
MODEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL / "turkce"))
from demo_adapter import Encoder


def image_order(path):
    return [int(part) if part.isdigit() else part.casefold()
            for part in re.split(r"(\d+)", path)]


def list_clips(label, archive):
    clips = defaultdict(list)
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if "__MACOSX" in path.parts or any(part.startswith(".") for part in path.parts):
            continue
        if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            clips[str(path.parent)].append(info)
    for clip, images in sorted(clips.items()):
        if len(images) < 2:
            raise ValueError(f"Kare gruplaması doğrulanmalı: {label}/{clip}")
        images.sort(key=lambda image: image_order(image.filename))
        signature = tuple((image.CRC, image.file_size) for image in images)
        yield {"id": f"{label}/{clip}", "label": label, "frame_count": len(images),
               "files": [image.filename for image in images]}, signature


def build_manifest(archives):
    rows = []
    seen = {}
    for label, archive in archives.items():
        for row, signature in list_clips(label, archive):
            previous = seen.get(signature)
            if previous is not None:
                if previous != label:
                    raise ValueError(f"Aynı klip birden fazla etiket altında: {row['id']}")
                continue
            seen[signature] = label
            rows.append(row)
        if sum(row["label"] == label for row in rows) < 10:
            raise ValueError(f"Arşivde beklenenden az klip: {label}. Alt klasörleri inceleyin.")
    rng = random.Random(SEED)
    for label in LABELS:
        items = [row for row in rows if row["label"] == label]
        rng.shuffle(items)
        n_valid = round(0.15 * len(items))
        n_train = len(items) - 2 * n_valid
        for i, row in enumerate(items):
            row["split"] = "train" if i < n_train else "dev" if i < n_train + n_valid else "test"
    return rows


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def process_row(row, archive, encoder):
    # Keep the same 15 displayed frames for both models. Pad only the BGRU sequence.
    frames = []
    for name in row["files"][:FRAMES]:
        image = cv2.imdecode(np.frombuffer(archive.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Kare okunamadı: {name}")
        h, w = image.shape[:2]
        if max(h, w) > 640:
            scale = 640 / max(h, w)
            image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    pipeline = encoder.pipeline
    tracker = pipeline.landmarks_detector
    landmarks = tracker.detect(frames, tracker.full_range_detector)
    if not any(value is not None for value in landmarks):
        landmarks = tracker.detect(frames, tracker.short_range_detector)
    if not any(value is not None for value in landmarks):
        raise ValueError("Yüz bulunamadı.")
    try:
        mouth = pipeline.dataloader.video_process(frames, landmarks)
    except Exception as error:
        if str(error).startswith("too much bias"):
            raise ValueError(str(error)) from error
        raise
    if mouth.shape != (len(frames), 96, 96):
        raise ValueError(f"Beklenmeyen ağız kırpımı: {mouth.shape}")

    sequence = np.zeros((FRAMES, 32, 32), dtype=np.uint8)
    sequence[:len(mouth)] = [cv2.resize(frame, (32, 32), interpolation=cv2.INTER_AREA) for frame in mouth]
    video = pipeline.dataloader.video_transform(torch.from_numpy(mouth))
    with torch.inference_mode():
        vector = pipeline.model.model.encode(video.to(encoder.device)).mean(dim=0)
        vector = nn.functional.normalize(vector, dim=0).cpu().numpy()
    if not np.isfinite(vector).all() or not vector.any():
        raise ValueError("Geçerli görsel özellik çıkmadı.")
    return sequence, vector


class BGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(32 * 32, 72, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Flatten(), nn.Linear(FRAMES * 144, 64),
                                  nn.ReLU(), nn.Dropout(0.25), nn.Linear(64, len(LABELS)))

    def forward(self, sequence):
        hidden, _ = self.gru(sequence.flatten(start_dim=2))
        return self.head(hidden)


def features(rows, archives, cache):
    directories = {}
    for label, archive in archives.items():
        key = hashlib.sha256(b"berkol-v1:15:mp:96:32:lrs3-v")
        for info in archive.infolist():
            key.update(f"{info.filename}:{info.CRC}:{info.file_size};".encode())
        directories[label] = cache / key.hexdigest()[:20]
        directories[label].mkdir(parents=True, exist_ok=True)
    encoder = None
    for i, row in enumerate(rows, 1):
        name = hashlib.sha256(row["id"].encode()).hexdigest()[:24]
        saved = directories[row["label"]] / f"{name}.npz"
        failed = saved.with_suffix(".json")
        if not saved.exists() and not failed.exists():
            if encoder is None:
                encoder = Encoder(MODEL.parent)
            try:
                sequence, vector = process_row(row, archives[row["label"]], encoder)
            except (ValueError, cv2.error) as error:
                atomic_json(failed, str(error))
            else:
                with saved.with_suffix(".tmp").open("wb") as stream:
                    np.savez_compressed(stream, bgru=sequence, auto=vector)
                saved.with_suffix(".tmp").replace(saved)
        if i % 50 == 0 or i == len(rows):
            print(f"Görsel özellikler {i}/{len(rows)}", flush=True)
        if failed.exists():
            yield row, None, None, json.loads(failed.read_text(encoding="utf-8"))
        else:
            with np.load(saved, allow_pickle=False) as data:
                yield row, data["bgru"], data["auto"], None


def fit(model, x, y, splits, lr, epochs, device):
    model.to(device)
    train = splits == "train"
    dev = torch.from_numpy(splits == "dev")
    test = torch.from_numpy(splits == "test")
    for split in (train, dev, test):
        if len(y[split].unique()) != len(LABELS):
            raise ValueError("Her bölümde altı sınıftan en az bir işlenebilir klip gerekir.")
    generator = torch.Generator().manual_seed(SEED)
    batches = DataLoader(TensorDataset(x[train], y[train]), batch_size=32, shuffle=True, generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    best_loss = float("inf")
    best = None
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for inputs, labels in batches:
            optimizer.zero_grad()
            loss_fn(model(inputs.to(device)), labels.to(device)).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            valid_loss = float(loss_fn(model(x[dev].to(device)), y[dev].to(device)))
        if valid_loss < best_loss:
            best_loss = valid_loss
            best_epoch = epoch
            best = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        if epoch - best_epoch >= 3:
            break

    if best is None:
        raise ValueError("Doğrulama kaybı sonlu bir değere ulaşmadı.")
    model.load_state_dict(best)
    with torch.inference_mode():
        pred = model(x[test].to(device)).argmax(dim=1).cpu().tolist()
    return pred, best, best_epoch


def metrics(rows):
    matrix = [[0] * (len(LABELS) + 1) for _ in LABELS]
    for row in rows:
        truth = LABELS.index(row["label"])
        guess = LABELS.index(row["prediction"]) if row["prediction"] is not None else len(LABELS)
        matrix[truth][guess] += 1
    hits = sum(matrix[i][i] for i in range(len(LABELS)))
    covered = sum(sum(line[:-1]) for line in matrix)
    f1 = []
    for i, line in enumerate(matrix):
        denom = sum(line) + sum(other[i] for other in matrix)
        f1.append(2 * line[i] / denom if denom else 0)
    return {"test_count": len(rows), "covered": covered, "correct": hits,
            "accuracy_all": hits / len(rows), "accuracy_covered": hits / covered if covered else None,
            "macro_f1_all": float(np.mean(f1)), "confusion_columns": [*LABELS, "abstention"],
            "confusion_matrix": matrix}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=MODEL / "berkol" / "sonuclar")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs en az 1 olmalı")
    args.output.mkdir(parents=True, exist_ok=True)
    paths = {label: args.data / "ham" / f"{label}.zip" for label in LABELS}
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        parser.error("Eksik arşivler: " + ", ".join(missing))
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    with ExitStack() as stack:
        archives = {key: stack.enter_context(ZipFile(path)) for key, path in paths.items()}
        rows = build_manifest(archives)
        atomic_json(args.output / "bolumler.json", rows)
        cache = args.cache or args.output / "onbellek"
        items = list(features(rows, archives, cache))

    good = [item for item in items if item[3] is None]
    if not good:
        raise ValueError("Hiçbir klipten görsel özellik çıkarılamadı.")
    splits = np.asarray([row["split"] for row, _, _, _ in good])
    targets = torch.tensor([LABELS.index(row["label"]) for row, _, _, _ in good])
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    report = {"seed": SEED, "device": device, "split_unit": "clip", "speaker_disjoint_verified": False,
              "labels": LABELS, "split_counts": dict(Counter(row["split"] for row in rows)),
              "failures": {row["id"]: error for row, _, _, error in items if error is not None},
              "models": {}}
    for name in ("bgru", "auto"):
        torch.manual_seed(SEED)
        if name == "bgru":
            x = torch.from_numpy(np.stack([sequence for _, sequence, _, _ in good])).float().div_(255)
            model, lr = BGRU(), 1e-4
        else:
            x = torch.from_numpy(np.stack([vector for _, _, vector, _ in good])).float()
            model, lr = nn.Linear(x.shape[1], len(LABELS)), 1e-2
        predictions, weights, best_epoch = fit(model, x, targets, splits, lr, args.epochs, device)
        accepted = iter(predictions)
        results = [{"id": row["id"], "label": row["label"],
                    "prediction": LABELS[next(accepted)] if error is None else None}
                   for row, _, _, error in items if row["split"] == "test"]
        report["models"][name] = {"best_epoch": best_epoch, **metrics(results), "predictions": results}
        torch.save({"weights": weights, "labels": LABELS}, args.output / f"{name}.pt")
        scores = report["models"][name]
        print(f"{name}: {scores['correct']}/{scores['test_count']} | macro F1 {scores['macro_f1_all']:.3f}", flush=True)
    atomic_json(args.output / "karsilastirma.json", report)


if __name__ == "__main__":
    main()

