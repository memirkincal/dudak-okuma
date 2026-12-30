
"""Frozen English Auto-AVSR video encoder and the Turkish prototype classifier."""

from pathlib import Path
import re
import subprocess
import sys
import tempfile

import av
import cv2
import imageio_ffmpeg
import numpy as np
import torch


HERE = Path(__file__).resolve().parent
WORDS = ("masa", "kasa", "kalem")


class Encoder:
    def __init__(self, project):
        english = project / "model" / "auto_avsr_en"
        if str(english) not in sys.path:
            sys.path.insert(0, str(english))
        from pipelines.pipeline import InferencePipeline
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        config = english / "configs" / "LRS3_V_WER19.1.ini"
        self.pipeline = InferencePipeline(config, detector="mediapipe", face_track=True, device=self.device)
        self.pipeline.eval().requires_grad_(False)

    def feature(self, video, start_ms, end_ms):
        if not 0 <= start_ms < end_ms or not 120 <= end_ms - start_ms <= 5000:
            raise ValueError("Hedef aralığı 120 ms ile 5 saniye arasında olmalı.")
        try:
            with av.open(str(video)) as media:
                duration_ms = media.duration / 1000 if media.duration else None
                if not media.streams.video or (duration_ms and end_ms > duration_ms + 1):
                    raise ValueError("Hedef bitişi video süresi içinde olmalı.")
        except av.FFmpegError as error:
            raise ValueError("Video açılamadı.") from error

        with tempfile.TemporaryDirectory(prefix="turkce-vsr-") as temp:
            clip = Path(temp) / "hedef.mp4"
            command = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error",
                       "-ss", f"{start_ms / 1000:.3f}", "-i", str(video),
                       "-t", f"{(end_ms - start_ms) / 1000:.3f}", "-map", "0:v:0",
                       "-vf", "fps=25,scale=640:640:force_original_aspect_ratio=decrease:force_divisible_by=2",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)]
            try:
                result = subprocess.run(command, capture_output=True, timeout=60)
            except subprocess.TimeoutExpired as error:
                raise ValueError("Görüntü aralığı zaman sınırı içinde hazırlanamadı.") from error
            if result.returncode or not clip.is_file():
                raise ValueError("Görüntü aralığı işlenemedi.")
            try:
                landmarks = self.pipeline.process_landmarks(str(clip), None)
                frames = self.pipeline.dataloader.load_data(str(clip), landmarks)
                with torch.inference_mode():
                    embedding = self.pipeline.model.model.encode(frames.to(self.device)).mean(dim=0)
                vector = embedding.cpu().numpy()
            except (AssertionError, RuntimeError, ValueError, AttributeError, TypeError, cv2.error) as error:
                raise ValueError("Seçilen aralıkta ağız bölgesi işlenemedi.") from error
        norm = float(np.linalg.norm(vector))
        if not norm or not np.isfinite(norm):
            raise ValueError("Görüntüden geçerli özellik çıkarılamadı.")
        return vector / norm


def fit_centroids(features, labels):
    means = np.stack([features[labels == word].mean(axis=0) for word in WORDS])
    norms = np.linalg.norm(means, axis=1, keepdims=True)
    if not np.all(np.isfinite(means)) or np.any(norms == 0):
        raise ValueError("Her hedef için geçerli eğitim özelliği gerekli.")
    return means / norms


def target_words(text):
    normalized = text.translate(str.maketrans({"I": "ı", "İ": "i"})).lower()
    tokens = set(re.findall(r"[^\W\d_]+", normalized))
    return [word for word in WORDS if word in tokens]


def select_visual(embedding, centers, threshold, margin=0.0):
    similarities = centers @ embedding
    winner = int(np.argmax(similarities))
    runner_up = np.partition(similarities, -2)[-2]
    confident = similarities[winner] >= threshold and similarities[winner] - runner_up >= margin
    guess = WORDS[winner] if confident else None
    return guess, similarities


def decision_head(project):
    calibration = project / "raporlar/Cekimser_Gorsel_Baslik.npz"
    fallback = project / "raporlar/S08_Sabit_Gorsel_Baslik.npz"
    with np.load(calibration if calibration.is_file() else fallback, allow_pickle=False) as model:
        margin = float(model["margin"]) if "margin" in model else 0.0
        return model["centers"], float(model["threshold"]), margin


def predict_fused(video_path, start_ms, end_ms, transcript):
    project = HERE.parent.parent
    head = decision_head(project)
    hits = target_words(transcript)
    audio = hits[0] if len(hits) == 1 else None
    encoder = Encoder(project)
    try:
        visual, _ = select_visual(encoder.feature(video_path, start_ms, end_ms), *head)
        visual_text = visual or "Hedef yok"
    except ValueError:
        visual = None
        visual_text = "Görüntü işlenemedi"
    return encoder.device, {"Yalnız ses": audio or "Hedef yok",
                            "Yalnız görüntü": visual_text,
                            "Ses ve görüntü": audio or visual or "Hedef yok",
                            "Ses dökümü": transcript}


def predict(video_path, start_ms, end_ms):
    project = HERE.parent.parent
    encoder = Encoder(project)
    feature = encoder.feature(video_path, start_ms, end_ms)
    if (project / "raporlar/Cekimser_Gorsel_Baslik.npz").is_file():
        guess, _ = select_visual(feature, *decision_head(project))
        return encoder.device, {"Türkçe görüntü tahmini": guess or "Hedef yok"}
    with np.load(HERE / "turkce_pilot.npz", allow_pickle=False) as saved:
        centroids = saved["centroids"]
    word = WORDS[int(np.argmax(centroids @ feature))]
    return encoder.device, {"Türkçe görüntü tahmini": word}
