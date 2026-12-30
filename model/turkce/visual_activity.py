"""Find quiet edges with synchronized audio and visible lip motion."""

import wave

import av
import mediapipe as mp
import numpy as np

STEP = 0.08
PAD = 0.60
MIN_VISUAL_COVERAGE = 0.80


def lip_trace(path, bins):
    known = np.zeros(bins, dtype=bool)
    movement = np.zeros(bins, dtype=bool)
    landmark_ids = (61, 291, 13, 14, 82, 87, 312, 317)
    with av.open(str(path)) as media:
        if not media.streams.video or not media.streams.audio:
            return known, movement
        video, audio = media.streams.video[0], media.streams.audio[0]
        origin = float((audio.start_time or 0) * audio.time_base)
        previous = None
        last_bin = -1
        with mp.solutions.face_mesh.FaceMesh(max_num_faces=2) as face_mesh:
            for frame in media.decode(video):
                if frame.time is None:
                    continue
                timestamp = frame.time - origin
                index = int(timestamp / STEP + 0.5)
                if timestamp < -STEP or index <= last_bin:
                    continue
                if index >= bins:
                    break
                w, h = frame.width, frame.height
                scale = min(1.0, 480 / max(w, h))
                rgb = frame.reformat(width=round(w * scale), height=round(h * scale),
                                     format="rgb24").to_ndarray()
                if frame.rotation:
                    rgb = np.ascontiguousarray(np.rot90(rgb, frame.rotation // 90))
                faces = face_mesh.process(rgb).multi_face_landmarks or []
                if len(faces) == 1:
                    landmarks = faces[0].landmark
                    coords = np.array([(landmarks[i].x * rgb.shape[1], landmarks[i].y * rgb.shape[0])
                                       for i in landmark_ids])
                    width = float(np.linalg.norm(coords[0] - coords[1]))
                    if width > 6:
                        opening = np.linalg.norm(coords[2::2] - coords[3::2], axis=1) / width
                        known[index] = True
                        if previous is not None and index == last_bin + 1:
                            movement[index] = np.max(np.abs(opening - previous)) >= 0.035
                        previous = opening
                if not known[index]:
                    previous = None
                last_bin = index
    return known, movement


def find_trim(video, wav):
    with wave.open(str(wav), "rb") as audio:
        rate = audio.getframerate()
        signal = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(np.float32)
    step = round(rate * STEP)
    n = (len(signal) + step - 1) // step
    if n < 15:
        return None, "Kayıt kısa. Tüm ses değerlendirildi."
    padded = np.pad(signal, (0, n * step - len(signal))) / 32768.0
    rms = np.sqrt(np.mean(padded.reshape(n, step) ** 2, axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-6))
    threshold = float(np.clip(np.percentile(db, 20) + 9, -55, -40))
    sound = db >= threshold
    try:
        known, lips = lip_trace(video, n)
    except (av.FFmpegError, RuntimeError, ValueError):
        return None, "Ağız görüntüsü işlenemedi. Tüm ses değerlendirildi."
    if known.mean() < MIN_VISUAL_COVERAGE:
        return None, "Görünür tek yüz kesintili. Tüm ses değerlendirildi."
    # Preserve any audible or visible activity. Trim only edges supported as quiet by both channels.
    active = np.flatnonzero(sound | lips)
    if not sound.any() or not lips.any() or not (sound & lips).any():
        return None, "Eşzamanlı ses ve dudak hareketi doğrulanamadı. Tüm ses değerlendirildi."
    pad_bins = int(np.ceil(PAD / STEP))
    first = max(0, int(active[0]) - pad_bins)
    past_last = min(n, int(active[-1]) + 1 + pad_bins)
    if first and known[:first].mean() < MIN_VISUAL_COVERAGE:
        first = 0
    if past_last < n and known[past_last:].mean() < MIN_VISUAL_COVERAGE:
        past_last = n
    if first == 0 and past_last == n:
        return None, "Ses ve dudak hareketi incelendi. Kayıt baştan sona işlendi."
    start = first * step / rate
    end = min(past_last * step, len(signal)) / rate
    return (start, end), f"Ses ve dudak hareketine göre {start:.2f}–{end:.2f} sn arası işlendi."


def apply_trim(wav, span):
    with wave.open(str(wav), "rb") as audio:
        params = audio.getparams()
        first, last = (round(t * audio.getframerate()) for t in span)
        audio.setpos(first)
        data = audio.readframes(last - first)
    with wave.open(str(wav), "wb") as audio:
        audio.setparams(params)
        audio.writeframes(data)

