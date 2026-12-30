
"""Loopback demo for the local audio-visual speech project."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlsplit

import imageio_ffmpeg


MAX_UPLOAD = 100 * 1024 * 1024
UPLOAD_EXTENSIONS = {"video/webm": ".webm", "video/quicktime": ".mov"}
BUSY = threading.Lock()
EN_MODES = {"en-asr": "asr", "en-vsr": "vsr", "en-avsr": "avsr", "en-all": "all"}
ASSETS = {"/": ("index.html", "text/html"), "/demo.css": ("demo.css", "text/css"),
          "/demo.js": ("demo.js", "text/javascript")}


def execute(command, failure):
    try:
        result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", timeout=240)
    except subprocess.TimeoutExpired as error:
        raise ValueError("Bu klip zaman sınırı içinde işlenemedi. Daha kısa bir klip dene.") from error
    if result.returncode:
        print(result.stderr[-3000:], file=sys.stderr, flush=True)
        raise ValueError(failure)
    return result.stdout


class Models:
    def __init__(self, project, whisper_root):
        self.project = project
        self.english = project / "model/auto_avsr_en"
        self.adapter = project / "model/turkce/demo_adapter.py"
        self.whisper = whisper_root / "whisper/Release/whisper-cli.exe"
        self.weights = whisper_root / "ggml-small-q5_1.bin"
        self.examples = {}
        self.add("en-audio", "İngilizce kısa klip", "en", self.english / "ornekler/sample-avsr.mp4")
        self.add("en-silent", "İngilizce sessiz klip", "en", self.english / "ornekler/sample-visual.mp4")
        study = project / "veri/turkce/turetilmis/hafta_2_susturma"
        report = study / "asr_karsilastirma.json"
        if report.is_file():
            clips = json.loads(report.read_text(encoding="utf-8"))["sonuclar"]
            preferred = ("S04_masa_01", "S04_kasa_01", "S04_kalem_01")
            for row in clips:
                if row["klip_id"] in preferred:
                    code, word = row["klip_id"], row["hedef"]
                    times = row["aralik_ms"]
                    self.add(code, f"{word.capitalize()} · özgün", "tr", project / row["orijinal"],
                             times=times, pair=study / row["kopya"])
                    self.add(code + "-mute", f"{word.capitalize()} · susturulmuş", "tr", study / row["kopya"],
                             times=times)

        test = project / "raporlar/S08_Son_Test_Sonuclari.json"
        if test.is_file():
            for row in json.loads(test.read_text(encoding="utf-8"))["klipler"]:
                self.add(row["klip"], f'{row["klip"]} · son test', "tr",
                         project / row["dosya"], times=row["aralik_ms"])

        masked = project / "veri/multivsr/pilot_test/s08/manifest.json"
        if masked.is_file():
            cases = {row["klip"]: row for row in json.loads(masked.read_text(encoding="utf-8"))}
            for code in ("S08_01", "S08_02", "S08_03", "S08_07", "S08_09", "S08_11", "S08_05"):
                if code in cases:
                    row = cases[code]
                    self.add(f"multivsr-{code}", f"{code} · susturulmuş", "tr",
                             project / row["dosya"], times=row["aralik_ms"])

        self.add("multivsr-S01_kalem_02", "S01_kalem_02 · sesi açık", "tr",
                 project / "veri/turkce/ham/S01/S01_kalem_02.mp4", times=[1900, 2680])

    def add(self, key, label, language, path, times=None, pair=None):
        if path.is_file():
            self.examples[key] = {"etiket": label, "dil": language, "yol": path, "aralik": times,
                                  "es": pair if pair and pair.is_file() else None}

    def multivsr_ready(self):
        base = self.project / "model/multivsr"
        artifacts = [base / "cikarim.py", base / "weights/model.pth", base / "weights/feature_extractor.pth",
                     self.project / "raporlar/multivsr/turkce_genisletilmis_adapter.pt",
                     self.project / "raporlar/multivsr/turkce_kelime_dogrulayici.pt",
                     self.project / "raporlar/multivsr/genisletilmis_susturma_testi.json"]
        return all(path.is_file() for path in artifacts)

    def configuration(self):
        return {"ingilizce": (self.english / "run_local.py").is_file(),
                "en_fazla_bayt": MAX_UPLOAD,
                "multivsr": self.multivsr_ready(),
                "turkce_ses": self.whisper.is_file() and self.weights.is_file(),
                "turkce_zamanlama": self.whisper.is_file() and self.weights.is_file()
                and self.adapter.with_name("visual_activity.py").is_file(),
                "turkce_gorsel": self.adapter.is_file(),
                "turkce_birlesim": self.adapter.is_file() and self.whisper.is_file() and self.weights.is_file()
                and (self.project / "raporlar/S08_Sabit_Gorsel_Baslik.npz").is_file(),
                "ornekler": [{"id": key, "etiket": value["etiket"], "dil": value["dil"],
                              "aralik": value["aralik"], "karsilastirma": value["es"] is not None}
                             for key, value in self.examples.items()]}

    def prepare_audio(self, video, folder, name):
        if not self.whisper.is_file() or not self.weights.is_file():
            raise ValueError("Türkçe ses modeli bulunamadı. Başlatıcıdaki WhisperRoot yolunu kontrol et.")
        prefix = folder / name
        wav = prefix.with_suffix(".wav")
        execute([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-y", "-i", str(video),
                 "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)],
                "Klipten ses okunamadı. Ses akışı olan bir video seç.")
        return prefix

    def decode_audio(self, prefix):
        wav = prefix.with_suffix(".wav")
        execute([str(self.whisper), "-m", str(self.weights), "-l", "tr", "-ng", "-t", "4",
                 "-f", str(wav), "-oj", "-of", str(prefix)], "Türkçe ses tanıma çalıştırılamadı.")
        data = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
        return " ".join(row["text"].strip() for row in data["transcription"])

    def turkish_audio(self, video, folder, name):
        return self.decode_audio(self.prepare_audio(video, folder, name))

    def guided_transcript(self, video, folder):
        from importlib.util import module_from_spec, spec_from_file_location

        spec = spec_from_file_location("visual_activity", self.adapter.with_name("visual_activity.py"))
        if spec is None or spec.loader is None:
            raise ValueError("Dudak hareketi analizi bulunamadı.")
        analysis = module_from_spec(spec)
        spec.loader.exec_module(analysis)
        prefix = self.prepare_audio(video, folder, "dudak_destekli")
        wav = prefix.with_suffix(".wav")
        span, note = analysis.find_trim(video, wav)
        if span:
            analysis.apply_trim(wav, span)
        return "CPU", {"Türkçe döküm": self.decode_audio(prefix), "Zamanlama": note}

    def mute(self, video, folder, sound, start, end):
        """Görüntüye dokunmadan sesi tamamen ya da yalnız seçili aralıkta sıfırlar."""
        volume = "volume=0"
        if sound == "aralik":
            try:
                first, last = int(start), int(end)
            except (TypeError, ValueError) as error:
                raise ValueError("Aralığı susturmak için başlangıç ve bitişi gir.") from error
            volume += f":enable='between(t,{first / 1000},{last / 1000})'"
        kayit = self.project / "demo_ciktilari"
        kayit.mkdir(exist_ok=True)
        out = kayit / f"{time.strftime('%Y%m%d_%H%M%S')}_{'aralik_sessiz' if sound == 'aralik' else 'tamamen_sessiz'}.mp4"
        execute([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-y", "-i", str(video),
                 "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "copy", "-af", "asetnsamples=n=128," + volume, "-c:a", "aac", str(out)],
                "Videonun sesi kapatılamadı.")
        return out

    def peak(self, video, sound, start, end):
        """Dosyadaki en yüksek ses düzeyi (dB); aralık seçiliyse kenarlardan 50 ms içeride ölçülür."""
        window = []
        if sound == "aralik":
            window = ["-ss", str((int(start) + 50) / 1000), "-t", str(max(int(end) - int(start) - 100, 50) / 1000)]
        report = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", *window,
                                 "-i", str(video), "-vn", "-af", "volumedetect", "-f", "null", "-"],
                                capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
        found = re.search(r"max_volume: (-?[\d.]+) dB", report)
        return found[1] + " dB" if found else "ses izi yok"

    def predict(self, mode, video, folder, other, start, end, model="ikisi", sound="acik"):
        if mode == "tr-multivsr":
            if model not in ("ikisi", "ses", "goruntu") or sound not in ("acik", "aralik", "kapali"):
                raise ValueError("Geçersiz model ya da ses seçimi.")
            if model != "ses" and not self.multivsr_ready():
                raise ValueError("Türkçe MultiVSR ağırlıkları ve eşik dosyaları hazır değil.")
            if video.suffix == ".webm":
                # Tarayıcı kayıtlarında süre bilgisi yok; MP4'e çevirince okunabiliyor.
                converted = folder / "girdi_donusturulmus.mp4"
                execute([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-y", "-i", str(video),
                         "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-r", "25", "-c:v", "libx264",
                         "-pix_fmt", "yuv420p", "-c:a", "aac", str(converted)],
                        "Kayıt MP4 biçimine dönüştürülemedi.")
                video = converted
            proof = {}
            if sound != "acik":
                before = self.peak(video, sound, start, end)
                video = self.mute(video, folder, sound, start, end)
                where = "seçili aralıkta" if sound == "aralik" else "videonun tamamında"
                proof["Modele giden dosya"] = (f"demo_ciktilari\\{video.name}\n{where} en yüksek ses: "
                                               f"önce {before} → sonra {self.peak(video, sound, start, end)}")
            if model == "ses":
                return "CPU", {"Türkçe ses dökümü": self.turkish_audio(video, folder, "multivsr_ses"), **proof}
            entry = self.project / "model/multivsr/cikarim.py"
            command = [sys.executable, "-X", "utf8", str(entry), str(video)]
            if start is not None or end is not None:
                try:
                    first, last = int(start), int(end)
                except (TypeError, ValueError) as error:
                    raise ValueError("Başlangıç ve bitişi birlikte gir.") from error
                if first < 0 or last - first < 150:
                    raise ValueError("Görüntü aralığı en az 150 ms olmalı.")
                command.extend(["--baslangic", str(first), "--bitis", str(last)])
            payload = json.loads(execute(command, "MultiVSR görsel incelemeyi tamamlayamadı."))
            audio = None
            if model == "ikisi":
                try:
                    audio = self.turkish_audio(video, folder, "multivsr_ses")
                except ValueError:
                    audio = "Ses dökümü oluşturulamadı (videoda ses olmayabilir)."
            parts = payload["parcalar"]
            visual = "\n".join(
                f'{part["baslangic_ms"] / 1000:.2f}–{part["bitis_ms"] / 1000:.2f} sn · {part["aday"] or "Aday yok"}'
                for part in parts)
            results = {"MultiVSR görsel adayları": visual}
            if audio is not None:
                results["Türkçe ses dökümü"] = audio
            decisions = [part["karar"] for part in parts if "karar" in part]
            if decisions:
                results["Eşik sonrası hedef kararı"] = "\n".join(decisions)
            return payload["cihaz"], {**results, **proof}
        if mode == "tr-guided":
            return self.guided_transcript(video, folder)
        if mode == "tr-asr":
            return "CPU", {"Türkçe döküm": self.turkish_audio(video, folder, "transkript")}
        if mode == "tr-compare":
            if not other:
                raise ValueError("Karşılaştırma için özgün bir proje örneği seç.")
            return "CPU", {"Özgün ses": self.turkish_audio(video, folder, "ozgun"),
                           "Hedefi susturulmuş ses": self.turkish_audio(other, folder, "susturulmus")}
        if mode in ("tr-vsr", "tr-fusion"):
            if not self.adapter.is_file():
                raise ValueError("Türkçe görüntü modeli henüz eklenmedi.")
            try:
                start, end = int(start), int(end)
            except (TypeError, ValueError) as error:
                raise ValueError("Başlangıç ve bitişi milisaniye olarak gir.") from error
            if not 0 <= start < end:
                raise ValueError("Başlangıç bitişten küçük olmalı.")
            spec = importlib.util.spec_from_file_location("turkce_demo_adapter", self.adapter)
            adapter = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(adapter)
            if mode == "tr-fusion":
                transcript = self.turkish_audio(video, folder, "transkript")
                device, predictions = adapter.predict_fused(video, start, end, transcript)
            else:
                device, predictions = adapter.predict(video, start, end)
            if not isinstance(device, str) or not isinstance(predictions, dict) or not predictions:
                raise ValueError("Türkçe model bağdaştırıcısı geçerli sonuç döndürmedi.")
            if any(not isinstance(k, str) or not isinstance(v, str) for k, v in predictions.items()):
                raise ValueError("Türkçe model çıktıları metin olmalı.")
            return device, predictions
        if mode not in EN_MODES:
            raise ValueError("Geçersiz model seçimi.")
        text = execute([sys.executable, "-B", "-X", "utf8", str(self.english / "run_local.py"),
                        str(video), "--mode", EN_MODES[mode]],
                       "Auto-AVSR klibi işleyemedi. Video modlarında yüz görünmeli. Sesli modlar ses akışı ister.")
        device = "Bilinmiyor"
        predictions = {}
        labels = {"ASR": "Yalnız ses", "VSR": "Yalnız görüntü", "AVSR": "Ses ve görüntü"}
        for line in text.splitlines():
            key, _, value = line.partition(": ")
            if key == "Device":
                device = value.strip()
            elif key in labels:
                predictions[labels[key]] = value.strip()
        if not predictions:
            raise ValueError("Model çalıştı ancak okunabilir bir sonuç dönmedi.")
        return device, predictions


class Handler(BaseHTTPRequestHandler):
    def send_json(self, body, status=200):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            self.send_json({"hata": "Demo yalnızca yerel adresinden açılabilir."}, 403)
            return
        route = urlsplit(self.path)
        if route.path in ASSETS:
            name, mime = ASSETS[route.path]
            data = (Path(__file__).parent / name).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif route.path == "/api/durum":
            self.send_json(self.server.models.configuration())
        elif route.path == "/api/ses":
            # Tarayıcı ALAC sesi açamıyor; ses dalgası için örneğin sesini WAV olarak ver.
            example = self.server.models.examples.get(parse_qs(route.query).get("ornek", [""])[0])
            data = example and subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(example["yol"]),
                 "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", "pipe:1"],
                capture_output=True, timeout=60).stdout
            if not data:
                self.send_json({"hata": "Ses bulunamadı."}, 404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif route.path == "/api/video":
            key = parse_qs(route.query).get("ornek", [""])[0]
            example = self.server.models.examples.get(key)
            if not example:
                self.send_json({"hata": "Örnek bulunamadı."}, 404)
                return
            path = example["yol"]
            size = path.stat().st_size
            start, end = 0, size - 1
            range_header = self.headers.get("Range")
            if range_header:
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", range_header)
                if not match or not int(match[1]) < size or (match[2] and int(match[2]) < int(match[1])):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                start = int(match[1])
                if match[2]:
                    end = min(end, int(match[2]))
            self.send_response(206 if range_header else 200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(end - start + 1))
            if range_header:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as video:
                video.seek(start)
                remaining = end - start + 1
                try:
                    while remaining:
                        chunk = video.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                except ConnectionError:
                    pass
        else:
            self.send_json({"hata": "Sayfa bulunamadı."}, 404)

    def do_POST(self):
        route = urlsplit(self.path)
        if route.path != "/api/test":
            self.send_json({"hata": "İşlem bulunamadı."}, 404)
            return
        port = self.server.server_port
        if self.headers.get("Host") != f"127.0.0.1:{port}" or self.headers.get("Origin") not in (
                None, f"http://127.0.0.1:{port}"):
            self.send_json({"hata": "Bu demo yalnızca kendi yerel sayfasından çalıştırılabilir."}, 403)
            return
        if not BUSY.acquire(blocking=False):
            self.send_json({"hata": "Bir klip işleniyor. Sonuç geldikten sonra tekrar dene."}, 409)
            return
        try:
            self.connection.settimeout(30)
            params = parse_qs(route.query)
            mode, key = params.get("mod", [""])[0], params.get("ornek", [""])[0]
            start, end = params.get("baslangic", [None])[0], params.get("bitis", [None])[0]
            started = time.monotonic()
            with tempfile.TemporaryDirectory(prefix="avsr-demo-") as temp:
                folder = Path(temp)
                other = None
                if key:
                    example = self.server.models.examples.get(key)
                    if not example:
                        raise ValueError("Örnek bulunamadı.")
                    video = example["yol"]
                    other = example["es"]
                else:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= MAX_UPLOAD:
                        raise ValueError("1 bayt ile 100 MB arasında bir video seç.")
                    content_type = self.headers.get_content_type()
                    video = folder / ("girdi" + UPLOAD_EXTENSIONS.get(content_type, ".mp4"))
                    with video.open("wb") as staged:
                        remaining = length
                        while remaining:
                            chunk = self.rfile.read(min(remaining, 65536))
                            if not chunk:
                                raise ValueError("Video aktarımı tamamlanmadı.")
                            staged.write(chunk)
                            remaining -= len(chunk)
                device, result = self.server.models.predict(mode, video, folder, other, start, end,
                                                            params.get("model", ["ikisi"])[0],
                                                            params.get("ses", ["acik"])[0])
                elapsed = round(time.monotonic() - started, 2)
            self.send_json({"cihaz": device, "sonuclar": result, "sure": elapsed})
        except (ValueError, TimeoutError) as error:
            self.send_json({"hata": str(error)}, 422)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            print(f"Demo exception: {error}", file=sys.stderr, flush=True)
            self.send_json({"hata": "Model çalıştırılamadı. Başlatıcı penceresindeki hata kaydını kontrol et."}, 500)
        finally:
            BUSY.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proje", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--whisper-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.models = Models(args.proje.resolve(), args.whisper_root.resolve())
        print(f"Demo hazır: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
