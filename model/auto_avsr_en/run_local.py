import argparse
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg
import torch

from pipelines.pipeline import InferencePipeline


CONFIGS = {
    'asr': 'LRS3_A_WER1.0.ini',
    'vsr': 'LRS3_V_WER19.1.ini',
    'avsr': 'LRS3_AV_WER0.9.ini',
}


def main():
    parser = argparse.ArgumentParser(description='Run Auto-AVSR locally on an English clip.')
    parser.add_argument('video', type=Path)
    parser.add_argument('--mode', choices=[*CONFIGS, 'all'], default='avsr')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    source = args.video.resolve()
    if not source.is_file() or not source.stat().st_size:
        parser.error(f'Video file is missing or empty: {source}')

    model_root = Path(__file__).resolve().parent
    device = 'cuda:0' if torch.cuda.is_available() and not args.cpu else 'cpu'
    print(f'Device: {device}', flush=True)
    modes = list(CONFIGS) if args.mode == 'all' else [args.mode]
    with tempfile.TemporaryDirectory(prefix='autoavsr-') as directory:
        clip = Path(directory) / 'clip.mp4'
        audio = ['-an'] if args.mode == 'vsr' else ['-map', '0:a:0', '-c:a', 'aac', '-ar', '16000', '-ac', '1']
        video = ['-map', '0:v:0', '-vf', 'fps=25', '-c:v', 'libx264', '-pix_fmt', 'yuv420p']
        if args.mode == 'asr':
            video = ['-vn']
        command = [imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-v', 'error', '-i', str(source)]
        result = subprocess.run([*command, *video, *audio, str(clip)], capture_output=True, text=True)
        if result.returncode:
            parser.error(f'Video preparation failed: {result.stderr.strip()}')

        for mode in modes:
            print(f'Running {mode.upper()}...', flush=True)
            pipeline = InferencePipeline(
                model_root / 'configs' / CONFIGS[mode], detector='mediapipe',
                face_track=mode != 'asr', device=device,
            )
            print(f'{mode.upper()}: {pipeline(str(clip))}', flush=True)
            del pipeline
            if device.startswith('cuda'):
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
