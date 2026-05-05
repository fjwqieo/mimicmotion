"""
MimicMotion 출력 영상 전체를 RealESRGAN으로 업스케일하는 후처리 스크립트
사용법: python3 postprocess_upscale.py --input outputs/xxx.mp4 --output outputs/xxx_4K.mp4
"""
import argparse, os, sys, cv2, torch
import numpy as np
from tqdm import tqdm

sys.path.insert(0, '/home/hss9103/MusePose')

REALESRGAN_WEIGHT = '/home/hss9103/MusePose/weights/realesrgan/RealESRGAN_x2plus.pth'

def load_upscaler():
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                    num_block=23, num_grow_ch=32, scale=2)
    upsampler = RealESRGANer(
        scale=2,
        model_path=REALESRGAN_WEIGHT,
        model=model,
        tile=512,       # VRAM 절약용 타일 처리
        tile_pad=10,
        pre_pad=0,
        half=True,
        device=torch.device('cuda')
    )
    return upsampler

def upscale_video(input_path, output_path):
    upsampler = load_upscaler()

    cap = cv2.VideoCapture(input_path)
    fps   = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_w, out_h = w * 2, h * 2
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    tmp_path = output_path.replace('.mp4', '_tmp.mp4')
    writer = cv2.VideoWriter(tmp_path, fourcc, fps, (out_w, out_h))

    print(f"[upscale] {w}x{h} → {out_w}x{out_h} | {total}프레임 | {fps:.1f}fps")
    for _ in tqdm(range(total), desc="RealESRGAN 업스케일"):
        ret, frame = cap.read()
        if not ret:
            break
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        upscaled, _ = upsampler.enhance(img_rgb, outscale=2)
        writer.write(cv2.cvtColor(upscaled, cv2.COLOR_RGB2BGR))

    cap.release()
    writer.release()

    # 오디오 없는 영상이라 그냥 rename
    os.rename(tmp_path, output_path)
    print(f"[upscale] 완료 → {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',  required=True, help='입력 영상 경로')
    parser.add_argument('--output', default=None,  help='출력 영상 경로 (기본: 입력명_2x.mp4)')
    args = parser.parse_args()

    if args.output is None:
        base, ext = os.path.splitext(args.input)
        args.output = f"{base}_2x{ext}"

    upscale_video(args.input, args.output)
