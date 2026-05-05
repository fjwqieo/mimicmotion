#!/bin/bash
# =============================================
#  여기만 수정하세요
# =============================================
IMAGE="assets/images/user_ref.jpg"
VIDEO="assets/videos/yt_RNBfp8HKzqk_s0_d10.mp4"
# =============================================

cd "$(dirname "$0")"

TMP_CFG=$(mktemp /tmp/mimicmotion_XXXX.yaml)
VIDEO_STEM=$(basename "$VIDEO" .mp4)

cat > "$TMP_CFG" << EOF
base_model_path: stabilityai/stable-video-diffusion-img2vid-xt-1-1
ckpt_path: models/MimicMotion_1-1.pth

test_case:
  - ref_video_path: $VIDEO
    ref_image_path: $IMAGE
    num_frames: 72
    resolution: 768
    frames_overlap: 6
    num_inference_steps: 25
    noise_aug_strength: 0
    guidance_scale: 3.5
    sample_stride: 2
    fps: 15
    seed: 42
EOF

echo "================================================="
echo "  MimicMotion 실행"
echo "  이미지:        $IMAGE"
echo "  영상:          $VIDEO"
echo "  해상도:        768 (↑ 576에서 변경)"
echo "  guidance:      3.5 (↑ 2.0에서 변경)"
echo "================================================="

export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
python3 inference.py --inference_config "$TMP_CFG"
rm -f "$TMP_CFG"

# 가장 최근 생성된 결과물 찾기
LATEST=$(ls -t outputs/${VIDEO_STEM}_*.mp4 2>/dev/null | grep -v "_2x" | head -1)

if [ -z "$LATEST" ]; then
    echo "[오류] 결과 영상을 찾을 수 없습니다."
    exit 1
fi

echo "================================================="
echo "  [후처리] Hybrid 안면 복원 및 2x 업스케일 시작"
echo "  입력: $LATEST"
echo "  참조 이미지: $IMAGE"
echo "================================================="

HYBRID_OUT="${LATEST%.mp4}_hybrid_4k.mp4"

export PYTHONPATH="/home/hss9103/CodeFormer:$PYTHONPATH"
python3 postprocess_hybrid.py \
    --video "$LATEST" \
    --ref_image "$IMAGE" \
    --output "$HYBRID_OUT"

echo ""
echo "================================================="
echo "  완료!"
echo "  원본:       $LATEST"
echo "  최종 완성본: $HYBRID_OUT"
echo "================================================="
