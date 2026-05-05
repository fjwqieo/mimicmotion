#!/bin/bash
cd /home/hss9103/MimicMotion

echo "=========================================="
echo " Task 1: Profiling VRAM & FPS"
echo "=========================================="
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
python3 profile_metrics.py > profile_results.txt
cat profile_results.txt

echo "=========================================="
echo " Generating Base Video for Task 2"
echo "=========================================="
python3 inference.py --inference_config test_profile.yaml
LATEST=$(ls -t outputs/pose1_*.mp4 | head -1)

echo "=========================================="
echo " Task 2: Generating Post-processed Videos"
echo "=========================================="
export PYTHONPATH="/home/hss9103/CodeFormer:$PYTHONPATH"

echo "Generating Condition A (With bg_upscale -> Flickering)..."
python3 postprocess_hybrid.py --video "$LATEST" --ref_image /home/hss9103/MusePose/assets/images/user_ref.jpg --output outputs/pose1_bg_upscale.mp4 --bg_upscale

echo "Generating Condition B (Hybrid, No bg_upscale)..."
python3 postprocess_hybrid.py --video "$LATEST" --ref_image /home/hss9103/MusePose/assets/images/user_ref.jpg --output outputs/pose1_hybrid.mp4

echo "=========================================="
echo " Task 2: Evaluating Flickering (SSIM)"
echo "=========================================="
python3 /home/hss9103/evaluate_flickering.py --video outputs/pose1_bg_upscale.mp4 > ssim_results.txt
python3 /home/hss9103/evaluate_flickering.py --video outputs/pose1_hybrid.mp4 >> ssim_results.txt
cat ssim_results.txt

echo "ALL DONE!"
