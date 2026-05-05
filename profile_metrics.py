import sys
import time
import torch
import gc
from omegaconf import OmegaConf

sys.path.append('/home/hss9103/MimicMotion')
from inference import create_pipeline, preprocess
from torchvision.transforms.functional import to_pil_image

def test_pipeline(pipeline, image_pixels, pose_pixels, device, task_config, chunk_size):
    image_pixels = [to_pil_image(img.to(torch.uint8)) for img in (image_pixels + 1.0) * 127.5]
    generator = torch.Generator(device=device)
    generator.manual_seed(task_config.seed)
    
    start_time = time.time()
    try:
        frames = pipeline(
            image_pixels, image_pose=pose_pixels, num_frames=pose_pixels.size(0),
            tile_size=task_config.num_frames, tile_overlap=task_config.frames_overlap,
            height=pose_pixels.shape[-2], width=pose_pixels.shape[-1], fps=7,
            noise_aug_strength=task_config.noise_aug_strength, num_inference_steps=task_config.num_inference_steps,
            generator=generator, min_guidance_scale=task_config.guidance_scale, 
            max_guidance_scale=task_config.guidance_scale, decode_chunk_size=chunk_size, output_type="pt", device=device
        ).frames.cpu()
        
        end_time = time.time()
        max_vram = torch.cuda.max_memory_allocated() / (1024**3)
        fps = pose_pixels.size(0) / (end_time - start_time)
        return max_vram, fps, True
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            max_vram = torch.cuda.max_memory_allocated() / (1024**3)
            return max_vram, 0.0, False
        else:
            raise e

def main():
    device = torch.device('cuda')
    infer_config = OmegaConf.load('test_profile.yaml')
    task = infer_config.test_case[0]
    
    print("Loading pipeline...")
    pipeline = create_pipeline(infer_config, device)
    
    print("Preprocessing...")
    pose_pixels, image_pixels = preprocess(
        task.ref_video_path, task.ref_image_path, 
        resolution=task.resolution, sample_stride=task.sample_stride
    )
    
    results = {}
    
    print("\n--- Condition A: Original (chunk_size=8) ---")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    vram, fps, success = test_pipeline(pipeline, image_pixels, pose_pixels, device, task, 8)
    if success:
        print(f"Success! VRAM: {vram:.2f} GB, FPS: {fps:.3f}")
        results['A'] = (vram, fps)
    else:
        print(f"OOM Error! Peak VRAM before crash: {vram:.2f} GB")
        results['A'] = (vram, "OOM")
        
    print("\n--- Condition B: Optimized (chunk_size=2) ---")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    vram, fps, success = test_pipeline(pipeline, image_pixels, pose_pixels, device, task, 2)
    if success:
        print(f"Success! VRAM: {vram:.2f} GB, FPS: {fps:.3f}")
        results['B'] = (vram, fps)
    else:
        print(f"OOM Error! Peak VRAM before crash: {vram:.2f} GB")
        results['B'] = (vram, "OOM")

    print("\n=== Profiling Summary ===")
    print(f"Original (Chunk=8): Peak VRAM {results['A'][0]:.2f} GB | FPS: {results['A'][1]}")
    print(f"Optimized (Chunk=2): Peak VRAM {results['B'][0]:.2f} GB | FPS: {results['B'][1]}")

if __name__ == "__main__":
    main()
