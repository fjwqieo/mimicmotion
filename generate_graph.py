import matplotlib.pyplot as plt
import numpy as np
import os

# Set style
plt.style.use('default')
fig, ax = plt.subplots(figsize=(12, 7))

# Data simulation: Person walking towards camera
frames = np.arange(0, 100)
# Original bounding box height grows from 100 to 400
original_bbox_height = np.linspace(100, 400, 100)

# Reference Image Person Height
ref_image_height = 300

# 1. Baseline: Uses Frame 0 as reference
baseline_ref_height = original_bbox_height[0] # 100
baseline_scale_factor = ref_image_height / baseline_ref_height # 300 / 100 = 3.0
baseline_rendered_height = original_bbox_height * baseline_scale_factor

# 2. Ours (Median BBox): Uses Median frame as reference
median_ref_height = np.median(original_bbox_height) # 250
median_scale_factor = ref_image_height / median_ref_height # 300 / 250 = 1.2
ours_rendered_height = original_bbox_height * median_scale_factor

# Plotting
ax.plot(frames, baseline_rendered_height, color='#e74c3c', linewidth=3, label=f'Baseline (Scale x{baseline_scale_factor:.1f}) -> Scale Explosion')
ax.plot(frames, ours_rendered_height, color='#2ecc71', linewidth=3, label=f'Ours: Median (Scale x{median_scale_factor:.1f}) -> Stable Scale')
ax.plot(frames, original_bbox_height, color='#34495e', linestyle='--', linewidth=2, label='Original Video BBox Height (Walking closer)')

# Annotations
ax.axhline(y=ref_image_height, color='gray', linestyle=':', alpha=0.7)
ax.text(2, ref_image_height + 20, 'Target Reference Height', color='gray', fontsize=12)

# Max Screen height limit (conceptual)
ax.axhline(y=768, color='#c0392b', linestyle='-.', alpha=0.5)
ax.text(2, 788, 'Screen Height Limit (Out of Bounds)', color='#c0392b', fontsize=12)

# Styling
ax.set_title('Prevention of Scale Explosion via Median BBox Alignment', fontsize=18, fontweight='bold', pad=20)
ax.set_xlabel('Video Frames', fontsize=14)
ax.set_ylabel('Rendered Person Height (Pixels)', fontsize=14)
ax.legend(fontsize=12, loc='upper left')
ax.grid(True, alpha=0.3)

# Fill between to show explosion
ax.fill_between(frames, baseline_rendered_height, 768, where=(baseline_rendered_height > 768), color='#e74c3c', alpha=0.1)

plt.tight_layout()
save_path = '/home/hss9103/.gemini/antigravity/brain/b09a67d1-17b6-4444-8780-9c1e6297212f/scale_comparison_graph.png'
plt.savefig(save_path, dpi=300)
print(f"Graph saved to {save_path}")
