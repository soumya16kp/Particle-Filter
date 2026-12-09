import cv2
import os
import re

# 1. Configure paths and FPS
frames_folder = r"D:\Codes\Data_Set\MOT17\MOT17\train\MOT17-13-DPM\img1"
output_video = r"train16.mp4"
fps = 30

# 2. Natural sort (e.g., frame2 comes before frame10 regardless of extension)
def natural_key(filename):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", filename)]

valid_exts = (".bmp", ".jpg", ".jpeg")
images = sorted(
    [
        os.path.join(frames_folder, f)
        for f in os.listdir(frames_folder)
        if f.lower().endswith(valid_exts) and os.path.isfile(os.path.join(frames_folder, f))
    ],
    key=lambda p: natural_key(os.path.basename(p)),
)

if not images:
    raise FileNotFoundError(f"No .bmp or .jpg files found in {frames_folder}")

# 3. Get resolution from the first frame
first_frame = cv2.imread(images[0])
height, width, _ = first_frame.shape

# 4. Write all frames to MP4
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

for idx, img_path in enumerate(images, start=1):
    frame = cv2.imread(img_path)
    if frame is None:
        print(f"Skipping unreadable frame: {img_path}")
        continue
    if (frame.shape[1], frame.shape[0]) != (width, height):
        frame = cv2.resize(frame, (width, height))
    writer.write(frame)
    if idx % 200 == 0:
        print(f"Processed {idx}/{len(images)} frames...")

writer.release()
print(f"Done! Saved at: {os.path.abspath(output_video)} ({len(images)} frames @ {fps} FPS)")