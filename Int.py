import os
import shutil
import sys
import time
import cv2
import numpy as np

# Enable ANSI colors in Windows terminals
if os.name == "nt":
    os.system("")

RAIN_CHARS = np.array(list("01"))
SUBJECT_RAMP = np.array(list("01"))


class MatrixRain:
    """Two-layer parallax Matrix rain for depth behind the subject."""

    def __init__(self, width, height, density=0.65):
        self.width = width
        self.height = height
        self.active = np.random.rand(width) < density
        self.y = np.random.uniform(-height, 0, size=width)
        self.depth = np.random.uniform(0.45, 1.0, size=width)
        self.speed = self.depth * np.random.uniform(0.6, 1.3, size=width)
        self.trail_len = (
            self.depth * np.random.randint(8, max(12, height // 2), size=width)
        ).astype(int)
        self.chars = np.random.choice(RAIN_CHARS, size=(height, width))

    def step(self):
        self.y += self.speed

        flip_mask = np.random.rand(self.height, self.width) < 0.07
        self.chars[flip_mask] = np.random.choice(RAIN_CHARS, size=np.count_nonzero(flip_mask))

        off_screen = (self.y - self.trail_len) > self.height
        reset_count = np.count_nonzero(off_screen)
        if reset_count:
            self.y[off_screen] = np.random.uniform(-6, 0, size=reset_count)
            self.depth[off_screen] = np.random.uniform(0.45, 1.0, size=reset_count)
            self.speed[off_screen] = self.depth[off_screen] * np.random.uniform(
                0.6, 1.3, size=reset_count
            )
            self.trail_len[off_screen] = (
                self.depth[off_screen]
                * np.random.randint(8, max(12, self.height // 2), size=reset_count)
            ).astype(int)

        rows = np.arange(self.height)[:, None]
        dist_behind_head = self.y[None, :] - rows

        brightness = np.zeros((self.height, self.width), dtype=np.float32)
        in_trail = (
            self.active[None, :]
            & (dist_behind_head >= 0)
            & (dist_behind_head <= self.trail_len[None, :])
        )
        t_len_grid = np.maximum(1, self.trail_len[None, :].repeat(self.height, axis=0))
        brightness[in_trail] = (1.0 - (dist_behind_head[in_trail] / t_len_grid[in_trail])) * (
            self.depth[None, :].repeat(self.height, axis=0)[in_trail]
        )

        rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        is_head = self.active[None, :] & (dist_behind_head >= 0) & (dist_behind_head < 1.3)
        is_body = in_trail & (~is_head)

        rgb[is_head] = [220, 255, 225]
        b_vals = brightness[is_body]
        rgb[is_body, 0] = (b_vals ** 2.2 * 25).astype(np.uint8)
        rgb[is_body, 1] = (b_vals * 230).astype(np.uint8)
        rgb[is_body, 2] = (b_vals ** 1.6 * 70).astype(np.uint8)

        quantized_rgb = (rgb >> 3) << 3
        return self.chars, quantized_rgb, brightness > 0.06


def get_green_mask(bgr_img, green_tolerance=24, fill_holes=True):
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    low_h = max(35, 60 - green_tolerance)
    high_h = min(85, 60 + green_tolerance)
    lower_green = np.array([low_h, 75, 50], dtype=np.uint8)
    upper_green = np.array([high_h, 255, 255], dtype=np.uint8)
    is_green = cv2.inRange(hsv, lower_green, upper_green) > 0
    fg_uint8 = (~is_green).astype(np.uint8) * 255

    if fill_holes:
        kernel = np.ones((3, 3), np.uint8)
        fg_uint8 = cv2.morphologyEx(fg_uint8, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(fg_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(fg_uint8)
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
        return filled > 0
    return fg_uint8 > 0


def compute_subject_crop_box(filepath, green_tolerance=24, padding_ratio=0.08):
    cap = cv2.VideoCapture(filepath)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    sample_indices = np.linspace(0, max(0, total_frames - 1), min(25, total_frames), dtype=int)

    min_x, min_y = float("inf"), float("inf")
    max_x, max_y = 0, 0
    src_w, src_h = 0, 0

    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue
        src_h, src_w = frame.shape[:2]
        fg = get_green_mask(frame, green_tolerance=green_tolerance, fill_holes=False)
        ys, xs = np.where(fg)
        if len(xs) > 0 and len(ys) > 0:
            min_x = min(min_x, int(xs.min()))
            max_x = max(max_x, int(xs.max()))
            min_y = min(min_y, int(ys.min()))
            max_y = max(max_y, int(ys.max()))

    cap.release()
    if src_w == 0 or min_x >= max_x or min_y >= max_y:
        return None

    pad_x = int((max_x - min_x) * padding_ratio)
    pad_y = int((max_y - min_y) * padding_ratio)
    return (
        max(0, min_x - pad_x),
        max(0, min_y - pad_y),
        min(src_w, max_x + pad_x),
        min(src_h, max_y + pad_y),
    )


def process_frame_reel(
    frame,
    reel_width=54,
    reel_height=48,
    crop_box=None,
    subject_scale=0.88,
    remove_green=True,
    green_tolerance=24,
    brightness_boost=40,
    contrast=1.25,
    fill_holes=True,
):
    if crop_box is not None:
        x1, y1, x2, y2 = crop_box
        frame = frame[y1:y2, x1:x2]

    src_h, src_w = frame.shape[:2]
    max_w = int(reel_width * subject_scale)
    max_h = int(reel_height * subject_scale)

    target_w = max_w
    target_h = max(1, int(target_w * (src_h / src_w) * 0.5))
    if target_h > max_h:
        target_h = max_h
        target_w = max(1, int(target_h * (src_w / src_h) * 2.0))

    resized_bgr = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

    if remove_green:
        sub_fg = get_green_mask(resized_bgr, green_tolerance, fill_holes)
    else:
        sub_fg = np.ones((target_h, target_w), dtype=bool)

    resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
    resized_gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)

    enhanced_gray = cv2.convertScaleAbs(resized_gray, alpha=contrast, beta=brightness_boost // 2)
    boosted_rgb = np.clip(
        resized_rgb.astype(np.int16) * contrast + brightness_boost, 0, 255
    ).astype(np.uint8)
    sub_rgb = (boosted_rgb >> 3) << 3

    edges = np.abs(cv2.Laplacian(enhanced_gray, cv2.CV_16S, ksize=3))
    detail_score = np.clip(enhanced_gray.astype(np.int16) + (edges // 3), 0, 255)
    ramp_idx = (detail_score * (len(SUBJECT_RAMP) - 1)) // 255
    sub_chars = SUBJECT_RAMP[ramp_idx]

    canvas_chars = np.full((reel_height, reel_width), " ", dtype="<U1")
    canvas_rgb = np.zeros((reel_height, reel_width, 3), dtype=np.uint8)
    canvas_fg = np.zeros((reel_height, reel_width), dtype=bool)

    y_off = max(0, (reel_height - target_h) // 2)
    x_off = max(0, (reel_width - target_w) // 2)

    canvas_chars[y_off : y_off + target_h, x_off : x_off + target_w] = sub_chars
    canvas_rgb[y_off : y_off + target_h, x_off : x_off + target_w] = sub_rgb
    canvas_fg[y_off : y_off + target_h, x_off : x_off + target_w] = sub_fg

    return canvas_chars, canvas_rgb, canvas_fg, enhanced_gray


def fit_reel_to_terminal(desired_height=48):
    term_cols, term_lines = shutil.get_terminal_size(fallback=(80, 50))
    max_h = min(desired_height, max(24, term_lines - 2))
    max_w = int(round(max_h * 1.125))
    if max_w > term_cols - 1:
        max_w = term_cols - 1
        max_h = int(round(max_w / 1.125))
    return max_w, max_h


def apply_glitch_effect(chars, rgb, mask, intensity=0.15):
    """Shifts random horizontal bands with cyan/magenta chromatic aberration on energetic moves."""
    h, _ = chars.shape
    num_bands = max(1, int(h * intensity * 0.25))
    for _ in range(num_bands):
        r = np.random.randint(0, h - 2)
        band_h = np.random.randint(1, 3)
        shift = np.random.choice([-2, -1, 1, 2])
        chars[r : r + band_h] = np.roll(chars[r : r + band_h], shift, axis=1)
        rgb[r : r + band_h] = np.roll(rgb[r : r + band_h], shift, axis=1)
        mask[r : r + band_h] = np.roll(mask[r : r + band_h], shift, axis=1)
        if shift > 0:
            rgb[r : r + band_h, :, 0] = np.minimum(
                255, rgb[r : r + band_h, :, 0].astype(int) + 90
            )
        else:
            rgb[r : r + band_h, :, 2] = np.minimum(
                255, rgb[r : r + band_h, :, 2].astype(int) + 90
            )
    return chars, rgb, mask


def play_matrix_reel_reveal(
    filepath,
    reel_height=48,
    subject_scale=0.88,
    auto_crop=True,
    speed=1.0,
    reveal_seconds=2.5,
    rain_density=0.65,
    remove_green=True,
    green_tolerance=24,
    brightness_boost=40,
    contrast=1.25,
    fill_holes=True,
    motion_glitch=True,
    loop=True,
):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Could not open video: {filepath}")

    reel_width, reel_height = fit_reel_to_terminal(reel_height)
    crop_box = (
        compute_subject_crop_box(filepath, green_tolerance=green_tolerance)
        if (auto_crop and remove_green)
        else None
    )

    cap = cv2.VideoCapture(filepath)
    fps = (cap.get(cv2.CAP_PROP_FPS) or 24) * speed
    rain = MatrixRain(reel_width, reel_height, density=rain_density)

    revealed_row_per_col = np.zeros(reel_width, dtype=np.float32)
    prev_gray = None

    sys.stdout.write("\033[2J\033[?25l")
    sys.stdout.flush()

    try:
        playback_start = time.perf_counter()
        current_video_frame = 0

        while True:
            elapsed_total = time.perf_counter() - playback_start
            target_frame = int(elapsed_total * fps)

            if target_frame < current_video_frame:
                time.sleep((current_video_frame / fps) - elapsed_total)
                elapsed_total = time.perf_counter() - playback_start
                target_frame = int(elapsed_total * fps)

            while current_video_frame < target_frame:
                if not cap.grab():
                    break
                current_video_frame += 1

            ret, frame = cap.read()
            if not ret:
                if loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    playback_start = time.perf_counter()
                    current_video_frame = 0
                    continue
                break
            current_video_frame += 1

            fg_chars, fg_rgb, fg_mask, curr_gray = process_frame_reel(
                frame,
                reel_width,
                reel_height,
                crop_box,
                subject_scale,
                remove_green,
                green_tolerance,
                brightness_boost,
                contrast,
                fill_holes,
            )

            rain_chars, rain_rgb, rain_mask = rain.step()

            if elapsed_total < reveal_seconds:
                progress = elapsed_total / reveal_seconds
                min_frontier = progress * (reel_height + 6)
                revealed_row_per_col = np.maximum(
                    revealed_row_per_col,
                    np.minimum(reel_height, np.maximum(min_frontier, rain.y)),
                )
                row_grid = np.arange(reel_height)[:, None]
                reveal_mask = row_grid <= revealed_row_per_col[None, :]
                active_fg = reveal_mask & fg_mask
            else:
                active_fg = fg_mask

            final_chars = np.where(active_fg, fg_chars, rain_chars)
            final_rgb = np.where(active_fg[:, :, None], fg_rgb, rain_rgb)
            visible_mask = active_fg | rain_mask

            if motion_glitch and prev_gray is not None and prev_gray.shape == curr_gray.shape:
                motion_energy = float(np.mean(cv2.absdiff(curr_gray, prev_gray)))
                if motion_energy > 28.0:
                    final_chars, final_rgb, visible_mask = apply_glitch_effect(
                        final_chars,
                        final_rgb,
                        visible_mask,
                        intensity=min(0.4, motion_energy / 80.0),
                    )
            prev_gray = curr_gray

            lines = []
            for row_chars, row_vis, row_rgb in zip(
                final_chars.tolist(),
                visible_mask.tolist(),
                final_rgb.tolist(),
            ):
                parts = []
                last_color = None
                for ch, vis, color in zip(row_chars, row_vis, row_rgb):
                    if not vis:
                        if last_color is not None:
                            parts.append("\033[0m")
                            last_color = None
                        parts.append(" ")
                    else:
                        c_tuple = (color[0], color[1], color[2])
                        if c_tuple != last_color:
                            parts.append(f"\033[1;38;2;{c_tuple[0]};{c_tuple[1]};{c_tuple[2]}m")
                            last_color = c_tuple
                        parts.append(ch)
                if last_color is not None:
                    parts.append("\033[0m")
                lines.append("".join(parts))

            sys.stdout.write("\033[H" + "\n".join(lines))
            sys.stdout.flush()

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        sys.stdout.write("\033[0m\033[?25h\n")
        sys.stdout.flush()


if __name__ == "__main__":
    VIDEO_PATH = "Gangam.mp4"

    if os.path.exists(VIDEO_PATH):
        play_matrix_reel_reveal(
            VIDEO_PATH,
            reel_height=48,
            subject_scale=0.88,
            auto_crop=True,
            speed=1.0,
            reveal_seconds=2.5,
            rain_density=0.65,
            remove_green=True,
            green_tolerance=24,
            brightness_boost=40,
            contrast=1.25,
            fill_holes=True,
            motion_glitch=True,
            loop=True,
        )
    else:
        print(f"File not found: '{VIDEO_PATH}'")