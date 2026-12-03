ASCII Video Generator
----------------------
A Python terminal renderer that converts green-screen videos into true-color ANSI ASCII art revealed row-by-row behind falling Matrix rain, complete with edge sharpening, adjustable character scaling, and motion-reactive glitch effects.

Stepwise Explanation of the Code
--------------------------------
Step 1: Setup & Character Ramps

Terminal ANSI Initialization: On Windows (os.name == "nt"), os.system("") enables ANSI escape sequence support so true-color text renders properly.

Character Arrays:

RAIN_CHARS defines the symbols used for the falling background code (0123456789@#$%&*+=-/\|<>).

SUBJECT_RAMP defines the luminance-to-character gradient ( .:-=+*#%@), ordered from lightest/thinnest ( ) to darkest/densest (@).

Step 2: Parallax Matrix Rain (MatrixRain)

__init__: Initializes column states across the terminal grid—determining which columns are active, their starting vertical offsets (y), depth layers (0.45 to 1.0), falling speeds, and trail lengths.

Advances each stream downward by its speed and randomly flips 7% of characters for a live digital shimmer.

Resets streams that scroll past the bottom edge back to the top with randomized speed and depth.

Computes trail brightness based on distance behind the stream head—coloring the tip bright white-green ([220, 255, 225]) and fading the tail into deeper green.

Step 3: Green-Screen Keying & Auto-Cropping (get_green_mask, compute_subject_crop_box)
-
get_green_mask: Converts each frame from BGR to HSV color space, masks out pixels within the green hue range (60 ± green_tolerance), cleans up edge noise via morphological opening, and optionally closes interior holes using contour filling.

compute_subject_crop_box: Samples up to 25 evenly spaced frames across the video to find the bounding box where the foreground subject moves, adding padding so the subject stays centered without wasted green-screen margins.

Step 4: Frame Processing & Sharpening (sharpen_image, process_frame_reel)
-
Aspect-Ratio Resizing: Scales the cropped frame to fit the terminal grid while applying a 0.5 vertical factor (compensating for terminal characters being roughly twice as tall as they are wide).

Edge Sharpening: Applies a light Gaussian unsharp mask (sharpen_image) so facial and body contours remain crisp at low character resolutions.

Color & Character Mapping: Boosts brightness and contrast, quantizes RGB values for cleaner ANSI output, combines grayscale brightness with Laplacian edge detection, and maps each pixel to SUBJECT_RAMP.

Step 5: Terminal Sizing & Motion Glitch (fit_reel_to_terminal, apply_glitch_effect)
-
fit_reel_to_terminal: Reads the active terminal dimensions and scales the character grid by 1 / char_scale (values > 1.0 make characters appear larger; values < 1.0 pack higher detail).

apply_glitch_effect: Shifts random horizontal bands left or right with red/blue channel offsets whenever sudden movement occurs.

Step 6: Real-Time Reveal & Render Loop (play_matrix_reel_reveal)
-
Frame Timing: Synchronizes video playback to wall-clock elapsed time (time.perf_counter()), skipping or sleeping frames as needed to maintain target FPS.

Rain Reveal Transition: During the first reveal_seconds, tracks a falling frontier tied to rain.y so the subject is uncovered row-by-row behind the rain.

Compositing & Glitching: Blends foreground subject characters over the background rain, checks frame-to-frame motion energy (cv2.absdiff), and triggers apply_glitch_effect on high-motion spikes.

ANSI Rendering: Builds each row using 24-bit ANSI true-color codes (\033[1;38;2;R;G;Bm), moves the cursor home (\033[H), and flushes the frame smoothly until playback finishes or Ctrl+C is pressed.

Requirements & Quick Start
---------------------------
Install dependencies:

>>pip install opencv-python numpy


Run the script with your video file (default Gangam.mp4):

>>python intro_#.py


Press Ctrl+C at any time to stop playback and restore the terminal cursor.
