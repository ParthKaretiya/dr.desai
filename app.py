import gradio as gr
import cv2
import numpy as np
from PIL import Image
import zipfile
import os
import tempfile
import io
import time

# ═══════════════════════════════════════════════════════════════════
#   CORE IMAGE PROCESSING ENGINE (UNCHANGED)
# ═══════════════════════════════════════════════════════════════════

def detect_and_crop_circle(img_array: np.ndarray, padding: int = 12):
    """
    Detects the circular microscope field, removes the background outside the
    circle (making it transparent), and tightly crops the image to the bounding box
    of the circle. This results in a clean aspect ratio that displays perfectly
    on messaging apps like WhatsApp.
    Output: RGB PNG cropped to the circle's bounding box.
    """
    h, w = img_array.shape[:2]
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    # ── Strategy 1: Hough Circle Transform (5 attempts) ──────────
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)
    detection_attempts = [
        dict(dp=1.2, minDist=min(h,w)//2, param1=80,  param2=40,  minRadius=min(h,w)//6, maxRadius=0),
        dict(dp=1.5, minDist=min(h,w)//2, param1=60,  param2=30,  minRadius=min(h,w)//6, maxRadius=0),
        dict(dp=1.0, minDist=min(h,w)//2, param1=100, param2=50,  minRadius=min(h,w)//8, maxRadius=0),
        dict(dp=2.0, minDist=min(h,w)//3, param1=50,  param2=25,  minRadius=min(h,w)//8, maxRadius=0),
        dict(dp=1.3, minDist=min(h,w)//4, param1=70,  param2=35,  minRadius=min(h,w)//10,maxRadius=0),
    ]

    circles = None
    for params in detection_attempts:
        circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, **params)
        if circles is not None:
            break

    if circles is not None:
        circles = np.uint16(np.around(circles))
        cx_img, cy_img = w // 2, h // 2
        # Pick circle closest to image centre (the microscope field)
        best = min(circles[0], key=lambda c: (int(c[0])-cx_img)**2 + (int(c[1])-cy_img)**2)
        cx, cy, radius = int(best[0]), int(best[1]), int(best[2])
        message = "✅ Circle detected successfully (Hough Transform)"

    else:
        # ── Strategy 2: Threshold + largest contour fallback ─────
        _, thresh = cv2.threshold(blurred, 20, 255, cv2.THRESH_BINARY)
        # Remove small noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            (cx, cy), radius = cv2.minEnclosingCircle(largest)
            cx, cy, radius = int(cx), int(cy), int(radius)
            message = "⚠️ Estimated via contour fallback — please review"
        else:
            # ── Strategy 3: Assume full image is the circle ───────
            cx, cy = w // 2, h // 2
            radius = min(w, h) // 2
            message = "⚠️ Could not detect circle — used full image extent"

    # ── Apply padding (never exceed image bounds) ─────────────────
    radius_padded = min(radius + padding, min(w, h) // 2)

    # ── Build soft-edged circular alpha mask ──────────────────────
    # Use distance from circle edge for smooth anti-aliased boundary
    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - cx)**2 + (Y - cy)**2)

    # Hard mask inside circle
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[dist_from_center <= radius_padded] = 255

    # Soft feathered edge (3px smooth falloff) — looks more natural
    feather = 3
    feather_zone = (dist_from_center > radius_padded - feather) & (dist_from_center <= radius_padded + feather)
    alpha_feather = np.clip((radius_padded + feather - dist_from_center) / (2 * feather), 0, 1)
    mask = mask.astype(np.float32) / 255.0
    mask[feather_zone] = alpha_feather[feather_zone]
    mask = (mask * 255).astype(np.uint8)

    # ── Compose RGB with Black Background ─────────────────────────────
    # Multiply original pixels by the mask to make the background solid black
    mask_float = mask.astype(np.float32) / 255.0
    mask_3d = np.dstack([mask_float, mask_float, mask_float])
    
    rgb_black_bg = (img_array * mask_3d).astype(np.uint8)

    # ── Crop to tight bounding box of the circle ──────────────────
    x_min = max(0, cx - radius_padded)
    y_min = max(0, cy - radius_padded)
    x_max = min(w, cx + radius_padded)
    y_max = min(h, cy + radius_padded)

    rgb_cropped = rgb_black_bg[y_min:y_max, x_min:x_max]

    result = Image.fromarray(rgb_cropped, "RGB")
    return result, True, message


def process_images(files, padding, progress=gr.Progress(track_tqdm=False)):
    if not files:
        return [], "⚠️  No images uploaded. Please select at least one image to continue.", None

    padding = int(padding)
    cropped_images, status_lines, pil_results = [], [], []
    success_count, fail_count = 0, 0
    total = len(files)

    for idx, file_path in enumerate(files, 1):
        fname = os.path.basename(file_path)
        progress(idx / total, desc=f"Processing {fname}...")
        try:
            pil_img = Image.open(file_path).convert("RGB")
            img_array = np.array(pil_img)
            result, ok, msg = detect_and_crop_circle(img_array, padding=padding)
            pil_results.append(result)
            cropped_images.append(result)
            if ok: success_count += 1
            else:  fail_count += 1
            status_lines.append(f"  [{idx:02d}]  {fname}\n         → {msg}")
        except Exception as e:
            fail_count += 1
            status_lines.append(f"  [{idx:02d}]  {fname}\n         → ❌ Error: {str(e)}")
            
        time.sleep(0.05) # Tiny sleep to make the sleek progress bar smooth and visible

    zip_path = None
    if pil_results:
        progress(0.95, desc="Bundling ZIP file...")
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".zip")
        with zipfile.ZipFile(tmp.name, "w", zipfile.ZIP_DEFLATED) as zf:
            for i, img in enumerate(pil_results, 1):
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                zf.writestr(f"cropped_image_{i:02d}.png", buf.getvalue())
        zip_path = tmp.name

    divider = "━" * 52
    
    # Check if complete success
    if fail_count == 0:
        header = f"\n  ✅ SUCCESS REPORT  —  {len(files)} image(s) processed\n  {divider}"
    else:
        header = f"\n  ⚠️ PROCESSING REPORT  —  {len(files)} image(s) processed\n  {divider}"
        
    body = "\n\n".join(status_lines)
    summary = (
        f"\n  {divider}\n"
        f"  ✅  Success : {success_count}   |   ❌  Failed : {fail_count}   |   📦  Total : {len(files)}\n"
        f"  {divider}\n"
    )
    
    progress(1.0, desc="Complete!")
    return cropped_images, header + "\n\n" + body + "\n" + summary, zip_path


# ═══════════════════════════════════════════════════════════════════
#   PREMIUM CSS  —  SaaS MedTech Dark Theme ($99/mo aesthetic)
# ═══════════════════════════════════════════════════════════════════

CSS = """
@import url('https://fonts.googleapis.com/css2?family=SF+Pro+Display:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Root tokens ── */
:root {
    --bg-dark:       #050505;
    --bg-gradient:   radial-gradient(ellipse at top, #111116 0%, #030303 100%);
    --card-surface:  rgba(18, 18, 22, 0.65);
    --card-border:   rgba(255, 255, 255, 0.06);
    
    --text-pure:     #FFFFFF;
    --text-muted:    #A1A1AA;
    --text-dim:      #52525B;
    
    /* Vercel / Apple Pro style polished colors */
    --accent-blue:   #38BDF8;
    --accent-indigo: #818CF8;
    --glow-blue:     rgba(56, 189, 248, 0.2);
    --glow-indigo:   rgba(129, 140, 248, 0.2);
    
    --green-success: #10B981;
    
    --radius-lg:     24px;
    --radius-md:     16px;
    --radius-sm:     8px;
    
    --font-base:     'Inter', -apple-system, BlinkMacSystemFont, 'SF Pro Display', sans-serif;
    
    --shadow-depth:  0 20px 40px rgba(0,0,0,0.8), 0 1px 3px rgba(0,0,0,0.5);
    --shadow-neon:   0 0 20px var(--glow-blue), 0 0 40px var(--glow-indigo);
}

/* ── Base reset & Animations ── */
*, *::before, *::after { box-sizing: border-box; }

html, body, .gradio-container {
    font-family: var(--font-base) !important;
    background: var(--bg-dark) !important;
    background-image: var(--bg-gradient) !important;
    color: var(--text-pure) !important;
    margin: 0 !important;
    min-height: 100vh;
}

.gradio-container {
    max-width: 1000px !important;
    margin: 0 auto !important;
    padding: 60px 20px 100px !important;
}

/* ── Animated Background Vectors (CSS only) ── */
body::before {
    content: '';
    position: fixed;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: 
        radial-gradient(circle at 50% 50%, var(--glow-blue) 0%, transparent 20%),
        radial-gradient(circle at 60% 30%, var(--glow-indigo) 0%, transparent 20%);
    opacity: 0.3;
    z-index: 0;
    animation: rotateBg 40s linear infinite;
    pointer-events: none;
}
@keyframes rotateBg {
    from { transform: rotate(0deg); }
    to   { transform: rotate(360deg); }
}

/* ── Hero Header ── */
.medtech-hero {
    position: relative;
    text-align: center;
    margin-bottom: 40px;
    z-index: 10;
    animation: fadeSlideUp 0.8s cubic-bezier(0.2, 0.8, 0.2, 1) both;
}
.medtech-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--card-border);
    border-radius: 999px;
    padding: 6px 16px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    color: var(--text-muted);
    margin-bottom: 24px;
    backdrop-filter: blur(10px);
}
.medtech-badge span {
    width: 6px; height: 6px;
    background: var(--accent-blue);
    border-radius: 50%;
    box-shadow: 0 0 10px var(--accent-blue);
    animation: pulseGlow 2s infinite;
}
.medtech-title {
    font-size: clamp(2.4rem, 5vw, 3.8rem) !important;
    font-weight: 700 !important;
    line-height: 1.1 !important;
    letter-spacing: -0.03em !important;
    margin: 0 0 20px !important;
    background: linear-gradient(135deg, #FFFFFF 0%, #A1A1AA 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.medtech-title span {
    background: linear-gradient(135deg, var(--accent-blue) 0%, var(--accent-indigo) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.medtech-sub {
    font-size: clamp(0.95rem, 2vw, 1.1rem);
    color: var(--text-muted);
    max-width: 600px;
    margin: 0 auto;
    line-height: 1.6;
    font-weight: 400;
}

/* ── Instructions Step Card ── */
.steps-container {
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    margin-bottom: 40px;
    z-index: 10;
    position: relative;
    animation: fadeSlideUp 0.8s 0.1s cubic-bezier(0.2, 0.8, 0.2, 1) both;
}
.step-card {
    flex: 1;
    min-width: 200px;
    background: var(--card-surface);
    backdrop-filter: blur(24px);
    -webkit-backdrop-filter: blur(24px);
    border: 1px solid var(--card-border);
    border-radius: var(--radius-md);
    padding: 24px;
    display: flex;
    flex-direction: column;
    gap: 16px;
    transition: transform 0.3s, border-color 0.3s;
}
.step-card:hover {
    transform: translateY(-4px);
    border-color: rgba(255, 255, 255, 0.15);
}
.step-icon {
    width: 40px; height: 40px;
    border-radius: 12px;
    background: rgba(255,255,255,0.03);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.2rem;
    color: var(--accent-blue);
    border: 1px solid rgba(56, 189, 248, 0.2);
}
.step-card:nth-child(2) .step-icon { color: var(--accent-indigo); border-color: rgba(129, 140, 248, 0.2); }
.step-card:nth-child(3) .step-icon { color: #FFF; border-color: rgba(255, 255, 255, 0.1); }
.step-card:nth-child(4) .step-icon { color: var(--green-success); border-color: rgba(16, 185, 129, 0.2); }

.step-text {
    font-size: 0.9rem;
    color: var(--text-muted);
    line-height: 1.5;
}
.step-text strong { color: var(--text-pure); font-weight: 500; }

/* ── Panels (Glassmorphism) ── */
.glass-panel {
    background: var(--card-surface);
    backdrop-filter: blur(24px);
    -webkit-backdrop-filter: blur(24px);
    border: 1px solid var(--card-border);
    border-radius: var(--radius-lg);
    padding: 32px;
    margin-bottom: 24px;
    box-shadow: var(--shadow-depth);
    position: relative;
    z-index: 10;
    animation: fadeSlideUp 0.8s 0.2s cubic-bezier(0.2, 0.8, 0.2, 1) both;
    transition: box-shadow 0.3s, border-color 0.3s;
}
.glass-panel:hover {
    border-color: rgba(255, 255, 255, 0.12);
}

.panel-header {
    font-size: 0.85rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-pure);
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 12px;
}
.panel-header::after {
    content: '';
    flex: 1; height: 1px;
    background: linear-gradient(90deg, var(--card-border), transparent);
}

/* ── Upload Zone ── */
.upload-zone .wrap {
    border: 1px dashed rgba(255,255,255,0.1) !important;
    border-radius: var(--radius-md) !important;
    background: rgba(0,0,0,0.3) !important;
    transition: all 0.3s cubic-bezier(0.2, 0.8, 0.2, 1) !important;
    min-height: 200px !important;
    display: flex; justify-content: center; align-items: center;
}
.upload-zone .wrap:hover {
    border-color: var(--accent-blue) !important;
    background: rgba(56, 189, 248, 0.03) !important;
    box-shadow: inset 0 0 30px rgba(56, 189, 248, 0.05) !important;
}
.upload-zone label span { color: var(--text-pure) !important; font-weight: 500 !important; font-size: 1rem !important; }

/* ── Slider ── */
.gr-slider { margin-top: 10px; }
.gr-slider input[type=range] {
    -webkit-appearance: none;
    width: 100%; height: 6px;
    background: rgba(255,255,255,0.08);
    border-radius: 6px;
    outline: none;
}
.gr-slider input[type=range]::-webkit-slider-thumb {
    -webkit-appearance: none;
    width: 20px; height: 20px;
    border-radius: 50%;
    background: var(--text-pure);
    cursor: pointer;
    border: 2px solid #000;
    box-shadow: 0 0 10px rgba(255,255,255,0.3);
    transition: transform 0.2s, background 0.2s;
}
.gr-slider input[type=range]::-webkit-slider-thumb:hover {
    transform: scale(1.2);
    background: var(--accent-blue);
}

/* ── Buttons — ultra-high specificity to beat Svelte scoped styles ── */
/* Primary: Cyan → Indigo gradient (Process All Images) */
button.primary.btn-primary,
button.primary.btn-primary,
button.lg.primary.btn-primary,
.gradio-container button.primary.btn-primary {
    background: linear-gradient(135deg, #38BDF8 0%, #818CF8 100%) !important;
    background-image: linear-gradient(135deg, #38BDF8 0%, #818CF8 100%) !important;
    background-color: #38BDF8 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 14px !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    padding: 16px 32px !important;
    min-height: 52px !important;
    cursor: pointer !important;
    transition: all 0.3s cubic-bezier(0.2, 0.8, 0.2, 1) !important;
    box-shadow: 0 8px 24px rgba(56, 189, 248, 0.4), 0 2px 8px rgba(129, 140, 248, 0.3) !important;
    text-shadow: 0 1px 2px rgba(0,0,0,0.15) !important;
    letter-spacing: 0.02em !important;
}
button.primary.btn-primary:hover,
.gradio-container button.primary.btn-primary:hover {
    transform: translateY(-3px) scale(1.02) !important;
    box-shadow: 0 14px 36px rgba(56, 189, 248, 0.55), 0 0 60px rgba(129, 140, 248, 0.35) !important;
    filter: brightness(1.1) !important;
}
button.primary.btn-primary:active {
    transform: translateY(0) scale(0.97) !important;
    box-shadow: 0 4px 12px rgba(56, 189, 248, 0.3) !important;
}

/* Secondary: Rose/Crimson style (Reset State) */
button.secondary.btn-secondary,
button.secondary.btn-secondary,
button.lg.secondary.btn-secondary,
.gradio-container button.secondary.btn-secondary {
    background: rgba(244, 63, 94, 0.1) !important;
    background-color: rgba(244, 63, 94, 0.1) !important;
    border: 1.5px solid rgba(244, 63, 94, 0.4) !important;
    color: #fb7185 !important;
    border-radius: 14px !important;
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    padding: 16px 32px !important;
    min-height: 52px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 16px rgba(244, 63, 94, 0.12) !important;
    letter-spacing: 0.02em !important;
}
button.secondary.btn-secondary:hover,
.gradio-container button.secondary.btn-secondary:hover {
    background: rgba(244, 63, 94, 0.2) !important;
    background-color: rgba(244, 63, 94, 0.2) !important;
    border-color: rgba(244, 63, 94, 0.7) !important;
    box-shadow: 0 8px 24px rgba(244, 63, 94, 0.25) !important;
    transform: translateY(-2px) !important;
    color: #fda4af !important;
}

/* ── Button row spacing ── */
.glass-panel .row {
    gap: 16px !important;
    margin-top: 20px !important;
}

/* ── Panel spacing ── */
.glass-panel + .glass-panel {
    margin-top: 8px;
}


/* ── Status box ── */
.status-box textarea {
    font-family: 'SF Mono', Consolas, monospace !important;
    font-size: 0.85rem !important;
    line-height: 1.8 !important;
    background: rgba(0,0,0,0.3) !important;
    border: 1px solid rgba(255, 255, 255, 0.05) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-muted) !important;
    padding: 20px !important;
    transition: border-color 0.3s;
}
.status-box textarea:focus { border-color: var(--accent-blue) !important; outline: none; }

/* ── Gallery ── */
.gallery-wrap {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
}
.gallery-wrap .thumbnail-item {
    border-radius: var(--radius-sm) !important;
    overflow: hidden !important;
    border: 1px solid rgba(255,255,255,0.05) !important;
    background: rgba(0,0,0,0.3) !important;
    transition: all 0.3s cubic-bezier(0.2, 0.8, 0.2, 1) !important;
}
.gallery-wrap .thumbnail-item:hover {
    transform: translateY(-4px) scale(1.02) !important;
    box-shadow: 0 10px 20px rgba(0,0,0,0.5), 0 0 0 1px var(--accent-blue) !important;
    z-index: 10 !important;
}

/* ── Download Box ── */
.download-box {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.05), rgba(129, 140, 248, 0.05)) !important;
    border: 1px dashed rgba(255,255,255,0.1) !important;
    border-radius: var(--radius-md) !important;
    padding: 24px !important;
    transition: all 0.3s !important;
    display: flex; align-items: center; justify-content: center;
}
.download-box:hover {
    border-color: var(--accent-blue) !important;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.08), rgba(129, 140, 248, 0.08)) !important;
}
.download-box a {
    color: var(--accent-blue) !important;
    font-weight: 500 !important;
    font-size: 1.05rem !important;
    text-decoration: none !important;
    display: flex; align-items: center; gap: 8px;
}
.download-box a:hover { text-shadow: 0 0 8px rgba(56, 189, 248, 0.5); }

/* ── Overrides & Resets ── */
label.svelte-1b6s6s, label {
    color: var(--text-pure) !important;
    font-size: 0.95rem !important;
    font-weight: 500 !important;
    margin-bottom: 8px !important;
}
.gr-form { background: transparent !important; border: none !important; }
footer { display: none !important; }

/* ── Tabs Styling ── */
.medtech-tabs { background: transparent !important; border: none !important; }
.medtech-tabs > div:first-child { 
    background: rgba(255,255,255,0.03) !important; 
    border-radius: 999px !important; 
    padding: 6px !important; 
    border: 1px solid rgba(255,255,255,0.08) !important;
    display: flex !important;
    max-width: 300px !important;
    margin: 0 auto 32px !important;
    backdrop-filter: blur(20px);
}
.medtech-tabs button {
    border-radius: 999px !important;
    border: none !important;
    padding: 10px 24px !important;
    font-weight: 500 !important;
    color: var(--text-muted) !important;
    transition: all 0.3s !important;
    background: transparent !important;
    flex: 1;
}
.medtech-tabs button.selected {
    background: linear-gradient(135deg, var(--accent-blue) 0%, var(--accent-indigo) 100%) !important;
    color: #FFF !important;
    box-shadow: 0 8px 20px var(--glow-blue) !important;
    text-shadow: 0 1px 2px rgba(0,0,0,0.2) !important;
}
.medtech-tabs button:hover:not(.selected) {
    color: var(--text-pure) !important;
    background: rgba(255,255,255,0.05) !important;
}

/* ── Custom Animations ── */
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes pulseGlow {
    0%, 100% { opacity: 0.5; box-shadow: 0 0 5px var(--accent-blue); }
    50%      { opacity: 1; box-shadow: 0 0 12px var(--accent-blue); }
}

/* ═══════════════════════════════════════════════════════════════════
   MOBILE RESPONSIVENESS FIXES
═══════════════════════════════════════════════════════════════════ */
@media (max-width: 768px) {
    /* Container & Paddings tightened for small screens */
    .gradio-container { padding: 30px 15px 50px !important; }
    .glass-panel { padding: 20px !important; margin-bottom: 16px !important; }
    
    /* Auto wrap steps */
    .steps-container { flex-direction: column; gap: 12px; }
    
    /* Auto stack rows */
    .gradio-html ~ div > .gr-row {
        flex-direction: column !important;
        gap: 16px !important;
    }
    
    .gr-row > div {
        width: 100% !important;
        min-width: 100% !important;
    }

    /* Buttons full width on mobile */
    .btn-primary, .btn-secondary {
        width: 100% !important;
        margin-top: 5px !important;
        margin-bottom: 5px !important;
        display: block !important;
    }

    .medtech-hero { margin-bottom: 24px; }
}
"""

# ═══════════════════════════════════════════════════════════════════
#   GRADIO UI LAYOUT
# ═══════════════════════════════════════════════════════════════════

with gr.Blocks(title="MedTech Circle Cropper") as demo:

    # ── Hero Header ──────────────────────────────────────────────
    gr.HTML("""
    <div class="medtech-hero">
        <div class="medtech-badge"><span></span> Medical Imaging Tool • v2.0</div>
        <h1 class="medtech-title">Doctor's Bulk<br><span>Microscope Cropper</span></h1>
        <p class="medtech-sub">
            The industry standard for batch processing cellular imagery. 
            Our proprietary AI instantly detects the circular field of view, 
            snaps a perfectly tight bounding box, and creates a pristine black background.
        </p>
    </div>
    """)

    with gr.Tabs(elem_classes=["medtech-tabs"]):
        
        with gr.Tab("Instructions"):
            # ── How To Use Grid ───────────────────────────────────────────
            gr.HTML("""
            <div class="steps-container">
                <div class="step-card">
                    <div class="step-icon">01</div>
                    <div class="step-text"><strong>Upload</strong><br>Drag & drop uncropped microscope slides (PNG/JPEG).</div>
                </div>
                <div class="step-card">
                    <div class="step-icon">02</div>
                    <div class="step-text"><strong>Adjust Padding</strong><br>Default is 0 for a tight crop. Increase if edges clip.</div>
                </div>
                <div class="step-card">
                    <div class="step-icon">03</div>
                    <div class="step-text"><strong>Process</strong><br>AI detects bounds and blackens external background instantly.</div>
                </div>
                <div class="step-card">
                    <div class="step-icon">04</div>
                    <div class="step-text"><strong>Download</strong><br>Fetch individual high-res images or a bundled ZIP archive.</div>
                </div>
            </div>
            """)

        with gr.Tab("Workspace"):
            # ── Upload & Settings Panel ───────────────────────────────────
            with gr.Group(elem_classes=["glass-panel"]):
                gr.HTML('<div class="panel-header">Upload & Configuration</div>')

                with gr.Row():
                    with gr.Column(scale=3):
                        upload = gr.File(
                            label="📂  Drop microscope slides here (PNG / JPEG)",
                            file_types=[".jpg", ".jpeg", ".png"],
                            file_count="multiple",
                            elem_classes=["upload-zone"],
                            height=220,
                        )
                    with gr.Column(scale=2):
                        gr.HTML('<div style="height:8px"></div>')
                        padding_slider = gr.Slider(
                            minimum=0, maximum=80, value=0, step=1,
                            label="⬡  Circle Padding (px)",
                            elem_classes=["gr-slider"],
                            info="Add pixels around the detected edge. Start at 0 for tightest crop.",
                        )
                        gr.HTML("""
                        <div style="
                            margin-top:16px;
                            padding:14px 18px;
                            border-radius:12px;
                            background: rgba(56,189,248,0.05);
                            border: 1px solid rgba(56,189,248,0.15);
                            font-size:0.82rem;
                            color:#A1A1AA;
                            line-height:1.6;
                        ">
                            <span style="color:#38BDF8;font-weight:600;">💡 Tip:</span>
                            Keep padding at <strong style="color:#fff">0</strong> for tight circle crops.
                            Increase only if specimen edges are being cut off.
                        </div>
                        """)

                with gr.Row():
                    crop_btn  = gr.Button("✦  Process All Images", variant="primary",  elem_classes=["btn-primary"])
                    clear_btn = gr.Button("✕  Reset State",         variant="secondary", elem_classes=["btn-secondary"])


            # ── Status Report Panel ───────────────────────────────────────
            with gr.Group(elem_classes=["glass-panel"]):
                gr.HTML('<div class="panel-header">Processing Telemetry</div>')
                status_box = gr.Textbox(
                    label="System Logs",
                    lines=6,
                    interactive=False,
                    placeholder="Awaiting job submission...",
                    elem_classes=["status-box"],
                )

            # ── Results Gallery ───────────────────────────────────────────
            with gr.Group(elem_classes=["glass-panel"]):
                gr.HTML('<div class="panel-header">Extracted Fields of View</div>')
                gallery = gr.Gallery(
                    label="",
                    columns=5,
                    height=350,
                    object_fit="contain",
                    elem_classes=["gallery-wrap"],
                    show_label=False,
                    preview=True,
                )

            # ── Download Panel ────────────────────────────────────────────
            with gr.Group(elem_classes=["glass-panel"]):
                gr.HTML('<div class="panel-header">Export Bundle</div>')
                zip_output = gr.File(
                    label="ZIP output",
                    interactive=False,
                    elem_classes=["download-box"],
                )

    # ── Event Wiring ──────────────────────────────────────────────
    crop_btn.click(
        fn=process_images,
        inputs=[upload, padding_slider],
        outputs=[gallery, status_box, zip_output],
    )

    clear_btn.click(
        fn=lambda: ([], "", None),
        inputs=[],
        outputs=[gallery, status_box, zip_output],
    )

# ═══════════════════════════════════════════════════════════════════
#   LAUNCH
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
   demo.launch(
    server_name="0.0.0.0",
    server_port=10000
)
