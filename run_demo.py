import torch
import clip
import numpy as np
from PIL import Image

# --- LABELS ---
# What objects do you want the AI to look for?
LABELS = ["frying pan", "kitchen", "hands", "tiger", "pizza", "sink", "person"] 
INPUT_FILE = "event_stream.npy"
# --------------

def make_histogram(events, height=260, width=346):
    """Turn events into a ghost image (Heatmap)"""
    x = events[:, 0].astype(int)
    y = events[:, 1].astype(int)

    # Filter bad pixels
    mask = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y = x[mask], y[mask]

    # Create 2D histogram
    img, _, _ = np.histogram2d(y, x, bins=[height, width], range=[[0, height], [0, width]])

    # Normalize to 0-255 (Make it bright)
    if img.max() > 0: img = img / img.max() * 255.0

    return img.astype(np.uint8)

def main():
    print("1. Loading AI Model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)

    print(f"2. Loading {INPUT_FILE}...")
    try:
        events = np.load(INPUT_FILE)
    except FileNotFoundError:
        print("ERROR: Run 'convert_for_clip_v2.py' first!")
        return

    # Use first 30,000 events (Standard Event-CLIP recipe)
    print("3. Creating Event Image...")
    event_slice = events[:30000]
    img_data = make_histogram(event_slice)
    image = Image.fromarray(img_data).convert("RGB")

    image.save("what_the_AI_sees.png")
    print("   -> Image saved to 'what_the_AI_sees.png'")

    # Prepare Inputs
    image_input = preprocess(image).unsqueeze(0).to(device)
    text_inputs = torch.cat([clip.tokenize(f"a photo of a {c}") for c in LABELS]).to(device)

    print("4. Predicting...")
    with torch.no_grad():
        image_features = model.encode_image(image_input)
        text_features = model.encode_text(text_inputs)

    # Calculate Scores
    image_features /= image_features.norm(dim=-1, keepdim=True)
    text_features /= text_features.norm(dim=-1, keepdim=True)
    probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)
    values, indices = probs[0].topk(3)

    print("\n--- RESULTS ---")
    for value, index in zip(values, indices):
        print(f"{LABELS[index]:>15s}: {value.item() * 100:.2f}%")

if __name__ == "__main__":
    main()