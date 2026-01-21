# Event-CLIP-Simulation-Study
A pipeline for simulating neuromorphic event data from RGB video (using v2e) and performing zero-shot object recognition using a custom Event-CLIP adapter.

# Event-Camera Simulation & Object Recognition (Event-CLIP)

## Overview
This project demonstrates a pipeline for converting standard RGB video into neuromorphic event streams (spikes) and performing object recognition using the Event-CLIP architecture. The goal was to validate the feasibility of using simulated event data for scene understanding.

## Pipeline Methodology
1.  **Input:** Standard RGB Video (Kitchen Scene).
2.  **Temporal Upsampling:** Applied **SuperSloMo** to interpolate low-framerate video, preventing aliasing artifacts during event generation.
3.  **Simulation:** Used **v2e (Video2Events)** to generate asynchronous event streams (On/Off spikes) based on pixel intensity changes.
4.  **Encoding:** Implemented a custom adapter to aggregate raw spikes into a **2D Event Histogram** (Time-independent spatial accumulation).
5.  **Inference:** Adapted the **Event-CLIP** (ViT-B/32) architecture to classify the event histogram.

## Results
The model successfully identified the scene despite the lack of color and texture information.

* **Prediction:** "Kitchen"
* **Confidence:** **54.32%**
* **Secondary Detection:** "Sink" (29.08%)
* **Tertiary Detection:** "hands" 8.44%


### Visualization
Below is the "Event Histogram" generated from the spike stream, which the AI used for prediction:

![Event Representation](what_the_AI_sees.png)

## Usage
1.  Run `convert_for_clip_v2.py` to format v2e output (.h5) into Event-CLIP format (.npy).
2.  Run `run_demo.py` to perform inference.