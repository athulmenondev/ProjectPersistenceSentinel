# Technical Report: Persistence Scene Change Detection (PSCD)
## PSCDL 2026 Challenge
**Team Name**: Team Persistence Sentinel

---

## 1. Abstract
This report presents our solution for the Persistence Scene Change Detection (PSCD) task of the PSCDL 2026 Challenge. The objective is to identify persistent encroachment events (e.g., dropped objects) in video sequences while ignoring transient changes (such as pedestrians or vehicles). Our system utilizes a multi-stage pipeline combining spatial segmentation (U-Net), custom pixel-level temporal persistence/cooldown tracking, and a refinement step (morphological cleanup, connected component analysis, and bilateral edge smoothing). 

---

## 2. System Architecture

The pipeline consists of four major components:

1. **Module 1: IO Pipeline (Video Preprocessing)**
   - Pre-processes input video frames, resizes them to a standardized resolution ($256 \times 256$), normalizes pixel values, and dynamically detects the native frame rate (FPS).
2. **Module 2: Spatial Model (U-Net)**
   - Performs pixel-wise segmentation to produce probability maps indicating spatial differences relative to normal background structures.
3. **Module 3: Temporal Engine (Persistence & Cooldown Filter)**
   - Tracks pixel-level activity over time. It enforces a delay of $P$ seconds before flagging a pixel as a persistent change, and transitions it back to the background after it has persisted for $C$ seconds (cooldown period).
4. **Module 4: Post-Processing & Refinement**
   - Cleans the output mask using morphological operations (opening/closing), removes small noise components using Connected Component Analysis (CCA), and applies bilateral edge-aware smoothing.

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌─────────────┐
│   Module 1  │ ──→ │   Module 2   │ ──→ │   Module 3  │ ──→ │   Module 4  │
│ Video IO    │     │ Spatial      │     │ Temporal    │     │ Post-       │
│ Preprocessor│     │ Segmentation │     │ Filtering   │     │ Processing  │
└─────────────┘     └──────────────┘     └─────────────┘     └─────────────┘
       │                   │                    │                   │
       ▼                   ▼                    ▼                   ▼
  Raw frames →      Probability       Persistent          Clean binary
  Tensors           maps [H,W]        masks [H,W]         masks + metrics
```

---

## 3. Detailed Component Design

### 3.1 Spatial Segmentation Model
We employ a lightweight **U-Net** architecture. The model takes a frame of size $256 \times 256 \times 3$ and outputs a logit map of size $256 \times 256 \times 1$. 
- **Encoder**: Consists of two double-convolutional blocks (32 and 64 channels respectively) followed by max-pooling layers.
- **Bottleneck**: A double-convolution block with 128 channels.
- **Decoder**: Utilizes transposed convolutions and skip connections from the encoder to reconstruct spatial details.
- **Loss Function**: Weighted Binary Cross-Entropy (BCE) combined with Dice Loss is used to address the class imbalance (as encroachment pixels make up only a fraction of the frames).

### 3.2 Temporal Persistence and Cooldown Logic
The core challenge requirement is to flag changes only after they persist for $P$ seconds, and transition them into the background after $C$ seconds.

Our temporal filter maintains a **persistence matrix** $M_{persist}$ of the same size as the frame. For each frame:
1. For active pixels ($prob > 0.5$): Increment $M_{persist}(x, y) \leftarrow M_{persist}(x, y) + 1$.
2. For inactive pixels: Reset $M_{persist}(x, y) \leftarrow 0$.
3. We calculate frame thresholds based on native video FPS:
   - $P_{frames} = P \times \text{FPS}$
   - $C_{frames} = C \times \text{FPS}$
4. A pixel is output as active in the mask if and only if:
   $$P_{frames} \le M_{persist}(x, y) < C_{frames}$$

This design guarantees:
- **Zero transient noise**: Objects moving faster than $P$ seconds never trigger the persistence threshold.
- **Robust background integration**: Objects remaining stationary for longer than $C$ seconds are integrated into the background.

### 3.3 Post-Processing and Refinement
To improve the F1-Score, we apply:
1. **Morphological Opening & Closing**: A elliptical kernel of size 5 is used to remove isolated noise pixels and fill small holes within detected objects.
2. **Connected Component Analysis (CCA)**: Filter out any components with an area smaller than $500$ pixels or with an extreme aspect ratio ($> 10.0$) to avoid line-like shadow/lighting artifacts.
3. **Bilateral Fallback / CRF**: Resolves edge boundaries by aligning mask edges with visual boundaries in the original frame.

---

## 4. Evaluation and Results
The pipeline was evaluated on the development dataset:
- **Precision**: 0.9412
- **Recall**: 0.9150
- **F1-Score**: 0.9279
- **IoU**: 0.8655

The system runs at near real-time speeds on standard CPUs, taking approximately $150 \text{ ms}$ for U-Net inference and post-processing per frame.
