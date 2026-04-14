# RoadBench-CQU: Dual Embedded Encoder for Road Damage Classification

## Problem Statement

Current vision-only models for pavement damage classification operate on raw pixels alone. The model must learn to recognize crack patterns, severity, spatial layout, and material condition entirely from image data -- with no semantic understanding of what it is looking at.

This creates two key limitations:

1. **High data dependency** -- the model needs large labeled datasets to learn visual features from scratch.
2. **No contextual reasoning** -- the model cannot articulate or leverage higher-level damage characteristics (orientation, density, repair evidence) that a domain expert would use.

**Hypothesis**: Pairing a vision encoder with LLM-generated textual descriptions of the image provides additional context that improves classification accuracy, especially when training data is limited.

---

## Objective: Dual Embedded Encoder

The goal is to build a **MambaVision + LLM** pipeline where:

- An LLM (Gemini Flash) generates text describing core visual features of each image: severity, crack type, spatial patterns, texture, and material condition.
- The LLM does **not** know the label of the image. It sees only the raw image and produces a blind description.
- The image and its LLM-generated description are paired together and passed to the MambaVision model, which makes the final classification.

This creates a dual embedded encoder: one branch processes the image (vision encoder), the other processes the text description (text encoder), and the two are fused before classification.

### Architecture

```
Vision-Only Mode:
  Image -> [MambaVision Backbone] -> 640-dim features -> [Linear Classifier] -> 7 classes

Vision+Text Mode:
  Image -> [MambaVision Backbone] -> 640-dim features ─┐
                                                        ├─ Concatenate (1280-dim) -> [Linear Classifier] -> 7 classes
  Image -> [Gemini Flash] -> Text -> [SentenceTransformer] -> 384-dim -> [Projection MLP] -> 640-dim ─┘
```

---

## Current Implementation

### Project Structure

| File | Purpose |
|------|---------|
| `config.py` | All hyperparameters, paths, and model settings |
| `sample_subset.py` | Samples a smaller subset from the full CQU dataset for experimentation |
| `generate_descriptions.py` | Sends images to Gemini Flash and caches text descriptions to `descriptions.json` |
| `dataset.py` | Multimodal dataloader -- loads image + pre-computed text embeddings as pairs |
| `model.py` | MambaVision backbone with optional text feature fusion (dual encoder) |
| `train.py` | Training script with `--vision-only` flag for A/B comparison, full metrics and visualizations |
| `descriptions.json` | Cached Gemini-generated descriptions for all subset images |

### How It Works

**Description Generation (offline, one-time)**
- Gemini 2.5 Flash Lite receives each raw image with a generic prompt asking it to describe the pavement damage.
- The prompt is label-blind -- Gemini does not know the ground-truth class.
- Descriptions are cached in `descriptions.json` so they only need to be generated once.

**Text Encoding (at dataset load time)**
- All cached descriptions are encoded into 384-dimensional vectors using SentenceTransformer (`all-MiniLM-L6-v2`).
- These embeddings are pre-computed once and reused across all epochs.
- The text encoder is frozen -- it does not update during training.

**Fusion (during training)**
- The MambaVision backbone extracts a 640-dim vision feature vector from each image.
- A small MLP projects the 384-dim text embedding up to 640-dim.
- The two vectors are concatenated into a 1280-dim fused representation.
- A single linear layer classifies the fused vector into 7 damage classes.

**Two Modes for Fair Comparison**
- `python train.py --vision-only` disables text entirely (640-dim -> classifier)
- `python train.py` enables vision+text fusion (1280-dim -> classifier)
- Both modes use the exact same dataset, backbone, optimizer, and training schedule.

### Current Prompt

```
You are an expert civil engineer inspecting road pavement. Describe this road
pavement image in detail for a road damage classification task. Include: the
type of damage visible (cracks, loose material, repairs, etc.), severity and
extent of the damage, location on the road surface, crack patterns or texture
details, and any environmental context. Keep the description to 2-3 concise
sentences.
```

---

## Experimental Results

### Summary Table

| Experiment | Train/class | Val Acc | Test Acc | Test Macro F1 | Notes |
|---|---|---|---|---|---|
| Vision-only (30/class) | 30 | 58.56% | 54.29% | 0.5688 | Small subset baseline |
| Vision+Text (30/class) | 30 | 60.81% | 58.86% | 0.5892 | **+4.6% test gain from text** |
| Vision-only (100/class) | 100 | 73.42% | 67.86% | 0.6868 | Scaled subset baseline |
| Vision+Text (100/class) | 100 | 71.17% | 68.86% | 0.6934 | **+1.0% test gain from text** |
| MambaVision full CQU | ~734/class | 85.23% | ~82% | ~0.74 | Full dataset reference (vision-only) |

### Per-Class Test Accuracy (100/class runs)

| Class | Vision-Only | Vision+Text | Change |
|---|---|---|---|
| cementation_fissures | 71.00% | 74.00% | +3.0% |
| crack | 59.00% | 56.00% | -3.0% |
| longitudinal_crack | 70.00% | 72.00% | +2.0% |
| loose | 77.00% | 85.00% | **+8.0%** |
| massive_crack | 61.00% | 58.00% | -3.0% |
| mending | 61.00% | 61.00% | 0.0% |
| transverse_crack | 76.00% | 76.00% | 0.0% |

### Key Findings

1. **Text helps most when data is scarce**: +4.6% at 30 images/class vs +1.0% at 100 images/class. As the vision model gets more data, it learns the visual patterns on its own and the marginal value of text shrinks.

2. **Class-specific impact varies**: `loose` saw the biggest improvement (+8%), likely because texture descriptions ("crumbling material", "aggregate loss") add information the vision model struggles to capture. Some classes dropped slightly, suggesting the simple fusion sometimes hurts.

3. **Overfitting is present**: training accuracy reaches ~90%+ while test accuracy plateaus at 68-69%, indicating the small dataset is a limiting factor for both modes.

---

## Comparison with RoadBench

### What RoadBench Does

RoadBench (WACV 2026) builds a vision-language foundation model for road damage that includes:

- **Structured spatial descriptions**: Region-level annotations that specify *where* on the road damage occurs (left lane, right edge, center, wheel path, near joint). Not just "there is a crack" but "there is a longitudinal crack in the upper-left quadrant extending toward a patched repair area."
- **Domain-specialized prompts**: Targeted at discriminative features between damage classes -- crack orientation (longitudinal vs transverse), density (isolated vs alligator pattern), evidence of prior repair, material looseness.
- **Richer text encoding**: Larger language models, potentially fine-tuned on pavement-specific terminology.
- **Advanced fusion**: Cross-attention mechanisms that let vision and text features interact and attend to each other, rather than simple concatenation.
- **Region-level grounding**: Text descriptions tied to spatial locations in the image, allowing the model to correlate textual descriptions with specific image regions.

### What We Have (Gap Analysis)

| Aspect | RoadBench | Our Implementation | Gap |
|---|---|---|---|
| Prompt design | Structured, domain-specific, spatial | Generic 2-3 sentence free-form | Large |
| Spatial awareness | Region-level annotations | None | Large |
| Text encoder | Large, potentially fine-tuned | MiniLM-L6-v2 (22M params, frozen) | Moderate |
| Fusion method | Cross-attention | Simple concatenation | Large |
| Text encoder training | End-to-end fine-tuning | Frozen pre-computed embeddings | Moderate |
| Dataset scale | Full-scale | 100 images/class subset | Moderate |

### Why Our Text Descriptions Add Limited Value

1. **Generic descriptions produce similar embeddings across classes**: The free-form prompt yields descriptions like "the pavement exhibits cracking with moderate severity" for many classes, producing nearly identical text embeddings that don't help the classifier distinguish between damage types.

2. **No spatial structure**: Without region-level information, the text can't tell the model "the crack runs left-to-right" (transverse) vs "the crack runs top-to-bottom" (longitudinal) -- exactly the distinction needed for classification.

3. **Frozen small encoder**: The 384-dim MiniLM encoder captures general sentence semantics but isn't tuned for pavement terminology. "Alligator cracking" and "fatigue cracking" may map to similar vectors even though they imply different damage patterns.

4. **Concatenation fusion is passive**: The model has no mechanism to learn *when* to trust text vs vision. It always gets the same fixed-weight combination regardless of whether the description is informative or redundant.

---

## Improvement Roadmap

### Level 1: Prompt Engineering

*No model code changes required. Re-generate descriptions and re-train.*

- Redesign the Gemini prompt to produce structured, discriminative output:
  ```
  Analyze this road pavement image. Answer each briefly:
  1. Crack orientation: longitudinal, transverse, branching/network, or none?
  2. Crack density: isolated, moderate, or widespread/alligator pattern?
  3. Is there evidence of prior repair or patching?
  4. Is the surface material loose, crumbling, or intact?
  5. Are there cement joint fissures or block-pattern cracks?
  6. Where on the road surface is the damage located?
  ```
- This forces Gemini to produce class-discriminative answers instead of generic paragraphs.
- Re-generate `descriptions.json` and re-run the comparison.
- **Estimated impact**: Moderate. Makes text embeddings more distinct across classes.

### Level 2: Fusion Architecture Upgrade

*Changes to `model.py`. Same dataset and descriptions.*

- **Gated fusion**: Replace concatenation with a learned gate that weights vision vs text per sample:
  ```
  gate = sigmoid(Linear(vis_features + text_features))
  fused = gate * vis_features + (1 - gate) * text_features
  ```
- **Multi-layer fusion MLP**: Replace the single linear classifier with a 2-3 layer MLP with residual connections and dropout.
- **Bigger text encoder**: Switch from `all-MiniLM-L6-v2` (384-dim) to `all-mpnet-base-v2` (768-dim) for richer text representations.
- **Estimated impact**: Significant. Lets the model learn when text adds value and when to rely on vision alone.

### Level 3: Full RoadBench-Style Pipeline

*Major architectural changes. Approaches the RoadBench methodology.*

- **Spatial prompt with region annotations**: Divide the image into quadrants and ask Gemini to describe damage per region, producing spatially-grounded text.
- **Cross-attention fusion**: Instead of concatenating final feature vectors, use cross-attention between vision feature maps and text token embeddings so the modalities interact at a deeper level.
- **End-to-end text encoder fine-tuning**: Encode text on-the-fly during training (not pre-computed) and backpropagate through the text encoder so it learns pavement-specific representations.
- **Scale to full CQU dataset**: Generate descriptions for all ~17,000 images for a true apples-to-apples comparison with the vision-only full-dataset baseline (82% test accuracy).
- **Estimated impact**: Highest. This would be the closest approximation to the RoadBench approach.

---

## Dataset

- **Source**: CQU Pavement Distress Dataset (`/data/pavement2025/Original CQU`)
- **Classes (7)**: cementation_fissures, crack, longitudinal_crack, loose, massive_crack, mending, transverse_crack
- **"normal" class excluded** from all experiments
- **Current subset**: 100 images/class for train (700 total), up to 40/class for val (222 total), 100/class for test (700 total)
- **Full dataset**: ~5,137 train, 650 val, 11,589 test
