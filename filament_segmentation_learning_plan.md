# Solar Filament Segmentation 2026 — Kickoff Plan

**The goal of this document is twofold:** (1) make you *intuitively* able to choose a model architecture and training strategy for a problem, and (2) earn a solid spot on this competition's leaderboard as the vehicle for that learning.

**Your constraints:** Kaggle free GPU (~2×T4, ~9 GPU-hr/week) · ~10-15 hrs/week · theory-strong, hands-on-building-new · segmentation and instance-level tasks are brand new.

**Deadline: 2026-11-15.** Today is 2026-09-04. That's ~10 weeks. At 10-15 hrs/week, that's 100-150 hours. Plan uses ~6 weeks of it, leaving buffer.

---

## Part 1 — What we're actually solving

The competition is **instance segmentation of solar filaments** from GONG H-alpha images. Let me decode the jargon into decisions.

**The data.** 2048×2048 grayscale JPEGs (sun full-disk images). ~various thousand train images, each with COCO-style polygon annotations. Filaments are dark, thread-like structures on the disk. Key facts that matter:

- **Filaments occupy a tiny fraction of pixels** — often <2% of the image. Extreme class imbalance.
- **One image has multiple filaments** (sometimes dozens), and multiple annotators may label the same image independently.
- Filaments are **long, thin, contiguous** structures with fine "barbs" (thread-like extensions). Breakage is the enemy.

**The metric — Panoptic Quality (PQ).** This is the single most important thing to internalize, because it dictates the architecture.

```
PQ = (Σ IoU over matched pairs) / (|TP| + 0.5·|FP| + 0.5·|FN|)
```

- IoU measures *pixel* overlap.
- The denominator penalizes **wrong instance counts**.
- The numerator only sums over **matched** pairs (prediction ↔ ground-truth at IoU ≥ 0.5).

What this *means* in plain terms: **PQ rewards whole, uncut, un-fused objects.** If you split one filament into three pieces (fragmentation) or glue three filaments into one blob (over-merging), you get hammered — those extra pieces become FP and the surviving matched piece loses IoU. This is *why* the task is fundamentally instance-level, not just "paint the dark pixels."

A binary segmentation model that just paints filament-shaped pixels can still score poorly on PQ if the shapes aren't clean per-instance regions.

---

## Part 2 — The architecture decision, reasoned from first principles

You asked the *general* question: "how do I pick an architecture?" The honest, transferable answer is:

> **The architecture family is determined by the INPUT→OUTPUT mapping and the structure of the penalty. Then you pick a proven instance of that family, and only deviate when validation tells you to.**

Let me make that concrete.

### Step 1: Classify the output type
- Predicting a single number → regression. Predicting a category → classification.
- Predicting a *mask* where any pixel can be filament → binary/semantic segmentation. **Encoder-decoder with skip connections.**
- Predicting *many objects, each distinguished from the other* → instance segmentation (this competition). Two families here:
  1. **Top-down (detect-then-segment):** Mask R-CNN and friends. Detect bounding boxes, then segment within each box.
  2. **Bottom-up (segment-then-group):** U-Net-style masks + connected-component labeling, or pixel-embedding approaches (e.g., panoptic segmentation).

### Step 2: Match the penalty structure
PQ punishes wrong instance counts hard. So the architecture must produce objects that are **naturally separated by instance**.

### Step 3: Match your constraints
You have a T4. That's the decisive constraint here.

**Decision: Bottom-up.** A strong **U-Net/FlexiSeg-style encoder-decoder** that outputs a dense probability map, then **connected components** to split into instances. Here is the reasoning:

- **The instances are physically disconnected.** Filaments don't touch each other (they're spatially separated dark regions). So connected-component labeling on a clean binary mask *is* a valid way to split into instances. No need for a box-detection head.
- **Fine, thin structures** (barbs, thread-like tails) need *high resolution*. U-Net's skip connections preserve resolution — this is why they exist.
- **Mask R-CNN would amortize poorly on a T4.** It's heavy, needs high-res feature maps to see thin filaments, and its box proposals waste capacity. Bottom-up is far more compute-efficient per quality.
- **It's the simplest thing that can possibly work** — and for someone building a segmentation model for the first time, that's exactly the right starting point.
- The alternative (Mask R-CNN / panoptic head / embedding-based) is the "hard mode" upgrade *only if* connected components proves too crude.

There's a subtlety: an image can contain 30+ filaments in a full-disk view, and filaments *near the limb* get compressed/edge-on. Connected components will occasionally merge two close filaments. That's a real PQ risk — but it's small, fixable with heuristics (size/threshold tweaks), and far cheaper than a full detection head on a T4.

### Where this reasoning generalizes (the intuition to keep)
- Input→output shape tells you the *family* (encoder-decoder for masks, FPN+RoI for detect-then-segment, transformer for sequence, etc.).
- The **metric** tells you the *objective within the family* (PQ → care about instances; mIoU → care about area agreement).
- **Compute tells you the scale** (patch size, backbone depth, batch size). T4 → patch-based training, modest backbone.
- You don't pick an architecture by recalling a trending paper. You pick the family the problem *is*, then the smallest capable member, then grow only under validation pressure.

---

## Part 3 — The training strategy

Training is where the real gains are, and the order of importance for this problem (roughly):

1. **Get the evaluation loop correct before any fancy modeling.** Your local PQ must match the leaderboard's. Use the official **Self Evaluation notebook** (`https://www.kaggle.com/code/azimahmadzadeh/self-evaluation-notebook`) as your ground truth. If your local PQ doesn't track your submission score, every experiment is noise. This is the #1 beginner killer (and here it's *worse* — the metric was just changed and the leaderboard rescored; older public notebooks may be using the old metric).

2. **Handle the severe class imbalance.** Filaments are <2% of pixels. A naive cross-entropy will happily predict "all background" and get 98% accuracy but a terrible PQ. Use a **dice / focal + cross-entropy** composite loss. Learning this is a huge chunk of the "loss function" intuition you want.

3. **Train on patches, not full 2048² images.** A T4 can't fit 2048×2048 with a U-Net at reasonable batch size. Standard approach:
   - Random-crop **512×512** or **640×640** patches during training.
   - Pad and tile at inference, or slide-window with overlap.
   - This also gives you *many more samples per image* → better gradient signal and natural augmentation.

4. **Hold out validation that mimics the test.** Several things to be careful of:
   - Multiple annotators label the same image independently → the train set has *near-duplicate* images with different labels. **Split by image id, and preferably cluster annotators so a given source image's duplicates don't leak across the split.**
   - Test includes images with **no filaments** (empty masks). Your model must be able to output *zero* instances. Rarely emphasized, and it can tank PQ if it always predicts at least one blob. Make sure a non-trivial share of your validation has no filaments, and that empty-prediction = empty is rewarded.
   - The test set contains images from different observatories/time periods than train. Some generalization gap is unavoidable — don't overfit to training-day artifacts.

5. **Augmentations that make sense for the domain.** Grayscale solar disks: rotation (the disk is rotationally symmetric-ish around center), flips, small elastic/small affine, brightness/contrast jitter, slight blur. Avoid aggressive crops that chop filaments in half at training time (that trains the model to *emit* broken filaments — directly anti-PQ). If you crop a filament, keep the whole filament or be aware you're teaching fragmentation.

6. **Inference-time tricks that are cheap and help a lot:**
   - **Test-time augmentation (TTA)** — a few flips, averaged. Nearly free PQ.
   - **Morphological cleanup** — remove tiny connected components below a size threshold (noise); this directly reduces FP and fragmentation penalties.
   - Fill small holes / bridge near-gaps carefully (bridging a thin gap helps continuity; over-merging hurts) — tune this on validation.

7. **Track everything.** log a table of experiments: model, patch size, loss, lr schedule, local PQ, submission PQ. Since the leaderboard mixes old/new metric scores, *your local PQ is the trusted signal*, not the public board.

---

## Part 4 — The staged roadmap (what to do each week)

Each stage has a **build goal** (what you'll actually code/train) and a **lesson goal** (the intuition it installs). The lessons are the point.

### Stage 0 — Fundamentals recap + environment (Days 1-3, ~4-6 hrs)
- **Build:** Set up Kaggle notebook. Download the data. Write a loader that renders an image and overlays its ground-truth masks as polygons. Confirm grayscale (shape `[2048,2048]`, not RGB).
- **Lesson:** Develop the gut feeling for what a filament *looks like* — thin, dark, elongated, often near the limb, sometimes blurry. Being able to eyeball "that prediction is broken" is a core skill and it's the thing public notebooks train you to feel.
- Build a COCO loader and render masks to verify boxes/polygons decode correctly. Get a clean round-trip: polygon → mask → RLE → back, using `pycocotools`.

### Stage 1 — Baselines, and the "class imbalance" lesson (Days 4-9, ~8 hrs)
- **Build:** A **U-Net** (small, ~1M params, `segmentation_models_pytorch` has it ready) doing binary segmentation on 512² patches. Train with **dice loss**. Fix a validation split.
- **Lesson:** (a) What a baseline *is* — the deliberate low bar you measure everything against. (b) The class-imbalance problem: try BCE first, watch it collapse to background, then switch to dice and watch it wake up. *This is the experience that makes the loss-function concept make sense.* You won't get instance-level masks yet — this stage you only get a probability map.
- Run a notebook-vs-local PQ check against a sample of your validation using the official Self-Evaluation notebook to confirm your pipeline is trustworthy. **Target: a working end-to-end loop (train → predict → PQ).**

### Stage 2 — "The metric is the objective" (Days 10-15, ~8 hrs)
- **Build:** Add the **connected-components → instance step** after thresholding. So now you produce per-instance masks → CSV in submission format. Compute PQ locally. Run the official self-eval notebook on your predictions.
- **Lesson:** See how the same probability map produces very different PQ once you introduce fragmentation/merging penalties. Tune the threshold and the min-size filter, and *watch PQ move.* This is where PQ stops being a formula and becomes a felt constraint. Try to break it: set a threshold too low → many noisy blobs → PQ tanks; too high → filaments disappear → FN tanks.
- First actual submission. Compare local PQ vs leaderboard score. 

### Stage 3 — One architecture upgrade, chosen on evidence (Days 16-24, ~12 hrs)
- **Build:** Upgrade the encoder to something pretrained (e.g., `resnet34`/`resnet50`/`efficientnet` backbone via `segmentation_models_pytorch`) — pretrained ImageNet weights transfer *somewhat* even to grayscale sun images (and you can convert to 3-channel to use them). Now the real comparison: keep everything else fixed (patch, loss, lr, epochs) and measure **the same local PQ on both**. 
- **Lesson:** **A/B test, one variable at a time.** This is the scientific-method-of-training intuition. The reason pretraining is tempting and also risky: use it, but tie the decision to measured PQ, not to a belief it should help.
- Also try **TTA (flips)** here and measure. Two cheap upgrades, both measured.

### Stage 4 — The loss-engineering pass (Days 25-33, ~12 hrs)
- **Build:** Compare composite losses on the same model: `dice`, `dice + BCE`, `focal + dice`, and add a **boundary/edge-aware** term if it helps. This is where the biggest PQ wins often come from *after* architecture is fixed.
- **Lesson:** Loss is a *lever with direction*. Dice cares about overall overlap; boundary-aware losses sharpen edges; focal handles imbalance. Learn to reason: "PQ is dropping because edges are sloppy" → add boundary term; "because thin barbs vanish" → change weighting. Matching the diagnosis to the fix is the intuition you're building.
- Sweep a small lr / schedule grid (1cycle or cosine). Record everything.

### Stage 5 — Polish, ensemble-lite, and the write-up (Days 34-44, ~14 hrs)
- **Build:** Threshold/size-param tuning on validation (a small grid). A 2-model ensemble (your best small U-Net + the pretrained-backbone one) if time/compute allows. Morphological gap-bridging tuned to minimize fragmentation *without* over-merging.
- **Build:** The deliverable — a clean notebook + a short report. Don't underestimate this: **30% of the judging is qualitative** (pipeline description + visual morphology). A clear notebook, good predicted-vs-GT visualizations, and a concise write-up can move you more than 0.05 PQ. This also feeds your MLOps/GenAI portfolio directly (it's end-to-end, documented, versioned).
- Do a **TTA-on + final predictions** run, pick the best config by **local PQ**, submit.

### Stage 6 — Buffer & stretch (Days 45-60, optional)
- If time: try Mask R-CNN or a panoptic approach *just to see* (this is the real "upgrade path" comparison), OR squeeze more with subtle augmentations. This is where you grow from "baseline league" toward competitive — not required if the plan above already feels rich.

---

## Part 5 — The generalizable mental model (write this down)

This is the reusable intuition, distilled. It should survive this competition:

**Choosing an architecture:**
1. What's the output structure? (single value / category / mask / many objects)
2. That fixes the *family* (regressor / classifier / encoder-decoder / detect-then-segment or segment-then-group).
3. What does the *metric* emphasize? Pick the family member that matches (PQ → clean instances; IoU → area agreement).
4. What can my compute afford? That sets breadth, depth, input size, batch.
5. Start with the **smallest capable, proven instance** of that family. Get it *working end-to-end*. Then upgrade under measured pressure only.

**Training a model well:**
1. **Correct evaluation loop is sacred.** If local ≠ leaderboard, nothing else matters.
2. **Match loss to the metric** (and remember imbalance — pick a loss that doesn't fall for the easy majority class).
3. **One-variable-at-a-time experiments** with a logged table. Believing ≠ evidence; measure.
4. **Augment toward the test distribution**, not random nice-to-haves.
5. **Watch for the metric-specific failure modes** (fragmentation/merging for PQ; class confusion for CE, etc.) and engineer against the diagnosis.
6. Inference-time cheap wins (TTA, aggregation, cleanup, size filtering) are often the best ROI for small compute.

---

## References collected

- Competition overview: https://www.kaggle.com/competitions/filament-segmentation-2026/overview
- Data page (structure, format) : https://www.kaggle.com/competitions/filament-segmentation-2026/data
- **Official Self-Evaluation notebook (use as PQ ground truth):** https://www.kaggle.com/code/azimahmadzadeh/self-evaluation-notebook
- MAGFiLO paper (background): https://www.nature.com/articles/s41597-024-03876-y
- Panoptic Quality paper: https://arxiv.org/abs/1801.00868

**Note on the leaderboard:** the evaluation metric was changed in August and the leaderboard rescored; older public notebooks/leaderboard scores may reflect the *old* metric. Trust your local PQ computed with the official self-eval notebook over any public score.
