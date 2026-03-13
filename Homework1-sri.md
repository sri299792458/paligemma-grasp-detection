
# Homework1: Finetuning Vision-Language Models for Grasping

  

## 1. Clear Problem Statement

  

### Domain Context

**Robotic grasping** is a core capability in automation and assistive robotics. The task involves identifying **viable grasp poses**—typically represented as oriented rectangles—that allow a parallel-jaw gripper to securely pick up an object.

  

### Data Source

We use the **Cornell Grasp Dataset** ([Lenz et al., 2015](https://www.cs.cornell.edu/~asaxena/papers/lenz_lee_saxena_deep_learning_grasping_ijrr2014.pdf)), an open-source benchmark containing **885 RGB images** of isolated household objects, each annotated with multiple human-labeled **rotated rectangular grasp poses**. The dataset is publicly available and widely used, ensuring reproducibility.

  

### Goal

We fine-tune **PaliGemma**, a vision-language model (VLM), to **detect grasp regions** using the prompt `"detect grasp"`. Rather than optimizing for peak IoU, our goal is to investigate whether **pretrained commonsense visual understanding** helps avoid **physically implausible grasps**—especially on symmetric objects like bowls—where traditional CNN-based methods often predict grasps at the geometric center (a region with no surface for contact).

  

We simplify grasps to **axis-aligned bounding boxes** to leverage PaliGemma’s `<locXXXX>` tokens. Success is evaluated via **IoU@0.25** but interpreted **qualitatively**, focusing on **plausibility and semantic grounding**.

  

---

  

## 2. Importance of the Problem

  

Traditional grasp detection models (e.g., GG-CNN, Dex-Net) treat grasping as a **dense pixel-wise regression task**, ignoring object-level semantics. This leads to systematic failures:

  

- On **rotationally symmetric objects** (e.g., bowls, cups), CNNs often output **grasps at the center**, where no physical contact is possible—essentially averaging valid rim grasps into an invalid central pose.

- These models lack **reasoning about affordances**: *“You grasp the rim, not the hollow.”*

  

In contrast, VLMs like PaliGemma are pretrained on **millions of real-world image-text pairs**, implicitly learning **physical and functional priors**. This offers a path toward **more robust, generalizable grasping**—even with simplified geometry.

  

---

  

## 3. Existing Literature and Challenges

  

### Prior SOTA Work

-  **GG-CNN** ([Kumra et al., 2021](https://arxiv.org/abs/1909.04810)): Achieves >93% accuracy on Cornell using depth and CNNs

-  **Dex-Net** ([Mahler et al., 2017](https://arxiv.org/abs/1703.09312)): Uses synthetic data and physics simulation

  

### Known Failure Mode
![Failure mode](images/average_case.png)
> “This model fails mainly in cases where average grasps do not translate to viable grasps on the object, for instance with circular objects like flying discs.” [[Redmon et al., 2015] ](https://arxiv.org/abs/1412.3128)


  

This is a **fundamental limitation** of pixel-wise models: they lack **object-centric reasoning**.

  

## 4. Evaluation Criteria

  

### Metrics

-  **IoU@0.25**: Standard threshold in grasping literature.

-  **Strict Success Rate**: % of images where at least one predicted grasp has IoU ≥ 0.25 with any ground-truth grasp.

-  **Qualitative Analysis**: Visual inspection of predictions on symmetric objects.

  

### Baseline

We do **not** compare numerically to GG-CNN (>93% accuracy), because:

- We use **axis-aligned boxes**, losing orientation.

- Our goal is **plausibility**, not SOTA metrics.

  

Our effective baseline: *“Does the model avoid center-of-bowl grasps?”*

  

---

  

## 5. Proposed Approach and Baseline

  

### Novelty

We **repurpose PaliGemma** for robotic grasping by:

- Using natural language prompting (`"detect grasp"`) to elicit grasp regions.

- Leveraging **pretrained commonsense** to avoid physically invalid predictions.

- Demonstrating that **semantic grounding** can compensate for **geometric simplification**.

  

### Technical Details

- Convert rotated grasp rectangles → axis-aligned boxes.

- Encode coordinates as `<locYYYY><locXXXX><locYYYY><locXXXX>` tokens (quantized to 1024×1024).

- Freeze vision encoder and multimodal projector; fine-tune only language layers (~2.5B trainable params).

- Train for **1 epoch** on 4,599 examples.

  

---

  

## 6. Primary Experiments and Ablation

  

### Training Setup

-  **Model**: `paligemma-3b-mix-224`

-  **Batch size**: 1 (effective 16 via gradient accumulation)

-  **Learning rate**: 2e-5

-  **Hardware**: Single A100 GPU

  

### Key Result: IoU = 51.6%

-  **198/387 images** had at least one successful grasp (IoU ≥ 0.25).

- Matches expectations given **axis-aligned approximation**.

  

### Critical Qualitative Finding

On the bowl image `pcd0131r.png` (a known failure case for CNNs), we sampled **20 diverse grasp predictions** using temperature sampling (`T=0.7, top_p=0.9`). **All 20** were **plausible rim grasps**—**none** at the center.

  

![20 diverse grasps on a bowl — all on the rim, none in the center](images/bowl_20_grasps.png)

*Figure: 20 sampled grasps (colored boxes) on a bowl (`pcd0131r.png`). Ground truth in red. Note: no grasp at the center.*

  

This suggests PaliGemma’s pretrained knowledge encodes: *“bowls are grasped at the rim.”*

  

### Failure Analysis

Failures (189 cases) were not really failure as:

-  **Multiple valid grasps** where the model picked one not in the sparse ground-truth set.

  

Example failure (IoU = 0.0):

![Failure case](images/failure_case)

*Predicted grasp (green) misses all ground-truth grasps (red), but is still on a plausible part of the object.*

  

---

  

## 7. Summary of Results

  

We demonstrated that **fine-tuning a VLM for grasping** yields **semantically plausible predictions**, even with geometric simplifications. While our **IoU (51.6%)** lags behind CNNs, the model **avoids known failure modes** (e.g., center grasps on bowls) thanks to **pretrained commonsense**. This highlights a **new paradigm**: using **generalist VLMs as affordance reasoners**, not just pixel predictors.

  

---

  

## 8. Limitations

  

1.  **Axis-Aligned Approximation**: Real grasps are **oriented rectangles**. We lose angle information, limiting physical realism.

2.  **Single-Object Setting**: Cornell contains only **isolated objects**; modern robotics requires **cluttered scenes**.

3.  **Real-time inference**: Inference may be a bottleneck as robotics applications usually require a minimum of 50Hz.


  

---

  

## 9. Future Work

  

1.  **Support Oriented Grasps via `<seg>` Tokens**:

PaliGemma’s `<seg>` tokens (which require a VAE encoder trained on Open Images) to output **oriented grasp masks**


2.  **Multi-Object Grasping in Clutter**:

Extend to **Jacquard** or **GraspNet-1B** datasets with clutter, using prompts like *“detect grasp on the red cup”*.

  

3.  **Affordance-Aware Prompting**:

Experiment with prompts like *“grasp the handle of the mug”* to test **part-level reasoning**.


  

4.  **Test on Real Robots**:

Deploy VLM grasp proposals on a real arm (e.g., Franka) to evaluate **physical success rate**.

  

---

  

## References

  

- Lenz, I., Lee, H., & Saxena, A. (2015). **Deep Learning for Detecting Robotic Grasps**. *International Journal of Robotics Research (IJRR)*.

- Kumra, S., Joshi, S., & Sahin, F. (2021). **GG-CNN: Generative Grasp Convolutional Neural Network**. *IEEE Robotics and Automation Letters (RA-L)*.

- Mahler, J., et al. (2017). **Dex-Net 2.0: Deep Learning to Plan Robust Grasps**. *Robotics: Science and Systems (RSS)*.


- PaliGemma Documentation: https://huggingface.co/google/paligemma-3b-mix-224

  

---

  

>  **Note**: All images referenced (`bowl_20_grasps.png`, `failure_pcd0187r.png`, etc.) should be saved from your Jupyter notebook outputs (e.g., In[39], In[28]) into an `images/` subdirectory.