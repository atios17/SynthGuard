# SynthGuard: AI Generated Image Detection

SynthGuard detects whether an image was made by an AI image generator. This repository is our final year major project at RAIT, DY Patil University (B.Tech, AI and Data Science). The paper is in progress.

## Problem
Most detectors work well on the generators they were trained on and fail on new ones. SynthGuard measures how well a detector holds up on generators it has never seen.

## Approach
1. Extract features from images with frozen pretrained models, CLIP and DINOv2. No fine tuning of the backbones.
2. Train a lightweight classifier on images from one generator.
3. Test on 6 unseen generators.
4. Fix the false alarm rate at 5% on real images, then measure how many AI images are caught (catch rate) and the AUC.
5. Repeat with 3 random seeds and average the results.

## Key results
| Finding | Result |
|---|---|
| Catch rate on unseen generators at a 5% false alarm cutoff, baseline | 0.725 |
| After adding 200 extra training images | **0.880** |
| Effect of a single image format on AUC | lowers AUC by 0.07 to 0.12 |

Results are averaged over 3 seeds. [Add the table of per generator results here.]

## Data
[Name the real image dataset, the training generator, and the 6 unseen generators. Mention the image count and the train and test split.]

## Repository structure
[Replace with your real files, for example:]
- `notebooks/` experiments and analysis
- `src/` feature extraction and training code
- `results/` tables and figures

## How to run
```bash
pip install -r requirements.txt
[command to extract features]
[command to train and evaluate]
```

## Limitations
1. Results depend on the 6 generators we tested and may not hold for new ones.
2. Image format affects accuracy, as shown above.
3. The classifier uses frozen features, so it may miss signals a fine tuned model could learn.
4. Work in progress: the paper is not yet published.

## Team
Janvi Kadam, Atharva Kandekar, Aanchal Chauhan.
Guide: Prof. Saguna Ingle, Department of Computer Science and Engineering, RAIT.
My part: [write 1 or 2 lines on what you personally built or ran].

## Contact
Janvi Kadam | kadjann08@gmail.com | linkedin.com/in/janvi-kadam-ai2025
