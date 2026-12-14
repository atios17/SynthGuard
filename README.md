# SynthGuard: AI Generated Image Detection
 
SynthGuard detects whether an image was made by an AI image generator. It is our final year major project at RAIT, DY Patil University (B.Tech, AI and Data Science). The research paper is in progress.
 
## Problem
Most detectors work well on the generators they were trained on and fail on new ones. SynthGuard measures how well a detector holds up on generators it has never seen, and tests what helps.
 
## Approach
1. Take real photos and fake images from the Tiny-GenImage dataset.
2. Extract features with two frozen pretrained models, CLIP (ViT-B/16) and DINOv2 (base), using the output of every transformer block. The backbones are not fine tuned.
3. Train a lightweight classifier on real images and images from one generator, Stable Diffusion 1.5.
4. Test on 6 generators never seen in training: ADM, BigGAN, GLIDE, Midjourney, VQDM and Wukong.
5. Set the decision cutoff so that 5% of real images are wrongly flagged (5% false alarm rate), then measure how many fake images are caught (catch rate) and the AUC.
6. Repeat the trained models with 3 random seeds and report the average and standard deviation.
 
We also compare against single layer baselines (CLIP last layer, which follows the UnivFD idea, and DINOv2 last layer), and test an extra branch that looks at image noise.
 
## Dataset
Tiny-GenImage on Hugging Face (`TheKernel01/Tiny-GenImage`), loaded with the `datasets` library.
1. Real images: 1,700 (about 1,000 for training and the rest for testing).
2. Training fake images: Stable Diffusion 1.5.
3. Test images: 200 per generator.
4. The threshold is set on held out real images, never on fake images.
 
## Key results
Average catch rate and AUC over the 6 unseen generators (5% false alarm rate):
 
| Model | Catch rate | AUC |
|---|---|---|
| CLIP last layer (UnivFD style) | 0.623 | 0.904 |
| CLIP all 12 layers | 0.807 | 0.977 |
| CLIP + DINOv2 all layers | 0.798 | 0.968 |
| Ours: frozen layers (3 seeds) | 0.862 | 0.960 |
 
**Image format matters.** When every image (real and fake) is re-encoded with the same JPEG quality 90, AUC on unseen generators drops by about 0.07 to 0.11 for the main models (for example CLIP all 12 layers 0.977 to 0.905).
 
**A little extra data helps a lot.** Adding 200 fake images from two more generators (100 from ADM and 100 from BigGAN) to training raised the catch rate on the four generators that stayed unseen (GLIDE, VQDM, Midjourney, Wukong) from **0.725 to 0.880** (CLIP all 12 layers).
 
## Repository contents
1. `SynthGuard_Stage1.ipynb` to `stage-8.ipynb`: experiments in order. Early stages are baselines, the middle stages add fair metrics (5% false alarm cutoff, 3 seeds) and robustness tests (JPEG, blur, resize), and the late stages test format neutral training and training on several generators.
2. `SynthGuard_Research_Paper.pdf`, `SynthGuard_IEEE_Final.pdf`, `ieee_conference_paper.pdf`: paper drafts.
3. `block diagram.png`, `transformer block.png`, `fake score.png`, `fig 2.png`: figures.
4. `SynthGuard_Explained_Simple.docx`: a plain language explanation.
5. `requirements.txt`: Python libraries.
 
## How to run
1. Use Google Colab or any machine with a GPU (the models run in half precision).
2. Install the libraries:
```bash
pip install -r requirements.txt
```
3. Open the notebooks in order, starting with `SynthGuard_Stage1.ipynb`, and run all cells. Each notebook streams the dataset from Hugging Face, extracts CLIP and DINOv2 features, trains the classifiers and prints the results tables.
4. A fixed seed (42) is used for data sampling. The trained models use seeds 0, 1 and 2.
 
## Limitations
1. Results depend on the generators tested and may not hold for new ones.
2. Image format (JPEG compression, blur, resizing) lowers accuracy.
3. Features are frozen, so signals that fine tuning could learn may be missed.
4. Each test generator has 200 images, so single numbers can move by a few points.
5. Work in progress: the paper is not yet published.
 

 
## Contact
Janvi Kadam | kadjann08@gmail.com | linkedin.com/in/janvi-kadam-ai2025
 
