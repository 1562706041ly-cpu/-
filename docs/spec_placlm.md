# PLA-CLM: implementation spec (reimplementation-grade)

Source: W. Wang, C. Li, Z. Zhang, J. Chen, S. He, Y. Feng, "Pseudo-label assisted contrastive learning model for unsupervised open-set domain adaptation in fault diagnosis", *Reliability Engineering & System Safety* 254 (2025) 110650, doi:10.1016/j.ress.2024.110650.

Text used: `/projects/sandbox/papers-new2/Wang 等 - 2025 - Pseudo-label assisted contrastive learning model for unsupervised open-set domain adaptation in faul.txt` (2878 lines).

**Citation convention.** `p.N` is the journal page. `L a–b` is the line range in the .txt file. Page breaks in the .txt are where "W. Wang et al. / Reliability Engineering… / N" appears: p1 L1–71, p2 L72–215, p3 L216–251, p4 L252–429, p5 L430–624, p6 L625–802, p7 L803–896, p8 L897–1052, p9 L1053–1387, p10 L1388–1400, p11 L1401–2076, p12 L2077–2081, p13 L2082–2361, p14 L2362–2366, p15 L2367–2401, p16 L2402–2449, p17 L2450–2734, p18 L2735–2763, p19 L2764–2878. Tables and figures float, so a table may be cited from a page where its caption is not.

**Labels.**
- **NOT SPECIFIED**: the paper gives no value or rule.
- **plausible default**: my suggestion. It does not come from the paper.
- **TYPO?**: the printed formula is internally inconsistent. The suspected intended form is given next to it.

---

## 0. Executive summary of what is and is not given

| Item | Paper value | Where |
|---|---|---|
| Encoder | 1-D ResNet-10, output feature length 128 | §3.1, p4 L259–261 |
| Momentum encoder | same structure as the encoder, EMA update, m NOT SPECIFIED | §3.1 p4 L257–259; Eq.28 p6 L719–725 |
| Classifier | "ensemble classifier composed of N linear binary classifier" | §3.1 p4 L261–263 |
| Sample length | 2048 (all three datasets) | Tables 2, 4, 6 |
| Normalisation | per-sample z-score | Eq.30, p8 L912–929 |
| Batch size | 256 | §4 p6 L769–770 |
| Iterations | "maximum of 10,000 iterations" | §4 p6 L769 |
| Classifier temperature T | "0.05 or 0.1, is advisable" (no single value) | §5.1 p13 L2082–2083 |
| Label smoothing ε | NOT SPECIFIED (only a sweep in Fig.14) | §5.1 |
| Contrastive temperature t | 0.07 | Eq.24 text, p6 L657 |
| Margin δ | NOT SPECIFIED | Eq.26, p6 L697–706 |
| α1..α4 | recommended 1.0 / 0.5 / 0.1 / 0.1 | §5.2 p15 L2367–2369 |
| Confidence threshold τ (pseudo-label) | NOT SPECIFIED ("predefined threshold") | §3.5 p5 L492 |
| TopK K | NOT SPECIFIED | §3.5 p5 L568–569 |
| DBSCAN | ε = 1.0, minPts = \|S_c^init\|/2 | Eq.23, p5 L601–611 |
| Queue length Lq | NOT SPECIFIED | Eq.18 |
| Optimizer / lr / wd | NOT SPECIFIED | (§4.1 p7 L824–826 says only that they are shared with baselines) |
| Augmentation parameters | NOT SPECIFIED (only the functional forms Eq.8–11) | §3.3 p4 L349–377 |
| Test rule | per-class 3σ threshold on source probabilities | Eq.29, p6 L736–760 |
| Code | No code URL. "The authors do not have permission to share data." | p19 L2774–2775 |

---

## 1. Problem setting, inputs, architecture

### 1.1 Problem setting
- **Spaces.** Source D_S = {(x_i^s, y_i^s) | y ∈ [1..N]} and target D_T = {(x_i^t, y_i^t) | y ∈ [1..M]}, with N ≤ M (Eq.1, p2 L195–212).
- **Unsupervised target.** Quote: "the labels yt i in the target domain remain invisible throughout" (p3 L220–221).
- **Unknowns merged.** Quote: "any additional OOD categories in the target domain are uniformly treated as the N + 1 class" (p3 L223–225). All unknown classes are therefore **merged into a single class N+1**, both for training (the OOD queue) and for evaluation (Eq.32).
- **Single source, single target, transductive.** The target samples used in training are the samples that are evaluated. A separate target train/test split is NOT SPECIFIED. The paper describes no held-out target set.

### 1.2 Input and normalisation
- **Raw 1-D vibration segments** of length **2048** (Table 2 p7/8 L1036–1049, Table 4 p11, Table 6 p13 L2127+; for CWRU: "segmenting them into samples of length 2048", p8 L897–898).
- **Channels.** One channel (single accelerometer). Quote: "time-series vibration signals collected using an accelerometer" (p7 L832–833). The paper does not state the channel count of the network input explicitly. **plausible default:** in_channels = 1.
- **Normalisation, Eq.30** (p8 L912–929). Quote: "preprocess the sample data through normalization". The formula is
  x_norm = (x − mean(x)) / sqrt( (1/L) Σ_i (x_i − mean(x))² ).
  This is a **per-sample z-score with population std (1/L)**. **TYPO?** Eq.30 sums i = 0..L, which is L+1 terms. Use i = 1..L.
- **Order with augmentation.** NOT SPECIFIED. **plausible default:** normalise first, then augment (augmentations are defined on x_i, Eq.8–11).
- **Windowing.** The overlap/stride used when segmenting is NOT SPECIFIED. CWRU gives 116 samples per class per load, DFIG gives 617–806 (Table 4), SQ gives 561 (Table 6).

### 1.3 Network
**Components.** Quote: "consists of an encoder f, a momentum encoder fm and a classifier h. The encoder and momentum encoder have identical network structures" (§3.1 p4 L257–259).

**Encoder f (also written f_e).** Quote: "one-dimensional ResNet-10 [34] as encoders, which transforms input raw signals into output feature vectors of length 128" (p4 L259–261).
- Exact layers, channels, kernel sizes, strides, pooling: **NOT SPECIFIED**. The paper only cites [34] (Liu et al., J. Manuf. Process. 2022).
- Feature dim = **128**.
- Whether the 128-d feature is L2-normalised: NOT SPECIFIED. Cosine similarity (Eq.6) normalises inside the losses anyway.

**Parameter count.** Quote: "The total number of trainable parameters is 1,833,796, which is approximately 7,163KB" (§5.4 p16 L2405–2406). 1,833,796 × 4 B / 1024 = 7,163.3 KB, which is consistent with fp32.

I computed (my own calculation, not in the paper) the count for the "standard" 1-D ResNet-10:
- conv1 k=7 (1→64, no bias) + BN
- 4 stages × 1 BasicBlock (two k=3 convs + BN each), channels 64/128/256/512
- 1×1 conv + BN downsample shortcuts when the channel count changes
- global average pool, then FC 512→128 with bias

This encoder has **1,816,768** trainable parameters. The gap of **17,028** decomposes exactly as 128×128+128 (=16,512, an extra 128→128 linear layer) plus 4×(128+1) (=516, a 128→4 linear head, e.g. N=3 known classes + 1 for DFIG, or 4 binary units). The decomposition is not unique. It does show that a standard 64-128-256-512 1-D ResNet-10 with a 128-d output is the right size. **plausible default:**

```
Conv1d(1,64,k=7,s=2,p=3,bias=False)-BN-ReLU-MaxPool1d(3,2,1)
Stage1: BasicBlock(64→64,  s=1)
Stage2: BasicBlock(64→128, s=2)  (1x1 conv s=2 + BN shortcut)
Stage3: BasicBlock(128→256,s=2)
Stage4: BasicBlock(256→512,s=2)
AdaptiveAvgPool1d(1) → Flatten → Linear(512,128)     # feature f ∈ R^128
```

Strides and maxpool are NOT SPECIFIED. Biases, BN running stats and the stride pattern do not change the parameter count (except bias terms).

**Classifier h.** Quote: "not a conventional linear classifier but an ensemble classifier composed of N linear binary classifier, where N represents the number of source domain categories" (p4 L261–263).
- Every equation that uses h applies a **softmax over N outputs** with temperature T (Eq.4 p4 L310–317, Eq.14 p5 L478–480), and κ normalises by log N (Eq.17).
- See ambiguity **A1**. **plausible default:** `Linear(128, N)` treated as N one-vs-rest linear scorers whose logits z_c are fed to softmax(z/T).
- There is no N+1-th logit. Unknown is decided only at test time (Eq.29).

**Projection heads.** None are described. Fig.2 (p3 L246–247) shows only encoder, momentum encoder, classifier and queue. All losses use the encoder features f(·) directly. NOT SPECIFIED beyond that. The 17,028-parameter remainder above *could* be a 128→128 head; treat that as speculation.

**Momentum encoder f_m.** It is not trained by the optimizer. Quote: "The momentum encoder's parameters are updated through momentum transfer from the encoder and are not directly trained" (p16 L2403–2405).

---

## 2. Loss terms

Total loss, **Eq.27** (p6 L711–718):
L_sum = L_c + α1·L_cl + α2·L_en + α3·L_bqc + α4·L_iqc

Quote: "update the parameters of the encoder fe and classifier h" (p6 L717–718).

### 2.1 Classification loss L_c (source only). Eq.2–4, §3.2 p4 L271–325
- **Formula.**
  - L_c = − Σ_{c=1}^{N} y'_c log p_c (Eq.3)
  - p_c = exp(z_c/T) / Σ_{c'} exp(z_{c'}/T) (Eq.4)
- **Soft label.** Quote: "yʹc = 1 −ε when the label of sample x is c, yic = ε/(N−1) otherwise" (p4 L319–321). This is non-standard smoothing: the off-classes get ε/(N−1), not ε/N.
- **T.** Quote: "T is a temperature scaling hyperparameter, which helps to sharpen the output probability distribution" (p4 L322–323). §5.1 p13 L2082–2083: "choosing an appropriate temperature coefficient, such as 0.05 or 0.1, is advisable". T = 0.02 was too low (p11 L1436). **plausible default:** T = 0.1 (or 0.05).
- **ε.** NOT SPECIFIED numerically. Fig.14 sweeps it, and the text says only that "Implementing a certain label smoothing threshold can significantly alleviate" overfitting (p13 L2087–2088). **plausible default:** ε = 0.1.
- **Samples.** The source batch (x^s, y^s) through f_e and h. Algorithm 1 L869–871. **TYPO?** Algorithm 1 cites "Eqs. (4) and (5)"; it means Eqs.(3)–(4).
- **Reduction.** Mean over the batch: NOT SPECIFIED, **plausible default**.

### 2.2 Cluster loss L_cl (target only). Eq.5–7, §3.3 p4 L327–348
- **Idea.** Quote: "augment the target domain sample xt to obtain x̃t and then require the encoder f to extract features from these two samples that are as similar as possible" (p4 L329–332).
- **sim.** Cosine similarity (Eq.6): sim(a,b) = a·b/(‖a‖‖b‖).
- **Printed Eq.7.** L_cl = 1 − f(x_t)·f(aug(x_t)) / (‖f(aug(x_t))‖‖f(aug(x_t))‖). **TYPO?** The denominator should be ‖f(x_t)‖‖f(aug(x_t))‖, i.e. L_cl = 1 − cos(f(x_t), f(aug(x_t))).
- **Encoder used.** "encoder f" (Eq.5). Algorithm 1 extracts target features with f_m (see ambiguity A2).
- **Reduction.** Mean over the target batch: **plausible default**.
- **Stop-gradient.** Whether there is a stop-gradient on one branch is NOT SPECIFIED. **plausible default:** gradient flows through both branches.

### 2.3 Entropy loss L_en (target only). Eq.12, §3.4 p4 L379–427
- **Printed Eq.12.** L_en = −H(sim(f_i^t, f_j^t)) = Σ_{i}^{B} Σ_{j≠i}^{B} sim(f_i^t, f_j^t) · log sim(f_i^t, f_j^t). Quote: "B denotes the batch size; ft i and ft j are extracted features from target domain samples" (p4 L422–424).
- **Motivation.** Quote: "we abandon the traditional definition of negative samples and instead design an entropy loss function" (p4 L412–413).
- **Problem.** Cosine sim lies in [−1,1], so log is undefined for sim ≤ 0. Normalisation by B(B−1) is NOT SPECIFIED. See A4.
- **Samples.** All pairs (i≠j) within the target batch.

### 2.4 Batch-queue contrastive loss L_bqc. Eq.24–25, §3.6 p5/6 L626–664
- **Formula.**
  - L_bqc = − log [ exp(sim*(f_c^T, f_c^Q)/t) / Σ_{d=1}^{N+1} exp(sim*(f_c^T, f_d^Q)/t) ] (Eq.24)
  - sim*(a,b) = (κ_a a · κ_b b)/(‖a‖‖b‖) = κ_a κ_b cos(a,b) (Eq.25). The printed "==" is a typo.
- **Positives and negatives.** Quote: "treats samples in the target domain that match pseudo-labels in the queue as positive samples and those that do not match as negative samples" (p5 L633–635).
- **t.** Quote: "It is set to 0.07 in our model" (p6 L657).
- **κ.** κ_a is the confidence of the target sample (Eq.17). κ_b is the confidence stored with the queue entry (1 for source prototypes).
- **Samples.** Target batch features with pseudo-label c (including c = N+1) against queue entries of all N+1 queues.
- How multiple entries per queue enter (prototype mean vs. all entries) is NOT SPECIFIED (A14).

### 2.5 Intra-queue contrastive loss L_iqc. Eq.26, p6 L665–706
- **Printed formula.** L_iqc = − Σ_{c=1}^{N+1} log [ exp(min(sim*(f_{ci}^Q, f_{cj}^Q)/t, δ)) / Σ_{d=1}^{N+1} exp(min(sim*(f_{ci}^Q, f_{dj}^Q)/t)) ].
- **TYPO?** The denominator's min has no second argument. **plausible default:** apply min(·, δ) to the positive terms in both numerator and denominator, and use plain sim*/t for negatives.
- **δ.** Quote: "δ is the margin that controls the similarity between positive samples, preventing them from clustering too tightly" (p6 L703–705). The value is NOT SPECIFIED. Because δ caps sim*/t, it is in logit units. **plausible default:** δ = 0.9/t ≈ 12.9, i.e. a cap at cos ≈ 0.9.
- **Samples.** Queue entries only. f_{ci}, f_{cj} are "different features stored in the queue labeled c" (p6 L699). f_{dj} is from "other queues with labels different from c" (p6 L700–701). t is the same as in Eq.24.

### 2.6 Weights α1..α4
- **Recommended values.** Quote: "the recommended default hyperparameters are α1 = 1.0, α2 = 0.5, α3 = 0.1, α4 = 0.1" (§5.2 p14/15 L2367–2369).
- **How they were tuned.** On CWRU 0HP→1HP with IF as OOD (p13 L2105–2106), "fix the other parameters and adjust each hyperparameter one at a time" (p13 L2102–2104). Fig.15 shows the sweep.
- **Per-dataset values.** NOT SPECIFIED. The paper never says it used different α for DFIG or SQ. **plausible default:** use the recommended values for all datasets.

### 2.7 Loss roles (Table 1, p6 L777–800)
| Loss | Role (Table 1, paraphrased) |
|---|---|
| L_c | source baseline; provides pseudo-label confidence |
| L_cl | clusters target samples |
| L_en | separates classes, helps OOD identification |
| L_iqc | uniform distribution within clusters |
| L_bqc | minimises domain shift; aligns categories including potential OOD |

---

## 3. Queues

### 3.1 Structure
- **N+1 queues.** Quote: "The pseudo-label queue is comprised of N+1 individual queues, each dedicated to storing samples from one of the N+1 categories" (§3.5 p5 L433–435).
- **Contents.** Each entry is a feature vector plus a confidence κ: "storing features extracted by the encoder as well as the confidence of the corresponding pseudo-label" (p5 L437–439).
- **Queue length** L_q (it appears as the upper summation index in Eq.18): **NOT SPECIFIED**. **plausible default:** L_q = 32–64 per class, FIFO.
- **Initialisation.** Algorithm 1 says only "Initialize queue Q" (p7 L863). The content is NOT SPECIFIED. **plausible default:** empty queues; skip empty queues in L_bqc / L_iqc and in I_d. Optionally run a few source-only iterations first to fill queues 1..N.
- **Momentum on queue entries.** None. Entries are FIFO-replaced, not EMA-updated. NOT SPECIFIED otherwise. The only momentum in the model is the encoder EMA (Eq.28).
- **Detach.** Not stated. Standard practice is that queue entries are detached tensors, which is consistent with Table 9 and with "pseudo-label queue … does not need to be saved" (p16 L2408–2409). **plausible default:** detach.

### 3.2 Source enqueue (Eq.13, p5 L441–470)
- **Per-class prototypes.** Source features go into queue y^s with κ = 1. Quote: "instead of enqueueing features individually, we enqueue prototypes of features from a batch" (p5 L443–444).
- **Mixing.** f_c^q = Σ_{i}^{M} ω_i f_i^s over samples with y_i^s = c, with Σ ω_i = 1. Quote: "we use random linear interpolation for feature augmentation of the source domain" (p5 L445–446). "When all ωi are equal, this corresponds to an average summation" (p5 L469).
- **Distribution of ω.** NOT SPECIFIED. **plausible default:** ω ~ Dirichlet(1,…,1).
- **Prototypes per class per batch.** NOT SPECIFIED. **plausible default:** one per class present in the batch.
- **Encoder.** Source features come from f_e (Algorithm 1 L869: "fs = fe(xs)"). Detach before enqueueing. **TYPO?** Algorithm 1 L872 cites "Eq. (12)" for this step; it means Eq.(13).

### 3.3 Target enqueue (Eq.14–23, p5 L472–617)
1. **Momentum features and probabilities.** p^t = softmax(h(f_m(x^t))/T) (Eq.14), and ŷ^t = argmax_i p_i^t (Eq.15). Quote: "We extract features of the target domain samples using the momentum encoder" (p5 L474–475).
2. **Confidence gate.** Quote: "When maxipt i = pt yt > τ (where τ is a predefined threshold), the prediction is considered reliable" (p5 L491–493). τ is NOT SPECIFIED (A6).
3. **Prototype per pseudo-class.** f_c^q = (1/M) Σ f_m(x_i^t) for samples with ŷ_i^t = c (Eq.16, p5 L509–514). Quote: "average the extracted features of samples with the same pseudo-label within a batch" (p5 L495–496).
4. **Confidence κ** (Eq.17, p5 L522–531): κ = 1 − H(p)/log N = 1 + Σ_i p_i log p_i / log N. N is "the dimensionality of the classifier's output" (p5 L533–534).
   - How the κ of a prototype is formed from its members' κ is NOT SPECIFIED. **plausible default:** mean κ of the samples that were averaged.
5. **OOD selection** (Eq.18–21) and **DBSCAN screening** (Eq.22–23) are applied as part of this enqueue step. Algorithm 1 L884–885: "Enqueue ft to Q as Eqs. (16)-(23)". Details are in §4 below.
6. **OOD entries.** Quote: "the pseudo-labels of the sample features in SOOD are set to N + 1, and they are placed into the (N + 1)th queue" (p5 L578–580). Whether these are enqueued individually or as a prototype is NOT SPECIFIED (A12).

---

## 4. Pseudo-labelling and OOD screening

All indicators are computed on target samples using p^t from Eq.14 and features f^t from f_m.

**Distance indicator I_d** (Eq.18, p5 L540–550): I_d = max_c Σ_{i}^{L_q} sim(f^t, f^q_{ci}). Quote: "measures the proximity of a sample to the nearest category prototype within the queue" (p5 L541–542).
- The sum runs over the L_q entries of queue c. With equal-length queues, sum and mean give the same ordering.
- Whether c ranges over 1..N or 1..N+1 is NOT SPECIFIED. **plausible default:** c ∈ 1..N, since "category prototype" refers to the known classes.
- sim is plain cosine (Eq.6), not κ-weighted.

**Probability indicator I_p** (Eq.19, p5 L551–557): I_p = max_i p_i. Quote: "captures the highest probability value assigned by the model to any class" (p5 L552–553).

**Entropy indicator I_h** (Eq.20, p5 L558–565): I_h = −H(p) = Σ_i p_i log p_i.

**TopK and intersection** (Eq.21, p5 L566–577). Quote: "Lower values of these indicators signify a higher probability of a sample being OOD … sort the samples in the target domain in ascending order based on each I, and use the TopK algorithm to select the top K samples" (p5 L566–569).
- S_OOD = S_d ∩ S_p ∩ S_h. In other words, each S is the K samples with the **lowest** value of that indicator.
- **K: NOT SPECIFIED.** The sort pool is also NOT SPECIFIED: the current target batch, or the whole target set. **plausible default:** current batch of 256, with K = ⌈B/(N+1)⌉ (uniform prior over N+1 classes, no target-label leakage). See A8.

**DBSCAN secondary screening** (Eq.22–23, p5 L581–617). Quote: "we apply the density-based spatial clustering of applications with noise (DBSCAN) [35] for secondary screening of samples that have been assigned pseudo-labels of known classes" (p5 L585–588).
- S_c^init = {f_i^t | ŷ_i^t = c}, and S_c^fin = DBSCAN(S_c^init, ε, q = |S_c^init|/2).
- **eps.** Quote: "ε is the maximum distance between two samples for one to be considered as in the neighborhood of the other, here set as 1.0" (p5 L608–610). This ε is DBSCAN eps and is distinct from the label-smoothing ε.
- **minPts.** Quote: "q is the minimum number of points required to form a dense region, here set as half the of elements in Sinit c" (p5 L610–612).
- **Distance metric: NOT SPECIFIED.** **plausible default:** Euclidean on L2-normalised 128-d f_m features. On unit vectors, eps = 1.0 means cos ≥ 0.5. On raw (un-normalised) features eps = 1.0 has no fixed meaning.
- **Feature space.** f^t, the f_m encoder output (128-d). This is implied by Eq.22 using f_i^t, and by "Extract features ft = fm(xt)" in Algorithm 1 L876.
- **Points kept.** NOT SPECIFIED. **plausible default:** keep points with a DBSCAN label ≠ −1, i.e. core + border points (A10).
- **Fate of rejected points.** NOT SPECIFIED. The paper says only "To exclude potential OOD samples" (p5 L584–585). **plausible default:** do not enqueue them anywhere.
- **Cost.** Screening costs about 24% of iteration time (Table 9 p17, "No screening" 76.0%).

**When pseudo-labels are recomputed.** Every iteration, on the current target batch (Algorithm 1 loop body p7 L874–885). No epoch-level relabelling is described.

---

## 5. Training schedule

| Item | Value | Source |
|---|---|---|
| Optimizer | NOT SPECIFIED (Algorithm 1 input "optimizer", L861–862). **plausible default:** Adam, lr 1e-3 | — |
| lr / lr schedule | NOT SPECIFIED. §4.1 p7 L824–826 says only that baselines used the "same … training parameters (epochs, batch size, learning rate, etc.)" | — |
| Weight decay | NOT SPECIFIED. **plausible default:** 0 or 1e-4 | — |
| Momentum m (Eq.28) | NOT SPECIFIED. Quote: "m is the momentum hyper-parameter that smoothens parameter update" (p6 L724). **plausible default:** 0.99 (0.999 is common in MoCo but slow for 10k iters) | p6 L719–725 |
| Batch size | 256. Whether this is per domain or the total is NOT SPECIFIED. **plausible default:** 256 source + 256 target | p6 L770 |
| Iterations | "trained for a maximum of 10,000 iterations". Early stopping and the criterion for stopping are NOT SPECIFIED | p6 L769–770 |
| Warm-up stages | None described. Algorithm 1 applies all losses from iteration 1 | p7 L863–891 |
| Hardware / SW | RTX 4070, Python 3.10, PyTorch 2.0.1, CUDA 11.8 | p7 L826–827 |
| Time | ≈195–197 ms/iter (Table 9) | p17 |

**Momentum update, Eq.28** (p6 L719–723). Printed form: θ_fe ← m θ_fm + (1−m) θ_fe. **TYPO?** The text says "fe pass its parameters to the moment encoder fm" (p6 L721), so the intended rule is θ_fm ← m θ_fm + (1−m) θ_fe. Whether BN buffers are copied is NOT SPECIFIED.

**Augmentations** (Eq.8–11, p4 L349–377). Quote: "four techniques: random noise(RN), amplitude scaling(AS), dropout (DO), and sequence reversal(SR)".

| Aug | Formula | Params given | plausible default |
|---|---|---|---|
| RN | x_i + n_i, n_i ~ N(0, σ²) | σ NOT SPECIFIED (no SNR given) | σ = 0.05 on z-scored signal |
| AS | s_i·x_i, s_i ~ U(a,b) | a, b NOT SPECIFIED. The subscript i suggests per element, but the text calls it "a random scaling factor" | one scalar per sample, U(0.8, 1.2) |
| DO | x_i·d_i, d_i ~ Bernoulli; "takes a value of 0 with probability p" (p4 L376–377) | p NOT SPECIFIED | p = 0.1 |
| SR | x_{L−i+1} (time reversal) | probability NOT SPECIFIED | apply with prob 0.5 |

How the four are combined (all at once, or one chosen at random) is NOT SPECIFIED. **plausible default:** apply RN→AS→DO always and SR with prob 0.5. Table 9 notes that "computing Lcl with additional data augmentation" costs about 21% of the time (p16 L2425–2427).

---

## 6. Test-time decision (§3.8, Eq.29, p6 L728–760)

- **Threshold.** τ_c = μ(p_c^s) − 3σ(p_c^s). "p_c^s is model's predicted probability for source domain samples of category c" (p6 L754–755).
- **Decision.** Quote: "When the model's predicted probability for a target domain sample belonging to category c is less than the τc, i.e. pt c < τc, the sample is considered an OOD sample" (p6 L757–760).
- **Per class.** Yes, there is one τ_c per known class.
- **Which probabilities.** NOT SPECIFIED precisely. **plausible default:** for each source sample whose true label is c, take p_c (the softmax-with-T probability of its own class). μ and σ are taken over those samples.
- **Which source samples.** NOT SPECIFIED. **plausible default:** the full source training set after training. There is no source val split.
- **train vs eval mode.** NOT SPECIFIED. **plausible default:** eval mode (BN running stats, no augmentation) for both source and target.
- **Which encoder.** Algorithm 1 outputs "Trained encoder fe" (p7 L892). §5.4 says "only the encoder is needed for subsequent OOD detection" (p16 L2407–2408), but h is also needed to produce p. **plausible default:** f_e + h with the same T as in training.
- **Rule applied to the argmax class.** ŷ = argmax_c p_c^t. If p_ŷ^t < τ_ŷ, then ŷ ← N+1 (unknown). Otherwise keep ŷ.
- **Label for unknown.** N+1 (§2.1 p3 L223–225; Eq.32).
- **Edge case.** If σ is large, τ_c ≤ 0 and nothing is rejected. Not discussed in the paper.

---

## 7. Algorithm 1 (p7 L844–892), reproduced with fixes noted

```
Input: source S={(xs,ys)}, target T={xt}, encoder fe, momentum encoder fm, classifier h, max iters, optimizer
Initialize queue Q                                            # N+1 FIFO queues; content NOT SPECIFIED
for i = 1..iter:
  # Source domain
  (xs, ys) ← source batch
  fs = fe(xs);  ps = h(fe(xs))
  Lc(ps, ys)                         # paper: "Eqs. (4) and (5)" → actually Eqs.(3)-(4)
  enqueue fs to Q (Eq.13 prototypes; paper writes Eq.(12)), κ = 1
  # Target domain
  xt ← target batch
  ft = fm(xt);  pt = h(fm(xt))       # Eq.14 uses softmax(·/T)
  x̃t = aug(xt) (Eq.8-11);  Lcl (Eq.7)
  Len (Eq.12)
  ŷt = argmax(pt);  κ (Eq.17)
  if max(pt) > τ:  enqueue ft to Q as Eqs.(16)-(23), with κ   # TopK∩ → queue N+1; DBSCAN for known
  Lbqc (Eq.24);  Liqc (Eq.26)
  # Update
  Lsum = Lc + α1 Lcl + α2 Len + α3 Lbqc + α4 Liqc   (Eq.27)
  backprop; update fe, h
  fm ← m·fm + (1−m)·fe               (Eq.28, corrected direction)
Output: trained encoder fe
```

**Recommended concrete order per iteration** (my resolution of A2, A7, A14):
1. Compute `zs = fe(xs)` and `L_c`.
2. Compute `zt = fe(xt)` and `zt_aug = fe(aug(xt))`. These carry gradients for L_cl, L_en and the L_bqc query.
3. Under `no_grad`, compute `mt = fm(xt)` and `pt = softmax(h(mt)/T)`, then I_d, I_p, I_h and κ.
4. Form S_OOD by TopK-intersection over the batch.
5. For non-OOD samples with max p > τ, group them by ŷ, run DBSCAN per class, and keep the survivors.
6. Compute L_bqc using zt (grad) of the labelled samples (survivors plus S_OOD with label N+1) against the queue *before* this iteration's enqueue. Then compute L_iqc on the queue.
7. Enqueue: source prototypes (κ=1), target survivor prototypes (mean κ) and OOD entries (detached).
8. Compute L_sum, step the optimizer, then EMA-update f_m.

There is a subtlety. L_iqc as printed has inputs only from the queue. If queue entries are detached it has **no gradient**. Choices:
- (a) Keep the current batch's prototypes un-detached when computing L_iqc, then detach when storing.
- (b) Accept that L_iqc acts only through current-batch entries.

**plausible default:** (a). Table 9 shows that removing L_iqc saves about 1.5% of time, which suggests it is cheap.

---

## 8. Datasets, settings, metrics

**Datasets.** Experiments use **three** datasets, although the abstract and §4 say "two datasets" (p1, p6 L763).

**CWRU (§4.2, Table 2)**
- Drive-end bearings, 10 classes: NC, IF/OF/RF × 7, 14, 21 mils.
- 116 samples per class per load, length 2048.
- Sampling rate: "12000 Hz" in the text (p7 L835) but "12800Hz" in Table 2, after "We resampled the vibration signals" (p7 L843).
- Source is 0HP. Targets are 1HP, 2HP and 3HP.
- OOD is all three severities of one fault type (IF, OF or RF). Quote: "the source domain includes seven health states, and the target domains comprise ten health states, including three OOD faults" (p8 L937–939).
- So N = 7, and the target has 10 classes, with the 3 unknown subclasses merged to N+1. That gives 9 settings (Table 3).

**DFIG (§4.4, Tables 4–5)**
- Cylindrical roller bearings, 12800 Hz, classes NC/IF/OF/RF.
- Speeds 900, 1000 and 1100 rpm, with unequal class sizes (Table 4).
- One fault removed from the source, so N = 3 and the target has 4 classes.
- Six speed transfers in Table 5. **TYPO?** "1100rpm-900rpm" appears twice (L1878, L1976); the second is presumably 1100→1000.

**SQ (§4.5, Tables 6–7)**
- Spectra Quest motor bearings, 25600 Hz, classes NC, IF-1..3, OF-1..3, 561 samples per class per frequency.
- Domains 29 Hz and 39 Hz. The text says "three different operating conditions" (p9 L1067), but Table 6 lists only two.
- OOD is one severity level, which means two unknown subclasses (IF-k and OF-k). So N = 5 and the target has 7 classes.
- **TYPO?** Table 7's caption says "DFIG dataset" but the content is SQ (29Hz↔39Hz).

**Splits / repeats.** No train/test split and no number of runs or seeds are reported. NOT SPECIFIED.

**Metrics** (Eq.31–33, p8 L943–963):
- Acc_k = |{ŷ_i = y_i ∧ y_i ≤ N}| / |{y_i ≤ N}|
- Acc_u = |{ŷ_i = y_i = N+1}| / |{y_i = N+1}|
- Acc_t = |{ŷ_i = y_i}| / |{i}|

These are **sample-wise** (micro) accuracies.

The paper does **not** report OS*, UNK or H-score.
- Acc_k is the micro analogue of OS*; OS* is usually class-averaged over known classes.
- Acc_u equals UNK.
- If you need an H-score, compute H = 2·Acc_k·Acc_u/(Acc_k + Acc_u) yourself. The paper does not provide it.

**Ablation (Table 8, DFIG 900→1000 and 900→1100).** Average Acc_t:
- Origin 90.0
- no L_cl 88.5
- no L_en 87.2
- no L_bqc 83.7
- no L_iqc 85.0
- no screening 82.3 (Acc_u 72.6)

**TYPO?** In the 900→1100 / IF row, the "No Lbqc" through "No screening" cells repeat the 900→1000 / RF row.

**Sensitivity.** Fig.13 (T), Fig.14 (ε) and Fig.15 (α) are all on CWRU 0→1HP. §5.1 refers to "validation accuracy in the target domain" (p11 L1430–1432), which implies target labels were used for these sweeps.

---

## 9. Code availability
No GitHub link or code URL appears anywhere in the text. The only URL is the DOI (p1 L69). The Data availability statement reads: "The authors do not have permission to share data" (p19 L2774–2775). There is no code statement. Official code: **not available / not mentioned**.

---

## 10. Ambiguities a reimplementer must decide

| # | Ambiguity | Most defensible choice | Why |
|---|---|---|---|
| A1 | The classifier is called an "ensemble of N linear binary classifiers", but every equation uses a softmax over N outputs | `Linear(128,N)` + softmax(z/T). Optional variant: N sigmoid one-vs-rest heads trained with BCE plus label smoothing | Eq.3, 4, 14 and 17 all assume an N-way softmax. A linear N-output layer is N linear scorers |
| A2 | Encoder used for the target losses. Algorithm 1 uses f_m(x^t) (no gradient), while Eq.5 says "encoder f" | f_e for L_cl, L_en and the L_bqc query. f_m (no_grad) for pseudo-labels, indicators, DBSCAN and the target queue | Losses on f_m features have no gradient (f_m "not directly trained", p16). This is the MoCo convention |
| A3 | Eq.7 denominator typo | 1 − cos(f(x), f(aug x)), batch mean | Eq.5–6 define cosine similarity |
| A4 | Eq.12 needs log of a cosine that can be negative; sign and normalisation are unclear | Literal form with s = clamp(cos, 1e-6, 1), L_en = mean_{i≠j} s log s. Alternative: map s = (cos+1)/2 | Keeps the paper's formula. Minimising s·log s pushes off-diagonal similarities from 1 toward 1/e, which is "separating" without forcing negatives |
| A5 | ω in Eq.13 | Dirichlet(1), one prototype per present class per batch | "random weight factors that sum to one" |
| A6 | Pseudo-label threshold τ is unspecified, and it interacts with a small T | τ = 0.9 (with T=0.1) | With T ≤ 0.1 the softmax is sharp. Label smoothing limits overconfidence on source data. A high τ keeps queue purity |
| A7 | Order of the τ gate vs. the OOD TopK. OOD samples have low max p, so gating first would remove them | Run TopK-intersection on the **whole** target batch. Apply τ and DBSCAN only to the remaining known-labelled samples | Otherwise S_OOD would almost always be empty |
| A8 | K unspecified; pool unspecified | Per batch, K = ⌈B/(N+1)⌉ | No label leakage. The intersection of three top-K sets shrinks the set further, so a generous K is safe |
| A9 | Range of c in I_d; sum vs mean | c ∈ 1..N, mean over queue entries | "nearest category prototype". Mean is invariant to queue fill level |
| A10 | DBSCAN metric, feature normalisation, which points survive | sklearn DBSCAN(eps=1.0, min_samples=max(2, ⌈\|S\|/2⌉), metric='euclidean') on L2-normalised f_m features. Keep label ≠ −1. If \|S\| < 4, keep all | eps=1.0 is only meaningful on a bounded (unit-sphere) space. minPts=\|S\|/2 is the paper's rule |
| A11 | κ for a prototype | Mean member κ (Eq.17, log N with N = #outputs) | Prototype = mean of members |
| A12 | OOD queue entries per sample vs. prototype; κ for OOD entries | Enqueue the S_OOD mean as one prototype per batch (κ = its mean Eq.17 confidence). Option: per sample | Symmetric with the known queues and prevents the OOD queue from being flooded. The literal text ("sample features … placed") favours per sample, so make it configurable |
| A13 | Queue length and initialisation | L_q = 64 per class, start empty, mask empty queues. Optionally 1 epoch of L_c-only warm-up | Not given. Masking avoids NaN in the softmax denominators |
| A14 | L_bqc with multi-entry queues | Positive = κ-weighted cos to the mean of queue c. Denominator = all N+1 queue means (ProtoNCE). Alternative: SupCon over all entries | Eq.24 indexes only by class (f_c^Q, d = 1..N+1), i.e. one term per class |
| A15 | L_iqc denominator typo and the units of δ | SupCon over queue entries. Positives use min(sim*/t, δ), negatives use sim*/t, and the denominator includes positives. δ = 0.9/t | δ sits inside min with sim*/t, so it is in logit units |
| A16 | Eq.28 direction and m | θ_fm ← m θ_fm + (1−m) θ_fe, m = 0.99. Copy BN buffers too | The text states the direction. 10k iterations is short |
| A17 | Test probabilities and mode | Eval mode, softmax(h(f_e(x))/T). τ_c from source training samples of class c using p_c. Reject if p_ŷ < τ_ŷ | The most direct reading of Eq.29 |
| A18 | Augmentation parameters and composition | σ=0.05, AS U(0.8,1.2) per sample, DO p=0.1, SR prob 0.5, applied in sequence | Mild settings on z-scored data |
| A19 | ε (label smoothing) and T | ε=0.1, T=0.1 | §5.1 recommends T ∈ {0.05, 0.1}. ε>0 is needed (Fig.14) |
| A20 | Optimizer, lr, wd | Adam, lr 1e-3, wd 0 (or 1e-4), constant lr | Common for 1-D ResNets on bearing data. The paper is silent |
| A21 | Batch composition | 256 source + 256 target per iteration, sampled with replacement / reshuffled | "batch size set to 256", and Algorithm 1 draws one batch per domain |
| A22 | Stopping and model selection | Train the full 10k iterations and report the last checkpoint | Target-validation selection would leak labels (§5.1 used target validation for its sweeps) |
| A23 | Target train/test split | Transductive: the same unlabeled target set is used for training and evaluation | No split is described. This is standard in UDA fault papers |
| A24 | Normalisation index typo (i=0..L) | Population z-score over the L samples | Eq.30 intent |
| A25 | Encoder layer details | Standard 1-D ResNet-10 (§1.3). This reproduces about 1.82M of the 1.83M parameters | Matches the reported parameter count |
| A26 | When to start the contrastive losses (the queue is empty early on) | Start L_bqc / L_iqc once every known queue has ≥ 1 entry. The OOD queue term is optional until it is non-empty | Avoids degenerate softmax denominators. The paper describes no warm-up |
