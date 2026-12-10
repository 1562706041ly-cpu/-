# Implementation specs: DCC, OSBP, DANN + entropy threshold (from official code)

Purpose: faithful re-implementation of three open-set DA baselines on 1-D vibration windows
(2 known classes, 3 target-private "unknown" classes; ~90 labelled source windows, ~900-1400 unlabelled target windows).
Nothing is implemented here. All file:line references are relative to the cloned repos under
`/projects/sandbox/cmp2-work/ref/`. Papers were downloaded to `/projects/sandbox/cmp2-work/papers/` (PDF + extracted .txt).

## 0. Sources and exact versions

| Item | Repo / source | Commit |
|---|---|---|
| DCC (Li et al., CVPR 2021) | https://github.com/Solacex/Domain-Consensus-Clustering (official: README title "[CVPR2021] Domain Consensus Clustering for Universal Domain Adaptation"; paper link to reler.net) | `7e9712cca81856bd4767dd3b0c63662f6845c383` |
| OSBP (Saito et al., ECCV 2018) | https://github.com/ksaito-ut/OPDA_BP (README: "Official Implementation of Open Set Domain Adaptation by Back-propagation"; only VisDA code released) | `fae43145adf22588f825db68f0b6255534690853` |
| DANCE (Saito et al., NeurIPS 2020) | https://github.com/VisionLearningGroup/DANCE | `6d84da24961aca75b011ed5fe185f36c4a3c1b88` |
| DANN schedule reference implementations | thuml/CDAN `pytorch/network.py` (master `c904cd3f2fe092bb5175be1c5b6e42fa2036dece`); thuml/Transfer-Learning-Library `tllib/modules/grl.py`, `tllib/alignment/dann.py` (master `c4aa59eb565650a552b809411601d0589efbbfe4`) | fetched raw, not cloned |
| Papers | arXiv 2002.07953 (DANCE), 1804.10427 (OSBP), 1409.7495 (Ganin & Lempitsky DANN, ICML 2015), CVF open-access DCC paper | — |

Paths below: `DCC/` = `ref/Domain-Consensus-Clustering/`, `OSBP/` = `ref/OPDA_BP/`, `DANCE/` = `ref/DANCE/`.

---

## A. DCC — Domain Consensus Clustering

Entry: `DCC/office_run.py` / `DCC/officehome_run.py` → `trainer/dcc1_trainer.py:Trainer.train()`.
The trainer actually used is `trainer.dcc{version}_trainer` with `trainer: 'dcc'`, `version: 1` (`office_run.py:30`, `config/office.yaml:15-16`).

Note: `office_run.py:28` loads `"config/office.yml"` but the repo file is `config/office.yaml` (same for `officehome_run.py:25` / `oh.yaml`). The code does not run as-is without renaming; this does not change any hyperparameter.

### A.1 Overall training loop

`dcc1_trainer.py:76-87` (`optimize`) and `:89-117` (`train`):

```python
for i_iter in range(self.config.stop_steps):            # 3000
    losses = self.iter(i_iter)
    if not self.warmup or i_iter+1 >= self.config.warmup_steps:
        if (i_iter+1) % self.config.stage_size == 0:     # 200
            self.class_set = self.re_clustering(i_iter)
        if (i_iter+1) % self.config.val_freq == 0:       # 100
            self.validate(i_iter, self.class_set)
```

- Total iterations: `stop_steps = 3000` (both configs). The LR schedule uses `num_steps = 10000` (so LR never fully decays; see A.5).
- Stages: if `warmup` is False (Office config), clustering + matching is done once before training at step 0 (`train`, `:101-110`), then re-done every `stage_size = 200` iterations (`:84-85`), i.e. 15 clusterings over 3000 iterations. If `warmup` is True (OfficeHome config, `warmup_steps: 400`), iterations 0-399 are source-only CE (`iter`, `:29-31`), and the first clustering happens at `i_iter = 399` (because `(399+1) % 200 == 0` and `399+1 >= 400`), then every 200 iterations.
- Each iteration (`iter`, `:14-74`) accumulates gradients from three mini-batches and makes a single `optimizer.step()`:
  1. **Plain source batch** (`:19-27`): `batch_size = 36` random source samples, CE loss, `backward()`.
  2. **Class-aware cross-domain batch** (`:37-54`): from `ClassAwareDataset` (`dataset/class_dataset.py`). DataLoader `batch_size = num_sample`; each dataset item is one class with `num_pclass` source samples and `num_pclass` target samples pseudo-labelled to that class (`class_dataset.py:50-85`, sampling with replacement via `np.random.choice`, `:61-62`). So a batch = `num_sample × num_pclass` source + same number of target. Loss = `s_loss + lamb * cdd_loss` (`:53`), `backward()`. Office: 10 × 3 = 30 + 30; OfficeHome: 6 × 6 = 36 + 36.
  3. **Target cluster-aware batch** (`:58-72`): from `TargetClassAwareDataset` (`dataset/target_dataset.py:34-60`) over **all** target clusters (common and private), `num_sample` clusters × `num_pclass` samples each. Loss = prototypical regulariser (memory loss) × `ExpWeight(i_iter)`, `backward()`.
- Class indices in batches 2-3 are drawn by `index % n_classes` over a shuffled index range (`class_dataset.py:51-53`, `target_dataset.py:35-37`), so a batch can contain the same class/cluster more than once. With few classes this is almost certain (see Ambiguities).
- Augmentation (images): Resize 256, RandomCrop 224, RandomHorizontalFlip for training; CenterCrop for feature extraction/testing (`dataset/__init__.py:14-30`).
- Seeds: 1234 for torch/numpy/random (`init_config.py:67-71`).

### A.2 Target clustering and K search

Feature extraction:
- Target features: `gather_feats` (`base_trainer.py:101-123`) runs the model in eval mode over **all** target samples (test transform, `self.tgt_loader`, `:45`), takes the **bottleneck** output (256-d, after BatchNorm1d, before the final FC; `model/res50.py:23-24`, `:53`), then L2-normalises (`:121`).
- Source features and centres: `get_src_centers` (`base_trainer.py:361-394`): bottleneck features of all source samples, L2-normalised (`:381`); class centre = mean of normalised features, re-normalised (`:390-392`). Rows for classes with no samples stay zero (`:364-368`).

Clustering algorithm (`base_trainer.py:395-404`):
```python
kmeans = KMeans(n_clusters=num_centers, random_state=0).fit(feat)        # random init (k-means++)
kmeans = KMeans(n_clusters=num_centers, init=init, random_state=0).fit(feat)  # when K is fixed
score = sklearn.metrics.silhouette_score(feat, t_codes)   # computed, NOT used
```
- Plain Euclidean sklearn k-means on L2-normalised features (approximates spherical k-means). sklearn pinned at 0.24.2 (`requirements.txt`), so `n_init=10`, `init='k-means++'`. (VisDA/DomainNet switch to faiss spherical k-means, `:396-397`, `:406-418`; not relevant.)
- Initial centres are **not** the source class centres. During search, k-means++ with `random_state=0`. Once K is frozen, k-means is warm-started from the current memory bank (target prototypes) (`dcc1_trainer.py:247`).

K search (`dcc1_trainer.py:180-266`, `get_tgt_centers`):
- Start value: `init_center = num_classes` (number of source classes) at the first clustering round (`step == init_step`, where `init_step = 0`, or `warmup_steps-1` with warmup); at later rounds `init_center = interval` (`:184-191`). Later rounds therefore restart the search from K = `interval` (2 for Office, 5 for OfficeHome).
- Upper bound: `max_center = num_classes * max_search` (`:192`).
- Step: `n_center += interval` (`:237`).
- For each K: run k-means, compute the consensus score (below), keep the K with the highest mean score (`:229-231`).
- Early stop inside a round (`drop_stop`, `:234-236`): `detect_continuous_drop(score_his, n=drop=4, con=True)` (`:354-372`) is true when, in the last 4 scores, each is ≤ its predecessor at least 3 times. Then `final_n_center = n_center - interval*(drop-1)`, i.e. the K at the start of the drop run. That overrides the best-score K.
- Freezing K across rounds (`search_stop`, `:209-211`, `fix_k` `:340-352` with `n=2`): if the last 2 rounds chose the same K, the search is skipped from then on. K stays fixed, and k-means is initialised from the memory bank (`:246-251`).
- After the choice: `config.num_centers = K` and a new `Memory(K, 256)` is created (`:255-256`). Target centres are L2-normalised (`:265`).

Domain consensus score (`consensus_score`, `dcc1_trainer.py:134-178`):
```python
s_centers = F.normalize(s_centers); t_centers = F.normalize(t_centers)
simis   = s_centers @ t_centers.T
s_index = simis.argmax(dim=1); t_index = simis.argmax(dim=0)
inter   = [(i, s_index[i]) for i in src if (i, s_index[i]) in {(t_index[j], j)}]   # cycle-consistent pairs
for i, j in inter:
    p_i2j = mean_{source x of class i}  [argmax_k <x, t_center_k> == j]        # S^s(i,j)
    p_j2i = mean_{target x in cluster j}[argmax_c <x, s_center_c> == i]        # S^t(i,j)
    cu_score = (p_j2i + p_i2j) / 2
score = mean over inter of cu_score
```
- Cluster level: cycle-consistent matching (mutual nearest neighbours between source class centres and target cluster centres, cosine similarity).
- Sample level: for each matched pair, the fraction of source samples of class i whose nearest target centre is j, and the fraction of target samples of cluster j whose nearest source centre is i. These two fractions are averaged.
- Combination: an unweighted mean over matched pairs, regardless of cluster size. Unmatched clusters do not enter the score. If no pair is matched, the code divides by zero (`:174`).
- Paper Eq. 2-3 and §4.2 (dcc_cvf.txt l.301-350) agree with the code.

Memory bank (prototype bank), `utils/joint_memory.py` (this one is used; `dcc1_trainer.py:5` overrides the `utils/memory.py` import):
- `init(center)`: memory = L2-normalised target cluster centres (`:15-17`); refreshed at every re-clustering (`dcc1_trainer.py:121`).
- Update on every target batch, before the loss (`forward` → `update`, `:116-118`, `:39-61`, `:26-36`). The per-cluster batch centre is the normalised sum of normalised features, and the momentum is the cosine similarity between the old and the new centre:
  ```python
  w = (old_center * batch_center).sum(-1)       # cosine
  w = 1 - (1 - w) * flag                         # flag=0 if cluster absent from batch
  memory = normalize(w*memory + (1-w)*batch_center)
  ```
  The memory is used for the regulariser and for inference. The `momentum=0.9` ctor argument is unused.

### A.3 Common vs private clusters

`cluster_matching` (`dcc1_trainer.py:303-338`) and `target_filtering` (`:268-287`):
- Common pairs = cycle-consistent pairs `inter` from the chosen K, filtered: pairs whose target cluster has `≤ num_pclass` samples are dropped (`:278-279`).
- Target samples in retained common clusters get pseudo-label = matched source class (`filtered_cluster_label`, `:284-285`). These samples are the only target data in the CDD batch.
- `self.cluster_mapping = {target_cluster: source_class}` (`:324`). `global_label_set` = matched source classes (`:330`). Source classes without a match form `private_label_set` (`:326`), whose centres go to `memory.init_source` (unused because `joint=False`).
- Private target clusters (all unmatched clusters) are **not** used in CE or CDD. They **are** used in the prototypical regulariser: `self.cluster_label` gives every target sample its raw cluster id (`:333-336`). `init_target_dataset` samples from all K clusters (`:110`, `:131`). Their prototypes stay in the memory bank and define "unknown" at test time.

### A.4 Losses

Total (paper Eq. 6; code `iter`): `L = L_ce + λ·L_cdd + γ(i)·L_reg`, with L_ce applied twice per iteration (plain source batch and source half of the class-aware batch).

1. **Source CE** (`dcc1_trainer.py:25`, `:49`): `F.cross_entropy(logits, y)` on linear-classifier logits (no temperature, no label smoothing).
2. **CDD** (`utils/cdd.py`, built as `CDD(1, (5,5), (2,2), num_classes=len(class_set))`, `dcc1_trainer.py:106`, `:123`; called with `counter = [num_pclass]*num_sample` for both domains, `:46-48`), on **bottleneck features (not normalised)**:
   - Pairwise squared Euclidean distances (`cdd.py:144-153`).
   - For each (source class a, target class b) patch, the bandwidth is `gamma = sum(D_ss_a)+sum(D_tt_b)+2·sum(D_st_ab)` divided by `(n_s²+n_t²+2·n_s·n_t − n_s − n_t)` (`:32-40`, `:42-77`). That is the mean pairwise squared distance over the union of the two patches.
   - Multi-kernel Gaussian with `kernel_num=5`, `kernel_mul=2`: gammas = `gamma/2² · 2^i`, i=0..4, i.e. {γ/4, γ/2, γ, 2γ, 4γ}. Kernel = Σ_i exp(−D/γ_i), with D/γ clamped to [1e-5, 1e5] (`:79-98`).
     ```python
     base_gamma = gamma / (kernel_mul ** (kernel_num // 2))
     kernel_val = torch.sum(torch.exp(-1.0 * dist), dim=0)   # dist already divided by gamma_i
     ```
   - `mmd[a,b] = mean K_ss(a) + mean K_tt(b) − 2·mean K_st(a,b)` (`:188-202`). The means include diagonal (self) terms.
   - `intra = Σ_a mmd[a,a] / num_classes`, `inter = Σ_{a≠b} mmd[a,b] / (num_classes(num_classes−1))`, `cdd = intra − inter` (`:205-216`). If `num_classes == 1`, intra only (`:17`).
   - Normalisation uses `num_classes = len(class_set)` (number of matched common classes), while the matrix size is `num_sample`. These differ whenever `num_sample ≠ |common|`.
   - Weight `lamb = 0.1` (`config/*.yaml`, `dcc1_trainer.py:53`). Paper: λ = 0.1 for all datasets.
3. **Prototypical regulariser** (named `entropy_loss` in code; `joint_memory.py:116-126`):
   ```python
   feat  = F.normalize(feat); self.update(feat, label)
   simis = feat @ memory.T / t                 # t = 0.1
   loss  = F.cross_entropy(simis, cluster_label)
   ```
   It is CE over all K target prototypes (common and private) with temperature τ = 0.1 (`t: 0.1`). It acts on bottleneck features of target samples.
   Weight: `ExpWeight(i_iter, gamma=gm=3)` with **hard-coded `max_iter=5000`** (`dcc1_trainer.py:7-10`, `:70`):
   ```python
   step = max_iter - step;  w = exp(-gamma * step / max_iter)   # = exp(-3*(5000-i)/5000)
   ```
   This is a ramp-up from 0.0498 at i=0 to 0.301 at i=3000 (it would reach 1 at i=5000, but training stops at 3000). The paper text writes γ = e^{−ω·i/N} with ω = 3 and calls it a ramp-up. The code is the version actually run (exp(−3·(1−i/5000))).
4. No entropy-minimisation loss and no adversarial loss in `dcc1_trainer`.

### A.5 Optimisation and architecture

- Backbone: torchvision ResNet-50 ImageNet-pretrained, without its fc (`model/res50.py:31-37`), output 2048-d.
- Head `CLS` (`res50.py:6-28`): `Linear(2048,256) → BatchNorm1d(256)` = bottleneck (no ReLU, no dropout), then `Linear(256, num_classes)`. This is a **linear** classifier with no temperature and no weight normalisation. The bottleneck output is the feature used for clustering, CDD and memory. Code comment: "From thuml/Universal-Domain-Adaptation".
- `num_classes` = `cls_share + cls_src` (`office_run.py:44`). For Office OSDA this is 20 although the source has only 10 classes (`:35-38`, `:53`). Classifier outputs 10-19 are never supervised, and the source-centre rows 10-19 are zero vectors (see A.7).
- `fix_bn: True` → `freeze_bn` sets `requires_grad=False` only on **BatchNorm2d** affine params (`model/__init__.py:6-10`, `:26-29`). Running stats still update because the model is in train mode. BatchNorm1d in the head is trained.
- Optimiser (`dcc1_trainer.py:96`): `SGD(param_groups, lr, momentum=0.9, weight_decay=5e-4, nesterov=True)`. Param groups (`res50.py:60-63`): backbone `lr`, head `10·lr`.
- LR schedule (`utils/optimize.py:5-24`, called each iteration `dcc1_trainer.py:18`):
  `lr_i = lr0 · (1 + 10·min(1, i/10000))^(−0.75)`, with group 1 (head) = 10× that. Training stops at i = 3000, so the final factor is (1+3)^(−0.75) = 0.354.
- lr0: Office `1e-4`, OfficeHome `1e-3` (paper: 1e-4 for Office-31/VisDA, 1e-3 for OfficeHome/DomainNet).
- Batch size: `batch_size: 36` for the plain source batch (paper: "batch size 36"). Class-aware batches use `num_sample × num_pclass` (A.1).

### A.6 Open-set inference

`base_trainer.py:278-359` (`open_validate`, second definition; the first at `:194-276` is identical and is overridden):
```python
simi2cluster = normalize(neck) @ memory.T        # memory = current EMA target prototypes
clus_index   = simi2cluster.argmax(-1)           # nearest prototype
cls_pred     = classifier_softmax.argmax(-1)     # over all num_classes outputs
map_mask     = clus_index in cluster_mapping.keys()   # common clusters
pred_label   = where(map_mask, cls_pred, UNKNOWN=num_classes)
```
- A target sample is "unknown" iff its nearest target prototype (cosine, memory bank) is a **private** (unmatched) cluster. Otherwise, the label is the **classifier's** argmax, not the matched source class of the cluster. No threshold is involved.
- Which validation runs (`:125-136`): with `prior: False`, if `num_centers == len(cluster_mapping)` (every cluster matched), `close_validate` is used. It is a pure classifier argmax and never predicts unknown (`:157-192`). Otherwise `open_validate`.
- Native unknown clusters: yes, in effect. Each private prototype is a separate cluster, and `clus_index` holds the private-cluster id per test sample. The evaluation code then collapses all private clusters to the single label `num_classes`. The number of private clusters = K − |common|. It is a by-product of the consensus-score K search, which scores only the matched pairs, so the code does not tune it to the true number of unknown classes.
- Evaluation is transductive: `test_loader` is the same target set (`:40`). The code logs both "best" (max over validations, using test labels) and "last" (at `stop_steps`) results (`:139-153`, `save_txt` `:69-73`). Report "last" to avoid label leakage.
- Metrics: per-class mean accuracy including unknown (`acc`), `k_acc`, and the H-score of common_acc (sample-weighted over known classes) and unknown accuracy (`:333-353`).

### A.7 Config values (every hyperparameter)

Two config files exist (`config/office.yaml`, `config/oh.yaml`). The setting is chosen on the CLI (`setting=uda|osda|pda`, README). `uda` = OPDA/UniDA, `osda` = ODA.

| Key | Office-31 (`office.yaml`) | OfficeHome (`oh.yaml`) | Meaning / used at |
|---|---|---|---|
| fix_seed | True | True | seed 1234 |
| train / fix_bn / multi_gpu | True / True / False | same | |
| model / pretrained / bottleneck / extra | res50 / True / True / False | same | `extra` would add a K+1-th output (unused) |
| init_weight | None | None | |
| transfer_all | False | False, but forced to 1 at `officehome_run.py:44` | |
| trainer / version | dcc / 1 | dcc / 1 | |
| setting | uda (default) | uda (default) | overridden on CLI |
| lr | 1e-4 | 1e-3 | backbone; head ×10 |
| momentum | 0.9 | 0.9 | SGD nesterov |
| weight_decay | 5e-4 | 5e-4 | |
| power / gamma | 0.75 / 10 | 0.75 / 10 | inverse-decay LR |
| num_steps | 10000 | 10000 | LR schedule horizon only |
| stop_steps | 3000 | 3000 | actual training iterations |
| stage_size | 200 | 200 | re-clustering period (iterations) |
| warmup / warmup_steps | False / 400 | True / 400 | source-only warm-up |
| num_workers | 2 | 2 | |
| batch_size | 36 | 36 | plain source batch |
| num_pclass | 3 | 6 | samples per class per domain in class-aware batches; also min cluster size filter (`> num_pclass`) |
| num_sample | 10 | 6 | classes (clusters) per class-aware batch |
| interval | 2 | 5 | K search step and restart value |
| max_search | 3 | 5 | K_max = num_classes × max_search |
| drop_stop / drop / drop_con | True / 4 / True | same | stop round after 3 non-increasing scores among last 4 |
| search_stop | True | True | freeze K after 2 equal rounds |
| k_converge | True | True | not read by dcc1 trainer |
| t | 0.1 | 0.1 | prototype-regulariser temperature |
| lamb | 0.1 | 0.1 | CDD weight |
| gm | 3 | 3 | ExpWeight gamma (max_iter hard-coded 5000) |
| prior | False | False | choose open/closed validate automatically |
| val_freq / save_freq / print_freq | 100 / 2000 / 1 | 100 / 1000 / 1 | |
| CDD constructor | (layers=1, kernel_num=5, kernel_mul=2) | same | `dcc1_trainer.py:106` |
| feat_dim | 256 | 256 | `dcc1_trainer.py:98` |

Class splits set in the run scripts (`office_run.py:31-56`, `officehome_run.py:28-52`); `num_classes = cls_share + cls_src`:

| Setting | Office-31 share/src-private/total | OfficeHome | num_classes (Office/OH) | K range in 1st round (Office/OH) |
|---|---|---|---|---|
| uda (OPDA) | 10/10/31 → target-private 11 | 10/5/65 → 50 | 20 / 15 | 20..60 step 2 / 15..75 step 5 |
| osda (ODA) | 10/10/31 but `source_classes=[]` → source has 10 classes; target 0-9 + 20-30 | 25/0/65 → 40 | **20** (quirk) / 25 | 20..60 step 2 / 25..125 step 5 |

Later rounds restart at K = `interval` (2 / 5) with the same K_max.
Paper class splits (Table 3): Office OSDA 10/0/11, UniDA 10/10/11; OfficeHome OSDA 25/0/40, UniDA 10/5/50.

### A.8 Dataset-size-dependent pieces

| Piece | Where | Why it scales with data |
|---|---|---|
| K search range: start = num_classes / interval, max = num_classes·max_search, step = interval | `dcc1_trainer.py:188-192`, `:237` | With |Cs| = 2 and `max_search=3`, K_max = 6 and a 5-class target barely fits. A step of 2 or 5 is too coarse. |
| `drop=4` early stop | `:234` | Needs ≥4 candidate Ks to trigger. |
| `num_pclass`, `num_sample` | class-aware samplers | `num_sample` > number of common classes forces repeated classes in the CDD batch. `num_pclass` is also the minimum cluster size to count as common (`:278`). |
| `stage_size=200`, `stop_steps=3000`, `batch_size=36` | loop | Iterations per epoch differ: 90 source windows ≈ 2.5 iterations/epoch. |
| ExpWeight `max_iter=5000` hard-coded | `:7` | Tied to the original horizon, not to `stop_steps`. |
| Bottleneck 256, ResNet-50 pretrained, `fix_bn` on BN2d, head lr ×10 | `res50.py`, `model/__init__.py` | Image-specific. |
| k-means `n_init=10`, silhouette computed on all samples | `base_trainer.py:395-404` | Cheap at ~1000 samples. |

---

## B. OSBP — Open Set DA by Backpropagation

Only the VisDA script is released (`OSBP/README.md`). Entry `OSBP/trainer_osda.py`. `trainer_osda_sourceonly.py` is the same without the adversarial term.

### B.1 Network
- `get_model` (`utils/utils.py:5-15`): `net` default `'resnet152'` (`trainer_osda.py:21`); README example `--net alex`. The paper used AlexNet/VGG features with the backbone **not updated** (paper §4.1).
- ResNet generator `ResBase` (`models/basenet.py:108-147`): frozen ResNet features (2048-d) → `Linear(2048,u)+BN1d+ReLU+Dropout(0.5)` → `Linear(u,u)+BN1d+ReLU+Dropout(0.5)` (`:141-142`; `F.dropout` default p=0.5, active only in training). `u = unit_size = 1000` (trainer arg `trainer_osda.py:33`, passed at `:82`).
- AlexNet/VGG generators (`basenet.py:20-81`): FC 4096→100→100 with BN1d + LeakyReLU (+dropout). This matches the paper ("100 hidden units", "Batch Normalization and Leaky-ReLU").
- Classifier: a **single linear layer** with K+1 outputs. `ResClassifier`: `Linear(u, K+1)` (`basenet.py:150-164`). `Classifier` (Alex/VGG): only `fc3: Linear(100, K+1)` is used in `forward` (`:95-105`); fc1/bn1/fc2/bn2 are defined but unused. `num_class = 7` = 6 known + 1 unknown (`trainer_osda.py:78-79`). The unknown is the **last** index.
- GRL position: at the **input of the classifier** (between G and C), `C(feat_t, reverse=True)` → `grad_reverse(x, self.lambd)` (`basenet.py:160-163`, `:95-97`). GRL definition (`basenet.py:7-18`): forward identity, backward `grad * -lambd`.
- GRL coefficient: **constant 1.0**, `p = 1.0; C.set_lambda(p)` every iteration (`trainer_osda.py:121-122`). No schedule.

### B.2 Losses (`trainer_osda.py:116-131`, `utils/utils.py:31-36`)
```python
loss_s = CrossEntropy(C(G(x_s)), y_s)                 # over K+1 logits; y_s in 0..K-1
out_t  = softmax(C(G(x_t), reverse=True))
prob   = cat([sum(out_t[:, :K]), out_t[:, K]])        # [p_known, p_unk]
target = 0.5 (both columns)
loss_t = bce_loss(prob, target)
# bce_loss: -( mean(t*log(o+1e-6)) + mean((1-t)*log(1-o+1e-6)) )
```
Because p_known = 1 − p_unk, `bce_loss` equals the paper's Eq. 3 exactly:
`L_adv = −t·log p(K+1|x_t) − (1−t)·log(1 − p(K+1|x_t))`, with t = 0.5 (eps 1e-6). C minimises L_adv (pushes p_unk toward t). Through the GRL, G receives −∇ and maximises L_adv (pushes p_unk toward 0 or 1). Paper Eq. 4/5: C minimises `Ls + Ladv`, G minimises `Ls − Ladv`. Both losses are `backward()`ed separately, then both optimisers step once (`:119`, `:131-133`).

### B.3 Optimisation
- `get_optimizer_visda` (`utils/utils.py:18-28`): two SGD optimisers, `lr=1e-3` (`trainer_osda.py:19`), `momentum=0.9`, `weight_decay=5e-4`, `nesterov=True`. `opt_g` covers only `linear1, linear2, bn1, bn2` unless `--update_lower` is given (then all of G).
- No LR schedule (`adjust_learning_rate` exists at `utils.py:54-62` but is never called). Paper supp.: no decay.
- Batch 32 source + 32 target (`trainer_osda.py:13`). Unaligned loaders, independently shuffled (`data_loader/unaligned_data_loader.py:57-79`). An "epoch" ends once both loaders have been exhausted (`:47-50`), and a short final batch breaks the epoch (`trainer_osda.py:110-113`).
- Epochs: `--epochs 1000` default (`:15`). Paper supp.: Office batch 32, **500 epochs**, VisDA 10 epochs, digits batch 128 / 200 epochs.
- Augmentation: Scale 256, RandomHorizontalFlip, RandomCrop 224, for both source and target (`:47-61`).
- `G.train()` keeps the frozen backbone's BN running statistics updating (`:97`). This quirk follows from `model.train()` on the full G.

### B.4 Inference (`trainer_osda.py:152-183`)
`pred = argmax over K+1 logits`; index K means unknown. There is no threshold. The metric is the per-class accuracy mean over K+1 classes (OS) and the known-class mean (OS*) in the paper.

---

## C. DANN + entropy-threshold baseline (DANCE practice) and DANN GRL schedule

### C.1 DANCE unknown rejection (`DANCE/eval.py:6-45`)
```python
out_t = F.softmax(C1(G(x)))
entr  = -torch.sum(out_t * torch.log(out_t), 1)       # natural log, no eps
pred  = out_t.argmax(1); pred[entr > threshold] = unk_class
```
- `threshold = conf.train.thr`, passed from `train_dance.py:213-215`.
- The paper defines ρ = log(K)/2 with K = number of source classes (arXiv 2002.07953, §3.3, txt l.207-211). Config values match log(|Cs|)/2:
  - `configs/office-train-config_ODA.yaml:23` `thr: 1.15` = ln(10)/2 = 1.1513
  - `configs/officehome-train-config_ODA.yaml:23` `thr: 1.354025100551105` = ln(15)/2
  - `configs/visda-train-config_ODA.yaml:24` `thr: 0.895` = ln(6)/2 = 0.8959
  - `configs/office-train-config_OPDA.yaml:23` `thr: 1.49` ≈ ln(20)/2 = 1.4979
  - Exceptions: `configs/office-train-config_CDA.yaml:23`/`PDA` `1.71` = ln(31)/2, `officehome-…_PDA/CDA` `2.09` = ln(65)/2.
- **For our setting (|Cs| = 2): ρ = ln(2)/2 = 0.3466 nats.** The maximum entropy is ln 2 = 0.693.
- Baselines in DANCE: the paper says that, for all methods in the universal comparison, "we reject samples using the entropy of classifier's output" (txt l.276-292). It also says that DANN was implemented by the authors and tuned on OPDA A→D (supp., txt l.574). **The DANN code is not in the DANCE repo.** The paper does not state explicitly that the baseline threshold equals ρ. `eval.test` is the only rejection routine in the repo and it uses `conf.train.thr`, and the paper states that all comparisons use "the same hyper-parameters, batch-size, learning rate, and checkpoint" (l.284-285). So the defensible reading is: DANN + entropy > log(|Cs|)/2 → unknown.
- DANCE common training setup (shared by its baselines per l.284-285): ResNet-50, batch 36, 10,000 iterations, nesterov SGD momentum 0.9, wd 5e-4, lr 0.01 for new layers and ×0.1 for pre-trained (`multi: 0.1`), inverse decay `(1+10·i/10000)^−0.75` (`utils/lr_schedule.py:2-12`, `train_dance.py:103-125`, `:155-160`), class-balanced source sampler (`class_balance: true`, `data_loader/get_loader.py:19-25`), report the last checkpoint. DANCE's own classifier is cosine with T = 0.05 (`models/basenet.py:56-61`). Whether the DANN baseline used this classifier is not documented.
- DANCE's GRL (`models/basenet.py:9-20`) exists but is not used by `train_dance.py`.

### C.2 Ganin & Lempitsky DANN schedule
- Paper (arXiv 1409.7495, txt l.530-535): `λ_p = 2/(1+exp(−γ·p)) − 1`, γ = 10, p = training progress 0→1. LR `μ_p = μ0/(1+α·p)^β`, μ0 = 0.01, α = 10, β = 0.75, SGD momentum 0.9 (Appendix C, l.811-817). Office: domain classifier `x→1024→1024→2` on the 256-d bottleneck (l.804-806). Batch: half source, half target.
- thuml/CDAN `pytorch/network.py:10-11` (also used by AdversarialNetwork with `alpha=10, max_iter=10000`, 1024-1024-1 with Dropout 0.5):
  ```python
  def calc_coeff(iter_num, high=1.0, low=0.0, alpha=10.0, max_iter=10000.0):
      return 2.0*(high-low)/(1.0+np.exp(-alpha*iter_num/max_iter)) - (high-low) + low
  ```
  This equals Ganin's schedule with p = iter/max_iter.
- thuml TLLib `tllib/modules/grl.py:33-72` `WarmStartGradientReverseLayer` uses the same formula. Its DANN default is `alpha=1., lo=0., hi=1., max_iters=1000, auto_step=True` (`tllib/alignment/dann.py:62`). That is a much slower ramp (λ = 0.46 at iteration 1000, approaching 1 only asymptotically), so it does **not** reproduce Ganin's γ = 10. The TLLib `DomainDiscriminator` is in→1024→1024→1 with BN+ReLU and a sigmoid (`tllib/modules/domain_discriminator.py:29-44`).

---

## D. Ambiguities / adaptations needed for small 1-D data

Each item lists the decision and the most defensible choice. "Faithful" means it keeps the official mechanism and changes only what must change.

### D.1 DCC

1. **Backbone and bottleneck.** ResNet-50 is image-specific. Choice: use the same 1-D CNN feature extractor as the other compared methods, followed by DCC's head exactly: `Linear(d,256) → BN1d → Linear(256, 2)`, with the 256-d BN output used as the feature for clustering, CDD and memory. If d < 256, keep 256 anyway (the official dimension).
2. **No pretrained backbone → warm-up.** `office.yaml` clusters at step 0 on ImageNet features. With a randomly initialised 1-D CNN, step-0 clustering is meaningless. Choice: `warmup=True`, `warmup_steps=400` (the official OfficeHome option). This means source-only CE before the first clustering.
3. **LR groups.** Head ×10 assumes a pretrained backbone. Choice: if the backbone is trained from scratch, use a single LR for all parameters equal to the official head LR for the closer benchmark (Office: 1e-3). Keep nesterov SGD 0.9, wd 5e-4 and the inverse decay with `num_steps` = 10/3 × stop_steps (the same ratio as 10000/3000). Alternatively keep 10000/3000 literally. Document which.
4. **`fix_bn`.** It only touches BatchNorm2d, so it has no effect on 1-D (BN1d) models. Choice: do not freeze BN, which is equivalent to running the official code on a BN1d net.
5. **num_classes.** Use num_classes = |Cs| = 2. Do not copy the Office-OSDA quirk (20 outputs for 10 classes).
6. **K search range.** The official rule gives K ∈ {2,4,6} (interval 2, max_search 3). With 5 true target classes, step 2 can never hit K = 5, and `drop=4` cannot trigger on 3 candidates. Choice: `interval=1`, start at |Cs| = 2 in every round (the official code restarts at `interval`. With interval = 1 that would be K = 1, and `silhouette_score` would crash with 1 label). Set K_max = |Cs|·max_search with `max_search=5`, giving K ∈ {2..10}. Keep `drop=4`, `drop_con=True`, `search_stop=True` (freeze after 2 equal rounds). Report the chosen K per round.
7. **Class-aware batch composition.** With 2 common classes and `num_sample=10` or 6, CDD would see repeated class slots, and the inter-class term would push same-class groups apart. The normaliser `len(class_set)` would also mismatch. Choice: `num_sample = number of matched common classes` (≤ 2). Sample each class exactly once per batch (deterministic class-balanced sampler), with `num_pclass` chosen so the CDD batch ≈ the official size. With ~90 source windows (~45 per class), `num_pclass=9` gives 18 + 18. Do the same for the target cluster-aware batch: draw all K clusters once each, `num_pclass` per cluster (K ≤ 10, so ≤ 90 samples), or cap at 36. If only one common class is matched, CDD reduces to intra-only MMD (official behaviour, `cdd.py:17`).
8. **Minimum cluster size for "common".** The official rule is `> num_pclass`. If `num_pclass` changes, keep the coupling. Any value between 3 and 9 is negligible at ~1000 target samples.
9. **Iteration budget.** Official: 3000 iterations, re-cluster every 200, val every 100. At batch 36, 3000 iterations ≈ 100 target epochs (~1000 windows) and ≈ 1200 source epochs (90 windows). Choice: keep 3000/200 (faithful in optimisation steps; DA methods are compared at equal iterations), and set the ExpWeight horizon to `5000/3000 × stop_steps` if stop_steps changes. Alternatively, scale everything by target epochs. Do not tune on target labels.
10. **ExpWeight sign/horizon.** The paper text has γ = e^{−ω i/N}, the code has exp(−3·(5000−i)/5000). Choice: follow the code (ramp-up 0.05→0.30 over 3000 iterations).
11. **k-means.** sklearn KMeans(n_init=10, k-means++, random_state=0) on L2-normalised features. Set `n_init=10` explicitly, because sklearn ≥1.4 defaults to 1 when n_init is 'auto'. K-fixed rounds warm-start from the memory bank.
12. **Inference / output.** Unknown = the nearest memory prototype is unmatched; the known label comes from the classifier argmax. If all clusters are matched, the official code falls back to closed-set prediction (no unknowns). Keep that behaviour and report it. For unknown-class discovery metrics, the private-cluster index from the nearest prototype is the natural native output. K − |common| may differ from 3; report it as is rather than forcing K.
13. **Checkpoint.** Report the last iteration (the official code also logs "best" using target labels, which is leakage).
14. **Augmentation.** The image crops/flips have no 1-D equivalent. Choice: use the same 1-D training augmentation as the other compared methods (or none). Use un-augmented windows for feature gathering and testing (the official code uses the test transform for clustering).
15. **Degenerate matching.** With |Cs| = 2, cycle-consistent matching can return 0 pairs, which divides by zero at `consensus_score:174`. Choice: score such K as 0 (and skip it). If the final round has 0 pairs, skip CDD for that stage.

### D.2 OSBP

1. **Backbone trainability.** The official code freezes the pretrained backbone (`update_lower=False`). From scratch, there is nothing to freeze. Choice: train all of G (`--update_lower` behaviour). The paper's digits experiments, which are trained from scratch, also update the whole generator (supp. Table 7).
2. **Generator head.** Choice: 1-D CNN feature extractor → `Linear(d,100)+BN1d+(Leaky)ReLU+Dropout0.5 → Linear(100,100)+BN1d+ReLU+Dropout0.5` (paper: 100 hidden units; code ResNet path uses 1000, AlexNet path 100). Use 100 (the paper value, closer to small data).
3. **Classifier.** A single `Linear(100, K+1 = 3)`, with unknown at index 2.
4. **t and GRL λ.** t = 0.5, λ = 1.0 constant (no schedule), both as in the official code.
5. **Optimiser.** SGD lr 1e-3, momentum 0.9, nesterov, wd 5e-4, no decay. Batch 32 + 32 (90 source windows → sample with replacement or cycle the loader. The official loader cycles each domain independently).
6. **Training length.** The paper reports 500 epochs on Office, where an epoch = one pass over the larger domain. With ~1000 target windows and batch 32, that is ≈ 31 iterations/epoch × 500 ≈ 15k iterations. Choice: fix the iteration count to match the other methods' budget (e.g. the DANCE/DANN 10k iterations), and state it. Report the last checkpoint.
7. **Inference.** Argmax over 3 outputs. OSBP has no unknown sub-clusters. If unknown sub-cluster metrics are needed, cluster the predicted-unknown features post hoc and label it as an extension.

### D.3 DANN + entropy threshold

1. **Threshold.** ρ = ln(|Cs|)/2 = ln 2 / 2 = 0.3466 nats, with entropy over the K = 2 softmax outputs (natural log), `entropy > ρ → unknown` (strict inequality, as `eval.py:32`).
2. **GRL schedule.** Ganin's `λ_p = 2/(1+exp(−10p)) − 1`, with p = iter / total_iters (CDAN `calc_coeff` with `max_iter` = total iterations). Do not use the TLLib default (`alpha=1, max_iters=1000`), which is a different schedule.
3. **Domain discriminator.** `feat → 1024 → 1024 → 1` with ReLU + Dropout 0.5 and BCE on a sigmoid output (Ganin Office / CDAN). For ~1000 samples, a narrower 256-256 discriminator is a defensible size adaptation if 1024 overfits. Keep 1024 as the faithful default.
4. **LR schedule and optimiser.** `μ_p = μ0/(1+10p)^0.75`, μ0 = 0.01, SGD momentum 0.9 (Ganin). The DANCE setting uses the same inverse decay, wd 5e-4, nesterov, batch 36, 10k iterations, and the last checkpoint. From scratch, use a single LR group.
5. **Classifier type.** The DANCE repo does not specify the DANN baseline classifier. Choice: a plain linear classifier on a bottleneck (Ganin/CDAN standard). The entropy threshold applies to its softmax. A cosine classifier with T = 0.05 (DANCE's own) would sharpen softmax entropy considerably and change the meaning of ρ. Do not use it for the DANN baseline.
6. **Source sampler.** Class-balanced source sampling (DANCE `class_balance: true`). With 2 classes and ~45 windows each, this hardly matters, but it is cheap to match.
7. **Unknown sub-clusters.** Not produced natively, same as OSBP.

### D.4 Cross-cutting
- **Common budget/protocol.** Use the same 1-D backbone, the same augmentation, the same total iterations (or explicitly method-specific official counts), the last checkpoint, ≥3 seeds, and no target-label model selection.
- **Metrics.** Use the official open-set metrics: OS = per-class mean accuracy over K + 1 classes (DCC `acc`, OSBP/DANCE per-class mean), OS*, and the H-score. For DCC, H-score in code = harmonic mean of the **sample-weighted** known accuracy and unknown accuracy (`base_trainer.py:345-353`). Compute all metrics with one shared function across methods.
