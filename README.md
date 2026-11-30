# Depth-Blind by Design

**An interpretability autopsy of a frozen Kepler transit classifier on TESS**

Code, deployed checkpoint, per-target results, training logs and a number-checking script for the
paper of the same name, accepted at the NeurIPS 2026 workshop *Interpretability for Discovery:
Understanding and Discovering Novel Knowledge in AI Models* (Atlanta, 12 December 2026).

[Paper (OpenReview)](https://openreview.net/forum?id=FsXDGS0hb9) |
[NeurIPS page](https://neurips.cc/virtual/2026/loc/atlanta/164256) |
[Citation](#citation)

---

## Summary

A two-view convolutional classifier is trained on Kepler, frozen, and deployed unchanged on three
TESS populations. Three questions are asked of the deployed system, and each is answered by an
intervention rather than read off the architecture.

| Probe | Question | Answer |
|---|---|---|
| 1 | What does the deployed network compute with? | Its local view only. Without batch normalisation the 8.4M-parameter global branch fails to train; knocking it out changes no logit by more than $5\times10^{-7}$. With batch normalisation, two views beat one by $+0.018$ PR-AUC ($p=7\times10^{-9}$). |
| 2 | Which stage loses the planets? | It depends on the operating point and the ephemeris. With search ephemerides at threshold 0.5 the classifier loses more confirmed planets than the vetting rules (26.0% against 21.6%, paired $p=0.007$); with catalogue ephemerides the gap vanishes (21.6% against 20.8%, $p=0.66$). |
| 3 | Is depth what the classifier cannot see? | No. The views are depth-invariant by construction, but restoring depth as an explicit input has no detectable effect on the faint-star failure. Injection-recovery shows the pipeline recovers 15.7% of injected transits and none below S/N 7, so the faint-star null says little about the stars. |

The contribution is not a new architecture. It is a measurement of what an unfixed model does when
transferred across surveys, with seed-level intervals throughout.

---

## Contents

1. [Notation and pipeline](#1-notation-and-pipeline)
2. [The representation: why the network is depth-blind](#2-the-representation-why-the-network-is-depth-blind)
3. [Network and training](#3-network-and-training)
4. [Deployment, vetting and screening](#4-deployment-vetting-and-screening)
5. [Probe 1: what the deployed network computes with](#5-probe-1-what-the-deployed-network-computes-with)
6. [Probe 2: which stage loses the planets](#6-probe-2-which-stage-loses-the-planets)
7. [Probe 3: is depth what the classifier cannot see?](#7-probe-3-is-depth-what-the-classifier-cannot-see)
8. [Statistical methods](#8-statistical-methods)
9. [Limitations](#9-limitations)
10. [Repository layout](#10-repository-layout)
11. [Reproducing the paper](#11-reproducing-the-paper)
12. [Citation](#citation)

---

## 1. Notation and pipeline

A light curve is a sequence of cadences $\lbrace (t_i, f_i) \rbrace_{i=1}^{n}$, with $t_i$ in days
and $f_i$ the PDCSAP flux.

**Preprocessing** (identical for Kepler and TESS):

1. Drop cadences with a non-zero quality flag.
2. Normalise each Kepler quarter (or TESS sector) to unit median: $f_i \leftarrow f_i / \operatorname{med}(f)$.
3. One-sided $5\sigma$ clip that removes upward outliers (flares) but never downward ones (transits).
4. Detrend with a running median of window $w = 1.0$ d ([wotan](https://github.com/hippke/wotan)):

$$
\tilde f_i = \frac{f_i}{\operatorname{med}\lbrace f_j : \lvert t_j - t_i \rvert \le w/2 \rbrace} - 1 .
$$

**Ephemeris.** A transit hypothesis is $\theta = (P, t_0, D)$: period, mid-transit epoch and
duration. Training views use the Kepler catalogue ephemeris. At deployment $\theta$ comes from a Box
Least Squares (BLS) search, so the network is trained on catalogue-quality ephemerides and served
search-quality ones.

**BLS search.** $K = 50{,}000$ log-spaced trial periods and eight trial durations:

$$
P_k = P_{\min}\left(\frac{P_{\max}}{P_{\min}}\right)^{k/(K-1)},\quad k = 0,\dots,K-1,\qquad
P_{\min} = 0.5\ \text{d},\ P_{\max} = 20\ \text{d},\qquad D \in [0.5, 8]\ \text{h}.
$$

With $\mathcal P(P_k)$ the BLS power at the best duration for $P_k$, the **BLS S/N** is the peak
power relative to the median over the grid:

$$
\mathrm{S/N}_{\mathrm{BLS}} = \frac{\max_k \mathcal P(P_k)}{\operatorname{med}_k \mathcal P(P_k)} .
$$

This is a detection statistic, not a photometric signal-to-noise ratio.

**Phase folding.** Each cadence maps to a phase in $[-\tfrac12, \tfrac12)$ with the transit at 0:

$$
\phi_i = \frac{(t_i - t_0) \bmod P}{P}, \qquad \phi_i \leftarrow \phi_i - \mathbb 1[\phi_i > \tfrac12].
$$

**Views.** Bin $\tilde f$ by phase, take the median of each bin, and fill empty bins by linear
interpolation from their neighbours.

| View | Bins | Phase range |
|---|---|---|
| Global $v_G$ | 2,001 | $[-\tfrac12, \tfrac12)$, the whole orbit |
| Local $v_L$ | 201 | $\lvert\phi\rvert < h$, with $h = 4D/P$ ($\pm 4$ transit durations) |

The local view exists only if $h < \tfrac12$, that is $D < P/8$, and the window holds at least
$\lfloor 201/4 \rfloor = 50$ cadences. When the search returns a duration too long for its period,
view construction fails. This single condition accounts for 1,524 of the 1,526 losses in the
faint-star regime R3 (Appendix H of the paper).

---

## 2. The representation: why the network is depth-blind

Each binned view $v \in \mathbb R^m$ is centred on its median and divided by the magnitude of its own
minimum:

$$
N(v) = \frac{v - \operatorname{med}(v)}{s(v)}, \qquad s(v) = \bigl\lvert \min_j \bigl(v_j - \operatorname{med}(v)\bigr) \bigr\rvert ,
$$

so $\min_j N(v)_j = -1$ for every input. This is standard in this model family (Shallue and
Vanderburg 2018; Yu et al. 2019), and it is implemented in `_normalise()` in
[`src/stellaris/views.py`](src/stellaris/views.py).

**Invariance.** For any $c > 0$ and constant $a$,

$$
N(c\thinspace v + a\mathbf 1) = \frac{c\thinspace (v - \operatorname{med} v)}{c\thinspace  s(v)} = N(v) .
$$

Absolute depth therefore cannot be recovered from the views.

**What leaks through.** Model a binned view as a transit of depth $\delta$ and unit-depth shape $u$,
plus noise $\varepsilon$ with per-bin scatter $\sigma$:

$$
v = -\delta\thinspace  u + \varepsilon \quad\Longrightarrow\quad
N(v) \approx -u + \frac{\varepsilon}{\delta}\quad (\text{when } \delta \gg \sigma).
$$

The residual noise in the normalised view scales as $\sigma/\delta$. At fixed noise a deeper dip
gives a cleaner view, so the network sees **transit shape and signal-to-noise, not depth**.

**The scale factor.** The discarded divisor $s_L = s(v_L)$ tracks the transit depth. Probe 3 hands it
back to the network as the scalar $\log_{10} s_L$, floored at $10^{-7}$.

---

## 3. Network and training

### Data

Positives are Kepler Objects of Interest dispositioned CONFIRMED; negatives are dispositioned FALSE
POSITIVE (DR25). 6,726 of the 7,586 such objects yield usable views. The split is grouped by host
star (`kepid`), so no star crosses partitions:

| Split | Examples |
|---|---|
| Train | 4,680 |
| Validation | 1,026 |
| Test | 1,020 (412 positives, 608 negatives) |

The split is deterministic: `GroupShuffleSplit(random_state=42)`.

### Architecture

Two branches, no weight sharing. A block $B_{c \to c'}$ is

$$
B_{c\to c'} = \mathrm{MaxPool}_{5,2} \circ \mathrm{ReLU} \circ \mathrm{Conv}_{5}^{c'\to c'} \circ \mathrm{ReLU} \circ \mathrm{Conv}_{5}^{c\to c'} ,
$$

with kernel 5, same padding, and max-pooling of kernel 5 and stride 2. The global branch stacks
five blocks ($1\to16\to32\to64\to128\to256$); the local branch stacks two ($1\to16\to32$). Flattened
outputs have width 15,104 (global) and 1,536 (local). The classifier is

$$
p(\text{planet}\mid x) = \sigma\Bigl(h\bigl(\bigl[\thinspace g(N(v_G));\ \ell(N(v_L));\ z\thinspace \bigr]\bigr)\Bigr),
$$

where $g$ and $\ell$ are the two branches, $z$ is an optional scalar vector (empty for the released
model), and $h$ is three dense layers of width 512 with ReLU and dropout 0.5 followed by a single
logit. The released model has **no batch normalisation**.

**Parameter accounting.** Of 9,710,305 parameters, 8.4M exist only to process the global view:
0.66M in its convolutions and $15{,}104 \times 512 \approx 7.73$M in the first dense layer's weights
on its flattened output.

### Objective and optimiser

Weighted binary cross-entropy over the training set, with positive weight
$w_+ = n_-/n_+ \approx 1.46$:

$$
\mathcal L = -\frac1n \sum_{i=1}^{n} \Bigl[\thinspace  w_+\thinspace  y_i \log p_i + (1 - y_i)\log(1 - p_i) \Bigr].
$$

| Setting | Value |
|---|---|
| Optimiser | Adam |
| Learning rate | $10^{-4}$ |
| Weight decay | $10^{-5}$ |
| Batch size | 64 |
| Epochs | 40, keeping the epoch with the best validation PR-AUC |

The released checkpoint (`checkpoints/stellaris_best.pt`, epoch 33, validation PR-AUC 0.9463)
predates seed control. It is the frozen model behind every TESS search result. Seed-controlled runs
use seeds 0 to 9 on the fixed split.

---

## 4. Deployment, vetting and screening

### TESS populations

Two-minute SPOC light curves are fetched and preprocessed as above. A target needs at least 5,000
surviving cadences.

| Regime | Population | Attempted | Processed | Vetted | Endorsed |
|---|---|---|---|---|---|
| R1 | Confirmed planets | 1,190 | 1,102 | 78.4% | 44.9% |
| R2 | Unresolved TOIs | 5,107 | 4,002 | 70.3% | 39.1% |
| R3 | Faint stars ($T_{\mathrm{mag}}$ 13 to 15), multi-sector, no TOI | 2,000 | 474 | 29.3% | 0.2% |

### Vetting rules

With $\delta$ the BLS depth as a fraction of stellar flux, and $\delta_{\mathrm{odd}}$,
$\delta_{\mathrm{even}}$ the absolute median in-transit flux of the odd- and even-numbered transits:

$$
V_{\mathrm{depth}} : \ \delta \le 0.03, \qquad
V_{\mathrm{oe}} : \ \frac{\lvert \delta_{\mathrm{odd}} - \delta_{\mathrm{even}} \rvert}{\tfrac12(\delta_{\mathrm{odd}} + \delta_{\mathrm{even}})} \le 0.15, \qquad
V = V_{\mathrm{depth}} \wedge V_{\mathrm{oe}} .
$$

A target is **recovered** if $p \ge 0.5 \wedge V$ and **endorsed** if $p \ge 0.9 \wedge V$.

### Four-check screening

The highest-ranked endorsements with $\mathrm{S/N}_{\mathrm{BLS}} \ge 10$ are screened by four checks
in [`scripts/validate_candidates.py`](scripts/validate_candidates.py).

1. **Secondary eclipse.** Median flux within half a duration of phase $\pm\tfrac12$, against an
   out-of-transit baseline with standard error $\sigma_{\mathrm{base}}/\sqrt{n_{\mathrm{sec}}}$.
   Flag if the dip is more than $3\sigma$ deep.
2. **Instrumental period.** With $\mathcal S = \lbrace 1, 2, 6.85, 13.7, 27.4 \rbrace$ d, flag if
   $$
   \exists\thinspace  S \in \mathcal S,\ m \in \lbrace \tfrac12, 1, 2, 3 \rbrace :\quad \frac{\lvert P - mS \rvert}{mS} < 0.05 .
   $$
3. **Residual alias.** Mask the primary transit, rerun BLS on the residuals, and flag if the
   strongest residual power exceeds half the primary's.
4. **Reproduction.** Split the light curve into segments at gaps longer than 5 d. The transit
   reproduces if at least $\max(2, \lceil 0.6\thinspace n_{\mathrm{seg}} \rceil)$ segments show an in-transit
   median below $-10^{-4}$.

This is screening, not validation. It computes no false-positive probability and is no substitute
for TRICERATOPS.

### Rescoring at matched thresholds

To compare checkpoints on TESS without repeating the search, each target's preprocessed light curve
is cached and rescored by any checkpoint. The ephemeris is either a full-precision BLS rerun on the
time-ordered light curves (identical to the original search for 5,242 of 5,504 targets) or the TOI
catalogue ephemeris.

Models differ in calibration, so each is compared at its own threshold $t^\star$. $t^\star$ is
chosen so that the model passes the same fraction of R1 planets as the released model does at 0.5:

$$
\frac{1}{\lvert \mathrm{R1} \rvert} \sum_{j \in \mathrm{R1}} \mathbb 1\bigl[p_j \ge t^\star\bigr]
= \frac{1}{\lvert \mathrm{R1} \rvert} \sum_{j \in \mathrm{R1}} \mathbb 1\bigl[p^{\mathrm{rel}}_j \ge 0.5\bigr] = 0.741 .
$$

---

## 5. Probe 1: what the deployed network computes with

### Kepler test set (1,020 examples; mean ± s.d. over ten seeds)

| Model | Params | PR-AUC | ROC-AUC | R@95%P |
|---|---:|---|---|---|
| XGBoost (19 view statistics) | – | 0.918 | 0.934 | 0.575 |
| *No batch normalisation (released configuration), 40 epochs* | | | | |
| CNN, global view only&dagger; | 8,914,737 | 0.433 ± 0.026 | 0.551 ± 0.046 | 0.000 ± 0.000 |
| CNN, local view only | 1,321,905 | 0.943 ± 0.003 | 0.958 ± 0.002 | 0.685 ± 0.026 |
| CNN, both views | 9,710,305 | 0.944 ± 0.006 | 0.959 ± 0.004 | 0.674 ± 0.047 |
| Released checkpoint | 9,710,305 | 0.945 | 0.959 | 0.716 |
| *Batch normalisation, 100 epochs* | | | | |
| CNN, global view only | 8,916,721 | 0.928 ± 0.007 | 0.949 ± 0.005 | 0.606 ± 0.041 |
| CNN, local view only | 1,322,097 | 0.938 ± 0.004 | 0.955 ± 0.002 | 0.666 ± 0.038 |
| CNN, both views | 9,712,481 | 0.956 ± 0.004 | 0.967 ± 0.003 | 0.764 ± 0.051 |

&dagger; Near-constant output in all ten seeds. R@95%P is the highest recall at 95% precision or better.

**Ablation.** Without batch normalisation, local-only and both-view models are indistinguishable:
the difference is $+0.0005$, 95% CI $[-0.004, +0.005]$, Welch $p = 0.83$. Training for 100 epochs
instead of 40 changes neither ($p = 0.75$). The global-only model scores 0.433, close to the 0.404
positive rate.

**Collapse, not absence of signal.** All ten global-only seeds give a near-constant output: test-logit
standard deviations below $10^{-6}$, against 3.2 to 3.8 for working models. Across learning rates
$\lbrace 10^{-5}, 10^{-4}, 3\times10^{-4} \rbrace$ and two pooling heads (flatten, global average
pooling), every global-only configuration without batch normalisation collapses ($3/3$ seeds each),
and every one with it reaches 0.91 to 0.93. A collapsed run is one whose validation-logit s.d. is
below $10^{-3}$.

**Test-time knockout.** For view $X \in \lbrace G, L \rbrace$, with $\pi$ a fixed permutation of the
1,020 test examples:

$$
\mathrm{zero}_X : \ N(v_X^{(i)}) \leftarrow \mathbf 0, \qquad
\mathrm{shuffle}_X : \ N(v_X^{(i)}) \leftarrow N(v_X^{(\pi(i))}) .
$$

| Checkpoint | Global zero or shuffle | Local zero / shuffle |
|---|---|---|
| Released | PR-AUC stays 0.9451; no logit moves by more than $4.8\times10^{-7}$ | $-0.541$ / $-0.549$ |
| 9 of 10 seed-controlled, no BN | no logit moves by more than $10^{-6}$ | – |
| Batch-normalised | shuffle costs $0.388 \pm 0.033$ | shuffle costs $0.086 \pm 0.024$ |

The nine dead-branch models score $0.9421 \pm 0.0026$ against $0.9434 \pm 0.0032$ for local-only
(difference $-0.0013$ $[-0.0041, +0.0015]$, $p = 0.35$). The one full model whose global branch
trained (seed 2) is the best model without batch normalisation or scalar inputs (0.960).

**Conclusion.** The released classifier is in effect a 1.3M-parameter local-view model carrying 8.4M
parameters that do nothing. An ablation alone would say the two-view design does not pay for its
parameters; the knockout and the batch-normalised runs show that reading is a trainability artefact.
With batch normalisation, two views beat one by $+0.018$ $[+0.014, +0.022]$ ($p = 7\times10^{-9}$).

---

## 6. Probe 2: which stage loses the planets

On R1 (1,102 processed confirmed planets) the pipeline recovers 685 (62.2% of processed targets,
59.1% of the 1,159 with data). Of the other 417, 131 are lost to vetting alone, 179 to the
classifier alone and 107 to both.

**Per-stage loss rates** at the default operating point:

$$
\hat\pi_{\mathrm{clf}} = \frac{\lvert \lbrace j : p_j < 0.5 \rbrace \rvert}{1102} = \frac{286}{1102} = 0.260, \qquad
\hat\pi_{\mathrm{vet}} = \frac{\lvert \lbrace j : \neg V_j \rbrace \rvert}{1102} = \frac{238}{1102} = 0.216 .
$$

The vetting losses split as 215 odd-even and 28 depth cap, five of them both. The stages act on the
same targets, so the comparison is paired. Of the $179 + 131 = 310$ discordant targets, the network
is the sole cause 179 times against the rules' 131 (McNemar exact, $p = 0.007$; see
[Section 8](#8-statistical-methods)).

**The ordering belongs to the operating point, not the stages.**

| Classifier threshold | 0.1 | 0.3 | 0.345 | 0.5 | 0.9 |
|---|---|---|---|---|---|
| Classifier false-negative rate | 9.8% | 20.4% | 21.6% | 26.0% | 47.3% |

| Odd-even tolerance | 15% | 20% | 25% | 50% |
|---|---|---|---|---|
| Vetting false-rejection rate | 21.6% | 17.4% | 15.3% | 10.6% |

The two rates meet at $t = 0.345$.

**The ephemeris matters as much.** BLS lands within 2% of a catalogued period for 936 targets
(84.9%). 70 of the 166 misses are unrecoverable by construction: single transits, or outside the
period or duration grid. R1 rescored at threshold 0.5 under each ephemeris:

| Subset | $n$ | BLS: classifier / vetting | McNemar $p$ | Catalogue: classifier / vetting | McNemar $p$ |
|---|---:|---|---|---|---|
| All rescored | 1,085 | 25.6% / 21.2% | 0.007 | 21.6% / 20.8% | 0.66 |
| BLS period correct | 928 | 20.4% / 12.7% | $1.5\times10^{-6}$ | 21.4% / 18.4% | 0.05 |
| BLS period wrong | 157 | 56.7% / 71.3% | 0.02 | 22.3% / 35.0% | 0.01 |

The classifier's own rate stays near 21% whenever the period is right. About half the odd-even
rule's losses are folding errors: all 33 half-period BLS aliases are odd-even rejections, and 113
of the 215 odd-even rejections fall on targets where BLS missed the catalogued period.

**R2 (unresolved TOIs).** Here the task is ranking. Of 4,002 processed targets, 1,564 are endorsed;
361 more score above 0.9 but are rejected by the rules. Of the 30 highest-ranked endorsements
screened, 10 survive. Of the 20 failures:
- 12 fall inside the instrumental-period set;
- 11 fail reproduction (four of them fail both), and 10 of the 11 have a single observing segment,
  where reproduction is untestable rather than falsified;
- one fails only the alias check.

This is a positive control on the ranking, not a discovery. All 30 are catalogued TOIs (28 PC,
2 APC), and all 10 survivors are known planet candidates (9 PC, 1 APC) whose published ephemerides
the pipeline recovered independently.

---

## 7. Probe 3: is depth what the classifier cannot see?

### The faint-star pile-up

Of 2,000 faint targets with no TOI flag, 474 produce usable views. One is endorsed (TIC 155810890,
BLS S/N 9.3, admitted with the S/N floor waived), and it fails screening: the transit appears in
only one of its three observing segments. **The screened yield is zero.**

The detections look like search artefacts, not missed shallow transits. R3's median detected depth is
10,525 ppm, nearly double R1's 5,319 ppm, at a median BLS S/N of 5.8 against R1's 49.8.

TESS occupies a 13.7-day lunar-resonant orbit. Define the band

$$
\mathcal B = \lbrace P : \lvert P - 13.7 \rvert \le 0.1 \times 13.7 \rbrace = [12.33,\ 15.07]\ \text{d} .
$$

If BLS periods were log-uniform on the search range $[0.5, 20]$ d, the expected share in the band
would be

$$
\Pr[P \in \mathcal B] = \frac{\ln(15.07/12.33)}{\ln(20/0.5)} = \frac{\ln(1.1/0.9)}{\ln 40} \approx 0.054 .
$$

The observed share is 197/474 = 41.6%, a **7.6-fold excess**. The band contains all four targets
scoring above 0.9 and six of the top eight.

<p align="center">
  <img src="figures/r3_period_histogram.png" width="560" alt="Histogram of BLS periods on the 474 faint stars, with a pile-up at 13.7 days">
</p>

**The classifier is indifferent to the pile-up.** Its median score is 0.030 inside the band and
0.032 outside. The rules catch only part of the tail: three of the four targets above 0.9 exceed the
depth cap, but at a median depth of 13,791 ppm two-thirds of the band sits below it.

### Restoring the missing inputs

If the network cannot reject these signals because normalisation hides their depth, giving depth
back should help. The full model (no batch normalisation, ten seeds, same split) is retrained with
cumulative scalar inputs $z$ appended to the dense head:

| Variant | Scalar input $z$ | Kepler PR-AUC | R3 near 13.7 d, $\ge t^\star$ (of 195) | R2 depth-cap, $\ge t^\star$ (of 120) |
|---|---|---|---|---|
| Released checkpoint | – | 0.945 | 15 | 59 |
| Local view only | – | 0.943 ± 0.003 | 18.1 ± 5.3 | 62.2 ± 1.5 |
| Both views, BN | – | 0.956 ± 0.004 | 46.0 ± 9.2 | 63.5 ± 3.0 |
| A | none | 0.944 ± 0.006 | 16.0 ± 2.9 | 62.7 ± 3.3 |
| B | $\log_{10} s_L$ (depth) | 0.947 ± 0.004 | 15.5 ± 5.6 | 64.0 ± 2.9 |
| C | B + $\log_{10} P$, $\log_{10} D$ | 0.958 ± 0.003 | 10.1 ± 3.1 | 62.6 ± 4.0 |
| D | C + $\log_{10} R_\star$, $T_{\mathrm{eff}}$, $\log g$ | 0.977 ± 0.002 | 12.1 ± 4.0 | 65.7 ± 2.6 |

The two TESS columns count, at each model's own $t^\star$:
- the R3 detections within 10% of 13.7 d (of 195 rescored) that score at or above $t^\star$;
- the R2 targets rejected by the depth cap (of 120) that score at or above $t^\star$.

The 120 are rule rejections, not confirmed false positives, so the second column measures
disagreement with the cap rather than error.

**Sequential differences** (Welch, ten seeds; difference [95% CI], then $p$):

| Metric | B − A (depth) | C − B (period, duration) | D − C (stellar) |
|---|---|---|---|
| Kepler PR-AUC | $+0.0031$ $[-0.0016, +0.0078]$, $p=0.18$ | $+0.0116$ $[+0.0085, +0.0146]$, $p=3\times10^{-7}$ | $+0.0182$ $[+0.0159, +0.0204]$, $p=2\times10^{-11}$ |
| Kepler R@95%P | $+0.050$ $[+0.006, +0.093]$, $p=0.03$ | $+0.038$ $[+0.004, +0.073]$, $p=0.03$ | $+0.120$ $[+0.093, +0.147]$, $p=9\times10^{-7}$ |
| R3 near 13.7 d | $-0.5$ $[-4.8, +3.8]$, $p=0.81$ | $-5.4$ $[-9.8, -1.0]$, $p=0.02$ | $+2.0$ $[-1.4, +5.4]$, $p=0.23$ |
| R2 depth-cap | $+1.3$ $[-1.6, +4.2]$, $p=0.36$ | $-1.4$ $[-4.7, +1.9]$, $p=0.38$ | $+3.1$ $[-0.1, +6.3]$, $p=0.06$ |

- **Depth (B − A) has no detectable effect on TESS.** On Kepler it gains $+0.003$ PR-AUC
  ($p=0.18$), with recall at 95% precision $+0.050$ ($p=0.03$, one of three metrics tested).
- **B uses its depth input, weakly.** Permuting it across the Kepler test set costs
  $0.0075 \pm 0.0032$ PR-AUC.
- **B does not use depth as a ceiling.** In a counterfactual, $\log_{10} s_L$ of the 120 deep R2
  signals is set to $-3.27$, the median over Kepler training positives (about 530 ppm), against
  their own median of $-1.24$ (5.8%). All other inputs are unchanged. B's scores fall by
  $0.042 \pm 0.036$ on average, and the number at or above $t^\star$ falls from $64.0 \pm 2.9$ to
  $55.8 \pm 3.3$. If anything, depth pushes these signals up.
- **Only period and duration (C − B) move the 13.7-day tail**, by $-5.4$ $[-9.8, -1.0]$
  ($p=0.02$, uncorrected for six TESS comparisons). C relies on them heavily: permuting either
  costs 0.06 to 0.07 PR-AUC.
- **Stellar parameters (D − C)** give the largest Kepler gain and nothing further on TESS.

The batch-normalised model, which relies on its global view, is drawn to the systematic: its median
score is 0.43 in the band and 0.05 elsewhere. No model learned a depth ceiling from the Kepler
labels. Kepler's negatives carry Kepler's failure modes (stellar eclipse 46.0%, centroid offset
38.1%, not transit-like 30.2%, ephemeris match 19.9%), and nothing resembling the 13.7-day TESS
orbital systematic.

### Injection-recovery

To tell an empty population from a blind pipeline, two limb-darkened transits (batman, quadratic
coefficients $(0.4, 0.25)$) are injected into each of the 2,000 R3 light curves before
preprocessing. The frozen pipeline then runs end to end.

$$
P \sim \mathrm{LogU}[0.5, 20]\ \text{d},\qquad
\delta \sim \mathrm{LogU}[500, 30{,}000]\ \text{ppm},\qquad
b \sim \mathrm U[0, 0.9),\qquad
R_p/R_\star = \sqrt{\delta} .
$$

The scaled semi-major axis follows from Kepler's third law, with $M_\star = g R_\star^2 / G$:

$$
\frac{a}{R_\star} = \left(\frac{g\thinspace P^2}{4\pi^2 R_\star}\right)^{1/3} .
$$

$R_\star$ and $\log g$ come from the TIC where available (3,452 injections) and are solar otherwise.
The circular-orbit duration is

$$
T_{14} = \frac{P}{\pi}\arcsin\negthinspace \left(\frac{\sqrt{(1 + R_p/R_\star)^2 - b^2}}{(a/R_\star)\sin i}\right),
\qquad \cos i = \frac{b}{a/R_\star} .
$$

Completeness is binned by white-noise **expected S/N**:

$$
\mathrm{S/N}_{\mathrm{exp}} = \frac{\delta_{\mathrm{real}}}{\hat\sigma}\sqrt{n_{\mathrm{in}}},
\qquad \hat\sigma = 1.4826\ \operatorname{MAD}(\tilde f) ,
$$

where $\delta_{\mathrm{real}}$ is the depth realised in the light curve and $n_{\mathrm{in}}$ the
number of in-transit cadences. A BLS period match is a period within 2% of the injected one.

**Results.** Of 4,000 injections, 3,990 lie inside the search grid. 42 have no FITS file (1.1%),
1,942 are lost at view construction (48.6%) and 2,016 are scored. BLS finds the injected period for
34.9%. Overall, **15.7% are recovered and 10.3% endorsed.**

| Expected S/N | 0–3 | 3–5 | 5–7 | 7–10 | 10–15 | 15–20 | 20–30 | 30–50 | 50–100 | >100 |
|---|---|---|---|---|---|---|---|---|---|---|
| Injections | 959 | 431 | 291 | 328 | 380 | 252 | 330 | 381 | 349 | 257 |
| Period found (%) | 1.0 | 2.1 | 5.5 | 17.1 | 46.3 | 60.3 | 70.6 | 68.2 | 77.9 | 81.7 |
| Recovered at 0.5 (%) | 0.0 | 0.0 | 0.0 | 0.3 | 3.7 | 17.5 | 32.7 | 47.0 | 52.1 | 39.3 |
| Endorsed at 0.9 (%) | 0.0 | 0.0 | 0.0 | 0.0 | 0.3 | 9.1 | 18.5 | 34.6 | 35.2 | 27.2 |

<p align="center">
  <img src="figures/camera_ready/injection_recovery.png" width="560" alt="Injection completeness against expected S/N">
</p>

Completeness is zero below expected S/N 7 and reaches about 50% only at S/N 30 to 100. Even given
the right period, the classifier rejects 58% of injections at S/N 10 to 20, and the rules reject 61%.
**The faint-star null is therefore weak evidence about the stars.**

Where BLS returned neither the injected period nor an alias of it, 41.4% of the periods it returned
fall within 10% of 13.7 d. That matches real R3's 41.6%: the pile-up is what the search returns when
no strong signal is there.

---

## 8. Statistical methods

**Seed-level comparisons.** For variants $a$ and $b$ with per-seed metrics $x_{a,1..n_a}$ and
$x_{b,1..n_b}$ (sample standard deviations $s_a$, $s_b$ with ddof = 1):

$$
\Delta = \bar x_b - \bar x_a, \qquad
\mathrm{SE} = \sqrt{\frac{s_a^2}{n_a} + \frac{s_b^2}{n_b}}, \qquad
\nu = \frac{\mathrm{SE}^4}{\dfrac{(s_a^2/n_a)^2}{n_a - 1} + \dfrac{(s_b^2/n_b)^2}{n_b - 1}},
$$

$$
\mathrm{CI}_{95} = \Delta \pm t_{0.975,\thinspace \nu}\thinspace \mathrm{SE}, \qquad
p = 2\thinspace \Pr\bigl[T_\nu > \lvert \Delta \rvert / \mathrm{SE}\bigr] .
$$

This is Welch's unequal-variance $t$-test. `tests/camera_ready/test_welch_ci.py` checks the
implementation against `scipy.stats.ttest_ind(equal_var=False)`.

**Paired stage comparisons.** For two loss rules on the same targets, only discordant targets carry
information. With $b$ targets lost to the classifier only and $c$ lost to vetting only, under
$H_0$ either is equally likely:

$$
p = \min\negthinspace \left(1,\ 2\sum_{k=0}^{\min(b,c)} \binom{b+c}{k} 2^{-(b+c)}\right).
$$

For R1, $b = 179$ and $c = 131$ give $p = 0.007$.

**S/N reweighting (Appendix G).** R1 and R3 differ in signal quality as well as stellar brightness.
To separate the two, R1 targets are reweighted to R3's BLS S/N distribution with histogram-ratio
weights $w_j = h_{\mathrm{R3}}(\beta(j)) / h_{\mathrm{R1}}(\beta(j))$, where $\beta(j)$ is target
$j$'s S/N bin. This lowers R1's vetting pass rate from 78.4% to 60%, 54% and 53% for bin widths 1,
2 and 3, against R3's 29.3%. Composition therefore accounts for 37% to 52% of the 49.1-point gap.

---

## 9. Limitations

- **One deployed checkpoint.** Every search result comes from one released checkpoint. The rescoring
  spans ten seeds but uses one set of BLS ephemerides.
- **No TESS training.** No model was trained on TESS labels, which would be the direct test of the
  inheritance reading.
- **R3 is depleted by construction.** It contains $T_{\mathrm{mag}}$ 13 to 15, multi-sector,
  non-TOI stars, which SPOC has already searched. Injection-recovery bounds recall, not the base
  rate.
- **Attrition is not neutral.** The 76% attrition in R3 removes the targets on which the search
  behaved most pathologically, so the 474 survivors sit at the easier end of the faint sample
  (Appendix H).
- **Mixed catalogues.** Variant D's stellar inputs come from different catalogues on Kepler and TESS.
- **Screening is conservative.** The instrumental-period check can reject real planets, and
  single-segment candidates fail reproduction where it is untestable rather than falsified.
- **No centroid analysis.** TESS pixels are 21 arcseconds wide, and a blended background eclipsing
  binary is indistinguishable from a planet by shape alone.
- **Two disclosed data errors** (Appendix A of the paper):
  - Sector order: 262 of 5,504 TESS targets were stitched out of time order, because the download
    library sorts the text "Sector 100" before "Sector 99". This moves no reported count by more
    than five targets. The time-ordered rerun is in `results/camera_ready/corrected_hunt/`.
  - Truncated downloads: three Kepler negatives (KIC 6287131, 8288404, 8757213) were built from
    incomplete downloads. Rebuilding changes only those rows. Variant A on the rebuilt set scores
    $0.9438 \pm 0.0060$ against $0.9439 \pm 0.0060$, with indistinguishable TESS counts.
- **Not bit-reproducible.** The released checkpoint predates seed control; its test PR-AUC (0.945)
  sits within 0.2 s.d. of the ten-seed mean. Seed-controlled runs are deterministic on Apple MPS.

Candidates surfaced by this pipeline are worth investigating, not declaring discovered.

---

## 10. Repository layout

```
├── src/stellaris/
│   ├── fetch.py, tess_fetch.py          # Kepler and TESS light-curve download (lightkurve)
│   ├── preprocess.py, tess_preprocess.py  # quality mask, 5σ upper clip, 1.0 d running-median detrend
│   ├── bls_search.py                    # BLS over 50,000 log-spaced periods; S/N = peak / median power
│   ├── views.py                         # phase folding, binning, N(v) normalisation (Section 2)
│   ├── model.py                         # StellarisNetwork: use_global / use_local, batch_norm,
│   │                                    #   pool ("flatten" | "gap"), n_scalars
│   ├── dataset.py                       # HDF5 dataset; grouped split (random_state=42)
│   ├── vetting.py                       # depth cap and odd-even rule (Section 4)
│   ├── tess_cache.py                    # per-target cache of preprocessed light curves
│   ├── rescore.py                       # view building, scalar inputs, scoring for rescoring
│   ├── injection.py                     # batman transit model, a/R*, T14, robust σ
│   └── targets.py, kepler_local.py, kepler_v1.py
│
├── scripts/
│   ├── fetch_catalogs.py, fetch_kepler_lightcurves.py, build_kepler_trainset.py
│   ├── train.py, evaluate.py, dump_split.py, train_xgboost_baseline.py, run_ablation.py
│   ├── build_tic_target_list.py, build_unresolved_list.py, build_novel_target_list.py
│   ├── hunting.py                       # BLS → CNN → vetting on a TIC list (resumable)
│   ├── validate_candidates.py           # four-check screening
│   ├── build_tess_cache.py, rerun_bls.py, rescore_tess.py
│   ├── build_kepler_trainset_v2.py, compare_trainsets.py
│   ├── train_variants.py                # groups: ablation, ablation-long, bn-ablation,
│   │                                    #   global-tuning, scalars
│   ├── branch_knockout.py               # Probe 1 test-time knockout
│   ├── scalar_knockout.py               # Probe 3 permutation and depth counterfactual
│   ├── injection_recovery.py            # Probe 3 injection-recovery
│   ├── corrected_hunt.py, compare_hunts.py # Appendix A sector-order correction
│   ├── analyse_camera_ready.py          # stages | training | rescore | injection | probe | negatives
│   └── verify_paper_numbers.py          # recomputes the paper's numbers, exits non-zero on mismatch
│
├── checkpoints/stellaris_best.pt        # the frozen released model (epoch 33)
├── data/catalogs/                       # KOI, TOI and target lists; tic_stellar.csv
├── figures/                             # r3_period_histogram, camera_ready/ learning curves and injection
├── results/
│   ├── test_predictions.npz, ablation_results.json, xgboost_baseline_metrics.json
│   ├── tier1_results.csv                # R1: 1,102 rows
│   ├── tier3_results.csv                # R2: 4,002 rows
│   ├── novel_results.csv                # R3: 474 rows
│   ├── validation/, validation_novel/   # screening summaries and plots
│   └── camera_ready/
│       ├── training/                    # per-run JSON histories and group summaries
│       ├── bls_full/, rescore/          # full-precision ephemerides; long-format rescoring
│       ├── injection/r3_injections.csv
│       ├── corrected_hunt/              # time-ordered rerun and comparison
│       └── analysis/                    # every table behind the paper's figures and appendices
└── tests/camera_ready/                  # equivalence and unit checks
```

`data/raw/`, `data/processed/` and `checkpoints/camera_ready/` are not committed.

---

## 11. Reproducing the paper

### Setup

```bash
git clone https://github.com/SrihariSr/Stellaris.git
cd Stellaris
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
pip install torch lightkurve astropy wotan numpy pandas scipy scikit-learn h5py xgboost batman-package tqdm matplotlib
```

`pyproject.toml` requires Python 3.11 or later; development used 3.14 on an M4 Max (MPS). The code
is device-agnostic. Allow about 50 GB for Kepler light curves and 50 to 150 GB for cached TESS FITS.

### Check the paper's numbers from committed artefacts

```bash
PYTHONPATH=src python scripts/verify_paper_numbers.py
```

This recomputes the paper's quantitative claims from the committed results and exits non-zero on
any mismatch (662 checks, per Appendix A). A few details that depend on the raw light curves, such
as the quarter counts of the truncated downloads, are not rechecked.

### Original pipeline

```bash
python scripts/fetch_catalogs.py
python scripts/fetch_kepler_lightcurves.py                 # hours
python scripts/build_kepler_trainset.py                    # → data/processed/kepler_trainset.h5
PYTHONPATH=src python scripts/train.py                     # released configuration (unseeded)
PYTHONPATH=src python scripts/evaluate.py
PYTHONPATH=src python scripts/dump_split.py                # run before the baseline, so it scores the CNN's split
PYTHONPATH=src python scripts/train_xgboost_baseline.py
PYTHONPATH=src python scripts/run_ablation.py              # 3 variants × seeds 0–9

caffeinate -i python scripts/hunting.py --tic-list data/catalogs/<list>.txt \
  --output results/<name>_results.csv --failures results/<name>_failures.log
PYTHONPATH=src python scripts/validate_candidates.py --results results/tier3_results.csv \
  --threshold 0.9 --min-snr 10 --max-candidates 30
```

### Camera-ready experiments

Every script takes `--limit` for a quick trial and resumes if interrupted. Quoted globs are expanded
by the scripts, so the same lines work in bash and zsh.

```bash
# Local TESS cache and full-precision BLS
PYTHONPATH=src python scripts/build_tess_cache.py --targets r1 r2 r3 --cache-dir data/processed/tess_cache
for r in r1 r2 r3; do
  PYTHONPATH=src python scripts/rerun_bls.py --regime $r --cache-dir data/processed/tess_cache \
    --out results/camera_ready/bls_full/${r}_bls_full.csv
done

# Training set v2 (adds view scales, catalogue scalars, FP flags), then all training groups
PYTHONPATH=src python scripts/build_kepler_trainset_v2.py --out data/processed/kepler_trainset_v2.h5
PYTHONPATH=src python scripts/compare_trainsets.py --v2 data/processed/kepler_trainset_v2.h5 \
  --out results/camera_ready/trainset_v2_comparison.json
for g in ablation ablation-long bn-ablation global-tuning scalars; do
  PYTHONPATH=src python scripts/train_variants.py --group $g
done

# Probe 1: test-time knockout
PYTHONPATH=src python scripts/branch_knockout.py

# Rescoring with every checkpoint (BLS and catalogue ephemerides)
PYTHONPATH=src python scripts/fetch_tic_stellar.py --targets r3 --out data/catalogs/tic_stellar.csv
for r in r1 r2 r3; do
  PYTHONPATH=src python scripts/rescore_tess.py --regime $r --ephemeris bls_full \
    --checkpoints checkpoints/stellaris_best.pt 'checkpoints/camera_ready/*/*.pt' \
    --cache-dir data/processed/tess_cache --out results/camera_ready/rescore/${r}_bls_full.csv
done
for r in r1 r2; do
  PYTHONPATH=src python scripts/rescore_tess.py --regime $r --ephemeris catalogue \
    --checkpoints checkpoints/stellaris_best.pt 'checkpoints/camera_ready/*/*.pt' \
    --cache-dir data/processed/tess_cache --out results/camera_ready/rescore/${r}_catalogue.csv
done

# Probe 3: scalar permutation and depth counterfactual; injection-recovery (overnight)
PYTHONPATH=src python scripts/scalar_knockout.py
caffeinate -i env PYTHONPATH=src python scripts/injection_recovery.py --injections-per-target 2 \
  --checkpoints checkpoints/stellaris_best.pt --out results/camera_ready/injection/r3_injections.csv

# Appendix A: time-ordered rerun
PYTHONPATH=src python scripts/corrected_hunt.py
PYTHONPATH=src python scripts/compare_hunts.py --common-only

# Tables and figures
for c in stages training injection negatives; do
  PYTHONPATH=src python scripts/analyse_camera_ready.py $c
done
PYTHONPATH=src python scripts/analyse_camera_ready.py rescore --ephemeris-tag bls_full
```

The hunt CSVs round the BLS period to six decimal places, which over a multi-year baseline moves
local-view bins enough to shift single scores. Rescoring therefore uses `--ephemeris bls_full`.

The equivalence tests run with `PYTHONPATH=src python tests/camera_ready/<test>.py`.

The repository also contains tooling that the paper does not use: a false-positive-host regime (R0)
and a fixed-noise depth sweep (`depth_probe.py`).

---

## Citation

```bibtex
@inproceedings{srinivasan2026depthblind,
  title     = {Depth-Blind by Design: An Interpretability Autopsy of a Frozen Kepler Transit Classifier on TESS},
  author    = {Srinivasan, Srihari},
  booktitle = {NeurIPS 2026 Workshop on Interpretability for Discovery},
  year      = {2026},
  url       = {https://openreview.net/forum?id=FsXDGS0hb9}
}
```

## Acknowledgements

This work uses data collected by the Kepler and TESS missions and obtained from the Mikulski Archive
for Space Telescopes (MAST). Funding for the Kepler mission is provided by the NASA Science Mission
Directorate, and for the TESS mission by the NASA Explorer Program. It also uses the NASA Exoplanet
Archive and the Exoplanet Follow-up Observation Program (ExoFOP) website, both operated by the
California Institute of Technology under contract with NASA under the Exoplanet Exploration Program.

## Licence

MIT (see [`LICENSE`](LICENSE)).

## Author

Srihari Srinivasan, University of Warwick