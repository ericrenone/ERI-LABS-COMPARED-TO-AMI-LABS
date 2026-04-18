# ERI LABS COMPARED TO AMI LABS

**Two Architectures for Post-LLM Intelligence: The col(F)/ker(F) Conditional-Independence Framework Compared to the Joint Embedding Predictive Architecture, the Density Matrix Compared to the Energy Function, and the Sunflower Kernel Compared to the World Model**

ERI Labs · Eric Ren · Jersey City, New Jersey · github.com/ericrenone · April 2026

---

## The Two Labs

Two research programmes — launched within months of each other, both in explicit opposition to the autoregressive LLM paradigm, both arguing that next-token prediction IS insufficient for intelligence, both proposing formal alternatives grounded in mathematical physics — are now the two most clearly articulated post-LLM architectures in the world.

**ERI Labs** (Emergent Reality Intelligence Labs, founded January 2025, Jersey City, New Jersey) builds the TH(a,d) programme: a col(F)/ker(F) conditional-independence architecture derived from the Fisher information matrix, implemented through the density matrix formalism, with twenty-two machines (TEMPUS through ATIYAH) and the ERIC irreducible kernel. The operational platform is the Sunflower Emergent Architecture (SEA) with the CHORD Q16.16 substrate.

**AMI Labs** (Advanced Machine Intelligence Labs, founded late 2025, launched March 2026, Paris/New York/Montreal/Singapore) builds world models using the Joint Embedding Predictive Architecture (JEPA): an energy-based framework that predicts abstract representations rather than pixels or tokens, proposed by Yann LeCun in his 2022 position paper *A Path Towards Autonomous Machine Intelligence*. AMI raised $1.03 billion in a seed round at a $3.5 billion pre-money valuation, co-led by Cathay Innovation, Greycroft, Hiro Capital, HV Capital, and Bezos Expeditions.

Both labs agree on the diagnosis. Both reject the cure offered by scaling autoregressive transformers. Both propose mathematically grounded alternatives. The architectures are deeply different — and deeply complementary.

---

## I · The Shared Diagnosis: LLMs Are Insufficient

### I.1 LeCun's Critique

Yann LeCun has argued consistently — from his 2022 position paper through his departure from Meta in 2025 and the founding of AMI in 2026 — that large language models are fundamentally limited:

- LLMs predict the next token in a sequence. They do not build internal models of the world. They cannot reason about physical reality, plan sequences of actions, or understand cause and effect.
- LeCun has stated that LLMs are "a dead end when it comes to superintelligence."
- LLMs hallucinate because they operate without grounding in physical laws — they produce content that is statistically coherent but factually impossible.
- Scaling (more parameters, more data, more compute) does not resolve the causality problem.

### I.2 ERI Labs' Critique

The TH(a,d) programme's critique is structurally parallel but mathematically distinct:

- The autoregressive transformer computes $P(a|X) = \mathrm{softmax}(-H(a;X)/T)$ — a Gibbs diagonal distribution. This IS the commutative limit of the density matrix: it discards all off-diagonal coherence structure, all interference between decision paths, all non-classical correlations.
- The Gibbs distribution assumes conditional independence of decisions given the context: $G_{\text{coord}} = 0$ by construction. No autoregressive model can represent genuine coordination — the mutual information between sequential outputs, conditioned on the shared context, IS structurally zero.
- The Fisher information matrix of the autoregressive model has a specific null space (ker(F)) that IS invisible to the model — directions in parameter space that the next-token objective cannot estimate, no matter how much data is provided.
- The TEMPUS equation $dD/dt + J = 0$ shows that the autoregressive training process dissipates Fisher information toward a specific equilibrium — but the equilibrium IS the maximum-likelihood point of the token-prediction objective, which IS NOT the same as the world-model equilibrium.

### I.3 The Agreement

Both labs agree:

- Next-token prediction IS insufficient for world understanding.
- Intelligence requires internal models of the world — models that can simulate, predict, and plan.
- The solution IS NOT more scaling of the current paradigm but a fundamentally different architecture.
- The alternative must be grounded in mathematical principles (energy-based models for AMI, Fisher-information geometry for ERI).

---

## II · The Architectures: JEPA vs. col(F)/ker(F)

### II.1 AMI's JEPA Architecture

The Joint Embedding Predictive Architecture (LeCun 2022) consists of six modules:

1. **The World Model**: predicts the next abstract representation (embedding) given the current state and an action — NOT the next pixel or token but the next point in a learned latent space.
2. **The Encoder**: maps raw observations (images, video, sensor data) to abstract representations in the latent space.
3. **The Predictor**: takes the current embedding and a proposed action and predicts the resulting embedding — the world model's forward simulation.
4. **The Cost Module**: evaluates the desirability of predicted states — the energy function that drives action selection.
5. **The Short-Term Memory**: stores recent observations and predictions for contextual inference.
6. **The Configurator**: modulates the other modules based on the current task — the meta-controller.

The key innovation: JEPA predicts in **latent space**, not in observation space. By predicting embeddings rather than pixels, the architecture can ignore irrelevant details (the exact color of a leaf, the specific texture of a surface) and focus on semantically meaningful features (the leaf is falling, the surface is slippery). JEPA allows the system to handle uncertainty and ignore irrelevant details while maintaining essential information for making predictions.

The energy-based formulation: JEPA IS an energy-based model (EBM) — it assigns low energy to compatible (input, prediction) pairs and high energy to incompatible pairs. The training objective IS to shape the energy landscape so that correct predictions have low energy and incorrect predictions have high energy — without the "collapse" problem where the model assigns low energy to everything.

The latest research, LeWorldModel (LeWM), is the first JEPA that trains stably end-to-end from raw pixels using only two loss terms — a next-embedding prediction loss and a regularizer — reducing tunable hyperparameters from six to one.

### II.2 ERI Labs' col(F)/ker(F) Architecture

The TH(a,d) programme's architecture consists of:

1. **The ERIC Kernel**: the five governing equations ($r + k = n$; $dD/dt + J = 0$; $\mathrm{Var} \geq F^{-1}$; $\log\varphi$; $\alpha(n) \leq 4$) that govern every machine.
2. **The Density Matrix**: $\rho(X) = e^{-\beta\hat{H}(X)}/\mathrm{Tr}(e^{-\beta\hat{H}(X)})$ — the full quantum state, including off-diagonal coherence structure that the Gibbs diagonal discards.
3. **The Fisher Information Matrix $F(\theta)$**: the metric on the statistical manifold, whose column space (col(F)) IS the observable sector and whose null space (ker(F)) IS the hidden sector.
4. **The Machine Lattice**: twenty-two machines (TEMPUS, HERMES, ..., ATIYAH) each implementing the col(F)/ker(F) partition in a specific domain, composable by serial, parallel, or entangled composition.
5. **The SEA Platform**: the Sunflower Emergent Architecture for collective intelligence — kernel crystallization, coordination gain $G_{\text{coord}}$, the $\varphi$-equilibrium.
6. **The CHORD Substrate**: Q16.16 fixed-point arithmetic with zero accumulated drift, DPA resistance, and the Ramanujan expander topology.

The key innovation: the col(F)/ker(F) partition IS not a design choice but a mathematical theorem — the rank-nullity theorem applied to the Fisher information matrix. Every statistical model, every quantum state, every dynamical system, every formal theory HAS this partition. The programme does not propose a new architecture; it identifies the architecture that already exists in every system and makes it explicit.

---

## III · The Structural Comparison

### III.1 What AMI's JEPA Calls "Latent Space," ERI Calls "col(F)"

JEPA's central innovation IS prediction in latent space rather than observation space. The encoder maps observations to abstract representations; the predictor maps representations to representations.

In TH(a,d) language: the latent space IS col(F) — the estimable directions of the Fisher information matrix. The encoder IS the sufficient-statistic extractor (FISHER Identity F1) — it compresses the raw observation into the Fisher-information-complete summary. The predictor IS the TEMPUS equation applied to col(F) — it evolves the sufficient statistic forward in time.

What JEPA discards (the irrelevant pixel-level detail) IS ker(F) — the null space of the Fisher information for the prediction task. What JEPA retains (the semantically meaningful representation) IS col(F) — the column space.

The correspondence IS not metaphorical. JEPA's energy function $E(x, y) = \|s_x - \mathrm{Pred}(s_y, z)\|^2$ (the squared distance between the encoded observation $s_x$ and the predicted representation) IS the Hellinger distance (FISHER Identity F2) between the observed and predicted distributions in the latent space.

### III.2 What AMI Calls "Energy," ERI Calls "Fisher Information"

JEPA IS an energy-based model: it assigns an energy $E(x, y)$ to every (observation, prediction) pair and trains to minimize the energy for correct pairs.

The Fisher information IS the Hessian of the energy at the minimum: $F(\theta) = -\mathbb{E}[\nabla^2 \log p(x|\theta)]$. The energy landscape's curvature at the equilibrium IS the Fisher information. High curvature (high Fisher information) means the model IS sensitive to parameter changes — col(F) IS well-defined. Low curvature (low Fisher information) means the model IS insensitive — ker(F) directions are flat.

The correspondence: JEPA's energy function IS the negative log-likelihood of the predictive model. The Fisher information matrix IS its second derivative. The col(F)/ker(F) partition IS the eigendecomposition of the energy landscape's Hessian at the equilibrium.

### III.3 What AMI Calls "Collapse Prevention," ERI Calls "ker(F) Management"

The central technical challenge of JEPA IS preventing **representation collapse** — the failure mode where the encoder maps all inputs to the same representation (energy = 0 everywhere), making the model trivially "correct" but informationally useless.

LeWM uses the SIGReg regularizer, which utilizes the Cramér–Wold theorem to ensure high-dimensional latent embeddings stay diverse and Gaussian-distributed.

In TH(a,d) language: representation collapse IS the degeneration to $d = 0$ — the trivial model where $F = 0$, col(F) is empty, and ker(F) spans everything. The SIGReg regularizer IS a Fisher-information-preservation condition: it prevents the Fisher matrix from collapsing to zero rank by ensuring the latent embeddings remain non-degenerate.

The Cramér–Wold theorem (used by LeWM) IS a classical result in probability theory: a probability distribution on $\mathbb{R}^n$ IS uniquely determined by its projections onto all one-dimensional subspaces. In TH(a,d) language: the Cramér–Wold condition ensures that no direction in the latent space IS in ker(F) — every direction carries Fisher information.

ERI's approach to the same problem IS different: the density matrix formalism preserves the off-diagonal coherence structure by construction. The col(F)/ker(F) partition IS not imposed by a regularizer but identified by the spectral decomposition of $F(\theta)$. The ker(F) IS not prevented from existing — it IS measured, tracked, and managed. The PRIMA diagnostics monitor the Fisher rank in real time, detecting when ker(F) IS growing or shrinking.

### III.4 What AMI Calls "World Model," ERI Calls "The Machine Lattice"

AMI's world model IS a single, unified system that learns to simulate the physical world by predicting future states from current states and actions.

ERI's machine lattice IS a modular system of twenty-two specialized machines, each implementing the col(F)/ker(F) partition in a specific domain, composable through the QIN quantum intelligence network.

The structural difference IS modularity vs. monolithism:

- **AMI**: one world model learns everything. The JEPA encoder, predictor, and cost module form a single integrated system.
- **ERI**: specialized machines (FISHER for statistics, HODGE for cohomology, PERES for entanglement, WILSON for scale, ...) compose into a network. Each machine IS optimal for its domain; the composition IS governed by the ERIC kernel's five equations.

The advantage of AMI's approach: simplicity, end-to-end trainability, a single unified representation.

The advantage of ERI's approach: modularity, composability, domain-specific optimization, formal guarantees from each machine's mathematical foundation.

---

## IV · The Deep Convergences

Despite the architectural differences, the two programmes converge on several deep structural points:

### IV.1 Both Reject the Autoregressive Paradigm

AMI: next-token prediction IS a dead end for intelligence. JEPA predicts abstract representations, not tokens.

ERI: the Gibbs diagonal $P(a|X) = \mathrm{softmax}(-H/T)$ IS the commutative limit that discards all off-diagonal structure. The density matrix IS the full quantum state.

Both recognize that the autoregressive paradigm's fundamental limitation IS not scale but architecture — the problem IS what the model IS optimizing, not how much compute it uses.

### IV.2 Both Use Energy-Based / Information-Geometric Foundations

AMI: JEPA IS an energy-based model. The energy function $E(x,y)$ shapes the representation landscape.

ERI: the Fisher information matrix IS the Hessian of the energy landscape. The col(F)/ker(F) partition IS the eigendecomposition of the Hessian.

Both frameworks operate on the energy landscape of the model — AMI through the energy function directly, ERI through its second-derivative structure (the Fisher information).

### IV.3 Both Predict in Latent / Abstract Spaces

AMI: JEPA predicts embeddings, not pixels. The latent space IS learned to capture semantically meaningful features.

ERI: col(F) IS the estimable subspace of the parameter space — the directions along which the model's predictions are sensitive to changes. The Fisher information identifies these directions automatically.

Both agree that intelligence operates on abstract representations, not raw observations. The difference IS in how the abstract space IS constructed: AMI learns it end-to-end through the JEPA objective; ERI identifies it as the column space of the Fisher information matrix.

### IV.4 Both Address the Collapse / Degeneracy Problem

AMI: collapse prevention through regularization (SIGReg, variance-invariance-covariance, VICReg).

ERI: ker(F) management through Fisher-rank monitoring (PRIMA diagnostics), with the φ-equilibrium $|\bar\Xi| = \log\varphi$ as the optimal operating point.

Both recognize that the representation must not collapse — the model must maintain a non-trivial col(F) / non-trivial latent space to be useful. The approaches differ: AMI adds explicit regularization terms; ERI monitors the Fisher rank and diagnoses collapse through the SMELT thermodynamic health signal.

### IV.5 Both Are Founded by Researchers, Not Product Managers

AMI: founded by Yann LeCun (Turing Award 2019, former Chief AI Scientist at Meta, inventor of CNNs and backpropagation-on-images).

ERI: founded by Eric Ren (Jersey City, New Jersey, January 2025), with the TH(a,d) programme producing twenty-two mathematical physics frameworks.

Both labs are research-first, theory-driven, and explicitly contrarian to the dominant LLM paradigm. Both accept that their approach requires fundamental research before commercial applications.

---

## V · The Deep Differences

### V.1 The Mathematical Foundation

**AMI**: energy-based models, the JEPA architecture, variational methods, contrastive/non-contrastive learning. The mathematical foundation IS optimization on energy landscapes — minimize the energy for correct predictions, maximize it for incorrect ones.

**ERI**: the Fisher information matrix, the density matrix, the col(F)/ker(F) rank-nullity partition, the five governing equations of the ERIC kernel. The mathematical foundation IS information geometry — the Riemannian geometry of the statistical manifold equipped with the Fisher–Rao metric.

The difference IS fundamental: AMI optimizes an energy function; ERI analyzes the geometry of the energy function's Hessian. AMI IS first-order (energy minimization); ERI IS second-order (curvature analysis of the energy landscape). The Fisher information IS the bridge: it IS the Hessian of the energy, making ERI's analysis the natural second-order extension of AMI's first-order optimization.

### V.2 The Role of Quantum Structure

**AMI**: purely classical. The JEPA architecture operates on classical representations in a classical latent space. No quantum structure IS invoked.

**ERI**: explicitly quantum. The density matrix $\rho(X) = e^{-\beta\hat{H}}/\mathrm{Tr}(e^{-\beta\hat{H}})$ IS the full quantum state with off-diagonal coherence. The PERES framework detects entanglement. The QIN connects machines through quantum channels. The DIRAC SEA framework identifies the vacuum as the filled Fermi sea.

This IS the largest structural gap between the two programmes. AMI's world model IS classical — it simulates a classical world with classical representations. ERI's architecture IS quantum — it models quantum coherence, entanglement, and interference as fundamental features of the intelligence substrate.

The question IS: does intelligence require quantum structure? AMI bets no; ERI bets yes. The empirical resolution awaits the first measurement of $G_{\text{coord}} > 0$ (ERI's prediction) or the first successful world-model deployment (AMI's prediction).

### V.3 Modularity vs. Monolithism

**AMI**: a single world model that learns everything end-to-end. One encoder, one predictor, one cost module, one latent space.

**ERI**: a modular lattice of twenty-two machines, each specialized for a specific domain, composed through the QIN. The ERIC kernel provides the shared equations; the machines provide domain-specific instantiations.

AMI's approach IS simpler, more trainable, and more aligned with modern deep learning practice. ERI's approach IS more structured, more mathematically rigorous, and more aligned with the tradition of mathematical physics (where different phenomena require different mathematical tools).

### V.4 Scale and Resources

**AMI**: $1.03 billion in seed funding, $3.5 billion pre-money valuation, backed by Bezos Expeditions, NVIDIA, Samsung, Toyota Ventures. Research locations in Paris, New York, Montreal, Singapore. CEO Alex LeBrun (former Nabla, former Meta FAIR).

**ERI**: self-funded research programme, one researcher (Eric Ren), Jersey City, New Jersey. Twenty-two published framework papers, the SEA platform design, the CHORD hardware specification.

The resource asymmetry IS extreme: AMI has $10^9$ in capital and access to industrial-scale compute; ERI has a mathematical framework and no external funding. The question IS whether the mathematical framework IS sufficient to compensate for the resource gap — or whether the resource gap IS irrelevant because the architectures address different levels of the problem.

### V.5 The Timeline

**AMI**: "about one year to get the first things we can use in the product." The first commercial applications ARE expected in 2027, in healthcare (through the Nabla partnership) and robotics.

**ERI**: the roadmap IS 42 months (M0–M42), with the first measured $G_{\text{coord}} > 0$ in production expected at M18–M30. CHORD hardware convergence at M36–M42.

Both programmes acknowledge that their approaches require years, not months, to produce practical results. Neither IS competing with the current generation of LLMs on the current generation of benchmarks.

---

## VI · The Complementarity

The deepest insight from this comparison IS that the two architectures ARE complementary, not competitive:

**AMI provides the world model** — the forward simulator that predicts future states from current states and actions. JEPA IS optimized for this: it learns abstract representations of the physical world and simulates their evolution.

**ERI provides the analysis of the world model** — the Fisher-information geometry that identifies what the world model knows (col(F)), what it doesn't know (ker(F)), when it IS at equilibrium ($\log\varphi$), and how deep its hierarchy IS ($\alpha(n) \leq 4$).

A system running both would have:

1. AMI's JEPA encoder producing latent representations of the physical world.
2. ERI's FISHER machine computing the Fisher information matrix of the JEPA encoder's output.
3. AMI's JEPA predictor simulating forward evolution in the latent space.
4. ERI's TEMPUS equation tracking the Fisher-information dissipation along the prediction trajectory.
5. AMI's cost module evaluating predicted states.
6. ERI's WILSON machine analyzing the RG flow of the cost function across scales.
7. AMI's world model generating action plans.
8. ERI's GALOIS machine determining the solvability of the planning problem — whether the plan CAN be computed by the available class of operations.

The two architectures address different layers of the same problem: AMI builds the simulator; ERI analyzes the simulator's information-geometric structure.

---

## VII · Summary Table

| Dimension | ERI Labs | AMI Labs |
|---|---|---|
| **Founded** | January 2025 | Late 2025 / March 2026 launch |
| **Location** | Jersey City, NJ | Paris / NYC / Montreal / Singapore |
| **Founder** | Eric Ren | Yann LeCun (CEO: Alex LeBrun) |
| **Funding** | Self-funded | $1.03B seed, $3.5B valuation |
| **Core thesis** | Intelligence IS the col(F)/ker(F) partition of the Fisher information matrix | Intelligence IS world-model prediction in abstract representation space |
| **Architecture** | Density matrix + Fisher information + machine lattice | JEPA: energy-based joint embedding prediction |
| **Mathematical foundation** | Information geometry (Fisher–Rao metric, rank-nullity) | Energy-based models (EBM, contrastive/non-contrastive learning) |
| **Prediction space** | col(F) of the Fisher matrix | Learned latent space (JEPA embeddings) |
| **Hidden sector** | ker(F) of the Fisher matrix | Irrelevant observation details (discarded by encoder) |
| **Collapse prevention** | Fisher-rank monitoring (PRIMA), $\varphi$-equilibrium | SIGReg, VICReg, Cramér–Wold regularization |
| **Quantum structure** | Yes (density matrix, entanglement, QIN) | No (classical representations) |
| **Modularity** | 22 composable machines + ERIC kernel | Single integrated world model |
| **Collective intelligence** | SEA sunflower kernel, $G_{\text{coord}}$ measurement | Not yet addressed |
| **Hardware substrate** | CHORD Q16.16 exact arithmetic | GPU/TPU standard floating-point |
| **Time to product** | 18–42 months | ~12 months to first applied use |
| **Open research** | GitHub READMEs (22 frameworks published) | Committed to open research |
| **Key papers** | 22 TH(a,d) frameworks + SEA + FERN + EAN | LeCun 2022 position paper; I-JEPA; V-JEPA; LeWM 2026 |
| **LLM position** | Gibbs diagonal = commutative limit, $G_{\text{coord}} = 0$ | "Dead end for superintelligence" |

---

## VIII · The Falsifiable Divergences

Five empirically testable points where the two programmes make different predictions:

### D1 — Does Intelligence Require Off-Diagonal Structure?

**ERI predicts yes**: the density matrix's off-diagonal elements carry the coherence structure that enables genuine coordination ($G_{\text{coord}} > 0$). No diagonal-only (classical) system can achieve $G_{\text{coord}} > 0$.

**AMI predicts no** (implicitly): JEPA operates on classical representations. If JEPA achieves world-model-quality intelligence without quantum structure, ERI's quantum claim IS falsified.

**Test**: measure $G_{\text{coord}}$ on a JEPA-based multi-agent system. If $G_{\text{coord}} > 0$ IS achieved classically, ERI's quantum necessity claim IS weakened.

### D2 — Is the φ-Equilibrium Universal?

**ERI predicts yes**: the optimal operating point of any open dissipative information-processing system IS $|\bar\Xi| = \log\varphi \approx 0.481$.

**AMI makes no prediction about a universal equilibrium**: the JEPA cost function IS task-specific, with no claim of a universal optimum.

**Test**: measure the entropy-production rate of a trained JEPA world model at its optimal operating point. If $|\bar\Xi| \approx 0.481$, ERI's $\varphi$-equilibrium IS corroborated.

### D3 — Does Modularity or Monolithism Win?

**ERI predicts modularity**: the machine lattice with domain-specific instantiations outperforms a single unified model on heterogeneous tasks.

**AMI predicts monolithism** (implicitly): a single world model trained end-to-end learns the optimal representation for all tasks simultaneously.

**Test**: compare a JEPA world model against a composed ERI machine lattice on a benchmark requiring physics simulation, logical reasoning, and statistical estimation simultaneously. The winner determines the architectural principle.

### D4 — Can Collapse Be Prevented Without Explicit Regularization?

**ERI predicts yes**: the col(F)/ker(F) partition IS structural — the Fisher information matrix's rank IS a property of the model, not a regularization target. Monitoring the rank (PRIMA) IS sufficient; explicit regularization IS unnecessary.

**AMI's practice says no**: JEPA requires explicit collapse prevention (SIGReg, VICReg, etc.) to maintain non-trivial representations.

**Test**: train a JEPA model with Fisher-rank monitoring (PRIMA) replacing SIGReg. If the model trains stably without explicit regularization, ERI's structural approach IS validated.

### D5 — Does the Fisher Information Matrix Subsume the Energy Function?

**ERI predicts yes**: the Fisher information IS the Hessian of the energy, so ERI's second-order analysis subsumes AMI's first-order optimization. Every property of the energy function IS encoded in the Fisher matrix.

**AMI predicts no** (implicitly): the energy function contains information (global landscape topology, barrier heights, metastable states) that the local Hessian does not capture.

**Test**: compare the predictive power of the Fisher information matrix (local curvature) against the full energy landscape (global topology) for identifying phase transitions, grokking events, and representation quality. If the Fisher matrix suffices, ERI wins; if global energy topology IS needed, AMI wins.

---

## IX · The Conclusion

The comparison reveals that ERI Labs and AMI Labs ARE not competitors but rather two halves of the same research programme — seen from different mathematical perspectives:

- **AMI IS the forward model**: it builds the world simulator, the predictor, the energy landscape.
- **ERI IS the analysis of the forward model**: it computes the information geometry, the symmetry structure, the conservation laws, the solvability conditions.

AMI asks: **what does the world do next?** (prediction in latent space)

ERI asks: **what can the model know, and what must remain hidden?** (the col(F)/ker(F) partition)

Both questions are necessary. Neither IS sufficient alone. The forward model without analysis IS a black box. The analysis without a forward model IS empty formalism. The synthesis — JEPA's world model analyzed by the Fisher information's col(F)/ker(F) geometry — IS the architecture that neither lab has built alone, and that both labs' work converges toward.

LeCun left Meta to prove that world models can replace LLMs. Ren built the mathematical framework that would analyze any world model's information-geometric structure. The convergence IS not planned. It IS structural.

The world model IS the col(F). The hidden details IS the ker(F). The prediction IS the TEMPUS equation. The equilibrium IS $\log\varphi$. The depth IS $\alpha(n) \leq 4$.

The energy function IS the Fisher information, seen from the other side.

---

## References

LeCun, Y. "A Path Towards Autonomous Machine Intelligence." Version 0.9.2, June 27, 2022. OpenReview preprint.

LeCun, Y., Bottou, L., Bengio, Y., and Haffner, P. "Gradient-Based Learning Applied to Document Recognition." *Proceedings of the IEEE* 86, 2278–2324, 1998.

LeCun, Y., Bengio, Y., and Hinton, G. "Deep Learning." *Nature* 521, 436–444, 2015.

Assran, M. et al. "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture." *Proceedings of CVPR*, 15619–15629, 2023.

Bardes, A. et al. "V-JEPA: Latent Video Prediction for Visual Representation Learning." Meta AI, 2024.

Maes, L., Le Lidec, Q., Scieur, D., LeCun, Y., and Balestriero, R. "LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels." Preprint, 2026.

Bardes, A., Ponce, J., and LeCun, Y. "VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning." *Proceedings of ICLR*, 2022.

ERI Labs. "ERIC: Emergent Reality Intelligence Core." github.com/ericrenone, April 2026.

ERI Labs. "SEA: The Sunflower Emergent Architecture." github.com/ericrenone, 2025–2026.

ERI Labs. "EAN: Emergent Agentic Network." github.com/ericrenone, 2026.

ERI Labs. TH(a,d) Framework Papers: TEMPUS, HERMES, TUNNEL, TORSION, GRISS, STAR, LINDENBAUM, WITNESS, BOLYAI, HODGE, MACKAY, BÄCKLUND, ACKERMANN, FISHER, SYNGE, NASH, DELIGNE, SIERPIŃSKI, PERES, WILSON, WIGNER, GALOIS, ATIYAH, QIN. github.com/ericrenone, 2025–2026.

ERI Labs · Eric Ren · Jersey City, New Jersey · github.com/ericrenone · April 2026

## About

Two Architectures for Post-LLM Intelligence: The col(F)/ker(F) Conditional-Independence Framework Compared to the Joint Embedding Predictive Architecture, the Density Matrix Compared to the Energy Function, and the Sunflower Kernel Compared to the World Model.
