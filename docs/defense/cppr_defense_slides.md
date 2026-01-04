# CPPR Thesis Defense Presentation

**Title:** Continual Learning for Temporal Project Classification: Code-Proximity Prioritized Replay

**Presenter:** Ali Khan
**Program:** M.S. Data Science, Pace University
**Date:** May 2026
**Duration:** 25-30 minutes + Q&A

---

## Slide 1: Title Slide

**Continual Learning for Temporal Project Classification:**
**Code-Proximity Prioritized Replay (CPPR)**

Ali Khan
M.S. Data Science Thesis Defense
Pace University
May 2026

*Advisor: [Advisor Name]*

---

## Slide 2: Agenda

1. **Introduction & Motivation** (5 min)
2. **Related Work** (3 min)
3. **CPPR Methodology** (5 min)
4. **Experimental Setup** (3 min)
5. **Results & Ablations** (8 min)
6. **Discussion & Limitations** (3 min)
7. **Conclusion & Future Work** (3 min)
8. **Q&A** (10-15 min)

---

## Slide 3: The Problem - Software Evolves Over Time

**Challenge:** Software systems evolve continuously
- Programming paradigms shift (2001 → 2017)
- Libraries emerge and become obsolete
- Development practices change

**ML Systems Must:**
- Learn from new data continuously
- Retain knowledge of older patterns
- Avoid *catastrophic forgetting*

*[Image: Timeline showing code evolution 2001-2017]*

---

## Slide 4: What is Catastrophic Forgetting?

**Definition:** When learning new information causes dramatic loss of previously learned knowledge

**Example:**
- Model trained on 2001-2005 data: 95% accuracy on 2001
- After training on 2015-2017 data: 50% accuracy on 2001 ❌

**The Core Question:**
> How can we learn new tasks while preserving performance on old ones?

---

## Slide 5: Research Questions

**RQ1:** Can code-proximity signals improve continual learning over random replay?

**RQ2:** What is the optimal balance (β) between similarity-based and uniform sampling?

**RQ3:** What buffer configuration works best for temporal classification?

**RQ4:** How does CPPR scale across 17 years of data?

---

## Slide 6: Continual Learning Landscape

**Three Main Approaches:**

| Approach | Method | Limitation |
|----------|--------|------------|
| **Regularization** | EWC, SI | Over-constrains learning |
| **Architecture** | PackNet, PNN | Model grows unbounded |
| **Replay** | Random, GDumb | Ignores sample importance |

**Our Focus:** Replay-based methods with *intelligent sample selection*

---

## Slide 7: Related Work - Replay Methods

**Random Replay:**
- Store random samples from past tasks
- Replay during new task training
- Simple but effective baseline

**Prioritized Replay:**
- Weight samples by "importance"
- TD-error (RL), gradient magnitude
- Limited work on *domain-specific* signals

**Gap:** No prior work uses *code similarity* for software CL

---

## Slide 8: CPPR - Core Idea

**Code-Proximity Prioritized Replay:**

> Replay samples that are *semantically similar* (in code space) to current task data, while preserving temporal diversity.

**Key Insight:** Samples sharing code patterns provide stronger supervision for new tasks than arbitrary samples.

---

## Slide 9: CPPR Algorithm Overview

```
For each year 2001 → 2017:
    1. Load current year's data
    2. Compute code similarity to buffer samples
    3. Sample replay batch (weighted by similarity)
    4. Train on current + replay data
    5. Update buffer with age-weighted eviction
    6. Evaluate on all seen years
```

*[Diagram: CPPR training loop]*

---

## Slide 10: Similarity Computation

**Jaccard Similarity over Code Token Sets:**

$$\text{sim}(C_i, C_{new}) = \frac{|C_i \cap C_{new}|}{|C_i \cup C_{new}|}$$

**Why Jaccard?**
- Simple and interpretable
- No pre-trained embeddings needed
- Captures code overlap directly

---

## Slide 11: Sampling Weight Formula

**Combined similarity and uniform sampling:**

$$w_i = (1 - \beta) \cdot \text{uniform} + \beta \cdot \text{softmax}(\text{sim}_i / \tau)$$

| β | Behavior |
|---|----------|
| 0 | Pure random replay |
| 0.2 | **Optimal** - 20% similarity, 80% uniform |
| 1.0 | Pure similarity-based |

---

## Slide 12: Age-Weighted Eviction

**Problem:** Standard reservoir sampling loses early-year samples over time

**Solution:** Age-weighted eviction

$$\text{eviction\_weight}_i = \frac{1}{(\text{age}_i + 1)^{\alpha}}$$

**Effect:** Newer samples are more likely to be evicted, protecting older samples from complete loss.

---

## Slide 13: Dataset - SEOSS-12

**Temporal Issue Classification Dataset:**

| Property | Value |
|----------|-------|
| Total Issues | 112,408 |
| Projects | 12 |
| Years | 2001-2017 (17 tasks) |
| Features | SBERT embeddings (384d) + code tokens |
| Labels | Project classification |

*Real-world temporal distribution with growing data sizes*

---

## Slide 14: Experimental Setup

**Configuration:**

| Parameter | Value |
|-----------|-------|
| Buffer Size K | 5,000 |
| Replay Ratio | 0.5 |
| β (code weight) | 0.2 |
| Similarity | Jaccard |
| age_bias | 1.0 |
| Seeds | 5 (statistical validation) |

**Baselines:** Naive Online, Random Replay, EWC

---

## Slide 15: Main Results - CPPR vs Baselines

| Method | Accuracy | Forgetting | BWT |
|--------|----------|------------|-----|
| Naive Online | 65.65% | 26.35% | -0.238 |
| Random Replay | 80.26% | 9.39% | -0.062 |
| **CPPR (β=0.2)** | **84.32%** | **4.83%** | **-0.018** |

**Key Finding:** CPPR achieves +4.06% accuracy with ~50% less forgetting

*[Figure 1: Main comparison bar chart]*

---

## Slide 16: Statistical Significance

**Multi-seed validation (n=5):**

| Metric | CPPR | Replay | p-value | Cohen's d |
|--------|------|--------|---------|-----------|
| Accuracy | 84.32% ± 1.21% | 80.26% ± 1.50% | **0.0004** | 4.11 |
| Forgetting | 4.83% ± 1.10% | 9.39% ± 1.37% | **0.0003** | -4.38 |
| BWT | -0.018 ± 0.022 | -0.062 ± 0.028 | **0.0003** | 4.43 |

**All p < 0.001, effect sizes > 4.0 (very large)**

*[Figure 6: Confidence interval comparison]*

---

## Slide 17: Temporal Progression

**Accuracy over 17 years of training:**

- CPPR maintains higher accuracy throughout
- Advantage grows in middle years (2006-2012)
- Final gap: +4.59% at year 2017

*[Figure 2: Temporal progression line plot]*

---

## Slide 18: Beta Hyperparameter Sweep

| β | Accuracy | Forgetting | Interpretation |
|---|----------|------------|----------------|
| **0.2** | **84.85%** | 4.56% | **Optimal** |
| 0.3 | 84.71% | 4.77% | Near-optimal |
| 0.5 | 84.50% | 4.42% | Good |
| 0.7 | 84.25% | 4.85% | Over-weighted |

**Insight:** Low β (0.2) balances diversity and similarity best

*[Figure 3: Beta sweep curve]*

---

## Slide 19: Buffer Size Ablation

| Buffer K | CPPR | Replay | CPPR Advantage |
|----------|------|--------|----------------|
| 2,500 | 83.40% | 78.58% | +4.81% |
| **5,000** | **84.85%** | 80.24% | **+4.62%** |
| 10,000 | 85.22% | 82.43% | +2.79% |

**Insight:** CPPR advantage consistent across all buffer sizes

*[Figure 4: Buffer size comparison]*

---

## Slide 20: Similarity Metric Comparison

| Metric | Accuracy | Forgetting |
|--------|----------|------------|
| **Jaccard** | **84.85%** | 4.56% |
| Cosine | 84.83% | 4.59% |
| Temporal-only (β=0) | 84.02% | 5.34% |

**Code signal contribution:** +0.83% accuracy over temporal-only baseline

---

## Slide 21: Accuracy Heatmap

**Train-year × Test-year accuracy matrix:**

- Diagonal: Performance on current year
- Below diagonal: Retention of past years
- Green = high accuracy, Red = low

**Key observation:** Early years (2001-2005) maintain >90% accuracy throughout training

*[Figure 5: Accuracy heatmap]*

---

## Slide 22: Why CPPR Works

1. **Code similarity is meaningful:** Samples with shared code patterns reinforce learning

2. **Age-weighted eviction protects history:** Early years never completely forgotten

3. **Balanced sampling maintains diversity:** 80% uniform prevents mode collapse

4. **Simple and interpretable:** Jaccard similarity is explainable

---

## Slide 23: Limitations

1. **Code availability dependency:** ~49% of samples lack code features

2. **Single-domain evaluation:** Only tested on SEOSS/GitHub data

3. **Jaccard assumptions:** Token overlap may not capture semantic similarity for refactored code

4. **Limited baselines:** Did not compare to DER++, GDumb

---

## Slide 24: Future Work

1. **Adaptive hyperparameters:** Learn β, K dynamically

2. **Hybrid similarity:** Combine Jaccard with CodeBERT embeddings

3. **Cross-domain validation:** Test on industrial codebases

4. **Theoretical analysis:** Bounds on forgetting under code similarity

5. **Production deployment:** Integrate into CI/CD pipelines

---

## Slide 25: Contributions Summary

1. ✅ **Novel CPPR algorithm** with code-proximity sampling + age-weighted eviction

2. ✅ **Rigorous evaluation** across 17 temporal tasks (2001-2017)

3. ✅ **Statistical validation** with p < 0.001 and Cohen's d > 4.0

4. ✅ **Comprehensive ablations** (β sweep, buffer size, similarity metrics)

5. ✅ **Open-source implementation** with reproducible experiments

---

## Slide 26: Key Takeaways

**CPPR achieves:**
- **+4.59%** accuracy over Random Replay
- **-51%** reduction in forgetting
- **+67%** improvement in backward transfer

**Code-proximity signals matter for continual learning in software domains.**

---

## Slide 27: Conclusion

> **Code-Proximity Prioritized Replay (CPPR)** demonstrates that domain-specific similarity metrics—particularly Jaccard similarity over code token sets—enable more effective continual learning for temporal software classification.

**The method is simple, effective, and statistically validated.**

---

## Slide 28: Acknowledgments

- Thesis Advisor: [Advisor Name]
- Pace University Seidenberg School
- SEOSS Dataset maintainers
- Open-source community

---

## Slide 29: Questions?

**Contact:**
- Email: ak58214n@pace.edu
- GitHub: github.com/alikhan126/cppr
- Repository: https://github.com/alikhan126/cppr-msds-capstone-project

---

## Slide 30: Backup - Anticipated Questions

**Q1: Why did EWC underperform?**
A: EWC over-regularizes on high-dimensional sparse data, preventing effective learning of new tasks.

**Q2: How does CPPR handle samples without code features?**
A: Falls back to uniform sampling (β=0 effectively) for those samples.

**Q3: What is the computational overhead of CPPR?**
A: Jaccard similarity is O(n) per sample. Total overhead is ~5% vs random replay.

**Q4: Would CPPR work on other domains?**
A: The framework generalizes; need domain-specific similarity metric.

---

## Appendix: Figure References

| Figure | File |
|--------|------|
| Fig 1: Main Comparison | `reports/figures/thesis/fig1_main_comparison.pdf` |
| Fig 2: Temporal Progression | `reports/figures/thesis/fig2_temporal_progression.pdf` |
| Fig 3: Beta Sweep | `reports/figures/thesis/fig3_beta_sweep.pdf` |
| Fig 4: Buffer Size | `reports/figures/thesis/fig4_buffer_size.pdf` |
| Fig 5: Accuracy Heatmap | `reports/figures/thesis/fig5_accuracy_heatmap.pdf` |
| Fig 6: Confidence Intervals | `reports/figures/thesis/fig6_confidence_intervals.pdf` |

---

*Defense presentation created: January 2026*
