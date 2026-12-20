# InvRNA benchmark review

## Publication assessment

**Revise the evaluation before submitting a methods paper.** The project asks a useful question. Given ten minutes for a new RNA target, how many different sequences can each method find that meet the same predicted folding criterion? A credible answer would help researchers decide when training a model is worth the time.

The current results support a preliminary comparison with the tested baselines. They do not establish a general advantage over published design tools. No head-to-head SAMFEO result is available yet.

## What the current evidence supports

- **Timed search.** With training included and a strict 600-second cutoff, the GFlowNet returned more distinct matches than the adaptive walk on four targets, with one run per target. The largest ratio came from Taneda 6, with 8,145 versus 246 matches. The 33.1-fold figure applies to that comparison alone.
- **Hit rate.** In the separate ten-target experiment, the GFlowNet had a higher hit rate than both direct samplers on the seven harder targets. Boltzmann sampling led on the three easiest. This is a promising pattern to test on new targets. It does not establish a universal difficulty threshold.
- **Diversity.** The existing measurements describe differences among the model’s own sequences. Claiming a diversity advantage requires applying the same measure to competing methods.
- **Transfer.** The family-trained models found matches on all four unseen targets but exceeded the Boltzmann hit rate on none. This limits the case for reusing a trained model across folds.

All matches are computational predictions. The current criterion accepts a target tied for minimum free energy. It does not establish a unique fold or laboratory function.

## How the baselines compare

| Comparator | What it contributes | What to call it in the paper |
|---|---|---|
| Uniform sampling | Measures the value of searching beyond random compatible sequences | Single-target implementation of the RNAblueprint sampling distribution |
| Boltzmann sampling | Tests whether weighting adjacent pairs by energy is enough | Single-target stacking sampler based on RNARedPrint |
| RNAinverse | Provides an established local-search comparison | ViennaRNA implementation, with timing corrected before interpreting results |
| Adaptive walk | Tests a simple search guided by the same energy gap | Project-specific baseline |
| SAMFEO | Directly addresses generation of many successful designs per structure | Highest-priority additional comparator |
| Learned method such as LEARNA | Tests whether the gain extends to other learning approaches | Additional comparison if repeated sampling and training costs can be evaluated fairly |

[Zhou et al. (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10311297/) report multiple solutions per puzzle, distinguish minimum-energy and unique-minimum-energy solutions, and evaluate across five runs. That makes SAMFEO especially relevant. Their published totals combine results across runs for some metrics. Comparing those totals directly to a single ten-minute InvRNA run would be misleading.

## Corrections needed before submission

| Issue | Evidence from the supplied repository | Correction |
|---|---|---|
| RNAinverse timing | The timing code overrides the default batch of 8 with 2,048 restarts. The first reported batches took about 673–4,799 seconds across the four ten-minute runs. | Record each completed restart and its verification time. The logs cannot establish how many individual solutions were ready at 600 seconds. Treat the old comparison as unresolved. |
| Shared folding cache | The benchmark reuses one folding object across methods. Resetting its counters leaves stored results intact. | Start each method and replicate with an independent, empty cache. Document any permitted reuse within a run. The size of the old bias is unknown. |
| Replication | The four ten-minute comparisons each used seed 0. The three-seed hit-rate sweep is a separate experiment. | Repeat the timed comparisons independently and show variation by target. |
| Target count | The fifth timed run repeats Taneda 28 for 300 seconds. | Describe four distinct targets and one shorter sensitivity test. |
| Inconsistent headline | The manuscript’s 1.7–15.2-fold range uses inference-only counts and includes late batches. The poster’s 1.3–33.1-fold range includes training and compares with the adaptive walk at 600 seconds. | Pick one primary comparison and use it consistently in the abstract, table, figures and conclusion. Report pretrained performance separately. |
| Eterna100 attribution | The Eterna100 command invokes the adaptive walk. The 43 of 74 count comes from that search on the subset labeled solvable under the stricter criterion. | Relabel the result. Evaluate the GFlowNet directly before making an Eterna100 claim. Report all 100 puzzles and distinguish ties from unique folds. |

Repository checks refer to `InvRNA-Preliminary-Final(1).zip`, particularly `run.py`, `rnagfn.py`, `results/budget_*.json`, `results/eterna_shard*.json` and `paper/proposal.tex`. No new benchmark was run for this review.

## A practical next experiment

1. **Freeze the primary outcome before seeing SAMFEO results.** Count distinct verified sequences per target by 600 seconds, including target-specific training, search and verification. Report the fraction of targets with any match as well. Keep zero-result runs in the analysis.
2. **Run a small pilot.** Use the existing four targets to check timing, output capture, verification and resource accounting. Compare SAMFEO, the GFlowNet and the adaptive walk first. Keep tuning decisions separate from the final evaluation.
3. **Expand to a prespecified set of targets.** A practical starting point is 15–25 structures spanning multiple lengths, families and difficulty levels, with five independent runs per method and target. These are planning suggestions, not journal requirements. Include fresh targets and retain the hard failures.
4. **Make the comparison reproducible.** Record software versions, settings, CPU and GPU access, seeds, and time-stamped results. Apply the same folding model and acceptance rule to all outputs. Report training-included and pretrained results separately.
5. **Compare like with like.** Show individual runs, per-target medians and paired differences across targets. Report raw counts when a baseline returns zero. For diversity, repeatedly sample equal numbers of distinct matches per method on each target and compare the average percentage of bases that differ. State how often either method produced too few matches.
6. **Check the difficulty finding independently.** The original ranking uses the same baseline rates that enter the comparison. Estimate difficulty from separate runs and test the proposed crossover on held-out targets. This reduces the risk of interpreting random variation in baseline rates as a real pattern.

## If SAMFEO wins

| Observed result | Defensible conclusion |
|---|---|
| SAMFEO finds more sequences, while InvRNA yields greater diversity at equal sample sizes | Report a trade-off. Quantify the gain in diversity and the cost in lost designs. |
| SAMFEO leads overall, while InvRNA leads on a particular class of folds | Report both results. If the subgroup emerged after examining the data, label it exploratory and test it on fresh targets. |
| InvRNA wins only when training is excluded | The potential use case is repeated design for the same target. Include training cost when estimating how much reuse would justify it. |
| Differences vary widely across runs | The comparison is inconclusive. Show uncertainty and avoid declaring a tie or a winner. |
| SAMFEO consistently wins on yield, diversity and cost | Recommend SAMFEO for that tested setting. Drop the performance-superiority claim. A methods paper becomes harder to justify unless the study establishes a separate, useful finding. |

**The strongest fallback is an explanation that survives a new test.** For example, compare the full model with its limited-history variant to see whether earlier decisions reliably improve performance on difficult folds after accounting for training cost. If that effect holds on new targets, it can inform future model design even when SAMFEO wins. If it does not, an honest negative result still makes a valid science fair project. Publication would depend on how much others can learn from the evidence.

## Selected references

- [Zhou et al. (2023). RNA design via structure-aware multifrontier ensemble optimization.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10311297/)
- [Hammer et al. (2017). RNAblueprint.](https://pubmed.ncbi.nlm.nih.gov/28449031/)
- [Hammer et al. (2019). Fixed-parameter tractable sampling for RNA design with multiple target structures.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6482512/)
- [ViennaRNA documentation for RNAinverse.](https://www.tbi.univie.ac.at/RNA/ViennaRNA/doc/html/tutorial/RNAinverse.html)
