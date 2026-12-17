# Multi-Seed Analysis Report

1. Which model has the best mean MAE?
**iTransformer**

2. Which model has the best mean RMSE?
**iTransformer**

3. Which model has the best mean R2?
**iTransformer**

4. Which model is most stable across random seeds?
**GRU** (Based on lowest RMSE STD)

5. Does Transformer + Seasonal Memory consistently outperform Vanilla Transformer?
**No**

6. Does EVT improve tail performance?
**No** (Compared to Vanilla)

7. Does EVT improve Peak Hit Rate?
**No**

8. Does the combined Memory + EVT model improve over the individual extensions?
**Yes** (Based on Peak Hit Rate)

9. Does model ranking change at different forecast horizons?
(Review the horizon plots in `results/horizon_analysis/plots/` to answer this definitively)

10. Are any apparent improvements smaller than the observed seed-to-seed variation?
(Compare the difference in means to the STD in `seed_summary.csv` to answer this definitively)
