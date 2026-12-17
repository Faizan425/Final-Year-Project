# Paper Update Notes

1. **Dataset definition**: Ensure the dataset is explicitly defined as BWDF DMA 3 hourly net inflow, in L/s.
2. **Net Inflow Clarification**: Clarify that the net inflow signal represents water demand operationally and includes both consumption and leakage.
3. **Abstract Update**: Update the abstract if it currently says "historical water consumption" too broadly.
4. **Actual Metrics**: Replace any placeholder/illustrative model metrics with the actual experiment results found in `results/journal/model_comparison_table.csv`.
5. **iTransformer Label**: Change any "iTransformer (Proposed)" label to simply: "iTransformer". It is a baseline.
6. **Forecasting Problem**: Define the implemented forecasting problem explicitly: 7-day historical input -> 24-hour forecast.
7. **Current Implementation**: Ensure the current implementation is described as: Vanilla Transformer baseline + relevance-based historical memory + EVT where statistically appropriate.
8. **Future Scope**: Keep Optimal Transport (OT) and rainwater harvesting as future scope only.
