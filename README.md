# Project 3: Customer segmentation, retention, and marketing allocation

## Summary

This project segments households in the dunnhumby Complete Journey data
(the `completejourney` R package), models which households return, and
allocates a \$1,000,000 marketing budget across the segments.

- **Unit and periods:** one household. Features come from January 1 to
  September 30; the holdout is October 1 to December 31. A household is
  "retained" if it made at least one purchase in the holdout.
- **Features:** recency, frequency, monetary value, average basket, number of
  products and categories, weeks active, and discount per dollar.
- **PCA:** four components kept; PC1 is overall engagement.
- **k-means:** k = 3 on the component scores, giving three segments (Loyal
  Regulars, Occasional Shoppers, Lapsing Light Shoppers).
- **Logistic regression:** predicts return, evaluated on a held-out 20% test
  set (ROC-AUC about 0.80).
- **Budget:** 20% / 65% / 15% across the three segments, with the reasoning and
  a proposed randomized experiment in the report.

The data come from `transactions_sample`, which appears to be a partial sample,
so dollar amounts are best read as relative. See the report for limitations.

## Deliverables

- `customer_segmentation.qmd`: the full analysis and report
- `customer_segmentation.html`: the rendered report (self-contained)
- `README.md`: this file

## How to reproduce

1. Clone the repository and open the project in RStudio.
2. Install the packages once:

   ```r
   install.packages(c("completejourney", "tidyverse", "tidymodels",
                      "factoextra", "cluster"))
   ```

3. Render the report from the Terminal:

   ```
   quarto render customer_segmentation.qmd
   ```

   This produces `customer_segmentation.html`. The analysis uses fixed random
   seeds, so rerunning should reproduce the reported results.
