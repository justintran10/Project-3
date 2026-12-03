# Customer Segmentation, Retention, and Marketing Allocation


## Executive summary 

This analysis segments 2,325 households from the Complete Journey data
using their January to September shopping behavior, then predicts which
households return (make at least one purchase) between October and
December. About 86% of households returned.

**Segments.** PCA on eight behavior variables showed that overall
engagement drives most of the variation. K-means on the component scores
gives three segments, which are engagement tiers cut from a continuum
and not sharply separated groups (average silhouette about 0.29):

| Segment                | Households | Share of spend | Return rate |
|------------------------|-----------:|---------------:|------------:|
| Loyal Regulars         |        924 |            77% |       98.8% |
| Occasional Shoppers    |        900 |            20% |       85.2% |
| Lapsing Light Shoppers |        501 |             2% |       63.1% |

**Retention model.** A logistic regression on recency, frequency, basket
size, and discount use reaches a test ROC-AUC of 0.80. Frequency and
recency are the significant predictors. At the default 0.5 cutoff
accuracy (85.6%) is no better than predicting that everyone returns, so
the model is best used to rank households by risk. Adding PCA scores or
segment labels did not improve held-out performance.

**Budget.** I recommend splitting the \$1,000,000 as 20% (\$200,000) to
Loyal Regulars, 65% (\$650,000) to Occasional Shoppers, and 15%
(\$150,000) to Lapsing Light Shoppers. Occasional Shoppers hold the
largest share of spend at risk (47%) and are still active. Loyal
Regulars would mostly return anyway, so they get a modest loyalty
program. Lapsing households are numerous but low-value, so their money
funds a reactivation test.

**Caveats.** The transaction data appears to be a partial sample, so
dollar figures are relative. The test set has only 66 non-returners, so
test metrics are noisy. The split rests on an assumption that Occasional
Shoppers are the most responsive, which the data cannot verify. The
report proposes a randomized offer-versus-control test in each segment
to measure the real effect before scaling the spend.

## Data and features

``` r
library(completejourney)
library(tidyverse)
library(tidymodels)
library(factoextra)

data(demographics)
data(transactions_sample)
data(products)

cutoff <- as.Date("2017-09-30")

tx <- transactions_sample |>
  mutate(date = as.Date(transaction_timestamp),
         period = if_else(date <= cutoff, "feature", "holdout"))
```

### Data quality checks

``` r
summary(tx |> select(quantity, sales_value, retail_disc, coupon_disc, coupon_match_disc))
```

        quantity        sales_value       retail_disc       coupon_disc      
     Min.   :    0.0   Min.   :  0.000   Min.   : 0.0000   Min.   : 0.00000  
     1st Qu.:    1.0   1st Qu.:  1.290   1st Qu.: 0.0000   1st Qu.: 0.00000  
     Median :    1.0   Median :  2.000   Median : 0.0100   Median : 0.00000  
     Mean   :  103.8   Mean   :  3.119   Mean   : 0.5357   Mean   : 0.01809  
     3rd Qu.:    1.0   3rd Qu.:  3.490   3rd Qu.: 0.6900   3rd Qu.: 0.00000  
     Max.   :32623.0   Max.   :100.000   Max.   :90.0000   Max.   :15.00000  
     coupon_match_disc 
     Min.   :0.000000  
     1st Qu.:0.000000  
     Median :0.000000  
     Mean   :0.003228  
     3rd Qu.:0.000000  
     Max.   :2.000000  

``` r
c(negative_sales  = sum(tx$sales_value < 0),
  zero_sales      = sum(tx$sales_value == 0),
  zero_quantity   = sum(tx$quantity == 0))
```

    negative_sales     zero_sales  zero_quantity 
                 0            528            416 

``` r
names(products)
```

    [1] "product_id"       "manufacturer_id"  "department"       "brand"           
    [5] "product_category" "product_type"     "package_size"    

### Customer-level data

``` r
feature_tx <- tx |>
  filter(period == "feature") |>
  left_join(products |> select(product_id, department, product_category),
            by = "product_id")

customers <- feature_tx |>
  group_by(household_id) |>
  summarise(
    recency        = as.numeric(cutoff - max(date)),
    frequency      = n_distinct(basket_id),
    monetary       = sum(sales_value),
    n_products     = n_distinct(product_id),
    n_departments  = n_distinct(department, na.rm = TRUE),
    n_categories   = n_distinct(product_category, na.rm = TRUE),
    weeks_active   = n_distinct(week),
    total_discount = sum(retail_disc + coupon_disc + coupon_match_disc),
    coupon_baskets = n_distinct(basket_id[coupon_disc > 0 | coupon_match_disc > 0]),
    .groups = "drop"
  ) |>
  mutate(
    avg_basket          = monetary / frequency,
    discount_per_dollar = if_else(monetary > 0, total_discount / monetary, NA_real_),
    coupon_basket_share = coupon_baskets / frequency
  )

holdout_hh <- tx |> filter(period == "holdout") |>
  distinct(household_id) |> pull(household_id)

customers <- customers |>
  mutate(retained = as.integer(household_id %in% holdout_hh))
```

``` r
nrow(customers)
```

    [1] 2328

``` r
mean(customers$retained)
```

    [1] 0.8573883

``` r
sum(is.na(feature_tx$department))
```

    [1] 155

``` r
sum(is.na(customers$discount_per_dollar))
```

    [1] 3

``` r
summary(customers |> select(-household_id))
```

        recency         frequency         monetary        n_products    
     Min.   :  0.00   Min.   :  1.00   Min.   :  0.00   Min.   :  1.00  
     1st Qu.:  6.00   1st Qu.:  5.00   1st Qu.: 19.05   1st Qu.:  7.00  
     Median : 16.00   Median : 11.00   Median : 47.62   Median : 16.00  
     Mean   : 38.75   Mean   : 15.15   Mean   : 74.14   Mean   : 22.45  
     3rd Qu.: 48.25   3rd Qu.: 22.00   3rd Qu.:104.12   3rd Qu.: 32.00  
     Max.   :270.00   Max.   :133.00   Max.   :796.52   Max.   :141.00  
                                                                        
     n_departments     n_categories    weeks_active   total_discount  
     Min.   : 0.000   Min.   : 0.00   Min.   : 1.00   Min.   :  0.00  
     1st Qu.: 3.000   1st Qu.: 6.00   1st Qu.: 4.00   1st Qu.:  2.53  
     Median : 4.000   Median :14.00   Median :10.00   Median :  8.28  
     Mean   : 4.391   Mean   :17.04   Mean   :11.73   Mean   : 13.36  
     3rd Qu.: 6.000   3rd Qu.:25.00   3rd Qu.:17.00   3rd Qu.: 18.47  
     Max.   :14.000   Max.   :78.00   Max.   :38.00   Max.   :173.89  
                                                                      
     coupon_baskets     avg_basket     discount_per_dollar coupon_basket_share
     Min.   : 0.000   Min.   : 0.000   Min.   :0.0000      Min.   :0.00000    
     1st Qu.: 0.000   1st Qu.: 3.046   1st Qu.:0.0950      1st Qu.:0.00000    
     Median : 0.000   Median : 4.192   Median :0.1647      Median :0.00000    
     Mean   : 0.311   Mean   : 4.735   Mean   :0.1995      Mean   :0.01786    
     3rd Qu.: 0.000   3rd Qu.: 5.733   3rd Qu.:0.2585      3rd Qu.:0.00000    
     Max.   :11.000   Max.   :64.000   Max.   :1.3800      Max.   :1.00000    
                                       NAs    :3                              
        retained     
     Min.   :0.0000  
     1st Qu.:1.0000  
     Median :1.0000  
     Mean   :0.8574  
     3rd Qu.:1.0000  
     Max.   :1.0000  
                     

``` r
customers <- customers |> filter(monetary > 0)
nrow(customers)
```

    [1] 2325

``` r
behavior_vars <- c("recency", "frequency", "monetary", "avg_basket",
                   "n_products", "n_categories", "weeks_active",
                   "discount_per_dollar")

customers |>
  select(all_of(behavior_vars)) |>
  pivot_longer(everything()) |>
  ggplot(aes(value)) +
  geom_histogram(bins = 40) +
  facet_wrap(~ name, scales = "free")
```

![](customer_segmentation_files/figure-commonmark/unnamed-chunk-5-1.png)

``` r
round(cor(customers[behavior_vars]), 2)
```

                        recency frequency monetary avg_basket n_products
    recency                1.00     -0.44    -0.40      -0.08      -0.44
    frequency             -0.44      1.00     0.87       0.06       0.94
    monetary              -0.40      0.87     1.00       0.34       0.91
    avg_basket            -0.08      0.06     0.34       1.00       0.16
    n_products            -0.44      0.94     0.91       0.16       1.00
    n_categories          -0.47      0.92     0.90       0.17       0.98
    weeks_active          -0.52      0.95     0.86       0.08       0.93
    discount_per_dollar    0.02     -0.04    -0.11      -0.20      -0.03
                        n_categories weeks_active discount_per_dollar
    recency                    -0.47        -0.52                0.02
    frequency                   0.92         0.95               -0.04
    monetary                    0.90         0.86               -0.11
    avg_basket                  0.17         0.08               -0.20
    n_products                  0.98         0.93               -0.03
    n_categories                1.00         0.94               -0.04
    weeks_active                0.94         1.00               -0.04
    discount_per_dollar        -0.04        -0.04                1.00

## PCA

I summarized eight behavior variables for each household: recency,
frequency, monetary value, average basket, number of distinct products,
number of categories, weeks active, and discount per dollar. All except
discount per dollar were log-transformed (`log1p`) because of skew, and
all were standardized before PCA. The first four components explain
67.5%, 15.2%, 9.5%, and 6.7% of the variance (about 99% together).
Without the log transform, PC1 explained 62.2%.

- **PC1 (overall engagement):** frequency, monetary, products,
  categories, and weeks active all load at about +0.42, and recency at
  -0.30. A high score means shops often, spends more, buys broadly, and
  has shopped recently.
- **PC2 and PC3 (basket size vs. discount use):** PC2 contrasts discount
  per dollar (+0.72) with average basket (-0.64). PC3 loads both with
  the same sign (about -0.64 and -0.69). Those two variables are nearly
  uncorrelated, so I read PC2 and PC3 together as describing basket size
  and discount behavior.
- **PC4 (recency):** recency loads at +0.91 and everything else is
  small.

I kept four components. The Kaiser rule would keep two and 90% of
variance needs three, but PC4 isolates recency, which I wanted as its
own RFM dimension. Mean PC1 scores differ strongly between households
that returned (+0.38) and those that did not (-2.32), while PC2 to PC4
differ little. Component signs are arbitrary.

``` r
log_vars <- setdiff(behavior_vars, "discount_per_dollar")

pca_data_raw <- customers |> select(all_of(behavior_vars))
pca_data_log <- pca_data_raw |> mutate(across(all_of(log_vars), log1p))

pca_raw <- prcomp(pca_data_raw, scale. = TRUE)
pca_log <- prcomp(pca_data_log, scale. = TRUE)

# proportion and cumulative proportion of variance
round(summary(pca_raw)$importance[2:3, ], 3)
```

                             PC1   PC2   PC3   PC4   PC5   PC6   PC7   PC8
    Proportion of Variance 0.622 0.151 0.102 0.093 0.013 0.011 0.006 0.002
    Cumulative Proportion  0.622 0.774 0.875 0.968 0.981 0.992 0.998 1.000

``` r
round(summary(pca_log)$importance[2:3, ], 3)
```

                             PC1   PC2   PC3   PC4   PC5   PC6   PC7 PC8
    Proportion of Variance 0.675 0.152 0.095 0.067 0.007 0.002 0.001   0
    Cumulative Proportion  0.675 0.827 0.923 0.990 0.997 0.999 1.000   1

``` r
# loadings on the first three components (log version)
round(pca_log$rotation[, 1:3], 2)
```

                          PC1   PC2   PC3
    recency             -0.30 -0.12 -0.25
    frequency            0.42  0.13  0.11
    monetary             0.42 -0.15 -0.17
    avg_basket           0.17 -0.64 -0.64
    n_products           0.42  0.07 -0.01
    n_categories         0.42  0.06 -0.01
    weeks_active         0.42  0.12  0.10
    discount_per_dollar -0.04  0.72 -0.69

``` r
factoextra::fviz_eig(pca_log, addlabels = TRUE)
```

![](customer_segmentation_files/figure-commonmark/unnamed-chunk-6-1.png)

``` r
round(pca_log$rotation[, 4], 2)
```

                recency           frequency            monetary          avg_basket 
                   0.91                0.17                0.07               -0.21 
             n_products        n_categories        weeks_active discount_per_dollar 
                   0.16                0.17                0.16               -0.11 

``` r
pc_scores <- as_tibble(pca_log$x[, 1:4]) |>
  bind_cols(customers |> select(household_id, retained))

pc_scores |>
  group_by(retained) |>
  summarise(across(PC1:PC4, mean))
```

    # A tibble: 2 × 5
      retained    PC1     PC2     PC3     PC4
         <int>  <dbl>   <dbl>   <dbl>   <dbl>
    1        0 -2.32  -0.159  -0.142   0.112 
    2        1  0.382  0.0263  0.0235 -0.0185

``` r
factoextra::fviz_pca_var(pca_log, axes = c(1, 2), repel = TRUE)
```

![](customer_segmentation_files/figure-commonmark/unnamed-chunk-7-1.png)

## k-means and the choice of k

I ran k-means on the four PC scores for k = 2 to 6 (25 random starts
each). The elbow curve declines smoothly with no sharp bend. Average
silhouette is 0.40 at k=2, about 0.29 at k=3 and k=4, and about 0.23 at
k=5 and k=6. Values this low indicate weak cluster structure: the
households form a continuum of engagement, and k-means cuts it into
tiers. The k=2 solution is statistically best but splits households only
into more and less engaged halves, which gives little to act on. At k=4
the extra cluster splits the lapsing group by discount use (162
households, return rate 66.7%, versus 399 at 63.4%), a difference within
sampling noise, and the 7% cluster is too small for reliable per-segment
evaluation. I chose k=3. Both k=3 and k=4 reproduced exactly across 10
reseeded runs (adjusted Rand index of 1), which shows the algorithm is
stable but not that the groups are well separated.

``` r
set.seed(167)
n_pc <- 4   

km_input <- pca_log$x[, 1:n_pc]

k_range <- 2:6
km_fits <- map(k_range, ~ kmeans(km_input, centers = .x, nstart = 25))

km_summary <- tibble(
  k = k_range,
  tot_withinss = map_dbl(km_fits, "tot.withinss"),
  avg_sil = map2_dbl(km_fits, k_range, \(fit, k) {
    mean(cluster::silhouette(fit$cluster, dist(km_input))[, 3])
  }),
  smallest_pct = map_dbl(km_fits, \(fit) min(fit$size) / sum(fit$size) * 100)
)

km_summary |> mutate(across(where(is.numeric), \(x) round(x, 2)))
```

    # A tibble: 5 × 4
          k tot_withinss avg_sil smallest_pct
      <dbl>        <dbl>   <dbl>        <dbl>
    1     2        9697.    0.4         41.2 
    2     3        7684.    0.29        21.6 
    3     4        6617.    0.29         6.97
    4     5        5897.    0.23         6.45
    5     6        5317.    0.23         5.03

``` r
km_summary |>
  pivot_longer(c(tot_withinss, avg_sil), names_to = "metric", values_to = "value") |>
  ggplot(aes(k, value)) +
  geom_line() + geom_point() +
  facet_wrap(~ metric, scales = "free_y",
             labeller = as_labeller(c(tot_withinss = "Total within-cluster SS (elbow)",
                                      avg_sil = "Average silhouette"))) +
  labs(x = "Number of clusters k", y = NULL)
```

![](customer_segmentation_files/figure-commonmark/unnamed-chunk-9-1.png)

``` r
profile_k <- function(k) {
  fit <- km_fits[[which(k_range == k)]]
  customers |>
    mutate(cluster = fit$cluster) |>
    group_by(cluster) |>
    summarise(
      n = n(), pct = round(n() / nrow(customers) * 100, 1),
      med_recency = median(recency), med_frequency = median(frequency),
      med_monetary = round(median(monetary)),
      med_avg_basket = round(median(avg_basket), 1),
      med_disc = round(median(discount_per_dollar, na.rm = TRUE), 2),
      return_rate = round(mean(retained), 3)
    )
}
profile_k(3)
```

    # A tibble: 3 × 9
      cluster     n   pct med_recency med_frequency med_monetary med_avg_basket
        <int> <int> <dbl>       <dbl>         <dbl>        <dbl>          <dbl>
    1       1   924  39.7           6            24          123            4.9
    2       2   900  38.7          24             8           34            4.1
    3       3   501  21.5          80             2            7            3  
    # ℹ 2 more variables: med_disc <dbl>, return_rate <dbl>

``` r
profile_k(4)
```

    # A tibble: 4 × 9
      cluster     n   pct med_recency med_frequency med_monetary med_avg_basket
        <int> <int> <dbl>       <dbl>         <dbl>        <dbl>          <dbl>
    1       1   906  39             6            24          124            5  
    2       2   162   7            68             3            7            2.3
    3       3   399  17.2          79             2            8            3.5
    4       4   858  36.9          23             9           36            4  
    # ℹ 2 more variables: med_disc <dbl>, return_rate <dbl>

``` r
# stability: compare the original fit with fresh fits from other seeds
ari <- function(a, b) {
  tab <- table(a, b); n <- sum(tab)
  c2 <- function(x) x * (x - 1) / 2
  sum_ij <- sum(c2(tab)); sum_a <- sum(c2(rowSums(tab))); sum_b <- sum(c2(colSums(tab)))
  expected <- sum_a * sum_b / c2(n)
  (sum_ij - expected) / (0.5 * (sum_a + sum_b) - expected)
}
stab <- function(k, reps = 10) {
  base <- km_fits[[which(k_range == k)]]$cluster
  map_dbl(1:reps, \(i) {
    set.seed(1000 + i)
    ari(base, kmeans(km_input, k, nstart = 25)$cluster)
  })
}
round(summary(stab(3)), 3)
```

       Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
          1       1       1       1       1       1 

``` r
round(summary(stab(4)), 3)
```

       Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
          1       1       1       1       1       1 

## From clusters to segments

A cluster is a statistical grouping, and cluster numbers are arbitrary.
A segment is a named group with a business interpretation. The three
clusters differ almost entirely on PC1, so the segments are best
understood as engagement tiers: Loyal Regulars, Occasional Shoppers, and
Lapsing Light Shoppers.

``` r
k_final <- 3   

customers <- customers |>
  mutate(cluster = km_fits[[which(k_range == k_final)]]$cluster)

as_tibble(pca_log$x[, 1:4]) |>
  mutate(cluster = customers$cluster) |>
  group_by(cluster) |>
  summarise(across(PC1:PC4, \(x) round(mean(x), 2)))
```

    # A tibble: 3 × 5
      cluster   PC1   PC2   PC3   PC4
        <int> <dbl> <dbl> <dbl> <dbl>
    1       1  2.25  0.07  0.04  0   
    2       2 -0.4  -0.09 -0.05  0.05
    3       3 -3.43  0.04  0.02 -0.08

``` r
as_tibble(pca_log$x[, 1:2]) |>
  mutate(cluster = factor(customers$cluster)) |>
  ggplot(aes(PC1, PC2, color = cluster)) +
  geom_point(alpha = 0.5)
```

![](customer_segmentation_files/figure-commonmark/unnamed-chunk-11-1.png)

``` r
cluster_order <- tibble(cluster = customers$cluster, PC1 = pca_log$x[, 1]) |>
  group_by(cluster) |>
  summarise(m = mean(PC1)) |>
  arrange(desc(m)) |>
  pull(cluster)

segment_names <- c("Loyal Regulars", "Occasional Shoppers", "Lapsing Light Shoppers")

customers <- customers |>
  mutate(segment = factor(segment_names[match(cluster, cluster_order)],
                          levels = segment_names))

segment_table <- customers |>
  bind_cols(as_tibble(pca_log$x[, 1:4])) |>
  group_by(segment) |>
  summarise(
    n = n(),
    pct = round(n() / nrow(customers) * 100, 1),
    across(c(recency, frequency, monetary),
           list(med = median, mean = mean), .names = "{.col}_{.fn}"),
    across(PC1:PC4, \(x) round(mean(x), 2)),
    return_rate = round(mean(retained), 3)
  ) |>
  mutate(across(c(recency_mean, frequency_mean, monetary_mean), \(x) round(x, 1)))

print(segment_table, width = Inf)
```

    # A tibble: 3 × 14
      segment                    n   pct recency_med recency_mean frequency_med
      <fct>                  <int> <dbl>       <dbl>        <dbl>         <dbl>
    1 Loyal Regulars           924  39.7           6          9.9            24
    2 Occasional Shoppers      900  38.7          24         36               8
    3 Lapsing Light Shoppers   501  21.5          80         96.4             2
      frequency_mean monetary_med monetary_mean   PC1   PC2   PC3   PC4 return_rate
               <dbl>        <dbl>         <dbl> <dbl> <dbl> <dbl> <dbl>       <dbl>
    1           28.1       123.           144.   2.25  0.07  0.04  0          0.988
    2            9.1        34.4           39.1 -0.4  -0.09 -0.05  0.05       0.852
    3            2.4         6.99           8.1 -3.43  0.04  0.02 -0.08       0.631

``` r
actions <- c(
  "Loyal Regulars"         = "Low-cost loyalty rewards; no broad discounts",
  "Occasional Shoppers"    = "Targeted offers to raise visit frequency and basket size",
  "Lapsing Light Shoppers" = "Reactivation offers, run as a test before scaling"
)
needs <- c(
  "Loyal Regulars"         = "Recognition and convenience; keep the habit going",
  "Occasional Shoppers"    = "A reason to visit more often and fill the basket",
  "Lapsing Light Shoppers" = "A reason to come back; some may already be gone"
)

segment_profile <- segment_table |>
  left_join(
    tibble(segment = factor(segment_names, levels = segment_names),
           cluster_number = cluster_order),
    by = "segment") |>
  mutate(
    evidence = paste0("Median ", recency_med, " days since last purchase, ",
                      frequency_med, " baskets, $", round(monetary_med),
                      " spend; ", round(return_rate * 100, 1), "% returned"),
    needs = needs[as.character(segment)],
    marketing_action = actions[as.character(segment)]
  ) |>
  select(cluster_number, segment, n, pct,
         recency_med, recency_mean, frequency_med, frequency_mean,
         monetary_med, monetary_mean, PC1:PC4, return_rate,
         evidence, needs, marketing_action)

knitr::kable(segment_profile |>
               mutate(across(c(monetary_med, monetary_mean), \(x) round(x, 1))))
```

| cluster_number | segment | n | pct | recency_med | recency_mean | frequency_med | frequency_mean | monetary_med | monetary_mean | PC1 | PC2 | PC3 | PC4 | return_rate | evidence | needs | marketing_action |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|:---|:---|
| 1 | Loyal Regulars | 924 | 39.7 | 6 | 9.9 | 24 | 28.1 | 122.6 | 144.3 | 2.25 | 0.07 | 0.04 | 0.00 | 0.988 | Median 6 days since last purchase, 24 baskets, \$123 spend; 98.8% returned | Recognition and convenience; keep the habit going | Low-cost loyalty rewards; no broad discounts |
| 2 | Occasional Shoppers | 900 | 38.7 | 24 | 36.0 | 8 | 9.1 | 34.4 | 39.1 | -0.40 | -0.09 | -0.05 | 0.05 | 0.852 | Median 24 days since last purchase, 8 baskets, \$34 spend; 85.2% returned | A reason to visit more often and fill the basket | Targeted offers to raise visit frequency and basket size |
| 3 | Lapsing Light Shoppers | 501 | 21.5 | 80 | 96.4 | 2 | 2.4 | 7.0 | 8.1 | -3.43 | 0.04 | 0.02 | -0.08 | 0.631 | Median 80 days since last purchase, 2 baskets, \$7 spend; 63.1% returned | A reason to come back; some may already be gone | Reactivation offers, run as a test before scaling |

### Product mix

``` r
top_depts <- feature_tx |>
  filter(!is.na(department)) |>
  group_by(department) |>
  summarise(spend = sum(sales_value)) |>
  arrange(desc(spend)) |>
  slice_head(n = 5) |>
  pull(department)
top_depts
```

    [1] "GROCERY" "DRUG GM" "FUEL"    "PRODUCE" "MEAT"   

``` r
dept_share <- feature_tx |>
  filter(department %in% top_depts) |>
  group_by(household_id, department) |>
  summarise(spend = sum(sales_value), .groups = "drop") |>
  pivot_wider(names_from = department, values_from = spend, values_fill = 0)

customers |>
  select(household_id, monetary, segment) |>
  left_join(dept_share, by = "household_id") |>
  mutate(across(all_of(top_depts), \(x) replace_na(x, 0) / monetary)) |>
  group_by(segment) |>
  summarise(across(all_of(top_depts), \(x) round(mean(x), 3)))
```

    # A tibble: 3 × 6
      segment                GROCERY `DRUG GM`  FUEL PRODUCE  MEAT
      <fct>                    <dbl>     <dbl> <dbl>   <dbl> <dbl>
    1 Loyal Regulars           0.517     0.121 0.064   0.077 0.067
    2 Occasional Shoppers      0.558     0.113 0.038   0.074 0.063
    3 Lapsing Light Shoppers   0.585     0.13  0.018   0.097 0.032

The five largest departments by spend (grocery, drug general
merchandise, fuel, produce, and meat) cover about 85% of spend in each
segment. Shares differ modestly. Fuel falls from 6.4% (Loyal Regulars)
to 3.8% (Occasional) to 1.8% (Lapsing), meat is about 6 to 7% for the
two active segments but 3.2% for Lapsing, and grocery rises slightly as
engagement falls (51.7%, 55.8%, 58.5%). Drug general merchandise is
nearly flat. Lapsing households look more like small top-up shoppers,
but that is a hypothesis from average shares, not a tested result. The
department shares were used to profile the segments after clustering,
not as inputs to the PCA or k-means.

### Demographics

``` r
names(demographics)
```

    [1] "household_id"   "age"            "income"         "home_ownership"
    [5] "marital_status" "household_size" "household_comp" "kids_count"    

``` r
customers |>
  mutate(has_demo = household_id %in% demographics$household_id) |>
  group_by(segment) |>
  summarise(n = n(), with_demo = sum(has_demo),
            pct_with_demo = round(mean(has_demo) * 100, 1))
```

    # A tibble: 3 × 4
      segment                    n with_demo pct_with_demo
      <fct>                  <int>     <int>         <dbl>
    1 Loyal Regulars           924       597          64.6
    2 Occasional Shoppers      900       190          21.1
    3 Lapsing Light Shoppers   501        14           2.8

Demographic variables are available for only 801 of 2,325 households
(34%), and coverage falls with engagement: 64.6% of Loyal Regulars,
21.1% of Occasional Shoppers, and 2.8% (14 households) of Lapsing Light
Shoppers. Because missing demographics are tied to engagement, I
excluded them from the clustering and the model and did not compare
segments on them.

## Logistic regression for return

I split households 80/20, stratified on `retained`: 1,859 training
households (263 non-returners) and 466 test households (66
non-returners). The model predicts return from log recency, log
frequency, log average basket, and discount per dollar. I left out
monetary value, products, categories, and weeks active because they move
almost together with frequency, so including them would create
multicollinearity.

**Coefficients.** Frequency (+1.15, p \< 0.001) and recency (-0.41, p \<
0.001) are significant: households that shop more often and more
recently are more likely to return. Doubling frequency multiplies the
odds of returning by roughly 2.2, and doubling days since last purchase
by roughly 0.75 (approximate, because of the log(1 + x) transform).
Basket size (p = 0.19) and discount per dollar (p = 0.41) are not
significant once the others are included. These are associations, not
causal effects. McFadden pseudo-R² is about 0.24.

``` r
set.seed(167)

model_data <- customers |>
  mutate(log_recency = log1p(recency),
         log_frequency = log1p(frequency),
         log_avg_basket = log1p(avg_basket))

split <- initial_split(model_data, prop = 0.8, strata = retained)
train <- training(split)
test  <- testing(split)

count(train, retained); count(test, retained)
```

    # A tibble: 2 × 2
      retained     n
         <int> <int>
    1        0   263
    2        1  1596

    # A tibble: 2 × 2
      retained     n
         <int> <int>
    1        0    66
    2        1   400

``` r
fit1 <- glm(retained ~ log_recency + log_frequency + log_avg_basket +
              discount_per_dollar,
            data = train, family = binomial)
summary(fit1)
```


    Call:
    glm(formula = retained ~ log_recency + log_frequency + log_avg_basket + 
        discount_per_dollar, family = binomial, data = train)

    Coefficients:
                        Estimate Std. Error z value Pr(>|z|)    
    (Intercept)          1.25543    0.51376   2.444   0.0145 *  
    log_recency         -0.41186    0.07597  -5.421 5.92e-08 ***
    log_frequency        1.15220    0.11941   9.649  < 2e-16 ***
    log_avg_basket      -0.20915    0.15874  -1.318   0.1877    
    discount_per_dollar -0.28675    0.34973  -0.820   0.4123    
    ---
    Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1

    (Dispersion parameter for binomial family taken to be 1)

        Null deviance: 1515.6  on 1858  degrees of freedom
    Residual deviance: 1151.0  on 1854  degrees of freedom
    AIC: 1161

    Number of Fisher Scoring iterations: 6

**Test-set performance at a 0.5 cutoff.** Of 466 test households, 388
returners were correctly identified and 12 were missed, while only 11 of
66 non-returners were caught (55 were wrongly predicted to return).
Sensitivity is 0.970, specificity 0.167, precision 0.876, and accuracy
0.856. Accuracy is no better than always predicting “returned” (0.858),
because 86% of households return, so it is a misleading summary here.
ROC-AUC is 0.80, so the model ranks households well even though the 0.5
cutoff is poorly suited to the class imbalance.

``` r
test_pred <- test |>
  mutate(
    p_hat = predict(fit1, newdata = test, type = "response"),
    truth = factor(retained, levels = c(1, 0),
                   labels = c("returned", "not_returned")),
    pred_class = factor(if_else(p_hat >= 0.5, "returned", "not_returned"),
                        levels = c("returned", "not_returned"))
  )

conf_mat(test_pred, truth, pred_class)
```

                  Truth
    Prediction     returned not_returned
      returned          388           55
      not_returned       12           11

``` r
metric_set(sens, spec, precision, accuracy)(
  test_pred, truth = truth, estimate = pred_class)
```

    # A tibble: 4 × 3
      .metric   .estimator .estimate
      <chr>     <chr>          <dbl>
    1 sens      binary         0.97 
    2 spec      binary         0.167
    3 precision binary         0.876
    4 accuracy  binary         0.856

``` r
roc_auc(test_pred, truth, p_hat)
```

    # A tibble: 1 × 3
      .metric .estimator .estimate
      <chr>   <chr>          <dbl>
    1 roc_auc binary         0.800

``` r
mean(test_pred$truth == "returned")   # accuracy if you always predict "returned"
```

    [1] 0.8583691

**Cutoff.** Raising the cutoff flags more households as at risk and
catches more non-returners, at the cost of precision. At 0.85, about 156
test households are flagged, about 70% of the 66 non-returners are
caught, and roughly 29% of flags are correct, against a base non-return
rate of 14%. The right cutoff depends on the cost of an offer relative
to the value of keeping a household, which this data cannot tell us. The
cutoff sweep was run on the test set, so metrics at a cutoff chosen from
it are somewhat optimistic.

``` r
thresholds <- seq(0.5, 0.95, by = 0.05)

map_dfr(thresholds, \(t) {
  pred <- factor(if_else(test_pred$p_hat >= t, "returned", "not_returned"),
                 levels = c("returned", "not_returned"))
  tibble(
    cutoff = t,
    flagged_at_risk = sum(pred == "not_returned"),
    sens_returned = sens_vec(test_pred$truth, pred),
    spec_not_returned = spec_vec(test_pred$truth, pred),
    precision_at_risk = precision_vec(test_pred$truth, pred,
                                      event_level = "second"),
    accuracy = accuracy_vec(test_pred$truth, pred)
  )
}) |>
  mutate(across(where(is.double), \(x) round(x, 3)))
```

    # A tibble: 10 × 6
       cutoff flagged_at_risk sens_returned spec_not_returned precision_at_risk
        <dbl>           <int>         <dbl>             <dbl>             <dbl>
     1   0.5               23         0.97              0.167             0.478
     2   0.55              32         0.955             0.212             0.438
     3   0.6               41         0.945             0.288             0.463
     4   0.65              57         0.917             0.364             0.421
     5   0.7               80         0.873             0.439             0.362
     6   0.75             102         0.83              0.515             0.333
     7   0.8              130         0.767             0.561             0.285
     8   0.85             156         0.725             0.697             0.295
     9   0.9              204         0.627             0.833             0.27 
    10   0.95             291         0.432             0.97              0.22 
    # ℹ 1 more variable: accuracy <dbl>

``` r
roc_curve(test_pred, truth, p_hat) |> autoplot()
```

![](customer_segmentation_files/figure-commonmark/unnamed-chunk-18-1.png)

**Calibration and performance by segment.** Predicted probabilities
track observed return rates within about 8 points across five bins of
roughly 93 households each. The gaps are within sampling noise, so I see
no clear miscalibration. Within each segment, mean predicted and
observed return rates agree within about 5 points. Per-segment AUCs are
0.68 (Loyal Regulars, based on only 2 non-returners and therefore not
meaningful), 0.62 (Occasional Shoppers), and 0.67 (Lapsing Light
Shoppers), each uncertain by roughly 0.1. They are lower than the
overall AUC, probably because segments are engagement tiers and less
spread remains within each one (an untested interpretation).

``` r
calib <- test_pred |>
  mutate(bin = ntile(p_hat, 5)) |>
  group_by(bin) |>
  summarise(n = n(), mean_pred = mean(p_hat), observed = mean(retained))
calib
```

    # A tibble: 5 × 4
        bin     n mean_pred observed
      <int> <int>     <dbl>    <dbl>
    1     1    94     0.590    0.670
    2     2    93     0.821    0.763
    3     3    93     0.918    0.882
    4     4    93     0.962    0.989
    5     5    93     0.987    0.989

``` r
ggplot(calib, aes(mean_pred, observed)) +
  geom_abline(linetype = "dashed") +
  geom_point(size = 3) + geom_line() +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  labs(x = "Mean predicted return probability", y = "Observed return rate")
```

![](customer_segmentation_files/figure-commonmark/unnamed-chunk-19-1.png)

``` r
test_pred |>
  group_by(segment) |>
  summarise(n = n(), non_returners = sum(retained == 0),
            observed = round(mean(retained), 3),
            mean_pred = round(mean(p_hat), 3))
```

    # A tibble: 3 × 5
      segment                    n non_returners observed mean_pred
      <fct>                  <int>         <int>    <dbl>     <dbl>
    1 Loyal Regulars           178             2    0.989     0.973
    2 Occasional Shoppers      181            30    0.834     0.869
    3 Lapsing Light Shoppers   107            34    0.682     0.634

``` r
test_pred |> group_by(segment) |> roc_auc(truth, p_hat)
```

    # A tibble: 3 × 4
      segment                .metric .estimator .estimate
      <fct>                  <chr>   <chr>          <dbl>
    1 Loyal Regulars         roc_auc binary         0.682
    2 Occasional Shoppers    roc_auc binary         0.622
    3 Lapsing Light Shoppers roc_auc binary         0.674

**PCA scores, clusters, and multicollinearity.** I compared the baseline
model with models using PC1 to PC4 only, baseline plus segment, and
baseline plus PC scores. Test AUC was 0.798 to 0.800 for all of them, so
adding PCs or clusters did not improve held-out discrimination. Baseline
VIFs are at most 1.7. Adding segment pushes the VIFs for frequency and
the Lapsing segment to 5.9 and 7.4. Adding PC scores on top of the
variables they summarize produces VIFs from about 590 to about 2
million, essentially perfect collinearity. I use the baseline model.

``` r
model_data2 <- model_data |> bind_cols(as_tibble(pca_log$x[, 1:4]))
train2 <- model_data2 |> slice(split$in_id)
test2  <- model_data2 |> slice(-split$in_id)

base_f <- retained ~ log_recency + log_frequency + log_avg_basket + discount_per_dollar
fits <- list(
  A_baseline         = glm(base_f, data = train2, family = binomial),
  B_pcs_only         = glm(retained ~ PC1 + PC2 + PC3 + PC4, data = train2, family = binomial),
  C_baseline_segment = glm(update(base_f, . ~ . + segment), data = train2, family = binomial),
  D_baseline_pcs     = glm(update(base_f, . ~ . + PC1 + PC2 + PC3 + PC4), data = train2, family = binomial)
)

imap_dfr(fits, \(f, nm) {
  p <- predict(f, newdata = test2, type = "response")
  tibble(model = nm, AIC = round(AIC(f), 1),
         test_auc = round(roc_auc_vec(factor(test2$retained, levels = c(1, 0)), p), 3))
})
```

    # A tibble: 4 × 3
      model                AIC test_auc
      <chr>              <dbl>    <dbl>
    1 A_baseline         1161     0.8  
    2 B_pcs_only         1161.    0.798
    3 C_baseline_segment 1153.    0.8  
    4 D_baseline_pcs     1163.    0.8  

``` r
vif_manual <- function(fit) {
  X <- model.matrix(fit)[, -1, drop = FALSE]
  tibble(term = colnames(X),
         VIF = round(map_dbl(seq_len(ncol(X)),
                 \(j) 1 / (1 - summary(lm(X[, j] ~ X[, -j, drop = FALSE]))$r.squared)), 1))
}
map(fits[c("A_baseline", "C_baseline_segment", "D_baseline_pcs")], vif_manual)
```

    $A_baseline
    # A tibble: 4 × 2
      term                  VIF
      <chr>               <dbl>
    1 log_recency           1.7
    2 log_frequency         1.7
    3 log_avg_basket        1.1
    4 discount_per_dollar   1.1

    $C_baseline_segment
    # A tibble: 6 × 2
      term                            VIF
      <chr>                         <dbl>
    1 log_recency                     1.7
    2 log_frequency                   5.9
    3 log_avg_basket                  1.3
    4 discount_per_dollar             1.1
    5 segmentOccasional Shoppers      3.2
    6 segmentLapsing Light Shoppers   7.4

    $D_baseline_pcs
    # A tibble: 8 × 2
      term                     VIF
      <chr>                  <dbl>
    1 log_recency         1744515.
    2 log_frequency           589.
    3 log_avg_basket         9543.
    4 discount_per_dollar 1970017.
    5 PC1                  657272.
    6 PC2                 1497239.
    7 PC3                  361742.
    8 PC4                 1001049.

## Marketing allocation

``` r
customers_scored <- model_data2 |>
  mutate(p_hat = predict(fits$A_baseline, newdata = model_data2, type = "response"))

budget_inputs <- customers_scored |>
  group_by(segment) |>
  summarise(
    customers = n(),
    predicted_return = round(mean(p_hat), 3),
    observed_return = round(mean(retained), 3),
    mean_spend = round(mean(monetary), 1),
    total_spend = round(sum(monetary)),
    expected_nonreturners = round(sum(1 - p_hat)),
    spend_at_risk = round(sum((1 - p_hat) * monetary))
  ) |>
  mutate(spend_share_pct = round(total_spend / sum(total_spend) * 100, 1),
         at_risk_share_pct = round(spend_at_risk / sum(spend_at_risk) * 100, 1))

print(budget_inputs, width = Inf)
```

    # A tibble: 3 × 10
      segment                customers predicted_return observed_return mean_spend
      <fct>                      <int>            <dbl>           <dbl>      <dbl>
    1 Loyal Regulars               924            0.974           0.988      144. 
    2 Occasional Shoppers          900            0.878           0.852       39.1
    3 Lapsing Light Shoppers       501            0.608           0.631        8.1
      total_spend expected_nonreturners spend_at_risk spend_share_pct
            <dbl>                 <dbl>         <dbl>           <dbl>
    1      133290                    24          2963            77.2
    2       35227                   110          3970            20.4
    3        4080                   197          1487             2.4
      at_risk_share_pct
                  <dbl>
    1              35.2
    2              47.1
    3              17.7

``` r
alloc_pct <- c("Loyal Regulars" = 20,
               "Occasional Shoppers" = 65,
               "Lapsing Light Shoppers" = 15)

budget_table <- budget_inputs |>
  mutate(
    allocation = 1e6 * alloc_pct[as.character(segment)] / 100,
    percent_of_budget = alloc_pct[as.character(segment)],
    dollars_per_customer = round(allocation / customers)
  ) |>
  select(segment, customers, predicted_return, spend_share_pct,
         at_risk_share_pct, allocation, percent_of_budget, dollars_per_customer)

print(budget_table, width = Inf)
```

    # A tibble: 3 × 8
      segment                customers predicted_return spend_share_pct
      <fct>                      <int>            <dbl>           <dbl>
    1 Loyal Regulars               924            0.974            77.2
    2 Occasional Shoppers          900            0.878            20.4
    3 Lapsing Light Shoppers       501            0.608             2.4
      at_risk_share_pct allocation percent_of_budget dollars_per_customer
                  <dbl>      <dbl>             <dbl>                <dbl>
    1              35.2     200000                20                  216
    2              47.1     650000                65                  722
    3              17.7     150000                15                  299

``` r
justification <- c(
  "Loyal Regulars"         = "Return rate is already near 99%, so incremental lift should be small; some spend protects 77% of total spend.",
  "Occasional Shoppers"    = "Largest share of spend at risk, still active, and assumed to be the most responsive group.",
  "Lapsing Light Shoppers" = "Most expected non-returners but lowest value per household; funded as a test of whether reactivation works."
)

final_budget <- budget_table |>
  mutate(
    seg = as.character(segment),
    `Predicted return rate` = predicted_return,
    `Value measure` = paste0(at_risk_share_pct, "% of spend at risk; ",
                             spend_share_pct, "% of total spend"),
    `Marketing action` = actions[seg],
    Allocation = scales::dollar(allocation),
    `Percent of budget` = paste0(percent_of_budget, "%"),
    Justification = justification[seg]
  ) |>
  select(Segment = segment, Customers = customers, `Predicted return rate`,
         `Value measure`, `Marketing action`, Allocation,
         `Percent of budget`, Justification)

knitr::kable(final_budget)
```

| Segment | Customers | Predicted return rate | Value measure | Marketing action | Allocation | Percent of budget | Justification |
|:---|---:|---:|:---|:---|:---|:---|:---|
| Loyal Regulars | 924 | 0.974 | 35.2% of spend at risk; 77.2% of total spend | Low-cost loyalty rewards; no broad discounts | \$200,000 | 20% | Return rate is already near 99%, so incremental lift should be small; some spend protects 77% of total spend. |
| Occasional Shoppers | 900 | 0.878 | 47.1% of spend at risk; 20.4% of total spend | Targeted offers to raise visit frequency and basket size | \$650,000 | 65% | Largest share of spend at risk, still active, and assumed to be the most responsive group. |
| Lapsing Light Shoppers | 501 | 0.608 | 17.7% of spend at risk; 2.4% of total spend | Reactivation offers, run as a test before scaling | \$150,000 | 15% | Most expected non-returners but lowest value per household; funded as a test of whether reactivation works. |

I allocated \$200k (20%) to Loyal Regulars, \$650k (65%) to Occasional
Shoppers, and \$150k (15%) to Lapsing Light Shoppers, which comes to
about \$216, \$722, and \$299 per household. Absolute dollars are only a
rough guide because the transaction sample is partial, so the
percentages are what I would defend. The allocation starts from each
segment’s share of spend at risk (35%, 47%, and 18%) and adjusts for how
likely a household is to respond.

- **Loyal Regulars** return at about 99%, so most offers would go to
  households that would have shopped anyway. They hold 77% of spend, so
  I fund a modest loyalty program to protect the base.
- **Occasional Shoppers** hold the largest share of at-risk spend and
  are still active, so I assume they are the most responsive. This is an
  assumption the experiment should test.
- **Lapsing Light Shoppers** have the most expected non-returners
  (about 197) but the lowest value per household (about \$7.50 of spend
  at risk per expected non-returner), so I fund reactivation as a test.

The allocation is unequal because segments differ in size, value, risk,
and likely responsiveness. The segment with the highest predicted return
(Loyal Regulars) does not get the most money because those households
would mostly return anyway.

**Success metric.** Incremental return rate and incremental spend per
marketing dollar, measured against a randomized control group in each
segment.

**Testing causality.** Randomly assign households within each segment to
an offer group or a held-out control group (for example 80/20), and
measure return rate and spend over the following quarter. Compare the
groups within each segment, with confidence intervals. The control group
is necessary because the model predicts who will return, not who will
return because of an offer. For Loyal Regulars the non-return rate is
about 1.2% (roughly 11 households), so spend, not return rate, is the
more detectable outcome. Occasional Shoppers (about 15% non-return) and
Lapsing Light Shoppers (about 37%) have enough events to test return
rate.

## Answers to the key questions

1.  **What does PC1 mean?** Overall engagement: frequency, spend,
    products, categories, and weeks active load together at about +0.42,
    and recency loads negatively (-0.30).
2.  **Why k=3?** The elbow was ambiguous and silhouette was tied for k=3
    and k=4 (about 0.29). k=3 gives segments large enough to act on and
    evaluate, while the extra cluster at k=4 splits the lapsing group
    into two with return rates that cannot be told apart (66.7% vs
    63.4%).
3.  **Segments vs. clusters?** A cluster is a statistical grouping with
    an arbitrary number. A segment is a cluster with a name and a
    business interpretation. Here the clusters differ almost entirely on
    PC1, so the segments are engagement tiers.
4.  **Most valuable and highest-growth segments?** Loyal Regulars are
    the most valuable (77% of spend, about \$144 per household).
    Occasional Shoppers have the highest growth potential, because they
    shop 8 times against 24 for loyal households and hold 47% of the
    at-risk spend. The growth claim is a judgment, not a measured
    result.
5.  **Who is most likely to return?** Loyal Regulars: 98.8% observed,
    0.974 predicted by the model.
6.  **Why not spend most on the highest predicted return?** They would
    return anyway, so incremental value per dollar is low.
7.  **Why isn’t equal allocation automatically reasonable?** Segments
    differ in size, value, risk, and likely responsiveness. An equal
    split would send a third of the budget to a segment with 2.4% of
    spend.
8.  **Assumptions:** offers change behavior as assumed, Oct to Dec
    behavior predicts the future, spend is a fair measure of value
    (ignoring margin and offer cost), the partial sample reflects true
    patterns, and a single purchase in the holdout counts as “retained.”
9.  **Additional information needed:** margins and offer costs, past
    promotion response, demographics for all households (coverage is
    only 34% and skewed toward engaged households), the full transaction
    history, and more than one year to separate seasonality.
10. **Experiment for causality:** randomize households within each
    segment into offer and control groups and compare return rate and
    spend the following quarter (see the allocation section above).

## Limitations

- `transactions_sample` appears to be a partial, line-level sample of
  transactions, so dollar amounts are understated and some households
  may look like non-returners only because of sampling. Dollar figures
  are best read as relative, not absolute.
- Only 66 households in the test set did not return, so test metrics,
  the cutoff comparison, and per-segment results are noisy.
- The PCA and the clusters were fit on all households, including the
  test households. No outcome was used, so the effect should be mild.
- Demographics were excluded because coverage is low and tied to
  engagement.
- “Retained” means at least one purchase in October to December, which
  is a low bar.
- The segments are engagement tiers cut from a continuum (silhouette
  about 0.29), not naturally separate groups.
- The budget split rests on assumptions about responsiveness that the
  data cannot verify.
