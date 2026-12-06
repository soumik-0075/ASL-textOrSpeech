# ASL Translator — K-Fold Validation Report

## Configuration
| Parameter | Value |
|-----------|-------|
| K-Folds | 5 |
| SVM Kernel | RBF (C=10, gamma=scale) |
| RF Trees | 200 (max_depth=20) |
| Feature Vector | 63 (21 landmarks × 3 coords) |
| Normalization | Wrist-Centric (Point 0 subtraction + max-dist scaling) |

## Fold-Wise Results

| Fold | SVM Acc (%) | RF Acc (%) | Ensemble Acc (%) | Time (s) |
|------|------------|-----------|-----------------|----------|
| 1 | 99.98 | 99.98 | 99.98 | 20.83 |
| 2 | 99.98 | 99.98 | 99.98 | 21.15 |
| 3 | 99.9 | 99.95 | 99.97 | 20.42 |
| 4 | 99.96 | 99.98 | 99.98 | 20.89 |
| 5 | 99.87 | 99.95 | 99.98 | 20.69 |

## Summary

| Metric | Value |
|--------|-------|
| **Mean SVM Accuracy** | 99.94% |
| **Mean RF Accuracy** | 99.97% |
| **Mean Ensemble Accuracy** | **99.98%** |
| **Total Training Time** | 104.0s |

## Classification Report (All Folds Combined)

```
              precision    recall  f1-score   support

           0       1.00      1.00      1.00      1018
           1       1.00      1.00      1.00      1918
           2       1.00      1.00      1.00      2000
           3       1.00      1.00      1.00      2000
           4       1.00      1.00      1.00      2000
           5       1.00      1.00      1.00      2000
           6       1.00      1.00      1.00      2000
           7       1.00      1.00      1.00      2000
           8       1.00      1.00      1.00      1986
           9       1.00      1.00      1.00      2000
           A       1.00      1.00      1.00       742
           B       1.00      1.00      1.00      2000
           C       1.00      1.00      1.00       652
           D       1.00      1.00      1.00      1996
           E       1.00      1.00      1.00      1332
           F       1.00      1.00      1.00      1996
           G       1.00      1.00      1.00      1772
           H       1.00      1.00      1.00      1982
           I       1.00      1.00      1.00      1962
           J       1.00      1.00      1.00      1870
           K       1.00      1.00      1.00      2000
           L       1.00      1.00      1.00      1978
           M       1.00      1.00      1.00      1720
           N       1.00      1.00      1.00      1092
           O       1.00      1.00      1.00       508
           P       1.00      1.00      1.00      1880
           Q       1.00      1.00      1.00      1152
           R       1.00      1.00      1.00      1996
           S       1.00      1.00      1.00      1364
           T       1.00      0.99      1.00       782
           U       1.00      1.00      1.00      1996
           V       1.00      1.00      1.00      2000
           W       1.00      1.00      1.00      2000
           X       1.00      1.00      1.00      1464
           Y       1.00      1.00      1.00      1748
           Z       1.00      1.00      1.00      1946

    accuracy                           1.00     60852
   macro avg       1.00      1.00      1.00     60852
weighted avg       1.00      1.00      1.00     60852

```

## Confusion Matrix

![Confusion Matrix](confusion_matrix.png)
