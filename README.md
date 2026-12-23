# AI & ML Laboratory

Programs and datasets for **BE23CS409 – Foundations of Artificial Intelligence and Machine Learning Laboratory**.

## Setup

```
pip install -r requirements.txt
jupyter notebook
```

Then open a notebook from the `notebooks` folder. Each notebook reads its data from `../Datasets`, so keep the two folders side by side. No internet connection is needed to run the programs.

If you already have `pgmpy`, run `pip install --upgrade pgmpy`. Experiment 3 needs version 1.1.2 or later.

## Experiments

| Ex. No. | Experiment | Notebook | Dataset |
|---|---|---|---|
| 1 | Informed search (A*, memory-bounded A*) | `Expt1_InformedSearch.ipynb` | – |
| 2 | Naïve Bayes | `Expt2_NaiveBayes.ipynb` | `spam.csv` |
| 3 | Bayesian Networks | `Expt3_BayesianNetworks.ipynb` | `heart.csv` |
| 4.i | Linear Regression | `Expt4i_LinearRegression.ipynb` | `Salary_Data.csv` |
| 4.ii | Multiple Linear Regression | `Expt4ii_MultipleLinearRegression.ipynb` | `50_Startups.csv` |
| 5.i | Decision Trees | `Expt5i_DecisionTrees.ipynb` | Created in the program |
| 5.ii | Random Forests | `Expt5ii_RandomForests.ipynb` | `boston.csv` |
| 6 | SVM | `Expt6_SVM.ipynb` | `apples_and_oranges.csv` |
| 7 | Ensembling (Averaging, AdaBoost, Gradient Boosting) | `Expt7_EnsembleTechniques.ipynb` | Iris (built into scikit-learn), `boston.csv` |
| 8.i | K-Means Clustering | `Expt8i_KMeansClustering.ipynb` | `customer_purchases.csv` |
| 8.ii | Hierarchical Clustering | `Expt8ii_HierarchicalClustering.ipynb` | `animals.csv` |
| 8.iii | DBSCAN Clustering | `Expt8iii_DBSCANClustering.ipynb` | `customer_purchases.csv` |

`scripts/generate_datasets.py` recreates the datasets. The programs do not need it.
