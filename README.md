# Spaceship-Titanic
**SPACESHIP TITANIC - Ensemble Clustering + Classification**

**Predict which passengers were transported using ensemble clustering as feature engineering + multiple classifiers + ensemble learning.**

A clear, copy-and-paste-ready README.md for your repository. It documents purpose, setup, pipeline, how to run the code you provided, design decisions, and suggestions for improvement.

**Project overview**

This educational project implements a machine learning pipeline for the **Spaceship Titanic** Kaggle problem. The focus is on:

- building an **ensemble of clustering algorithms** to discover robust passenger groups,
- turning cluster information into features,
- comparing a set of baseline classifiers,
- building Voting and Stacking ensembles,
- making predictions for submission.

The approach demonstrates the value of cluster-informed features for classification tasks where hidden structure in data can help prediction.

**Methodology / Pipeline (step-by-step)**

The script follows these logical steps:

- **Load data** - read train.csv and test.csv.
- **Feature engineering**
  - Extract GroupId from PassengerId and compute GroupSize and IsAlone.
  - Aggregate spending features into TotalSpending.
- **Missing value handling**
  - Fill categorical modes and use medians for numeric features (Age).
  - Assume CryoSleep and VIP are False when missing.
- **Encoding**
  - Convert boolean to integers; label-encode HomePlanet and Destination.
- **Prepare features & labels**
  - Drop PassengerId, Name, Cabin, GroupId from training features.
- **Scale features** using StandardScaler.
- **Train/validation split** (80/20 stratified).
- **Ensemble clustering**: run multiple clustering algorithms (KMeans, DBSCAN, Agglomerative, GMM, Spectral) to create cluster assignments.
- **Co-occurrence matrix (consensus)**: build normalized co-occurrence matrix and apply spectral clustering to it producing consensus labels.
- **Cluster-based features**: cluster membership, ClusterSize, ClusterDist (distance to cluster centroid), one-hot cluster indicators.
- **Train baseline classifiers** (Logistic Regression, Random Forest, Gradient Boosting, SVM) on original features and on cluster-enhanced features; evaluate on validation set.
- **Ensembles (Voting & Stacking)** built from top-performing cluster-enhanced models.
- **Select best model**, retrain as appropriate and prepare test set with cluster features, then predict and save spaceship_predictions.csv.

**Features engineered (detailed)**

The script creates the following features (non-exhaustive list):

- **Group-based features**
  - GroupId - parsed from PassengerId.
  - GroupSize - size of the travel group; computed across train+test for test consistency.
  - IsAlone - binary indicator for solo travelers.
- **Spending features**
  - Raw: RoomService, FoodCourt, ShoppingMall, Spa, VRDeck (missing filled as 0).
  - TotalSpending - sum of the five above.
- **Missing value strategy**
  - HomePlanet, Destination filled with mode (train mode used for test).
  - CryoSleep, VIP filled with False.
  - Age filled with median.
- **Cluster-derived features**
  - ClusterLabel (consensus label).
  - ClusterSize - number of passengers in same consensus cluster.
  - ClusterDist - Euclidean distance from the sample to the cluster centroid.
  - C_0..C_4 - one-hot encoding for clusters.

These cluster features are appended to the scaled numeric features and used by classifiers.

**Ensemble clustering (how & why)**

**Why:** different clustering algorithms capture different structures (density vs centroid vs hierarchical vs spectral). Their consensus reduces method-specific noise.

**How in the script:**

- Run multiple clusterers with different configs:
  - KMeans (k=3,5,7)
  - DBSCAN (eps=0.5, 0.8)
  - Agglomerative (n_clusters=5)
  - GaussianMixture (n_components=5)
  - SpectralClustering (n_clusters=5)
- Build a **co-occurrence matrix**: for each pair of samples count how many clusterers put them in the same cluster. Normalize by the number of clustering runs to convert to similarity scores in \[0,1\].
- Apply **SpectralClustering** (affinity='precomputed') to the co-occurrence matrix to obtain consensus cluster labels.
- Create cluster-derived features (size, distance, one-hot).

**Note:** DBSCAN marks noise with -1 - the code shifts labels so they are non-negative.

**Classification models & ensembles used**

**Base classifiers (cluster-enhanced & baseline):**

- Logistic Regression (sklearn.linear_model.LogisticRegression)
- Random Forest (sklearn.ensemble.RandomForestClassifier)
- Gradient Boosting (sklearn.ensemble.GradientBoostingClassifier)
- Support Vector Machine (sklearn.svm.SVC with probability=True)

**Ensembles:**

- **VotingClassifier** (soft voting) - averages class probabilities of selected base estimators.
- **StackingClassifier** - trains a meta-learner (Logistic Regression by default) on out-of-fold predictions from base models (cv=3).

**Evaluation on validation set:** Accuracy & F1 score (you may extend to precision, recall, confusion matrix).

**Reproducibility & hyperparameters**

- RANDOM_STATE = 42 is used across scikit-learn calls for reproducibility.
- Scaler: StandardScaler() fit on training features. Ensure the same scaler is applied to validation and test.
- Clustering:
  - Consensus uses SpectralClustering(n_clusters=5) applied to co-occurrence matrix.
  - You can change n_clusters and clusterer hyperparameters in the code.
- Classifiers: defaults are used. For production, tune n_estimators, max_depth, learning_rate, C, kernel params, etc.
