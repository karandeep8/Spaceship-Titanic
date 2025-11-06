# -*- coding: utf-8 -*-
"""
SPACESHIP TITANIC - ENSEMBLE CLUSTERING + CLASSIFICATION
==========================================================
Educational Project: Predicting passenger transportation using ensemble methods

This project demonstrates advanced machine learning techniques including:
- Ensemble clustering for pattern discovery
- Feature engineering from cluster information
- Multiple classification algorithms comparison
- Ensemble methods (Voting and Stacking)

Dataset: Spaceship Titanic (Kaggle competition)
Goal: Predict which passengers were transported to another dimension
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Set random seed for reproducibility - ensures we get the same results every time
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Configure visualization settings for better looking plots
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("SPACESHIP TITANIC PROJECT")
print("="*80)

# ============================================================================
# STEP 1: DATA LOADING
# ============================================================================
# Load the training data (with labels) and test data (without labels)
# We'll use the training data to build our model and test data for predictions

train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')
print(f"Training: {train_df.shape}, Test: {test_df.shape}")

# ============================================================================
# STEP 2: FEATURE ENGINEERING
# ============================================================================
# Feature engineering is the process of creating new features from existing ones
# Good features can significantly improve model performance

train_fe = train_df.copy()
test_fe = test_df.copy()

# Store PassengerId for final submission - we'll need this later
train_passenger_id = train_fe['PassengerId']
test_passenger_id = test_fe['PassengerId']

# --- GROUP-BASED FEATURES ---
# PassengerId format: "gggg_pp" where gggg is group ID and pp is person number
# People traveling together might share similar transportation outcomes
# Extract the group ID from PassengerId (everything before underscore)
train_fe['GroupId'] = train_fe['PassengerId'].apply(lambda x: x.split('_')[0])
test_fe['GroupId'] = test_fe['PassengerId'].apply(lambda x: x.split('_')[0])

# Calculate group sizes - how many people are in each travel group
# Hypothesis: Solo travelers might behave differently from groups
group_sizes = train_fe['GroupId'].value_counts().to_dict()
train_fe['GroupSize'] = train_fe['GroupId'].map(group_sizes)

# For test set, we need to consider groups that span both train and test
# This ensures we get accurate group sizes even for groups split across datasets
all_group_sizes = pd.concat([train_fe['GroupId'], test_fe['GroupId']]).value_counts().to_dict()
test_fe['GroupSize'] = test_fe['GroupId'].map(all_group_sizes)

# Create binary feature: Is this person traveling alone?
# Solo travelers (GroupSize == 1) get value 1, others get 0
train_fe['IsAlone'] = (train_fe['GroupSize'] == 1).astype(int)
test_fe['IsAlone'] = (test_fe['GroupSize'] == 1).astype(int)

# --- SPENDING FEATURES ---
# Aggregate all luxury spending into a single feature
# Total spending might indicate passenger behavior or socioeconomic status
spending_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']

# Fill missing spending values with 0 (assume no spending if not recorded)
train_fe[spending_cols] = train_fe[spending_cols].fillna(0)
test_fe[spending_cols] = test_fe[spending_cols].fillna(0)

# Calculate total spending across all luxury amenities
train_fe['TotalSpending'] = train_fe[spending_cols].sum(axis=1)
test_fe['TotalSpending'] = test_fe[spending_cols].sum(axis=1)

# ============================================================================
# STEP 3: HANDLING MISSING VALUES
# ============================================================================
# Missing data is common in real-world datasets
# We need to fill these gaps before modeling

# Fill categorical features with the most common value (mode)
# HomePlanet: Where the passenger departed from
train_fe['HomePlanet'].fillna(train_fe['HomePlanet'].mode()[0], inplace=True)
test_fe['HomePlanet'].fillna(train_fe['HomePlanet'].mode()[0], inplace=True)

# CryoSleep: Was the passenger in suspended animation?
# Assume False if not specified (most passengers awake)
train_fe['CryoSleep'].fillna(False, inplace=True)
test_fe['CryoSleep'].fillna(False, inplace=True)

# Destination: Where the passenger was heading
train_fe['Destination'].fillna(train_fe['Destination'].mode()[0], inplace=True)
test_fe['Destination'].fillna(train_fe['Destination'].mode()[0], inplace=True)

# Fill numerical features with median (robust to outliers)
# Age: Median is better than mean because it's not affected by extreme values
train_fe['Age'].fillna(train_fe['Age'].median(), inplace=True)
test_fe['Age'].fillna(train_fe['Age'].median(), inplace=True)

# VIP: Very Important Person status, assume False if not specified
train_fe['VIP'].fillna(False, inplace=True)
test_fe['VIP'].fillna(False, inplace=True)

# ============================================================================
# STEP 4: ENCODING CATEGORICAL VARIABLES
# ============================================================================
# Machine learning models need numerical input
# We convert categorical variables (text) to numbers

train_encoded = train_fe.copy()
test_encoded = test_fe.copy()

# Convert boolean features to integers (True=1, False=0)
train_encoded['CryoSleep'] = train_encoded['CryoSleep'].astype(int)
test_encoded['CryoSleep'] = test_encoded['CryoSleep'].astype(int)
train_encoded['VIP'] = train_encoded['VIP'].astype(int)
test_encoded['VIP'] = test_encoded['VIP'].astype(int)

# Label Encoding: Convert categories to numbers (e.g., Earth=0, Mars=1, Europa=2)
# Used for features where there's no ordinal relationship
for feature in ['HomePlanet', 'Destination']:
    le = LabelEncoder()
    # Fit on training data and transform
    train_encoded[feature] = le.fit_transform(train_encoded[feature].astype(str))
    # For test data, handle unseen categories by assigning -1
    test_encoded[feature] = test_encoded[feature].astype(str).map(
        lambda x: le.transform([x])[0] if x in le.classes_ else -1
    )

# ============================================================================
# STEP 5: PREPARE FEATURES AND TARGET
# ============================================================================
# Separate features (X) from target variable (y)
# Drop columns that won't help prediction or would cause data leakage

drop_features = ['PassengerId', 'Name', 'Cabin', 'GroupId']

# Target variable: Did the passenger get transported? (1=Yes, 0=No)
y_train = train_encoded['Transported'].astype(int)

# Feature matrix: All columns except target and dropped features
X_train = train_encoded.drop(['Transported'] + drop_features, axis=1, errors='ignore')
X_test = test_encoded.drop(drop_features, axis=1, errors='ignore')

# ============================================================================
# STEP 6: FEATURE SCALING
# ============================================================================
# Standardization: Transform features to have mean=0 and std=1
# Why? Many algorithms perform better when features are on similar scales
# Example: Age (0-100) vs VIP (0-1) - we want them comparable

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_train.columns)

# ============================================================================
# STEP 7: TRAIN-VALIDATION SPLIT
# ============================================================================
# Split training data into train (80%) and validation (20%) sets
# Validation set helps us evaluate model performance before final testing
# stratify=y_train ensures both sets have similar class distributions

X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
    X_train_scaled, y_train, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train
)

print(f"Features: {X_train_scaled.shape[1]}, Train: {len(X_train_split)}, Val: {len(X_val_split)}")

# ============================================================================
# STEP 8: ENSEMBLE CLUSTERING
# ============================================================================
# Ensemble clustering combines multiple clustering algorithms to find robust patterns
# Why? Different algorithms capture different aspects of data structure
# The consensus of multiple methods is often more reliable than any single method

print("\nENSEMBLE CLUSTERING")
print("="*80)

cluster_assignments = {}

# --- K-MEANS CLUSTERING (Multiple configurations) ---
# K-Means: Partitions data into K spherical clusters
# Definition: Finds K cluster centers and assigns each point to nearest center
# Advantages: Fast, simple, works well with spherical clusters
# Disadvantages: Requires specifying K, sensitive to initialization, assumes spherical clusters
for k in [3, 5, 7]:
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    cluster_assignments[f'KMeans_{k}'] = kmeans.fit_predict(X_train_scaled)

# --- DBSCAN CLUSTERING (Multiple configurations) ---
# DBSCAN: Density-Based Spatial Clustering
# Definition: Groups together points that are closely packed, marks outliers as noise
# Advantages: Finds arbitrary-shaped clusters, automatically determines number of clusters, handles outliers
# Disadvantages: Sensitive to eps parameter, struggles with varying densities
for eps in [0.5, 0.8]:
    dbscan = DBSCAN(eps=eps, min_samples=5)
    labels = dbscan.fit_predict(X_train_scaled)
    # DBSCAN uses -1 for noise points, shift to make all labels non-negative
    if labels.min() == -1:
        labels = labels + 1
    cluster_assignments[f'DBSCAN_{eps}'] = labels

# --- HIERARCHICAL CLUSTERING ---
# Agglomerative Clustering: Bottom-up hierarchical approach
# Definition: Starts with each point as a cluster, iteratively merges closest clusters
# Advantages: Creates hierarchy (dendrogram), no need to specify K upfront, works with any distance metric
# Disadvantages: Computationally expensive O(n²), sensitive to noise and outliers
hierarchical = AgglomerativeClustering(n_clusters=5, linkage='ward')
cluster_assignments['Hierarchical'] = hierarchical.fit_predict(X_train_scaled)

# --- GAUSSIAN MIXTURE MODEL ---
# GMM: Probabilistic model assuming data comes from mixture of Gaussians
# Definition: Models each cluster as a Gaussian distribution, assigns soft membership probabilities
# Advantages: Provides probability estimates, handles elliptical clusters, models uncertainty
# Disadvantages: Sensitive to initialization, assumes Gaussian distributions, can overfit
gmm = GaussianMixture(n_components=5, random_state=RANDOM_STATE)
cluster_assignments['GMM'] = gmm.fit_predict(X_train_scaled)

# --- SPECTRAL CLUSTERING ---
# Spectral Clustering: Uses eigenvalues of similarity matrix
# Definition: Transforms data using graph theory, clusters in low-dimensional embedding space
# Advantages: Finds non-convex clusters, works with similarity graphs, theoretical guarantees
# Disadvantages: Computationally expensive, requires choosing number of clusters, memory intensive
spectral = SpectralClustering(n_clusters=5, random_state=RANDOM_STATE)
cluster_assignments['Spectral'] = spectral.fit_predict(X_train_scaled)

print(f"Base clusterers: {len(cluster_assignments)}")

# --- CREATE CO-OCCURRENCE MATRIX ---
# The co-occurrence matrix counts how often pairs of points are clustered together
# If two points are frequently in the same cluster across methods, they're truly similar
# This creates a consensus view of the data structure

n_samples = len(X_train_scaled)
M = len(cluster_assignments)  # Number of clustering methods
co_matrix = np.zeros((n_samples, n_samples))

# For each clustering result, increment count when points share a cluster
for labels in cluster_assignments.values():
    for i in range(n_samples):
        for j in range(i+1, n_samples):
            if labels[i] == labels[j]:
                # These points were in same cluster for this method
                co_matrix[i, j] += 1
                co_matrix[j, i] += 1  # Matrix is symmetric

# Diagonal: Each point is always clustered with itself in all M methods
np.fill_diagonal(co_matrix, M)

# Normalize to [0,1]: Now represents probability of co-occurrence
co_matrix = co_matrix / M

# --- CONSENSUS CLUSTERING ---
# Apply spectral clustering to the co-occurrence matrix
# This finds the final clusters based on consensus across all methods
# affinity='precomputed' tells it we're providing similarities, not raw features

consensus_clusterer = SpectralClustering(
    n_clusters=5,
    affinity='precomputed',
    random_state=RANDOM_STATE
)
consensus_labels = consensus_clusterer.fit_predict(co_matrix)

print(f"Consensus clusters: 5")

# ============================================================================
# STEP 9: CREATE CLUSTER-BASED FEATURES
# ============================================================================
# Now we'll use cluster information as additional features for classification
# Hypothesis: Cluster membership might correlate with transportation outcome

train_with_clusters = X_train_scaled.copy()
train_with_clusters['ClusterLabel'] = consensus_labels

# Feature 1: Cluster Size
# How many passengers belong to this cluster?
# Larger clusters might represent common passenger profiles
cluster_sizes = train_with_clusters['ClusterLabel'].value_counts().to_dict()
train_with_clusters['ClusterSize'] = train_with_clusters['ClusterLabel'].map(cluster_sizes)

# Feature 2: Distance to Cluster Center
# Calculate centroid (average point) for each cluster
# Distance tells us how "typical" a passenger is for their cluster
cluster_centers = []
for c in range(5):
    cluster_centers.append(X_train_scaled[consensus_labels == c].mean(axis=0).values)
cluster_centers = np.array(cluster_centers)

# Calculate Euclidean distance from each point to its cluster center
distances = []
for idx, c in enumerate(consensus_labels):
    distances.append(np.linalg.norm(X_train_scaled.iloc[idx].values - cluster_centers[c]))
train_with_clusters['ClusterDist'] = distances

# Feature 3: Cluster One-Hot Encoding
# Create binary features for each cluster (C_0, C_1, C_2, C_3, C_4)
# This lets the model learn different behaviors for each cluster
cluster_dummies = pd.get_dummies(train_with_clusters['ClusterLabel'], prefix='C')
train_with_clusters = pd.concat([train_with_clusters, cluster_dummies], axis=1).drop('ClusterLabel', axis=1)

# Split the cluster-enhanced training data for validation
X_train_clust_split, X_val_clust_split, y_train_clust, y_val_clust = train_test_split(
    train_with_clusters, y_train, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train
)

# --- ASSIGN VALIDATION DATA TO CLUSTERS ---
# For validation set, we assign each point to nearest cluster center
# We can't re-run clustering (would be cheating - using validation data in training)
val_clusters = []
for idx in range(len(X_val_split)):
    # Calculate distance to each cluster center
    dists = [np.linalg.norm(X_val_split.iloc[idx].values - c) for c in cluster_centers]
    # Assign to closest cluster
    val_clusters.append(np.argmin(dists))

# Add the same cluster features to validation set
X_val_with_clusters = X_val_split.copy()
X_val_with_clusters['ClusterSize'] = pd.Series(val_clusters).map(cluster_sizes)

# Calculate distances to assigned cluster centers
val_dists = [np.linalg.norm(X_val_split.iloc[i].values - cluster_centers[val_clusters[i]])
             for i in range(len(X_val_split))]
X_val_with_clusters['ClusterDist'] = val_dists

# Create one-hot encoding for validation clusters
val_dummies = pd.get_dummies(pd.Series(val_clusters), prefix='C')
# Ensure all cluster columns exist (some clusters might not appear in validation)
for col in cluster_dummies.columns:
    if col not in val_dummies.columns:
        val_dummies[col] = 0
X_val_with_clusters = pd.concat([X_val_with_clusters, val_dummies[cluster_dummies.columns]], axis=1)

print(f"Features with clusters: {train_with_clusters.shape[1]}")

# ============================================================================
# STEP 10: CLASSIFICATION - BASELINE MODELS
# ============================================================================
# Now we train classification models to predict transportation outcome
# We'll compare baseline (original features) vs cluster-enhanced performance

print("\nCLASSIFICATION")
print("="*80)

baseline_results = {}
cluster_results = {}

def evaluate(model, X_tr, X_va, y_tr, y_va, name):
    """
    Train and evaluate a model
    Returns accuracy and F1 score on validation set
    """
    model.fit(X_tr, y_tr)
    pred = model.predict(X_va)
    return {
        'Model': name,
        'Accuracy': accuracy_score(y_va, pred),
        'F1': f1_score(y_va, pred)
    }

# Define our classification models
models = {
    # LOGISTIC REGRESSION
    # Definition: Linear model that predicts probability using sigmoid function
    # Advantages: Fast, interpretable, works well with linearly separable data, provides probabilities
    # Disadvantages: Assumes linear relationships, struggles with complex patterns, sensitive to outliers
    'LR': LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),

    # RANDOM FOREST
    # Definition: Ensemble of decision trees, each trained on random subset of data and features
    # Advantages: Handles non-linear relationships, robust to outliers, provides feature importance, low overfitting
    # Disadvantages: Can be slow, less interpretable than single tree, requires more memory
    'RF': RandomForestClassifier(random_state=RANDOM_STATE),

    # GRADIENT BOOSTING
    # Definition: Builds trees sequentially, each correcting errors of previous ones
    # Advantages: Often highest accuracy, handles complex patterns, built-in feature selection
    # Disadvantages: Prone to overfitting, slower to train, sensitive to hyperparameters
    'GB': GradientBoostingClassifier(random_state=RANDOM_STATE),

    # SUPPORT VECTOR MACHINE
    # Definition: Finds optimal hyperplane that maximizes margin between classes
    # Advantages: Effective in high dimensions, memory efficient, works with non-linear kernels
    # Disadvantages: Slow on large datasets, sensitive to feature scaling, requires parameter tuning
    'SVM': SVC(probability=True, random_state=RANDOM_STATE)
}

# Evaluate baseline models (without cluster features)
print("\n--- BASELINE MODELS (Original Features Only) ---")
for name, model in models.items():
    baseline_results[name] = evaluate(model, X_train_split, X_val_split, y_train_split, y_val_split, name)
    print(f"{name} Baseline: {baseline_results[name]['Accuracy']:.4f}")

# Evaluate models with cluster features
print("\n--- CLUSTER-ENHANCED MODELS ---")
for name, model in models.items():
    cluster_results[f"{name}+C"] = evaluate(
        model, X_train_clust_split, X_val_with_clusters, y_train_clust, y_val_split, f"{name}+C"
    )
    print(f"{name} + Clusters: {cluster_results[f'{name}+C']['Accuracy']:.4f}")

# ============================================================================
# STEP 11: ENSEMBLE METHODS
# ============================================================================
# Ensemble methods combine multiple models for better predictions
# "Wisdom of crowds" - diverse models often outperform individual models

print("\n--- ENSEMBLE METHODS ---")

# Select top 3 cluster-enhanced models for ensemble
top_models = sorted(cluster_results.items(), key=lambda x: x[1]['Accuracy'], reverse=True)[:3]
estimators = [(name, models[name.replace('+C', '')]) for name, _ in top_models]

# VOTING CLASSIFIER
# Definition: Combines predictions from multiple models by voting (majority or average)
# Advantages: Simple, reduces variance, works with diverse models, easy to implement
# Disadvantages: All models weighted equally, requires training multiple models, no learning of weights
voting = VotingClassifier(estimators=estimators, voting='soft')
voting.fit(X_train_clust_split, y_train_clust)
voting_pred = voting.predict(X_val_with_clusters)
voting_acc = accuracy_score(y_val_split, voting_pred)
print(f"Voting Ensemble: {voting_acc:.4f}")

# STACKING CLASSIFIER
# Definition: Trains a meta-model to combine predictions from base models
# Advantages: Learns optimal weights, often best performance, uses model strengths, handles model correlation
# Disadvantages: More complex, risk of overfitting, computationally expensive, requires careful CV
stacking = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(random_state=RANDOM_STATE),
    cv=3  # Use 3-fold cross-validation to create meta-features
)
stacking.fit(X_train_clust_split, y_train_clust)
stacking_pred = stacking.predict(X_val_with_clusters)
stacking_acc = accuracy_score(y_val_split, stacking_pred)
print(f"Stacking Ensemble: {stacking_acc:.4f}")

# ============================================================================
# STEP 12: SELECT BEST MODEL
# ============================================================================
# Compare all models and select the one with highest validation accuracy

all_results = {
    **baseline_results,
    **cluster_results,
    'Voting': {'Accuracy': voting_acc},
    'Stacking': {'Accuracy': stacking_acc}
}
best_name = max(all_results, key=lambda x: all_results[x]['Accuracy'])
print(f"\n{'='*80}")
print(f"BEST MODEL: {best_name} (Validation Accuracy: {all_results[best_name]['Accuracy']:.4f})")
print(f"{'='*80}")

# ============================================================================
# STEP 13: PREPARE TEST SET AND MAKE PREDICTIONS
# ============================================================================
# Apply the same transformations to test set that we applied to training set
# This ensures consistency in feature engineering

# Helper function to assign test samples to clusters
def assign_to_clusters(X_scaled, centers, sizes, dummy_cols):
    """
    Assign new data points to existing clusters and create cluster features
    """
    # Find nearest cluster for each point
    test_clusters = [np.argmin([np.linalg.norm(X_scaled.iloc[i].values - c) for c in centers])
                     for i in range(len(X_scaled))]

    # Create cluster-enhanced features
    X_final = X_scaled.copy()
    X_final['ClusterSize'] = pd.Series(test_clusters).map(sizes)

    # Calculate distances to assigned cluster centers
    test_dists = [np.linalg.norm(X_scaled.iloc[i].values - centers[test_clusters[i]])
                  for i in range(len(X_scaled))]
    X_final['ClusterDist'] = test_dists

    # Create one-hot encoding
    test_dummies = pd.get_dummies(pd.Series(test_clusters), prefix='C')
    for col in dummy_cols:
        if col not in test_dummies.columns:
            test_dummies[col] = 0
    X_final = pd.concat([X_final, test_dummies[dummy_cols]], axis=1)

    return X_final

# Prepare test data based on best model type
if best_name == 'Voting':
    best_model = voting
    X_test_final = assign_to_clusters(X_test_scaled, cluster_centers, cluster_sizes, cluster_dummies.columns)

elif best_name == 'Stacking':
    best_model = stacking
    X_test_final = assign_to_clusters(X_test_scaled, cluster_centers, cluster_sizes, cluster_dummies.columns)

elif '+C' in best_name:
    # Cluster-enhanced individual model
    best_model = models[best_name.replace('+C', '')]
    best_model.fit(X_train_clust_split, y_train_clust)
    X_test_final = assign_to_clusters(X_test_scaled, cluster_centers, cluster_sizes, cluster_dummies.columns)

else:
    # Baseline model (no cluster features)
    best_model = models[best_name]
    best_model.fit(X_train_split, y_train_split)
    X_test_final = X_test_scaled

# ============================================================================
# STEP 14: GENERATE PREDICTIONS AND SAVE SUBMISSION
# ============================================================================
# Make final predictions on test set and create submission file

test_predictions = best_model.predict(X_test_final)

# Create submission dataframe in required format
submission = pd.DataFrame({
    'PassengerId': test_passenger_id,
    'Transported': test_predictions.astype(bool)  # Convert to boolean as required
})

# Save to CSV file for Kaggle submission
submission.to_csv('spaceship_predictions.csv', index=False)

print(f"\nPredictions saved to spaceship_predictions.csv")
print(f"Transport rate: {test_predictions.mean()*100:.1f}%")
print(f"\nSubmission file contains {len(submission)} predictions")
print("\n{'='*80}")
print("PROJECT COMPLETE!")
print("="*80)
print("\nKEY TAKEAWAYS:")
print("1. Ensemble clustering combines multiple algorithms for robust pattern discovery")
print("2. Cluster information can be valuable features for classification")
print("3. Ensemble methods (Voting/Stacking) often outperform individual models")
print("4. Feature engineering is critical for model performance")
print("5. Always validate on held-out data before making final predictions")
