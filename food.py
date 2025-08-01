from google.colab import files
uploaded = files.upload()

# 📊 Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# 📄 Load Dataset
df = pd.read_csv("food_data.csv")
df.columns = ['product', 'taste', 'smell', 'texture', 'packaging', 'label']

# 🔄 Encode Categorical Features
le_dict = {}
for col in df.columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# 🔎 Find-S Algorithm
def find_s(data):
    concepts = data.iloc[:, :-1].values
    target = data.iloc[:, -1].values
    hypothesis = ['0'] * len(concepts[0])
    for i, val in enumerate(target):
        if val == 1:
            if hypothesis == ['0'] * len(hypothesis):
                hypothesis = list(concepts[i])
            else:
                for j in range(len(hypothesis)):
                    if hypothesis[j] != concepts[i][j]:
                        hypothesis[j] = '?'
    return hypothesis

# 🔎 Candidate Elimination
def candidate_elimination(data):
    concepts = data.iloc[:, :-1].values
    target = data.iloc[:, -1].values
    n_features = concepts.shape[1]
    G = [['?' for _ in range(n_features)]]
    S = [['0' for _ in range(n_features)]]

    for i, val in enumerate(target):
        instance = concepts[i]
        if val == 1:
            for j in range(n_features):
                if S[0][j] == '0':
                    S[0][j] = instance[j]
                elif S[0][j] != instance[j]:
                    S[0][j] = '?'
            G = [g for g in G if all(g[j] == '?' or g[j] == S[0][j] for j in range(n_features))]
        else:
            G_new = []
            for g in G:
                for j in range(n_features):
                    if g[j] == '?':
                        for val in np.unique(concepts[:, j]):
                            if val != instance[j]:
                                new_hypo = g.copy()
                                new_hypo[j] = val
                                if all(new_hypo[k] == '?' or new_hypo[k] == S[0][k] for k in range(n_features)):
                                    G_new.append(new_hypo)
            G = G_new
    return S, G

# 📈 Split Data
X = df.drop('label', axis=1)
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ✅ Show shapes
print("Training set shape:", X_train.shape)
print("Test set shape:", X_test.shape)

# 🧠 KNN Model
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)
knn_acc = accuracy_score(y_test, knn_pred)

# 🌳 Decision Tree
dt = DecisionTreeClassifier(criterion='entropy')
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_acc = accuracy_score(y_test, dt_pred)

# ⚙️ Support Vector Machine
svm = SVC(kernel='linear')
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)

# 🔬 Concept Learning: Find-S & Candidate Elimination
fs_result = find_s(df[df['label'] == 1])
s_final, g_final = candidate_elimination(df)

# 📊 Results
print("\nFind-S Hypothesis:", fs_result)
print("Candidate Elimination:")
print("S (Specific):", s_final)
print("G (General):", g_final)
print(f"\n✅ KNN Accuracy: {knn_acc*100:.2f}%")
print(f"✅ Decision Tree Accuracy: {dt_acc*100:.2f}%")
print(f"✅ SVM Accuracy: {svm_acc*100:.2f}%")

# 📊 Plot: Decision Tree
plt.figure(figsize=(18,10))
plot_tree(dt, filled=True, feature_names=X.columns, class_names=le_dict['label'].classes_)
plt.title("Decision Tree")
plt.show()

# 📊 Plot: Confusion Matrix for SVM
cm = confusion_matrix(y_test, svm_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens')
plt.title("SVM Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 📊 Plot: Bar Chart
sns.countplot(x=le_dict['label'].inverse_transform(y))
plt.title("Label Distribution (Good vs Bad Products)")
plt.xlabel("Product Label")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.show()

# 📊 Plot: Pie Chart
df['label'].value_counts().plot.pie(autopct='%1.1f%%',
                                    labels=le_dict['label'].inverse_transform(df['label'].value_counts().index),
                                    figsize=(6,6))
plt.title("Pie Chart of Product Labels")
plt.ylabel("")
plt.show()

# 📊 Plot: Histogram
df['taste'].hist(bins=5)
plt.title("Histogram of Taste Feature")
plt.xlabel("Encoded Taste Value")
plt.ylabel("Count")
plt.show()

# 📊 Improved Scatter Plot: Taste vs Smell
plt.figure(figsize=(8,6))
scatter = plt.scatter(X['taste'], X['smell'], c=y, cmap='viridis', s=100, alpha=0.7, edgecolors='k')
plt.title("Scatter Plot: Taste vs Smell Colored by Label")
plt.xlabel("Taste (encoded)")
plt.ylabel("Smell (encoded)")
cbar = plt.colorbar(scatter)
cbar.set_label("Product Label (Encoded)")
plt.grid(True)
plt.show()