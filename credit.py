import pandas as p
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report,roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

dataset = p.read_csv('cs-training.csv')
# print(dataset.shape)
# print(dataset.columns)
# print(dataset.head(3))


dataset.fillna(dataset.median(), inplace=True)
# print(dataset)

x = dataset.drop('SeriousDlqin2yrs', axis=1)
y = dataset['SeriousDlqin2yrs']


xtrain,xtest,ytrain,ytest= train_test_split(x, y, test_size=0.2, random_state=0,stratify=y)

model = RandomForestClassifier(
  class_weight="balanced",
 n_estimators=500,
max_depth=16,
min_samples_split=8,
min_samples_leaf=4,

    random_state=0,
    )

model.fit(xtrain, ytrain)

probs = model.predict_proba(xtest)[:, 1]
predictions = (probs >= 0.40).astype(int)



print("Accuracy:", accuracy_score(ytest, predictions))
print("ROC-AUC:", roc_auc_score(ytest, probs))
print("Confusion Matrix:\n", confusion_matrix(ytest, predictions))
print("Classification Report:\n", classification_report(ytest, predictions))


plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title("Target Variable Distribution (SeriousDlqin2yrs)")
plt.xlabel("Class (0 = No Default, 1 = Default)")
plt.ylabel("Count")
plt.show()

cm = confusion_matrix(ytest, predictions)

plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Default", "Default"],
    yticklabels=["No Default", "Default"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

importances = model.feature_importances_
feature_names = x.columns

feature_df = p.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(
    x="Importance",
    y="Feature",
    hue="Feature",
    data=feature_df,
    palette="viridis",
    legend=False
)

plt.title("Feature Importance - Random Forest")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.show()


plt.figure(figsize=(6, 4))
sns.countplot(x=predictions)
plt.title("Prediction Distribution")
plt.xlabel("Predicted Class")
plt.ylabel("Count")
plt.show()

# pick a random customer from training data
# indices = dataset

limit = 100

for idx in xtest.index[:limit]:
    sample = x.loc[[idx]]
    true_val = y.loc[idx]
    pred = int(model.predict_proba(sample)[0, 1] >= 0.40)
    print(f"Index {idx} → Predicted: {pred}, Actual: {true_val}")



