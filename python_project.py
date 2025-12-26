# ---------------- AIR QUALITY CLASSIFICATION PROJECT ----------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

#  LOAD DATASET

df = pd.read_csv(r"c:\Users\hp\Downloads\city_day.csv")
print("Original Dataset Shape:", df.shape)

#  DATA CLEANING

df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

pollutants = ['PM2.5','PM10','NO','NO2','NOx','NH3',
              'CO','SO2','O3','Benzene','Toluene','Xylene']

# Remove rows where PM2.5 is missing
df = df.dropna(subset=['PM2.5'])

# Fill remaining missing values
df[pollutants] = df[pollutants].fillna(df[pollutants].median())

print(df.head(5))
print(df.info())
print("Cleaned Dataset Shape:", df.shape)
print(df.describe())

# EDA (Exploratory data analysis)


# Distribution of PM2.5

plt.figure(figsize=(8,4))
sns.histplot(df['PM2.5'], bins=40, kde=True)
plt.title("Distribution of PM2.5")
plt.show()

# Top 10 polluted cities (average PM2.5)

top_cities = df.groupby('City')['PM2.5'].mean().sort_values(ascending=False).head(10)
plt.figure(figsize=(10,5))
top_cities.plot(kind='bar')
plt.title("Top 10 Cities by Average PM2.5")
plt.xlabel("City names")
plt.ylabel("PM2.5")
plt.show()

# Year-wise pollution trend

df['Year'] = df['Date'].dt.year
yearly_pm = df.groupby('Year')['PM2.5'].mean()

plt.figure(figsize=(8,4))
yearly_pm.plot(marker='o')
plt.title("Year-wise Average PM2.5 Trend")
plt.ylabel("PM2.5")
plt.show()

# Correlation heatmap between pollutants

plt.figure(figsize=(12,6))
sns.heatmap(df[pollutants].corr(), cmap='coolwarm')
plt.title("Correlation Between Pollutants")
plt.show()

# CREATE TARGET VARIABLE

def create_aqi_class(pm):
    if pm <= 50:
        return 0
    elif pm <= 100:
        return 1
    elif pm <= 200:
        return 2
    else:
        return 3

df['AQI_Class'] = df['PM2.5'].apply(create_aqi_class)

# FEATURE SELECTION (PM2.5 REMOVED)

model_features = ['PM10','NO','NO2','NOx','NH3',
                  'CO','SO2','O3','Benzene','Toluene','Xylene']

X = df[model_features]
Y = df['AQI_Class']

# TRAIN TEST SPLIT & SCALING

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.25, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# LOGISTIC REGRESSION

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, Y_train)
log_pred = log_model.predict(X_test)

log_acc = accuracy_score(Y_test, log_pred)
log_f1 = f1_score(Y_test, log_pred, average='macro')

print("\nLogistic Regression Accuracy:", round(log_acc*100, 2), "%")
print("Logistic Regression F1:", round(log_f1, 4))

# K-NEAREST NEIGHBORS(KNN)

knn_model = KNeighborsClassifier(n_neighbors=7)
knn_model.fit(X_train, Y_train)
knn_pred = knn_model.predict(X_test)

knn_acc = accuracy_score(Y_test, knn_pred)
knn_f1 = f1_score(Y_test, knn_pred, average='macro')

print("\nKNN Accuracy:", round(knn_acc*100, 2), "%")
print("KNN F1:", round(knn_f1, 4))

# DECISION TREE

dt_model = DecisionTreeClassifier(max_depth=5)
dt_model.fit(X_train, Y_train)
dt_pred = dt_model.predict(X_test)

dt_acc = accuracy_score(Y_test, dt_pred)
dt_f1 = f1_score(Y_test, dt_pred, average='macro')

print("\nDecision Tree Accuracy:", round(dt_acc*100, 2), "%")
print("Decision Tree F1:", round(dt_f1, 4))

# RANDOM FOREST

rf_model = RandomForestClassifier(n_estimators=150, max_depth=7)
rf_model.fit(X_train, Y_train)
rf_pred = rf_model.predict(X_test)

rf_acc = accuracy_score(Y_test, rf_pred)
rf_f1 = f1_score(Y_test, rf_pred, average='macro')

print("\nRandom Forest Accuracy:", round(rf_acc*100, 2), "%")
print("Random Forest F1:", round(rf_f1, 4))

# NAIVE BAYES

nb_model = GaussianNB()
nb_model.fit(X_train, Y_train)
nb_pred = nb_model.predict(X_test)

nb_acc = accuracy_score(Y_test, nb_pred)
nb_f1 = f1_score(Y_test, nb_pred, average='macro')

print("\nNaive Bayes Accuracy:", round(nb_acc*100, 2), "%")
print("Naive Bayes F1:", round(nb_f1, 4))

# MODEL COMPARISON BAR GRAPH

models = ['Logistic', 'KNN', 'Decision Tree', 'Random Forest', 'Naive Bayes']
accuracies = [log_acc, knn_acc, dt_acc, rf_acc, nb_acc]

plt.figure(figsize=(8,5))
plt.bar(models, accuracies)
plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.ylim(0,1)
plt.show()

# BEST MODEL & CONFUSION MATRIX

best_accuracy = max(accuracies)
best_model_name = models[accuracies.index(best_accuracy)]

print("\nBest Model:", best_model_name)

best_predictions = rf_pred  # (change if another model wins)

cm = confusion_matrix(Y_test, best_predictions)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Best Model")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
