# AI-Prac8
classification of scikit learn


#import libraries

import pandas as pd
import plotly.express as px

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


#plotpy is used to creat interactive graphs

#Step 1 : Load Dataset

iris = load_iris()
X = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)
y = iris.target
print ("DataSet Shape : ",X.shape)


# Step 2: Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
#random state makes random split repetable
print("Training Data Size :",len(X_train))
print("Testing Data Size :",len(X_test))



# Step 3: Create classification model

model = DecisionTreeClassifier()
print(model)


# Step 4: Train Model

model.fit(X_train, y_train)


# Step 5: Predict Result

y_pred = model.predict(X_test)
print(y_pred)


# Step 6: Model Accuracy

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy :", round(accuracy*100,2),"%")


# Step 7: Confusion Matrix

conf_matrix = confusion_matrix(y_test, y_pred)
print("Confusion Matrix :")
print(conf_matrix)


# Step 8: Classification report

print("Classification Report :")
print(classification_report(y_test, y_pred))

# precision : out of all samples predicted as positive , how many were actually positive
# precision = TP / (TP+FP)
# TP
-------
# TP + FP

# recall: out of all samples that are actually positive , how many were correctly identified by model
# recall = TP / (TP+FN)

# F1 score :Harmonic mean of precision and recall
# F1 score = 2 * precision * recall
#           __________________________
#               precision + recall

# support : no of actual samples belonging to each class in test dataset
# accuracy = (TP + TN) / (TP+TN+FP+FN)


# Step 9: interactive scatter plot

iris_df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)
iris_df["Species"] = [
    iris.target_names[i]
    for i in iris.target
]
fig = px.scatter(
    iris_df,
    x="sepal length (cm)",
    y="sepal width (cm)",
    color="Species",
    title="interactive Iris Classification Visualization"
)
fig.show()


# Step 10: Histogram

fig2 = px.histogram(
    iris_df,
    x="sepal length (cm)",
    color="Species",
    title="Histogram of Sepal Length"
)
fig2.show()




