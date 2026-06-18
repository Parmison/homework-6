import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn import preprocessing
from sklearn.tree import DecisionTreeClassifier

DF = pd.read_csv("/Users/parmisazizi/Downloads/Coding Documents/ML and AI/adult.csv")

print(DF.head())
print(DF.info())

#label encoding

label_encoder = preprocessing.LabelEncoder()


DF["workclass"] = label_encoder.fit_transform(DF["workclass"])
DF["fnlwgt"] = label_encoder.fit_transform(DF["fnlwgt"])
DF["education"] = label_encoder.fit_transform(DF["education"])
DF["marital_status"] = label_encoder.fit_transform(DF["marital_status"])
DF["occupation"] = label_encoder.fit_transform(DF["occupation"])
DF["relationship"] = label_encoder.fit_transform(DF["relationship"])
DF["race"] = label_encoder.fit_transform(DF["race"])
DF["sex"] = label_encoder.fit_transform(DF["sex"])
DF["native_country"] = label_encoder.fit_transform(DF["native_country"])
DF["income"] = label_encoder.fit_transform(DF["income"])

x = DF.drop("income", axis = 1)
y = DF["income"]

xtrain, xtest, ytrain, ytest = train_test_split(x,y,test_size = 0.2, random_state = 3)

D_classifier = DecisionTreeClassifier(random_state = 13)
D_classifier.fit(xtrain, ytrain)
D_predict = D_classifier.predict(xtest)

classifier = RandomForestClassifier(n_estimators = 100)
classifier.fit(xtrain, ytrain)

ypred = classifier.predict(xtest)

CM_D = confusion_matrix(ytest, D_predict)
sns.heatmap(CM_D, annot = True)

print(classification_report(ytest, D_predict))

CM_R = confusion_matrix(ytest,ypred)
sns.heatmap(CM_R, annot = True)

print(classification_report(ytest, ypred))