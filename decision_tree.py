#-------------------------------------------------------------------------
# AUTHOR: Livia Inojoza
# FILENAME: decision_tree.py
# SPECIFICATION: This program imports data from contact_lens.csv and constructs a 2-depth decision tree
# FOR: CS 4210- Assignment #1
# TIME SPENT: 3 hours
#-----------------------------------------------------------*/

#IMPORTANT NOTE: DO NOT USE ANY ADVANCED PYTHON LIBRARY TO COMPLETE THIS CODE SUCH AS numpy OR pandas.
# You have to work here only with standard dictionaries, lists, and arrays

#importing some Python libraries
from sklearn import tree
import matplotlib.pyplot as plt
import csv
db = []
X = []
Y = []

#reading the data in a csv file
with open('contact_lens.csv', 'r') as csvfile:
  reader = csv.reader(csvfile)
  for i, row in enumerate(reader):
      if i > 0: #skipping the header
         db.append (row)

#encode the original categorical training features into numbers and add to the 4D array X.
age_dict = {"Young":0, "Prepresbyopic": 1, "Presbyopic":2}
spec_dict = {"Hypermetrope": 0, "Myope": 1}
ast_dict = {"No": 0, "Yes": 1}
tear_dict = {"Reduced": 0, "Normal": 1}
for row in db:
    X.append([age_dict[row[0]], spec_dict[row[1]], ast_dict[row[2]], tear_dict[row[3]]])

#encode the original categorical training classes into numbers and add to the vector Y.
rec_dict = {"Yes": 0, "No": 1}
for row in db:
    Y.append(rec_dict[row[4]])

#fitting the depth-2 decision tree to the data using entropy as your impurity measure
clf = tree.DecisionTreeClassifier(criterion="entropy", max_depth=2)
clf.fit(X, Y)

#plotting decision tree
tree.plot_tree(clf, feature_names=['Age', 'Spectacle', 'Astigmatism', 'Tear'], class_names=['Yes','No'], filled=True, rounded=True)

plt.show()
