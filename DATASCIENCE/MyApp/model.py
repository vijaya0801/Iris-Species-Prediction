import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import pickle
df = pd.read_csv('iris.csv')
# Select columns by index: columns 2 to 5 (index 1 to 4)
#X = df[["Sepal_Length", "Sepal_Width", "Petal_Length", "Petal_Width"]]
#y = df["Class"]
X = df.iloc[:,1:5]
y = df.iloc[:,5]

# split data
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=30 )
# create model
knn=KNeighborsClassifier(n_neighbors=23)
knn.fit(X_train,y_train)

# create pickle dump
pickle.dump(knn,open("model.pkl","wb"))