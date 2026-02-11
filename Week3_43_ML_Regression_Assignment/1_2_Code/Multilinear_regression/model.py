#1. Collect/load data
import pandas as pd
dataset = pd.read_csv(r"C:\AI_Learing_Folder\Week3_43_ML_Regression_Assignment\1_1_Requirement\insurance_pre.csv")
#print(dataset)

#2.extend the state column using get dummies function
dataset=pd.get_dummies(dataset,drop_first=True)
#print(dataset)

#3.Split independent and dependent values
#print(dataset.columns)
independent=dataset[['age', 'bmi', 'children', 'sex_male', 'smoker_yes']]
dependent=dataset[['charges']]
#print(independent)

#4. split training and test data
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(independent,dependent,test_size=0.30,random_state=0)

#5. Create the regression model
from sklearn.linear_model import LinearRegression
regressor_r2=LinearRegression()
regressor_r2.fit(x_train,y_train)

#6.Evaluate the model
weight=regressor_r2.coef_
print("Weight is", weight)
bias=regressor_r2.intercept_
print("bias is", bias)

from sklearn.metrics import r2_score
y_pred=regressor_r2.predict(x_test)
r_score=r2_score(y_test,y_pred)
print(r_score)

#6. Save the model
import pickle
file_name=r"C:\AI_Learing_Folder\Week3_43_ML_Regression_Assignment\multilinear_regression_model.sav"
pickle.dump(regressor_r2,open(file_name,'wb'))
print("model saved successfully")

'''
Weight is [[  257.8006705    321.06004271   469.58113407   -41.74825718
  23418.6671912 ]]
bias is [-12057.244846]
0.7894790349867009
model saved successfully
'''