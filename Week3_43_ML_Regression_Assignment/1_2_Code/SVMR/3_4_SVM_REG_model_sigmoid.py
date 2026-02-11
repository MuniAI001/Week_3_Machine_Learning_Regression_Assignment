#3_4_SVM_REG_model_sigmoid.py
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

#4.1 Standardization
from sklearn.preprocessing import StandardScaler
sc=StandardScaler()
x_train=sc.fit_transform(x_train)
x_test=sc.transform(x_test)

#5. Create the regression model
from sklearn.svm import SVR
regressor_s1=SVR(kernel='sigmoid',C=0.1)
regressor_s1.fit(x_train,y_train)

regressor_s2=SVR(kernel='sigmoid',C=1)
regressor_s2.fit(x_train,y_train)

regressor_s3=SVR(kernel='sigmoid',C=10)
regressor_s3.fit(x_train,y_train)

regressor_s4=SVR(kernel='sigmoid',C=100)
regressor_s4.fit(x_train,y_train)

regressor_s5=SVR(kernel='sigmoid',C=1000)
regressor_s5.fit(x_train,y_train)

#6.Evaluate the model
from sklearn.metrics import r2_score
y_pred1=regressor_s1.predict(x_test)
s1_score=r2_score(y_test,y_pred1)
print("s1_score is ", s1_score)

y_pred2=regressor_s2.predict(x_test)
s2_score=r2_score(y_test,y_pred2)
print("s2_score is ", s2_score)

y_pred3=regressor_s3.predict(x_test)
s3_score=r2_score(y_test,y_pred3)
print("s3_score is ", s3_score)

y_pred4=regressor_s4.predict(x_test)
s4_score=r2_score(y_test,y_pred4)
print("s4_score is ", s4_score)

y_pred5=regressor_s5.predict(x_test)
s5_score=r2_score(y_test,y_pred5)
print("s5_score is ", s5_score)

'''
output:
s1_score is  -0.08826991450485111
s2_score is  -0.07542924281107188
s3_score is  0.03930714378274347
s4_score is  0.5276103546510407
s5_score is  0.28747069486976295

'''

#6. Save the model
# import pickle
# file_name=r"C:\AI_Learing_Folder\SLR\Multilinear_regression\final_multilinear_regression_model.sav"
# pickle.dump(regressor_r2,open(file_name,'wb'))
# print("model saved successfully")
