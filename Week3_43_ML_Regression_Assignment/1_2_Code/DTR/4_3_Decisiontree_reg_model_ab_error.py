#4_3_Decisiontree_reg_model_ab_error.py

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

# #4.1 Standardization
# from sklearn.preprocessing import StandardScaler
# sc=StandardScaler()
# x_train=sc.fit_transform(x_train)
# x_test=sc.transform(x_test)

#5. Create the regression model
from sklearn.tree import DecisionTreeRegressor
regressor_s1=DecisionTreeRegressor(criterion='absolute_error',splitter='random',max_features='sqrt')
regressor_s1.fit(x_train,y_train)

regressor_s2=DecisionTreeRegressor(criterion='absolute_error',splitter='best',max_features='log2')
regressor_s2.fit(x_train,y_train)

regressor_s3=DecisionTreeRegressor(criterion='absolute_error',splitter='random',max_features='sqrt')
regressor_s3.fit(x_train,y_train)

regressor_s4=DecisionTreeRegressor(criterion='absolute_error',splitter='best',max_features='log2')
regressor_s4.fit(x_train,y_train)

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

'''
output:
s1_score is  0.7177728530618812
s2_score is  0.6854924189586145
s3_score is  0.6442448674930705
s4_score is  0.667061508634749

'''

#6. Save the model
# import pickle
# file_name=r"C:\AI_Learing_Folder\SLR\Multilinear_regression\final_multilinear_regression_model.sav"
# pickle.dump(regressor_r2,open(file_name,'wb'))
# print("model saved successfully")

