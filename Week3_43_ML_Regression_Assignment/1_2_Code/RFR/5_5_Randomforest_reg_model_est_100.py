#5_5_Randomforest_reg_model_est_100.py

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
from sklearn.preprocessing import StandardScaler
sc=StandardScaler()
x_train=sc.fit_transform(x_train)
x_test=sc.transform(x_test)

#5. Create the regression model
from sklearn.ensemble import RandomForestRegressor
regressor_s1=RandomForestRegressor(n_estimators=100,criterion='squared_error',max_features='sqrt')
regressor_s1.fit(x_train,y_train)

regressor_s2=RandomForestRegressor(n_estimators=100,criterion='absolute_error',max_features='sqrt')
regressor_s2.fit(x_train,y_train)

regressor_s3=RandomForestRegressor(n_estimators=100,criterion='friedman_mse',max_features='sqrt')
regressor_s3.fit(x_train,y_train)

regressor_s4=RandomForestRegressor(n_estimators=100,criterion='poisson',max_features='sqrt')
regressor_s4.fit(x_train,y_train)

regressor_s5=RandomForestRegressor(n_estimators=100,criterion='squared_error',max_features='log2')
regressor_s5.fit(x_train,y_train)

regressor_s6=RandomForestRegressor(n_estimators=100,criterion='absolute_error',max_features='log2')
regressor_s6.fit(x_train,y_train)

regressor_s7=RandomForestRegressor(n_estimators=100,criterion='friedman_mse',max_features='log2')
regressor_s7.fit(x_train,y_train)

regressor_s8=RandomForestRegressor(n_estimators=100,criterion='poisson',max_features='log2')
regressor_s8.fit(x_train,y_train)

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

y_pred6=regressor_s6.predict(x_test)
s6_score=r2_score(y_test,y_pred6)
print("s6_score is ", s6_score)

y_pred7=regressor_s7.predict(x_test)
s7_score=r2_score(y_test,y_pred7)
print("s7_score is ", s7_score)

y_pred8=regressor_s8.predict(x_test)
s8_score=r2_score(y_test,y_pred8)
print("s8_score is ", s8_score)
'''
output:
s1_score is  0.8697507802161362
s2_score is  0.8665857994468926
s3_score is  0.8716789546649614
s4_score is  0.8643467650848806
s5_score is  0.8698905232268972
s6_score is  0.8680357401741159
s7_score is  0.869185513582531
s8_score is  0.8712862165150725  --> this is high score one now

'''

#6. Save the model
import pickle
file_name=r"C:\AI_Learing_Folder\Week3_43_ML_Regression_Assignment\1_2_Code\RFR\final_random_forest_model.sav"
pickle.dump(regressor_s8,open(file_name,'wb'))
print("model saved successfully")


