#1. Collect/load data
#C:\AI_Learing_Folder\Week3_43_ML_Regression_Assignment\week3_50_gridsearch_assignment\SVMR_GCV.py
import pandas as pd
import numpy as np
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

#4. split training and test data ****removed as not required***
# from sklearn.model_selection import train_test_split
# x_train,x_test,y_train,y_test=train_test_split(independent,dependent,test_size=0.30,random_state=0)

#4.1 Standardization   **** Removed as not required  ****
# from sklearn.preprocessing import StandardScaler
# sc=StandardScaler()
# x_train=sc.fit_transform(x_train)
# x_test=sc.transform(x_test)

#5. Create the regression model
from sklearn.model_selection import GridSearchCV
# from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

#parm_grid = {'kernel':["rbf","poly","sigmoid","linear"],'C':[1,10,100],'gamma':["auto","scale"]}
parm_grid = {'criterion':['squared_error','absolute_error','friedman_mse','poisson'],'splitter':['random','best'],'max_features':['sqrt','log2']}
#parm_grid = {'kernel':["rbf","poly"],'C':[10,100,1000,2000,3000],'gamma':["auto","scale"]}
grid=GridSearchCV(DecisionTreeRegressor(),parm_grid,refit=True,verbose=3,n_jobs=-1)
print('step0')
grid.fit(independent,np.ravel(dependent))

#6.Evaluate the model
# from sklearn.metrics import r2_score
# y_pred1=regressor_s1.predict(x_test)
# s1_score=r2_score(y_test,y_pred1)
# print("s1_score is ", s1_score)
print('step01')
re=grid.cv_results_
print('step02')
print('The value of the best paramtere{}' .format(grid.best_params_))
print('step03')
table=pd.DataFrame.from_dict(re)
print('step04')
print(table)


#validate result:
future_prediction=grid.predict([[25,23.5,1,0,0]])
print('step05')
print("Future prediction={}" .format(future_prediction))
   
#6. Save the model
# import pickle
# file_name=r"C:\AI_Learing_Folder\SLR\Multilinear_regression\final_multilinear_regression_model.sav"
# pickle.dump(regressor_r2,open(file_name,'wb'))
# print("model saved successfully")
'''
Output:
DTR_GCV_Output.docx
'''