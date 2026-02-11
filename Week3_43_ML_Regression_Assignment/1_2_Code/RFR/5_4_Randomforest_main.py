#load and call the model for input.

#loading the saved model using pickle
import pickle
loaded_model2=pickle.load(open(r"C:\AI_Learing_Folder\Week3_43_ML_Regression_Assignment\1_2_Code\RFR\final_random_forest_model.sav",'rb'))

Inp=[[25,23.5,1,0,0]]
result=loaded_model2.predict(Inp)

print(result)

'''
Output:
(.venv) PS C:\AI_Learing_Folder\SLR> python 5_4_Randomforest_main.py

[15034.6461856]
'''
'''
Sample input for reference:
      age     bmi  children  sex_male  smoker_yes
0      19  27.900         0     False        True
1      18  33.770         1      True       False
2      28  33.000         3      True       False
3      33  22.705         0      True       False
4      32  28.880         0      True       False
'''