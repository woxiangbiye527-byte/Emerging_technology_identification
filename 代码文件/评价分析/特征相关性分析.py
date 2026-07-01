import pandas as pd
import numpy as np
from sklearn.linear_model import Lasso

inputFile='相关性分析1.csv'#data.csv
data=pd.read_csv(inputFile)
#求x之间的相关性
perx=data.iloc[:, :4].corr()
print(perx)
#求x与y之间的相关性
pery=data.corr()
pery.iloc[0, :]
#print(per.iloc[0, :])
print(pery)
''' 
#关键特征筛选
lasso=Lasso(100)#决定压缩效果，一般是越大越好100，1000，10000
lasso.fit(data.iloc[:, :5],data['y'])
mask=lasso.coef_ !=0
new_reg_data=data.loc[:, mask]
#new_reg_data.to_csv('new_reg_data.csv')
print(new_reg_data)
'''