import pandas as pd
#用于求整体数据集上的误差或训练集的误差
from math import sqrt
from sklearn.metrics import r2_score
from pathlib import Path
'''
target =[0.00054657]
prediction =[0.00831629]
'''
inputFile=Path(__file__).resolve().parent / '预测vs真实3.csv'
data=pd.read_csv(inputFile,index_col=0,encoding='ANSI')
data_tr=data.loc[range(0,29)].copy()
target =data_tr['real-PPI1']
prediction =data_tr['pred-PPI4']
#数据集足够大后，再来评价
error = []
for i in range(len(target)):
    error.append(target[i] - prediction[i])
print("Errors: ", error,len(error))
#print(error)
squaredError = []
absError = []
for val in error:
    squaredError.append(val * val)# target-prediction之差平方
    absError.append(abs(val)) # 误差绝对值
#print("Square Error: ", squaredError)
#print("Absolute Value of Error: ", absError)
print('误差分析：')

print("MSE = ", sum(squaredError) / len(squaredError)) # 均方误差MSE
print("RMSE = ", sqrt(sum(squaredError) / len(squaredError)))  # 均方根误差RMSE
print("MAE = ", sum(absError) / len(absError))  # 平均绝对误差MAE
'''
print("MSE = ", (sum(squaredError) / len(squaredError)*10)) # 均方误差MSE
print("RMSE = ", sqrt((sum(squaredError) / len(squaredError)*10)))  # 均方根误差RMSE
print("MAE = ", (sum(absError) / len(absError))*10)  # 平均绝对误差MAE
'''
print('R_score =',r2_score(target,prediction))
