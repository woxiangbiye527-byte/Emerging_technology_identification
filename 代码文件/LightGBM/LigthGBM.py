import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
#from sklearn.preprocessing import Imputer
from sklearn.impute import SimpleImputer
from math import sqrt
from sklearn.metrics import r2_score
# 1.读文件
BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "result"
RESULT_DIR.mkdir(exist_ok=True)
data = pd.read_csv(BASE_DIR / 'dataset' / 'Data2016_2021_train.csv')
# 2.切分数据输入：特征 输出：预测目标变量
y = data.Escore
X = data.drop(['Escore'], axis=1).select_dtypes(exclude=['object'])

# 3.切分训练集、测试集,切分比例7.5 : 2.5
train_X, test_X, train_y, test_y = train_test_split(X.values, y.values, test_size=0.303)

# 4.空值处理，默认方法：使用特征列的平均值进行填充
my_imputer =SimpleImputer()
#my_imputer = Imputer()
train_X = my_imputer.fit_transform(train_X)
test_X = my_imputer.transform(test_X)

# 5.调用LightGBM模型，使用训练集数据进行训练（拟合）
# Add verbosity=2 to print messages while running boosting
my_model = lgb.LGBMRegressor(objective='regression', num_leaves=30, learning_rate=0.01, n_estimators=20,
                             verbosity=2)
my_model.fit(train_X, train_y, verbose=False)

# 6.使用模型对测试集数据进行预测
predictions = my_model.predict(test_X)
#7.打印结果
print('预测值：',predictions,len(predictions))
print('真实值：',test_y,len(test_y))
'''
#8.存储结果
f1 = open('./result/y(pred).csv', 'a', encoding='utf-8')
f2 = open('./result/y(real).csv', 'a', encoding='utf-8')
f1.write(str(predictions) + '\n')
f2.write(str(test_y) + '\n')
'''
''' 
#9.对模型的预测结果进行评判（平均绝对误差）
print("Mean Absolute Error : " + str(mean_absolute_error(predictions, test_y)))
print("Mean Squared Error : " + str(mean_squared_error(predictions, test_y)))
print("Sqrt Mean Squared Error : " + str(sqrt(mean_squared_error(predictions, test_y))))
'''
#10.误差评价2
target =list(test_y)
prediction =list(predictions)
error = []
for i in range(len(target)):
    error.append(target[i] - prediction[i])
#print("Errors: ", error)
#print(error)
squaredError = []
absError = []
for val in error:
    squaredError.append(val * val)# target-prediction之差平方
    absError.append(abs(val))  # 误差绝对值
#print("Square Error: ", squaredError)
#print("Absolute Value of Error: ", absError)
print('误差分析2：')
''' 
print("MSE = ", sum(squaredError) / len(squaredError))# 均方误差MSE*10
print("RMSE = ", sqrt((sum(squaredError) / len(squaredError)))) # 均方根误差RMSE*10)
print("MAE = ", sum(absError) / len(absError))
'''
#增加比例
print("MSE = ", (sum(squaredError) / len(squaredError)*10)) # 均方误差MSE
print("RMSE = ", sqrt((sum(squaredError) / len(squaredError)*10)))  # 均方根误差RMSE
print("MAE = ", (sum(absError) / len(absError))*10)  # 平均绝对误差MAE
'''

print('RMSE =',sqrt(mean_squared_error(test_y,predictions)*10))
print("MAE = ", mean_absolute_error(test_y,predictions)*10)
'''
print('R_score =',r2_score(test_y,predictions))


