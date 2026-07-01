#1.多源数据***
#(1)输入单数据源分数2，9，19--[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30]
#(2)不输入单数据源分数，去掉2，9，19--[1,3,4,5,6,7,8,10,11,12,13,14,15,16,17,18,20,21,22,23,24,25,26,27,28,29,30]
#对比结果
#三种数据且含单一数据源分数
print(
    "The selected parameters are:",
    ", ".join([titles[i] for i in [1,2,3,5,6,7,8,9,20,22,23,24,25,26,27,28,29,30,10,11,13,14,15,16,17,18,19]]),
)
selected_features = [feature_keys[i] for i in [1,2,3,5,6,7,8,9,20,22,23,24,25,26,27,28,29,30,10,11,13,14,15,16,17,18,19]]#选择作为变量的参数索引
features = df[selected_features]
features.index = df[date_time_key]
features.head()

x_train = train_data[[i for i in range(27)]].values#特征的个数
y_train = features.iloc[start:end][[0]]#0的含义是被预测特征所在索引位置列index
sequence_length =int(past/step)#每个序列的长度(1个序列包含多少个tiemstep)

path_checkpoint = "model_checkpoint.h"

f1 = open('y(pred)多源数据30.csv', 'a', encoding='utf-8')
f2 = open('y(real)多源数据30.csv', 'a', encoding='utf-8')

#三种数据源且不要单一数据源score
print(
    "The selected parameters are:",
    ", ".join([titles[i] for i in [1,3,5,6,7,8,20,22,23,24,25,26,27,28,29,30,10,11,13,14,15,16,17,18]]),
)
selected_features = [feature_keys[i] for i in [1,3,5,6,7,8,20,22,23,24,25,26,27,28,29,30,10,11,13,14,15,16,17,18]]#选择作为变量的参数索引
features = df[selected_features]
features.index = df[date_time_key]
features.head()

x_train = train_data[[i for i in range(24)]].values#特征的个数
y_train = features.iloc[start:end][[0]]#0的含义是被预测特征所在索引位置列index
sequence_length =int(past/step)#每个序列的长度(1个序列包含多少个tiemstep)

path_checkpoint = "model_checkpoint.h1"

f1 = open('y(pred)多源数据27.csv', 'a', encoding='utf-8')
f2 = open('y(real)多源数据27.csv', 'a', encoding='utf-8')

#2.report
print(
    "The selected parameters are:",
    ", ".join([titles[i] for i in [1,3,5,6,7,8]]),
)
selected_features = [feature_keys[i] for i in  [1,3,5,6,7,8]]#选择作为变量的参数索引
features = df[selected_features]
features.index = df[date_time_key]
features.head()

x_train = train_data[[i for i in range(6)]].values#特征的个数
y_train = features.iloc[start:end][[0]]#0的含义是被预测特征所在索引位置列index
sequence_length =int(past/step)#每个序列的长度(1个序列包含多少个tiemstep)

path_checkpoint = "model_checkpoint.h3"

f1 = open('y(pred)report.csv', 'a', encoding='utf-8')
f2 = open('y(real)report.csv', 'a', encoding='utf-8')

#3.patent
print(
    "The selected parameters are:",
    ", ".join([titles[i] for i in [1,20,22,23,24,25,26,27,28,29,30]]),
)
selected_features = [feature_keys[i] for i in [1,20,22,23,24,25,26,27,28,29,30]]#选择作为变量的参数索引
features = df[selected_features]
features.index = df[date_time_key]
features.head()

x_train = train_data[[i for i in range(11)]].values#特征的个数
y_train = features.iloc[start:end][[0]]#0的含义是被预测特征所在索引位置列index
sequence_length =int(past/step)#每个序列的长度(1个序列包含多少个tiemstep)

path_checkpoint = "model_checkpoint.h4"

f1 = open('y(pred)patent.csv', 'a', encoding='utf-8')
f2 = open('y(real)patent.csv', 'a', encoding='utf-8')

#4.paper
print(
    "The selected parameters are:",
    ", ".join([titles[i] for i in [1,10,11,13,14,15,16,17,18]]),
)
selected_features = [feature_keys[i] for i in  [1,10,11,13,14,15,16,17,18]]#选择作为变量的参数索引
features = df[selected_features]
features.index = df[date_time_key]
features.head()

x_train = train_data[[i for i in range(9)]].values#特征的个数
y_train = features.iloc[start:end][[0]]#0的含义是被预测特征所在索引位置列index
sequence_length =int(past/step)#每个序列的长度(1个序列包含多少个tiemstep)

path_checkpoint = "model_checkpoint.h2"

f1 = open('y(pred)paper.csv', 'a', encoding='utf-8')
f2 = open('y(real)paper.csv', 'a', encoding='utf-8')

#两种数据源组合对比，验证哪几种对分数影响最大
#1.paper+patent
print(
    "The selected parameters are:",
    ", ".join([titles[i] for i in [1,10,11,13,14,15,16,17,18,20,22,23,24,25,26,27,28,29,30]]),
)
selected_features = [feature_keys[i] for i in  [1,10,11,13,14,15,16,17,18,20,22,23,24,25,26,27,28,29,30]]#选择作为变量的参数索引
features = df[selected_features]
features.index = df[date_time_key]
features.head()

x_train = train_data[[i for i in range(19)]].values#特征的个数
y_train = features.iloc[start:end][[0]]#0的含义是被预测特征所在索引位置列index
sequence_length =int(past/step)#每个序列的长度(1个序列包含多少个tiemstep)

path_checkpoint = "model_checkpoint.h5"

f1 = open('y(pred)paper-patent.csv', 'a', encoding='utf-8')
f2 = open('y(real)paper-petent.csv', 'a', encoding='utf-8')
#2.paper+report****
print(
    "The selected parameters are:",
    ", ".join([titles[i] for i in [1,10,11,13,14,15,16,17,18,3,5,6,7,8]]),
)
selected_features = [feature_keys[i] for i in  [1,10,11,13,14,15,16,17,18,3,5,6,7,8]]#选择作为变量的参数索引
features = df[selected_features]
features.index = df[date_time_key]
features.head()

x_train = train_data[[i for i in range(14)]].values#特征的个数
y_train = features.iloc[start:end][[0]]#0的含义是被预测特征所在索引位置列index
sequence_length =int(past/step)#每个序列的长度(1个序列包含多少个tiemstep)

path_checkpoint = "model_checkpoint.h6"

f1 = open('y(pred)paper-report.csv', 'a', encoding='utf-8')
f2 = open('y(real)paper-report.csv', 'a', encoding='utf-8')
#3.patent+report***
print(
    "The selected parameters are:",
    ", ".join([titles[i] for i in [1,20,22,23,24,25,26,27,28,29,30,3,5,6,7,8]]),
)
selected_features = [feature_keys[i] for i in  [1,20,22,23,24,25,26,27,28,29,30,3,5,6,7,8]]#选择作为变量的参数索引
features = df[selected_features]
features.index = df[date_time_key]
features.head()

x_train = train_data[[i for i in range(16)]].values#特征的个数
y_train = features.iloc[start:end][[0]]#0的含义是被预测特征所在索引位置列index
sequence_length =int(past/step)#每个序列的长度(1个序列包含多少个tiemstep)

path_checkpoint = "model_checkpoint.h7"

f1 = open('y(pred)patent-report.csv', 'a', encoding='utf-8')
f2 = open('y(real)patent-report.csv', 'a', encoding='utf-8')

#测试哪些特征对patent的分数有负向影响？
#1.三种数据源时-去掉22-引用文献数，23-引用专利数
print(
    "The selected parameters are:",
    ", ".join([titles[i] for i in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,24,25,26,27,28,29,30]]),
)
selected_features = [feature_keys[i] for i in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,24,25,26,27,28,29,30]]#选择作为变量的参数索引
features = df[selected_features]
features.index = df[date_time_key]
features.head()

x_train = train_data[[i for i in range(28)]].values#特征的个数
y_train = features.iloc[start:end][[0]]#0的含义是被预测特征所在索引位置列index
sequence_length =int(past/step)#每个序列的长度(1个序列包含多少个tiemstep)

path_checkpoint = "model_checkpoint.h8"

f1 = open('y(pred)patent不全.csv', 'a', encoding='utf-8')
f2 = open('y(real)patent不全.csv', 'a', encoding='utf-8')

#2.在上面基础上，把页数（paper,report)去掉--效果变差***
print(
    "The selected parameters are:",
    ", ".join([titles[i] for i in [1,2,3,4,5,6,7,9,11,12,13,14,15,16,17,18,19,20,21,24,25,26,27,28,29,30]]),
)
selected_features = [feature_keys[i] for i in [1,2,3,4,5,6,7,9,11,12,13,14,15,16,17,18,19,20,21,24,25,26,27,28,29,30]]#选择作为变量的参数索引
features = df[selected_features]
features.index = df[date_time_key]
features.head()

x_train = train_data[[i for i in range(26)]].values#特征的个数
y_train = features.iloc[start:end][[0]]#0的含义是被预测特征所在索引位置列index
sequence_length =int(past/step)#每个序列的长度(1个序列包含多少个tiemstep)

path_checkpoint = "model_checkpoint.h9"

f1 = open('y(pred)去掉4特征.csv', 'a', encoding='utf-8')
f2 = open('y(real)去掉4特征.csv', 'a', encoding='utf-8')

#3.三种数据源时-去掉22-引用文献数，23-引用专利数，25-手工代码
print(
    "The selected parameters are:",
    ", ".join([titles[i] for i in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,24,26,27,28,29,30]]),
)
selected_features = [feature_keys[i] for i in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,24,26,27,28,29,30]]#选择作为变量的参数索引
features = df[selected_features]
features.index = df[date_time_key]
features.head()

x_train = train_data[[i for i in range(27)]].values#特征的个数
y_train = features.iloc[start:end][[0]]#0的含义是被预测特征所在索引位置列index
sequence_length =int(past/step)#每个序列的长度(1个序列包含多少个tiemstep)

path_checkpoint = "model_checkpoint.h10"

f1 = open('y(pred)patent去3个.csv', 'a', encoding='utf-8')
f2 = open('y(real)patent去3个.csv', 'a', encoding='utf-8')
#3.三种数据源时-去掉22-引用文献数，23-引用专利数，28-发明人数
print(
    "The selected parameters are:",
    ", ".join([titles[i] for i in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,24,25,26,27,29,30]]),
)
selected_features = [feature_keys[i] for i in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,24,25,26,27,29,30]]#选择作为变量的参数索引
features = df[selected_features]
features.index = df[date_time_key]
features.head()

x_train = train_data[[i for i in range(27)]].values#特征的个数
y_train = features.iloc[start:end][[0]]#0的含义是被预测特征所在索引位置列index
sequence_length =int(past/step)#每个序列的长度(1个序列包含多少个tiemstep)

path_checkpoint = "model_checkpoint.h11"

f1 = open('y(pred)patent去3-发明人.csv', 'a', encoding='utf-8')
f2 = open('y(real)patent去3-发明人.csv', 'a', encoding='utf-8')