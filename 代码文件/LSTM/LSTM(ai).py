# -*- coding:utf-8 -*-
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from math import sqrt
#from tensorflow.keras.layers.experimental import preprocessing
from zipfile import ZipFile
import os
import argparse
from pathlib import Path
#输出不省略
pd.set_option('display.width', 10000)
pd.set_option('display.max_rows', None)
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "代码文件" / "数据"
parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "new result"))
parser.add_argument("--prefix", default="")
parser.add_argument("--no-show", action="store_true")
args = parser.parse_args()
RESULT_DIR = Path(args.output_dir)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
csv_path = DATA_DIR / "Data_2016-2021new.csv" # Escore已经重新计算并替换（把三种数据看作一种）
df = pd.read_csv(csv_path)
#特征项可视化
titles = [
'时间',
'总分数',
'report分数',
'发表量',
'文档频率',
'学科类别数',
'合作作者数',
'来源机构数',
'report页数',
'paper分数',
'paper页数',
'发表量',
'文档频率',
'引用参考文献数',
'被引数2',
'使用次数2',
'基金和资助数量',
'wos类别数',
'研究领域数',
'patent分数',
'申请量',
'文档频率',
'引用文献数',
'引用专利数',
'德温特分类代码',
'德温特手工代码',
'国际分类号',
'权利要求数',
'发明人',
'专利权人',
'专利号',
'paper-patent分数',
'paper-report分数',
'patent-report分数',
]
feature_keys = [
'Date Time',
'Escore',
'report Escore',
'report Publication',
'report df',
'SubjectCategory',
'CorporateAuthors',
'SourceAgency',
'report PageCount',
'paper Escore',
'paper PageCount',
'paper Publication ',
'paper df',
'Cited Reference',
'Times Cited',
'Usage Count',
'Funding Orgs',
'WoS Categories',
'Research Areas',
'patent Escore',
'patent Publication',
'patent df',
'CR',
'CP',
'DC',
'MC',
'IP',
'NC',
'AU',
'AE',
'PN',
'paper-patent Escore',
'paper-report Escore',
'patent-report Escore',
]
''' 
colors = [
    "blue",
    "orange",
    "green",
    "red",
    "purple",
    "brown",
    "pink",
    "gray",
    "olive",
    "cyan",
]
'''
date_time_key = "Date Time"
'''
def show_raw_visualization(data):
    time_data = data[date_time_key]
    fig, axes = plt.subplots(
        nrows=7, ncols=2, figsize=(15, 20), dpi=80, facecolor="w", edgecolor="k"
    )
    for i in range(len(feature_keys)):
        key = feature_keys[i]
        c = colors[i % (len(colors))]
        t_data = data[key]
        t_data.index = time_data
        t_data.head()
        ax = t_data.plot(
            ax=axes[i // 2, i % 2],
            color=c,
            title="{} - {}".format(titles[i], key),
            rot=25,
        )
        ax.legend([titles[i]])
    plt.tight_layout()
show_raw_visualization(df)
'''
'''
#特征相关性
def show_heatmap(data):
    plt.matshow(data.corr())
    plt.xticks(range(data.shape[1]), data.columns, fontsize=14, rotation=90)
    plt.gca().xaxis.tick_bottom()
    plt.yticks(range(data.shape[1]), data.columns, fontsize=14)
    cb = plt.colorbar()
    cb.ax.tick_params(labelsize=14)
    plt.title("Feature Correlation Heatmap", fontsize=14)
    plt.show()
show_heatmap(df)
'''
#预处理(参数设置，核心地方）
#参数设置
split_fraction = 0.849#数据集划分比例
train_split = int(split_fraction * int(df.shape[0]))
step = 1#构建序列时，采样频率（每次读取1条数据/1行）
past = 3#输入的每个序列的长度
future =2#预测3个时间间隔以后的值（第3年的值）.0:表示下一年；1表示下两年；2表示下三年(间隔三年)-已经再次验证，没有问题***
learning_rate = 0.001
batch_size =14#每批次读取的样本（相对于序列集而言）个数，例如每次读取10个序列，就是60条数据  **问题：128是指多少行
epochs =4
#标准化(归一化)***
def normalize(data, train_split):
    data_mean = data[:train_split].mean(axis=0)
    data_std = data[:train_split].std(axis=0)
    value_real=(data - data_mean) / data_std
    return (data - data_mean) / data_std

print(
    "The selected parameters are:",
    ", ".join([titles[i] for i in [1,10,11,13,14,15,16,17,18,20,22,23,24,25,26,27,28,29,30]]),
)
selected_features = [feature_keys[i] for i in  [1,10,11,13,14,15,16,17,18,20,22,23,24,25,26,27,28,29,30]]#选择作为变量的参数索引
features = df[selected_features]
features.index = df[date_time_key]
features.head()

features = normalize(features.values, train_split)
features = pd.DataFrame(features)
features.head()

train_data = features.loc[0 :train_split-1]#已更改***  train_split - 1
val_data = features.loc[train_split:]
'''
f=open('验证集504-593(2).csv','w')
f2=open('训练集集0-503(2).csv','w')
#print('查看验证集：',val_data)
f.write(str(val_data))
f2.write(str(train_data))
'''
#训练数据集构建(修改核心处)
#start = past + future
#end = start + train_split
start = past + future+1#20号修改***
end = train_split
x_train = train_data[[i for i in range(19)]].values#特征的个数
y_train = features.iloc[start:end][[0]]#0的含义是被预测特征所在位置的列序号
sequence_length =int(past/step)#每个序列的长度(1个序列包含多少个tiemstep)

dataset_train = keras.preprocessing.timeseries_dataset_from_array(
    x_train,
    y_train,
    sequence_length=sequence_length,
    sequence_stride=past,
    sampling_rate=step,
    batch_size=batch_size,
)
#验证数据集构建(修改核心,决定输入、输出)
#x_end = len(val_data) - past - future
#label_start = train_split + past + future
x_end = len(val_data)
label_start = train_split + past + future#20号更改
x_val = val_data.iloc[:x_end][[i for i in range(19)]].values#表示变量x的个数
y_val = features.iloc[label_start:][[0]]#1的含义是被预测特征所在索引位置，最后一列index

dataset_val = keras.preprocessing.timeseries_dataset_from_array(
    x_val,
    y_val,
    sequence_length=sequence_length,
    sequence_stride=past,
    sampling_rate=step,
    batch_size=batch_size,
)
for batch in dataset_train.take(1):
    inputs, targets = batch
    print("Input shape:", inputs.numpy().shape)
    print("Target shape:", targets.numpy().shape)
    #训练模型
    inputs = keras.layers.Input(shape=(inputs.shape[1], inputs.shape[2]))
    lstm_out = keras.layers.LSTM(32)(inputs)#32表示units的层数
    outputs = keras.layers.Dense(1)(lstm_out)#输出的维度=输入的维度（指第一维度，因为每次输入一个序列，所以是1维）-全连接层，控制输出维度
    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate), loss="mse")
    model.summary()
    #必要时中断训练过程
    path_checkpoint = RESULT_DIR / f"{args.prefix}model_checkpoint.PP0"
    es_callback = keras.callbacks.EarlyStopping(monitor="val_loss", min_delta=0, patience=5)
    modelckpt_callback = keras.callbacks.ModelCheckpoint(
        monitor="val_loss",
        filepath=path_checkpoint,
        verbose=1,
        save_weights_only=True,
        save_best_only=True,
    )

    history = model.fit(
        dataset_train,
        epochs=epochs,
        validation_data=dataset_val,
        callbacks=[es_callback, modelckpt_callback],
    )
    #可视化损失值
    def visualize_loss(history, title):
        loss = history.history["loss"]
        val_loss = history.history["val_loss"]
        epochs = range(len(loss))
        plt.figure()
        plt.plot(epochs, loss, "b", label="Training loss")
        plt.plot(epochs, val_loss, "r", label="Validation loss")
        plt.title(title)
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend()
        if args.no_show:
            plt.savefig(RESULT_DIR / f"{args.prefix}loss.png", dpi=200, bbox_inches="tight")
            plt.close()
        else:
            plt.show()
    visualize_loss(history, "Training and Validation Loss")
    #验证训练后的模型
    def show_plot(plot_data, delta, title):
        labels = ["History", "True Future", "Model Prediction"]
        marker = [".-", "rx", "go"]
        time_steps = list(range(-(plot_data[0].shape[0]), 0))
        if delta:
            future = delta
        else:
            future = 0
        plt.title(title)
        for i, val in enumerate(plot_data):
            if i:
                plt.plot(future, plot_data[i], marker[i], markersize=10, label=labels[i])
            else:
                plt.plot(time_steps, plot_data[i].flatten(), marker[i], label=labels[i])
        plt.legend()
        plt.xlim([time_steps[0], (future + 5) * 2])
        plt.xlabel("Time-Step")
        if args.no_show:
            plt.savefig(RESULT_DIR / f"{args.prefix}{title}.png", dpi=200, bbox_inches="tight")
            plt.close()
        else:
            plt.show()
        return
    for x, y in dataset_val.take(3):#这里的5是来自验证集的5次预测，每次输入样本数=batch_size(序列个数)
        result = model.predict(x)  # 预测结果
        print('预测x: ','\n',x)
        show_plot(
            [x[0][:,3].numpy(), y[0].numpy(), model.predict(x)[0]],#更改了数值2和3（原来为1，12）***
            3,
            "two Step Prediction",
        )
        # 打印验证结果
        # print(y)
        print('real: ',len(y),'\n',y)
        #print(result)
        print('pred:',len(result),'\n',result)
        f1 = open(RESULT_DIR / f'{args.prefix}y(pred)PP1.csv','a', encoding='utf-8')
        f2 = open(RESULT_DIR / f'{args.prefix}y(real)PP1.csv', 'a', encoding='utf-8')
        f1.write(str(result)+'\n')
        f2.write(str(y)+'\n')



