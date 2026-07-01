import os
import pandas as pd

'''
path ="E:/毕业论文实验/Data/合并/4.6短语词组/2016指标统计/paper指标统计/源文件/try"
files= os.listdir(path)
for file in files:
    print(file)
    data=pd.read_excel(path+'\\'+file,'savedrecs',usecols=['TC','PY'])#sheet_name='savedrecs',
    #print(type(data))
    df1=data['PY']
    df2=data['TC']
    print(data)#只打印TC列数据
    #x=len(data['TC'])
    #print(x)
    list2=[]
    for y in df1:
        for c in df2:
            list1=[2015,2016,2017,2018,2019,2020,2021]
            #for y in list1:
            if y==2021:
                list2.append(c)
                #print(len(list2))
        print(list2)
                #z=sum(list2)
                #print(zip(y,z))
        #list.append(i)
        #print(list)
    #未修改成功
'''
'''
#尝试2：先提取出特定列（PY,TC),然后对文本中的PY计数，对TC求和
path ="源文件"
files= os.listdir(path)
#f=open('2016被引/topic8.txt','w',encoding='utf-8')
for file in files:
    print(file)
    data=pd.read_excel(path+'\\'+file,'savedrecs',usecols=[32,45])
#data=pd.read_excel('E:/毕业论文实验/Data\合并/4.6短语词组/2016指标统计/paper指标统计/源文件/topic8.xls','savedrecs',usecols=[44,45])#index_col=1表示提取出的两列中，以第一列作为行索引
    #print(type(data))
    print(data)#数据结构：索引为年份，第二列（1）为被引数
with open(files[:]+'被引数.txt',mode='w',encoding='utf-8')as f:
        f.write(str(data)+'\n')#str(str(row).split('\n\n'))
f.close()
'''
#将所有结果存入一个excel中（可行）
import pandas as pd
#显示所有列2
pd.set_option('display.max_columns',None)
#显示所有行
pd.set_option('display.max_rows',None)
#f=pd.read_excel('2016被引/被引统计2.xls','a',encoding='utf-8')
#f=open('2016被引/topic60.xls','w',encoding='utf-8')
data=pd.read_excel("2016被引/源文件/topic91.xls",'savedrecs',header=None,skiprows =1,usecols=[32,45])#index_col=1表示提取出的两列中，以第一列作为行索引
#print(type(data))
print(data)#数据结构：索引为年份，第二列（1）为被引数
#追加写入excel
with pd.ExcelWriter('2016被引/合并excel/TC-PY.xlsx',engine='openpyxl',mode='a') as f:
    data.to_excel(f,sheet_name='topic91',index=false)
#f.write('topic91'+str(data)+'\n')#str(str(row).split('\n\n'))
#f.close()
''' 
#对被引数求和
#print(data['PY'])
list1=[]
list2=[]
for i in data['PY']:
    list1.append(i)
print(list1)
for y in  data['TC']:
    list2.append(y)
print(list2)
#创建字典的思路
#dict1=dict(zip(list1,list2))
#dict1=dict(zip([2020, 2021, 2020, 2021, 2021, 2020],[3, 0, 34, 1, 0, 0]))#键不唯一，不能实现
for each in zip([2020, 2021, 2020, 2021, 2021, 2020],[3, 0, 34, 1, 0, 0]):
    print(each)
    for i in each:
        if i==2020:
            print(sum(each))  # 对元组内部元素进行的求和
'''
''' 
#step2:可以在提取出的文本中进行各年份数量统计（但可能统计到非年份字段包含的年份信息）
f=open('2016被引/topic8.txt','r',encoding='utf-8')
txt=str(f.read())
list=['2015','2016','2017','2018','2019','2020','2021']
for i in list:
    count=txt.count(i)
    print('year_num:'+i)
    print(count)
'''


