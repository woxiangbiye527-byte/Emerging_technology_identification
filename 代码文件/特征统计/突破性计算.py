# -*- coding:utf-8 -*-
import pandas as pd
file = "report2.xls"#paper.xls
def breakthrough(year1,year2):
    data = pd.read_excel(file,sheet_name='Sheet3',header=0,index_col=0)#Sheet2
    i = 0
    for word1 in data.loc[year1]:
        for word2 in data.loc[year2]:
            if word1 == word2:
                i = i+1
    return i
#print(breakthrough('2011年topic9','2013年topic9'))
data2 = pd.read_excel(file, sheet_name='Sheet1')#Sheet1
list1 = []
#print(data2)
for index,row in data2.iterrows():
    print(row)
    #rint(breakthrough(row['year1'],row['year2']))
    list1.append(breakthrough(row['year1'],row['year2']))
print(list1)




