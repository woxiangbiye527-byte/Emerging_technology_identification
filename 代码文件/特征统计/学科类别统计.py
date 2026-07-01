# -*- coding: utf-8 -*-
import re
import os
def tec_value_get_patent(file_path):
    with open(file_path,mode='r',encoding='utf-8')as f:
        inde_claim = {}
        for  ab in f.read().split('topic')[:-1]:
            patent_id = ab.split('	')[0]

            try:
                detail_descri = ab.split('NTIS Subject Category-')[1].split('topic')[0]#   keywords
                if re.match('count', detail_descri):
                    num_of_inde_claim = len(detail_descri.split('\n'))//2#(\n),-1
                    inde_claim[patent_id] = num_of_inde_claim
                else:
                    inde_claim[patent_id] = 1
            except(IndexError):
                inde_claim[patent_id] = 0
    return inde_claim
                #print(inde_claim)
file_path0= '学科类别数/学科类别数语料16/txt格式//topic91.txt'#一个一个文档计算，然后复制到topicx.xlsx文件即可计算出影响力
file_path_list = [file_path0]
'''
file_path1 = '学科类别数语料/topic4.txt'
file_path2 = '学科类别数语料/topic5.txt'
file_path3 = '学科类别数语料/topic6.txt'
file_path4 = '学科类别数语料/topic7.txt'
file_path5 = '学科类别数语料/topic8.txt'
file_path6 = '学科类别数语料/topic9.txt'
#file_path_list = [file_path0, file_path1, file_path2]
#file_path_list = [file_path0, file_path1, file_path2, file_path3, file_path4, file_path5]
'''
for i in file_path_list:
        x = i.split('//')[1].split('.')[0]
        #with open('学科类别数/学科类别统计结果16/'+x+'汇总结果.txt', mode='a', encoding='utf-8')as f:
        with open('学科类别数/学科类别统计结果16/'+x+'汇总结果1.csv',mode='a', encoding='utf-8')as f:
            for i, l in tec_value_get_patent(i).items():
                f.write(' topic' + i + ' : ' + str(l) + '\n')
'''
            with open(i[:20]+'report_Subject_Category.txt',mode='w',encoding='utf-8')as f:
            for i,l in tec_value_get_patent(i).items():
                f.write('END____'+i+': '+str(l)+'\n')
'''


