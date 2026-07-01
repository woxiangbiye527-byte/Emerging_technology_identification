# -*- coding: utf-8 -*-
import re
def tec_value_get_patent(file_path):
    with open(file_path,mode='r',encoding='utf-8')as f:
        inde_claim = {}
        for  ab in f.read().split('END____')[:-1]:
            patent_id = ab.split('	')[0]
            try:
                detail_descri = ab.split('DETAILED DESCRIPTION - ')[1].split('   DESCRIPTION OF DRAWING(S) - ')[0]
                if re.match('INDEPENDENT CLAIMS', detail_descri):
                    num_of_inde_claim = len(detail_descri.split(';'))#\n
                    inde_claim[patent_id] = num_of_inde_claim
                else:
                    inde_claim[patent_id] = 1
            except(IndexError):
                inde_claim[patent_id] = 0
    return inde_claim
                #print(inde_claim)
file_path0= '专利权利数/NC统计语料//topic77.txt'
'''
file_path1 = '专利权利数/NC统计语料//topic9.txt'
file_path2 = 'ti_ab_text15.txt'
file_path3 = 'ti_ab_text16.txt'
file_path4 = 'ti_ab_text17.txt'
file_path5 = 'ti_ab_text18.txt'
file_path6 = 'ti_ab_text19.txt'
'''
file_path_list = [file_path0]
#file_path_list = [file_path0, file_path1, file_path2, file_path3, file_path4, file_path5, file_path6]
for i in file_path_list:
    x=i.split('//')[1].split('.')[0]
    #with open(i[:20]+'权利数.txt',mode='w',encoding='utf-8')as f:
    #with open('专利权利数/NC统计结果/'+i.split('//')[1].split('.')[0] + '权利数.txt', mode='w', encoding='utf-8')as f:
    with open('专利权利数/NC统计结果/'+ '权利数汇总.txt', mode='a', encoding='utf-8')as f:
        for i,l in tec_value_get_patent(i).items():
            f.write(x+' END____'+i+' : '+str(l)+'\n')

