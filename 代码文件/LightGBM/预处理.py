import csv
text_list = []
with open('./dataset/Data2016_2021.csv')as f:
    f_csv = csv.reader(f)
    ten_short_list = []
    count = 0
    for row in f_csv:
        ten_short_list.append(row[:])
        count = count +1
        if  count==3:
            text_list.append(ten_short_list)
            ten_short_list = []
            count = 0
    text_list.append(ten_short_list)
with open('./dataset/Data2016_2021(2).csv','w')as f:
    f_csv = csv.writer(f)
    f_csv.writerows(text_list)
