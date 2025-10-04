#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Mar  8 13:03:36 2024

@author: jeffreyhu
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math

def normalize(values, dataset):
    #return (values-np.mean(dataset))/np.std(dataset)
    return values

def neighbor(dataframe, testx, testy, k, testset):
    global dist
    distancesX = abs(normalize(dataframe[dataframe.columns[0]].values, dataframe[dataframe.columns[0]].values)-normalize(testx, testset[testset.columns[0]].values))
    distancesY = abs(normalize(dataframe[dataframe.columns[1]].values, dataframe[dataframe.columns[1]].values)-normalize(testy, testset[testset.columns[1]].values))
    dist = (distancesX**2 + distancesY**2)**0.5
    #print([np.argsort(dist)[0:k]])
    #np.argsort(dist)
    bins = np.bincount(dataframe[dataframe.columns[2]][np.argsort(dist)[0:k]])
    #bins = np.bincount(dataframe.loc[np.argsort(dist)[0:k]].at[dataframe.columns[2]])
    return np.argmax(bins)

def kNeighbor(d,t,k):
    ans = []
    for i in range(t.shape[0]):
        ans.append(neighbor(d, t[t.columns[0]].values[i], t[t.columns[1]].values[i], k, t))
    return ans

def getConfused(d, predict):
    #print(predict)
    confuse = [0,0,0,0]
    for i in range(len(predict)):
        if predict[i]==d[d.columns[2]].values[i]:
            if predict[i] == 0: confuse[3] += 1
            else: confuse[0] +=1
        else:
            if predict[i] == 0: confuse[1] += 1
            else: confuse[2] +=1
    precision = confuse[0]/(confuse[0]+confuse[1])
    recall = confuse[0]/(confuse[0]+confuse[2])

    print(confuse)
    print((confuse[0] + confuse[3])/sum(confuse))
    print(precision)
    print(recall)
    print((2*precision*recall)/(precision + recall))

def fold(d, folds):
    global notFold
    results = []
    xSlices = d.shape[0]/folds
    for ff in range(folds):
        notFold = d.drop(np.arange(ff*xSlices,(ff+1)*xSlices)).reset_index(drop = True)
        yesFold = d.iloc[np.arange(ff*xSlices,(ff+1)*xSlices)]
        results.append([notFold,yesFold])
    return results
        


fileName = "Data/" + input("What is the file name? ")
data = pd.read_csv(fileName)
#testName = "Data/" + input("What is the file name? ")
#test = pd.read_csv(fileName)

#get folds
folding = fold(data,5)

ks = [1,3,5,7,9]
for halpMe in ks:
    for ind in range(5):
        print(f"{halpMe} {ind}")
        getConfused(folding[ind][1], kNeighbor(folding[ind][0], folding[ind][1], halpMe))
    
#print(kNeighbor(test,test,3))
#print(test.shape[0])
