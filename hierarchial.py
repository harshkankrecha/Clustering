import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict


class HierarchialClustering:
    def __init__(self,X,r):       
        self.r = r   
        self.num_clusters = len(r)
        self.distances = {}
        self.X = X
        self.cluster_groups = {}
        self.loss = []
        
    def fit_predict(self):
        for i in range(self.X.shape[0]):
            self.cluster_groups[i]=[self.X[i]]
        for c1 in self.cluster_groups:
            for c2 in self.cluster_groups:
                if c1!=c2:
                    self.distances[(c1,c2)]=self.calculate_distance(c1,c2)
        #print(self.distances)
        while self.num_clusters>1:
            print('Clusters remaining:',self.num_clusters)
            self.loss.append(self.calculate_loss())
            # merge clusters
            self.merge_clusters()
            self.num_clusters-=1
            # update proximity matrix
            self.distances = self.update_distances()
            # print(len(self.cluster_groups))
            # print(self.cluster_groups)
        return (self.cluster_groups,self.loss)
            
    def merge_clusters(self):
        min_dist,c1,c2 = float('inf'),-1,-1
        for k in self.distances:
            cur_dist = self.distances[k]
            if cur_dist<min_dist:
                min_dist=cur_dist
                c1,c2=min(k[0],k[1]),max(k[0],k[1])
        self.cluster_groups[c1]+=self.cluster_groups[c2]
        print(f"{c1} and {c2} are merged")
        del self.cluster_groups[c2]
    
    def update_distances(self):
        new_distances = {}
        for c1 in self.cluster_groups:
            for c2 in self.cluster_groups:
                if c1!=c2:
                    cur_dist = self.calculate_distance(c1,c2)
                    new_distances[(c1,c2)] = cur_dist
        return new_distances
    
    def calculate_distance(self,c1,c2):
        p1 = self.cluster_groups[c1]
        p2 = self.cluster_groups[c2]
        min_dist = float('inf')
        for x in p1:
            for y in p2:
                cur_dist = np.sqrt(np.dot(x-y,x-y))
        if cur_dist<min_dist:min_dist = cur_dist
        return min_dist
    
    def calculate_loss(self):
        loss=0
        for c in self.cluster_groups:
            mean = self.calculate_center(c)
            for x in self.cluster_groups[c]:
                loss+=np.sqrt(np.dot(mean-x,mean-x))
        return loss

    def calculate_center(self,c):
        return np.mean(self.cluster_groups[c],axis=0)
        



                    
                

                    







