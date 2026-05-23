import numpy as np
import matplotlib.pyplot as plt
import random


class KMeansClustering:
    def __init__(self,num_clusters,max_iters):
        self.num_clusters = num_clusters
        self.max_iters = max_iters
        self.centroids = None
    
    def fit_predict(self,X):
        random_indexes = random.sample(range(0,X.shape[0]),self.num_clusters)
        self.centroids = X[random_indexes]
        for _ in range(self.max_iters):
            # assign clusters
            centroid_group = self.assign_clusters(X,self.centroids)
            # move centroids
            old_centroids = self.centroids
            self.centroids = self.move_centroids(X,centroid_group)            
            # check finish
            if (old_centroids == self.centroids).all():
                break
            
        return centroid_group 
    
    def assign_clusters(self,X,centroids):
        centroid_group = []
        distance = []
        for point in X:
            for centroid in centroids:
                cur_dist = np.sqrt(np.dot(point-centroid,point-centroid))
                distance.append(cur_dist)
            min_dist = min(distance)
            min_dist_idx = distance.index(min_dist)
            centroid_group.append(min_dist_idx)
            distance.clear()
        return np.array(centroid_group)
    
    def move_centroids(self,X,cluster_group):
        cluster_type = np.unique(cluster_group)
        new_centroids = []
        for type in cluster_type:
            new_centroids.append(X[cluster_group==type].mean(axis=0))
        return np.array(new_centroids)



