from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
from kMeans import KMeansClustering
from hierarchial import HierarchialClustering
import numpy as np


# centroids = [(-5,-5),(5,5)]
# cluster_std = [1,1]


# X,r = make_blobs(n_samples=10,cluster_std=cluster_std,centers=centroids,n_features=2,random_state=42)
# #print(r)
X = np.array([(-100,-100),(1,1),(2,0),(-100,-99),(-98,-100),(50,50),(50,51),(51,52)])
r = np.array([0,1,2,3,4,5,6,7])
hc = HierarchialClustering(X,r)
groups,loss = hc.fit_predict()
print(loss)

# plt.scatter(X[k_means== 0,0],X[k_means== 0,1],color='red')
# plt.scatter(X[k_means== 1,0],X[k_means== 1,1],color='blue')
# plt.show()