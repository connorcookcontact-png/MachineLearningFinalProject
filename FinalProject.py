import matplotlib.pyplot as plt
import pandas as pd
import pylab as pl
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn import linear_model
from sklearn.metrics import r2_score
from sklearn import preprocessing
import math
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import os
from sklearn import linear_model
from sklearn.preprocessing import PolynomialFeatures

print("Start")




script_dir = os.path.dirname(__file__) # Better way of finding the data file
file_path = os.path.join(script_dir, "data.txt")

data = pd.read_csv(file_path, sep=r"\s+") # Data had weird formating
data = data.drop_duplicates().reset_index(drop=True)
head = data.columns
print("Data Read\n")

targets = ['GTCompressorDecayStateCoefficient', 'GTTurbineDecayStateCoefficient'] # The Two things We are trying to predict


scaledData = StandardScaler().fit_transform(data) # Scale the data so clustering works better

epsilonRange = np.arange(0.01, 0.5, 0.01) # Decalring the range and scoring peramiters for the clustering
sampleRange = range(1,2)

bestepsilon = 0
bestsample = 0

BestNoise = float('inf')
BestCluster = float('inf')

#""" Making Clusters
for epsilon in epsilonRange:
    for minsample in sampleRange:
        print(f"Processing Epsilon {epsilon:.2f}, and MinSamples {minsample:.2f}.".ljust(200),end="\r",flush=True) # Cool way of overrighting the same line in  the text output

        dbscan = DBSCAN(eps=epsilon, min_samples=minsample) # declare the current DBSCAN values

        dbscan.fit(scaledData) # Runs the DBSCAN and pulls the core data points I want out of them
        labels = dbscan.labels_
        unique_labels = set(labels)
        n_clusters = len(unique_labels)


        if -1 in unique_labels: # if there is "noise" valuse subtract 1 from  the number of clusters
            n_clusters -= 1

        n_noise = np.sum(labels == -1) # the number of "noise" valuse is the about of points labled negative 1

        if n_noise <= BestNoise and n_clusters <= BestCluster and n_clusters > 4: #If the current DBSCAN has less noise and less clusters while still having more then 4 clusters record the settings
            BestCluster = n_clusters
            BestNoise = n_noise
            bestepsilon = epsilon
            bestsample = minsample

print("") #Reporting the best setings for the DBSCAN
print(f"Best Epsilon: {bestepsilon}")
print(f"Best Sample: {bestsample}\n")

dbscan = DBSCAN(eps=bestepsilon, min_samples=bestsample) #Rerunning the DBSCAN to get the clusters back
dbscan.fit(scaledData)

labels = dbscan.labels_

unique_labels = set(labels)

n_clusters = len(unique_labels)
if -1 in unique_labels:
    n_clusters -= 1
noisepoints = n_noise = np.sum(labels == -1)


#End of Clustering """ 

#""" Generating Graphs
print("Generating Graphs")
for i in targets:
    for j in head:
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels))) # Making a list of colors
        print(f"Generating Graph of {i} over {j}.".ljust(200),end="\r",flush=True)
        
        plt.figure(figsize=(10, 7)) # Setting a fixed size for the figuers

        for k, col in zip(unique_labels, colors): # Getting the Colors for each cluster
            if k == -1:
                # Noise points in black
                col = 'k'

            # Get points belonging to the current cluster (or noise)
            cluster_points = data[labels == k]

            plt.scatter(cluster_points[j],  
                        cluster_points[i],  
                        c=[col],
                        s=50,
                        alpha=0.6,
                        marker='o',
                        label='Noise' if k == -1 else f'Cluster {k}')

        # Add plot details
        plt.title(f'DBSCAN Clustering of NavalPlantData\nClusters found: {n_clusters}') # Naming the Chart
        plt.xlabel(j)
        plt.ylabel(i)
        plt.legend()
        plt.grid(True)

        output_dir = os.path.join(script_dir, "plots") #Making a Folder called Plots
        os.makedirs(output_dir, exist_ok=True)
        filename = os.path.join(output_dir, f"plot_{i}_vs_{j}.png")
        plt.savefig(filename, dpi=300, bbox_inches='tight') # Saving the figure to the folder
        plt.close()
print("\nAll plots saved.\n".ljust(200))

#End of Graphs """


#""" Saving the clusters to their own csv files
print("Saving Clusters As New CSV")

#Start of ChatGPT Code_________________________________________________________________________________________________________________________________
datawithlabels = data.copy() 
datawithlabels["Cluster"] = labels 

for label in sorted(datawithlabels["Cluster"].unique()): 
    group = datawithlabels[datawithlabels["Cluster"] == label]
    if label == -1:
        filename = os.path.join(script_dir, "cluster_noise.csv")
    else:
        filename = os.path.join(script_dir, f"cluster_{label}.csv")

    group.to_csv(filename, index=False)
    print(f"Saved: {filename}".ljust(200),end="\r",flush=True)

print("\nCluster Files Saved.\n".ljust(200))
# End of Chat Gpt Code__________________________________________________________________________________________________________________________________

#End of Saving Clusters"""

#""" Start of Cluster Graphing
print("Graphing Isolated Clusters.")
output_dir = os.path.join(script_dir, "cluster_plots") # Making Folder For plots
os.makedirs(output_dir, exist_ok=True) 

for clusterID in range(n_clusters): # loop for each cluster grop identifed
    
    file_path = os.path.join(script_dir, f"cluster_{clusterID}.csv") #find the cluster csv file for this loop
    data = pd.read_csv(file_path)
    data = data.drop_duplicates().reset_index(drop=True) # clean the data
    head = data.columns
    print(f"Cluster {clusterID} Read".ljust(200),end="\r",flush=True)
    

    for targetID in targets: # Loop for the two targets
        for i in range(18): # Loop for each featuer
            print(f"Generating Graph of Cluster {clusterID}, {targetID} over {head[i]}.".ljust(200),end="\r",flush=True)
            plt.figure(figsize=(8,6)) 

            colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels))) # use the same colors as the grouped graphs

            plt.scatter(data[head[i]],data[targetID],color=[colors[clusterID]])
            plt.xlabel(head[i])
            plt.ylabel(targetID)
            plt.title(f"Cluster {clusterID}")
            plt.grid(True)
            filename = os.path.join(output_dir,f"cluster_{clusterID}_{targetID}_vs_{head[i]}.png")

            plt.savefig(filename, dpi=300, bbox_inches='tight') #Save the plots
            plt.close()

print("\nCluster plots saved.\n".ljust(200))
#End of Cluster Graphing"""
 

#""" Start of Random Forest Clasifyer
# forest Classifyer is used because reaserch says it should be good. Classifyer allow for assigning new data points to the right cluster

print("Running Classifyer Using DBSCAN Clusters.")
script_dir = os.path.dirname(__file__)
file_path = os.path.join(script_dir, "data.txt") # Repull in the data just to be safe

data = pd.read_csv(file_path, sep=r"\s+") #Data formated weird
data = data.drop_duplicates().reset_index(drop=True)
head = data.columns


X = data.drop(columns=targets) #drop the targets fro the x values
y_cluster = labels

X_train, X_test, y_train, y_test = train_test_split(X, y_cluster, test_size=0.2) #Split the data

clusterRFC = RandomForestClassifier(n_estimators=200) #use 200 "trees" for the classifyer

clusterRFC.fit(X_train, y_train)

print("Cluster classifier accuracy: ", clusterRFC.score(X_test, y_test),"\n") # Print how well the classifier preforemed

# End of Random Forest Classifyer """


# """ Start of Random Forest Regression
print("Staring Random Forest Regression.")
clusterModels = {} # Declaring empty diconarys for the loop
clusterScores = {}

for clusterID in np.unique(labels): #Loop for all of the cluster groups identifyed 

    if clusterID == -1: # leave the loop if a noise cluster is given
        continue

    clusterData = data[labels == clusterID] # Only pull the rows that belong the the cluster being trained on in a new data frame

    X_cluster = clusterData.drop(columns=targets)
    modelsForCluster = {} # Declaring empty diconarys for the loop


    for target in targets: 

        yClusterTarget = clusterData[target] #Seting the y valuse to the target values

        X_train, X_test, y_train, y_test = train_test_split(X_cluster, yClusterTarget, test_size=0.3) # Using 30% split because why not

        model = RandomForestRegressor(n_estimators=100) # only 100 "Trees"

        model.fit(X_train, y_train)

        yPred = model.predict(X_test)

        r2 = r2_score(y_test, yPred) #Scoring the new modle
        mse = mean_squared_error(y_test, yPred)

        print(f"Cluster {clusterID}, Target {target} | "f"R2: {r2:.4f} | MSE: {mse:.6f}",end="\r",flush=True
)

        modelsForCluster[target] = model #Saving the modle peramiters per target to the dicionary


    clusterModels[clusterID] = modelsForCluster #Saving modle permaiter per cluster to diconary
print("\nRFR Compleated.")

# End of Random Forest Regression """

# """ Start of Linear Regression
print("Starting Linear Regression.")
clusterModelsLinear = {}
clusterScoresLinear = {}

for clusterID in np.unique(labels):

    if clusterID == -1:
        continue

    clusterData = data[labels == clusterID]

    XCluster = clusterData.drop(columns=targets)
    modelsForCluster = {}
    scoresForCluster = {}

    for target in targets:

        yClusterTarget = clusterData[target]

        XTrain, XTest, yTrain, yTest = train_test_split(XCluster, yClusterTarget, test_size=0.3)

        model = linear_model.LinearRegression()

        model.fit(XTrain, yTrain)

        yPred = model.predict(XTest)

        r2 = r2_score(yTest, yPred)
        mse = mean_squared_error(yTest, yPred)

        print(f"Cluster {clusterID}, Target {target} | Linear Regression | R2: {r2:.4f} | MSE: {mse:.6f}".ljust(200), end="\r", flush=True)

        modelsForCluster[target] = model
        scoresForCluster[target] = {"R2": r2, "MSE": mse}

    clusterModelsLinear[clusterID] = modelsForCluster
    clusterScoresLinear[clusterID] = scoresForCluster

print("\nLinear Regression Completed.")
# End of Linear Regression """

# """ Start of Polynomial Regression
print("Starting Polynomial Regression.")
clusterModelsPolynomial = {}
clusterScoresPolynomial = {}
clusterBestDegreesPolynomial = {}

degreeRange = range(1, 7)

for clusterID in np.unique(labels):

    if clusterID == -1:
        continue

    clusterData = data[labels == clusterID]

    XCluster = clusterData.drop(columns=targets)
    modelsForCluster = {}
    scoresForCluster = {}
    degreesForCluster = {}

    for target in targets:

        yClusterTarget = clusterData[target]

        XTrain, XTest, yTrain, yTest = train_test_split(XCluster, yClusterTarget, test_size=0.3)

        bestR2 = float("-inf")
        bestMSE = float("inf")
        bestDegree = 1
        bestModel = None
        bestPoly = None

        for degree in degreeRange:

            polyFeatures = PolynomialFeatures(degree=degree, include_bias=False)

            XTrainPoly = polyFeatures.fit_transform(XTrain)
            XTestPoly = polyFeatures.transform(XTest)

            model = linear_model.LinearRegression()
            model.fit(XTrainPoly, yTrain)

            yPred = model.predict(XTestPoly)

            r2 = r2_score(yTest, yPred)
            mse = mean_squared_error(yTest, yPred)

            print(f"Cluster {clusterID}, Target {target} | Polynomial Degree {degree} | R2: {r2:.4f} | MSE: {mse:.6f}".ljust(200), end="\r", flush=True)

            if r2 > bestR2:
                bestR2 = r2
                bestMSE = mse
                bestDegree = degree
                bestModel = model
                bestPoly = polyFeatures

        modelsForCluster[target] = {"Model": bestModel, "PolyFeatures": bestPoly}
        scoresForCluster[target] = {"R2": bestR2, "MSE": bestMSE}
        degreesForCluster[target] = bestDegree

    clusterModelsPolynomial[clusterID] = modelsForCluster
    clusterScoresPolynomial[clusterID] = scoresForCluster
    clusterBestDegreesPolynomial[clusterID] = degreesForCluster

print("\nPolynomial Regression Completed.")
# End of Polynomial Regression """

# """ Start of Prediction Plots

output_dir = os.path.join(script_dir, "prediction_plots")
os.makedirs(output_dir, exist_ok=True)

modelGroups = {
    "RandomForest": clusterModels,
    "LinearRegression": clusterModelsLinear,
    "PolynomialRegression": clusterModelsPolynomial
}

for modelName, currentClusterModels in modelGroups.items():

    print(f"Starting {modelName} prediction plots.".ljust(200))

    for clusterID in np.unique(labels):
        print(f"Graphing Prediction Plot for {modelName}, Cluster {clusterID}".ljust(200), end="\r", flush=True)

        if clusterID == -1:
            continue

        clusterData = data[labels == clusterID]
        XCluster = clusterData.drop(columns=targets)

        for target in targets:

            yTrue = clusterData[target]

            if modelName == "PolynomialRegression":
                model = currentClusterModels[clusterID][target]["Model"]
                polyFeatures = currentClusterModels[clusterID][target]["PolyFeatures"]
                bestDegree = clusterBestDegreesPolynomial[clusterID][target]

                XClusterPoly = polyFeatures.transform(XCluster)
                yPred = model.predict(XClusterPoly)
            else:
                model = currentClusterModels[clusterID][target]
                yPred = model.predict(XCluster)

            plt.figure(figsize=(6, 6))

            plt.scatter(yTrue, yPred, alpha=0.5)

            minVal = min(yTrue.min(), yPred.min())
            maxVal = max(yTrue.max(), yPred.max())

            plt.plot([minVal, maxVal], [minVal, maxVal], color='red', linewidth=2)

            r2 = r2_score(yTrue, yPred)

            plt.xlabel("Actual")
            plt.ylabel("Predicted")

            if modelName == "PolynomialRegression":
                plt.title(f"{modelName} - Cluster {clusterID} - {target}\nBest Degree = {bestDegree}, R² = {r2:.4f}")
            else:
                plt.title(f"{modelName} - Cluster {clusterID} - {target}\nR² = {r2:.4f}")

            plt.grid(True)

            filename = os.path.join(output_dir, f"{modelName}_cluster_{clusterID}_{target}_pred_vs_actual.png")

            plt.savefig(filename, dpi=300, bbox_inches='tight')
            plt.close()

    print(f"\n{modelName} per-cluster prediction plots saved.\n".ljust(200))


XAll = data.drop(columns=targets)
yAll = data[targets]

for modelName, currentClusterModels in modelGroups.items():

    predictions = {target: [] for target in targets}
    actuals = {target: [] for target in targets}

    for i in range(len(XAll)):
        print(f"Running line {i} through {modelName} full model".ljust(200), end="\r", flush=True)

        sample = XAll.iloc[[i]]
        trueVals = yAll.iloc[i]

        clusterID = clusterRFC.predict(sample)[0]

        if clusterID == -1:
            continue

        for target in targets:

            if modelName == "PolynomialRegression":
                model = currentClusterModels[clusterID][target]["Model"]
                polyFeatures = currentClusterModels[clusterID][target]["PolyFeatures"]
                samplePoly = polyFeatures.transform(sample)
                pred = model.predict(samplePoly)[0]
            else:
                model = currentClusterModels[clusterID][target]
                pred = model.predict(sample)[0]

            predictions[target].append(pred)
            actuals[target].append(trueVals[target])

    for target in targets:

        yTrue = np.array(actuals[target])
        yPred = np.array(predictions[target])

        plt.figure(figsize=(6, 6))

        plt.scatter(yTrue, yPred, alpha=0.5)

        minVal = min(yTrue.min(), yPred.min())
        maxVal = max(yTrue.max(), yPred.max())

        plt.plot([minVal, maxVal], [minVal, maxVal], color='red', linewidth=2)

        r2 = r2_score(yTrue, yPred)

        plt.xlabel("Actual")
        plt.ylabel("Predicted")

        if modelName == "PolynomialRegression":
            usedDegrees = []
            for clusterID in currentClusterModels:
                if target in clusterBestDegreesPolynomial[clusterID]:
                    usedDegrees.append(f"C{clusterID}:D{clusterBestDegreesPolynomial[clusterID][target]}")
            degreeText = ", ".join(usedDegrees)

            plt.title(f"FULL MODEL - {modelName} - {target}\nR² = {r2:.4f}\n{degreeText}")
        else:
            plt.title(f"FULL MODEL - {modelName} - {target}\nR² = {r2:.4f}")

        plt.grid(True)

        filename = os.path.join(output_dir, f"full_model_{modelName}_{target}_pred_vs_actual.png")

        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()

    print(f"\nFull pipeline prediction plots saved for {modelName}.\n".ljust(200))

print("All model prediction plots saved.")
# End of prediction Plots """
