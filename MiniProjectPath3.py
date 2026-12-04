#MiniProjectPath3
import numpy as np
import matplotlib.pyplot as plt
# Import datasets, classifiers and performance metrics
from sklearn import datasets, svm, metrics
from sklearn.model_selection import train_test_split
#import models
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA, KernelPCA
import copy


rng = np.random.RandomState(1)
digits = datasets.load_digits() # Import the digits dataset from sklearn (already exist)
images = digits.images # Get the images from the digits dataset
labels = digits.target # Get the labels from the digits dataset


#Get our training data
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.6, shuffle=False)

#Explanation: if I say number_list = [2,0,8,7,5], 
# then I want to find all the images and labels
#  that are 2,0,8,7,5 and put them in a numpy array.


def dataset_searcher(number_list,images,labels):
  #insert code that when given a list of integers, will find the labels and images
  images_list = []
  labels_list = []
  for number in number_list:
    #find the images corresponding to the number
    index = np.where(labels == number)[0][0] #(8x8) dataset
    #append the image and label to a list
    images_list.append(images[index])
    labels_list.append(labels[index])
  #and put them all in numpy arrary (at the same time, as training and testing data)
  images_nparray = np.array(images_list)
  labels_nparray = np.array(labels_list)

  return images_nparray, labels_nparray




def print_numbers(images,labels):
  #insert code that when given images and labels (of numpy arrays)

  #the code will plot the images and their labels in the title. 
  plt.figure(figsize=(10, 10))

  # create a subplot for each image and label
  for i in range(len(images)):
    plt.subplot(1, len(images), i + 1)
    plt.imshow(images[i], cmap='gray')
    plt.title(f'Label: {labels[i]}')
    plt.axis('off')
  plt.suptitle(f'Number of images: {len(images)}, Number of labels: {len(labels)}')
  plt.show()



# Part 1 &2: 20875
# We test the codes in here:
class_numbers = [2,0,8,7,5]
#Part 1
class_number_images , class_number_labels = dataset_searcher(class_numbers,images,labels)
#Part 2
print_numbers(class_number_images , class_number_labels)


#however, before we fit the model we need to change the 8x8 image data into 1 dimension
# so instead of having the Xtrain data beign of shape 718 (718 images) by 8 by 8
# the new shape would be 718 by 64

# ---- 1D reshpaed Dataset ----
X_train_reshaped = X_train.reshape(X_train.shape[0], -1)
X_test_reshaped = X_test.reshape(X_test.shape[0], -1)


# 1. Gaussian Naive Bayes
model_1 = GaussianNB()
model_1.fit(X_train_reshaped, y_train)
#Part 3 Calculate model1_results using model_1.predict()
model1_results = model_1.predict(X_test_reshaped)


# OverallAccuracy function that takes in the results of the model and the actual values and returns the overall accuracy of the model
def OverallAccuracy(results, actual_values):
  #Calculate the overall accuracy of the model (out of the predicted labels, how many were correct?)
  correct_predictions = np.sum(results == actual_values)
  Accuracy = correct_predictions / len(actual_values)
  return Accuracy




#=====================
# use allnumbers = [0,1,2,3,4,5,6,7,8,9]

# Part 4
Model1_Overall_Accuracy = OverallAccuracy(model1_results, y_test)
print("Overall accuracy of Gausian: " + str(Model1_Overall_Accuracy))


#Part 5
allnumbers = [0,1,2,3,4,5,6,7,8,9]

# by using dataset_searcher, bring images and labels (answers)
allnumbers_images, allnumbers_labels = dataset_searcher(allnumbers,images,labels)
allnumbers_reshaped = allnumbers_images.reshape(allnumbers_images.shape[0], -1)
model1_number_results = model_1.predict(allnumbers_reshaped)

# Correct images, labels that Gaussian predicted
print_numbers(allnumbers_images , model1_number_results)

#Part 6: Repeat steps 3 and 5 with the KNeighbors Classifier and the MLPClassifier

# 2. KNN
model_2 = KNeighborsClassifier(n_neighbors=10)
model_2.fit(X_train_reshaped, y_train)
#Print the image and labels 
model2_number_results = model_2.predict(allnumbers_reshaped) # Used in print_numbers function
print_numbers(allnumbers_images, model2_number_results)
#KNN Overall Accuracy for all numbers
model2_results = model_2.predict(X_test_reshaped) # Used in OverallAccuracy function
model2_Overall_Accuracy = OverallAccuracy(model2_results, y_test)
print("Overall accuracy of K-Nearest Neighbors: " + str(model2_Overall_Accuracy))


# 3. MLP
model_3 = MLPClassifier(random_state=0)
model_3.fit(X_train_reshaped, y_train)
model3_number_results = model_3.predict(allnumbers_reshaped) # Used in print_numbers function
print_numbers(allnumbers_images, model3_number_results)
#MLP Overall Accuracy for all numbers
model3_results = model_3.predict(X_test_reshaped) # Used in OverallAccuracy function
model3_Overall_Accuracy = OverallAccuracy(model3_results, y_test)
print("Overall accuracy of MLP Classifier: " + str(model3_Overall_Accuracy))

# From part1- part 7: safely done.



#=====================
#Part 8
#Poisoning:Describe what is happening to the training data
# Code for generating poison data. There is nothing to change here.
noise_scale = 10.0
poison = rng.normal(scale=noise_scale, size=X_train.shape)
X_train_poison = X_train + poison # use this as the new training data

# Print poisoned images and labels
#poison_imgs, poison_labels = dataset_searcher(allnumbers, X_train_poison, y_train)
#print_numbers(poison_imgs, poison_labels)


#Part 9-11
#Determine the 3 models performance but with the poisoned training data X_train_poison and y_train instead of X_train and y_train
#reshape xtrain
X_train_poison_reshaped = X_train_poison.reshape(X_train_poison.shape[0], -1)

#Model1: GaussianNB
model_1_poison = GaussianNB()
model_1_poison.fit(X_train_poison_reshaped, y_train)
model_1_poison_number_results = model_1_poison.predict(allnumbers_reshaped)
print_numbers(allnumbers_images, model_1_poison_number_results)
# Overall accuracy for model 1
model_1_poison_results = model_1_poison.predict(X_test_reshaped) # Used in OverallAccuracy function
model_1_poison_Overall_Accuracy = OverallAccuracy(model_1_poison_results, y_test)
print("Overall accuracy of Gaussian: " + str(model_1_poison_Overall_Accuracy))

#Model2: KNeighborsClassifier
model_2_poison = KNeighborsClassifier(n_neighbors=10)
model_2_poison.fit(X_train_poison_reshaped, y_train) # the model is trained on the poisoned data
model_2_poison_number_results = model_2_poison.predict(allnumbers_reshaped) # and tested on normal data
print_numbers(allnumbers_images, model_2_poison_number_results)
# Overall accuracy for model 2
model_2_poison_results = model_2_poison.predict(X_test_reshaped) # Used in OverallAccuracy function
model_2_poison_Overall_Accuracy = OverallAccuracy(model_2_poison_results, y_test)
print("Overall accuracy of K-Nearest Neighbors: " + str(model_2_poison_Overall_Accuracy))


#Model3: MLPClassifier
model_3_poison = MLPClassifier(random_state=0)
model_3_poison.fit(X_train_poison_reshaped, y_train)
model_3_poison_number_results = model_3_poison.predict(allnumbers_reshaped)
print_numbers(allnumbers_images, model_3_poison_number_results)
# Overall accuracy for model 3
model_3_poison_results = model_3_poison.predict(X_test_reshaped) # Used in OverallAccuracy function
model_3_poison_Overall_Accuracy = OverallAccuracy(model_3_poison_results, y_test)
print("Overall accuracy of MLP Classifier: " + str(model_3_poison_Overall_Accuracy))


#Part 10
# Discuss how the three model performances have changed after poisoning the training data
model1_accuracy_drop = (Model1_Overall_Accuracy - model_1_poison_Overall_Accuracy)
model2_accuracy_drop = (model2_Overall_Accuracy - model_2_poison_Overall_Accuracy)
model3_accuracy_drop = (model3_Overall_Accuracy - model_3_poison_Overall_Accuracy)
print("======================")
print("Accuracy drop for Gaussian model after poisoning: " + str(model1_accuracy_drop))
print("Accuracy drop for K-Nearest Neighbors model after poisoning: " + str(model2_accuracy_drop))
print("Accuracy drop for MLP model after poisoning: " + str(model3_accuracy_drop))
print("======================")

#Part 12-13
# Denoise the poisoned training data, X_train_poison. 
# hint --> Suggest using KernelPCA method from sklearn library, for denoising the data. 
# When fitting the KernelPCA method, the input image of size 8x8 should be reshaped into 1 dimension
# So instead of using the X_train_poison data of shape 718 (718 images) by 8 by 8, the new shape would be 718 by 64
pca = PCA(n_components=32, random_state=42)
kernel_pca = KernelPCA(n_components=400, 
                       kernel='rbf', 
                       gamma = 1e-3,
                       fit_inverse_transform=True, #reshape applied
                       alpha=5e-3,
                       random_state=42)
X_train_poison_reshaped = X_train_poison.reshape(X_train_poison.shape[0], -1)
pca.fit(X_train_poison_reshaped)
_ = kernel_pca.fit(X_train_poison_reshaped)

X_reconstructed = kernel_pca.inverse_transform(kernel_pca.transform(X_train_poison_reshaped))
X_reconstructed_pca = pca.inverse_transform(pca.transform(X_train_poison_reshaped))



#Part 14-15
#Determine the 3 models performance but with the denoised training data, X_train_denoised and y_train instead of X_train_poison and y_train
X_train_denoised = X_reconstructed # already fited and transformed

# Model 1: GaussianNB
model_1_denoised = GaussianNB()
model_1_denoised.fit(X_train_denoised, y_train)
model_1_denoised_number_results = model_1_denoised.predict(allnumbers_reshaped)
print_numbers(allnumbers_images, model_1_denoised_number_results)
# Overall accuracy for model 1
model_1_denoised_results = model_1_denoised.predict(X_test_reshaped) # Used in OverallAccuracy function
model_1_denoised_Overall_Accuracy = OverallAccuracy(model_1_denoised_results, y_test)
print("Overall accuracy of GaussianNB: " + str(model_1_denoised_Overall_Accuracy))


# Model 2: KNeighborsClassifier
model_2_denoised = KNeighborsClassifier(n_neighbors=10)
model_2_denoised.fit(X_train_denoised, y_train)
model_2_denoised_number_results = model_2_denoised.predict(allnumbers_reshaped)
print_numbers(allnumbers_images, model_2_denoised_number_results)
# Overall accuracy for model 2
model_2_denoised_results = model_2_denoised.predict(X_test_reshaped) # Used in OverallAccuracy function
model_2_denoised_Overall_Accuracy = OverallAccuracy(model_2_denoised_results, y_test)
print("Overall accuracy of K-Nearest Neighbors: " + str(model_2_denoised_Overall_Accuracy))


# Model 3: MLPClassifier
model_3_denoised = MLPClassifier(random_state=0)
model_3_denoised.fit(X_train_denoised, y_train)
model_3_denoised_number_results = model_3_denoised.predict(allnumbers_reshaped)
print_numbers(allnumbers_images, model_3_denoised_number_results)
# Overall accuracy for model 3
model_3_denoised_results = model_3_denoised.predict(X_test_reshaped) # Used in OverallAccuracy function
model_3_denoised_Overall_Accuracy = OverallAccuracy(model_3_denoised_results, y_test)
print("Overall accuracy of MLP Classifier: " + str(model_3_denoised_Overall_Accuracy))


# Part 15: Have the performances improved? Or was there no significant difference?
model1_improvement = model_1_denoised_Overall_Accuracy - model_1_poison_Overall_Accuracy
model2_improvement = model_2_denoised_Overall_Accuracy - model_2_poison_Overall_Accuracy
model3_improvement = model_3_denoised_Overall_Accuracy - model_3_poison_Overall_Accuracy

print("======================")
print("Accuracy improvement for Gaussian model after denoising: " + str(model1_improvement))
print("Accuracy improvement for K-Nearest Neighbors model after denoising: " + str(model2_improvement))
print("Accuracy improvement for MLP model after denoising: " + str(model3_improvement))
print("======================")

#Explain how the model performances changed after the denoising process.

