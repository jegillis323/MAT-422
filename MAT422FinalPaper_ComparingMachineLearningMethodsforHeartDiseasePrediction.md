1 

# **Comparing Machine Learning Methods for Heart Disease Prediction** 

Joshua E. Gillis Arizona State University MAT422: Math Methods in Data Science Dr. Haiyan Wang November 29th, 2026 

2 

# **Comparing Machine Learning Methods for Heart Disease Prediction** 

# **Section 1 : Introduction** 

# **1.1 Heart Disease** 

Death because of heart disease is not uncommon in the United States, rather it is the leading cause of death. According to the CDC, there were 683,491 deaths due to heart disease in the United States in 2024 (Centers for Disease Control and Prevention). These deaths cover a wide range of heart conditions, so being able to accurately predict and see the signs of heart disease before it becomes too much of an issue is important. This makes the identification of heart disease risk and signs of disease an important medical problem to try to solve. If there are trends in factors such as age, cholesterol, or blood pressure, machines would be able to analyze them to predict heart disease in the future. This is where the power of machine learning becomes important. 

# **1.2 Machine Learning** 

Machine learning is a broad classification for methods that identify patterns within data and use the patterns to make predictions about new observations. In the training of the models, observations with the correct classification are given to the machine to learn and analyze the patterns in the data. From that, the algorithm can predict and classify new observations even if it has not seen the specific observation before. While there are a lot of machine learning algorithms, three are being used, those being logistic regression, k-nearest neighbor, and random forest. Each model uses a different approach to both train and classify the data. 

Logistic regression uses a combination of predictor variables to classify binary decisions, KNN uses distance between the training values and testing value, and random forest predicts following decision trees created during the training. 

# **1.3 The Experiment Itself** 

The dataset was found at the UCI Machine Learning Repository under the Statlog (Heart) dataset. The dataset contained 270 observations and 13 clinical predictors for each observation ("Statlog (Heart)"). Using the dataset, the main question of the study is: How do Logistic Regression, K-Nearest Neighbors, and Random Forest compare in their ability to predict the presence or absence of heart disease using clinical data. 

The data will be split up and be common among the models. Each of the model’s performance will be determined by various factors such as accuracy and ROC-AUC. 

# **1.4 Hypothesis and Result Preview** 

It was hypothesized that random forest would provide the strongest predictive performance because its structure allows for complex nonlinear relationships between the predictor values that the other models cannot fully analyze. 

Contrary to the hypothesis, the logistic regression model performed the best, with the highest accuracy, recall, precision, F1 score, and ROC-AUC among the baseline models. These results show that an increase in the model complexity does not necessarily result in improved predictive performance. 

# **Section 2: Related Work** 

Machine learning is not a new concept and using it for classification of heart disease has also been done before. Several studies have been completed beforehand to do similar experiments to this one, using various machine learning methods to classify heart disease. Each of the studies aim to improve the prediction of heart disease and other heart complications. 

3 

# **2.1 Bouqentar et al.** 

The study by Bouqentar et al. uses the Cleveland data and many machine learning methods including decision tree (DT), random forest (RF), support vector machine (SVM), logistic regression (LR), adaptive boosting (AdaBoost), and K-nearest neighbors (KNN) to train and classify the data. The data from the dataset was preprocessed, with missing values, duplication, and standardization being accounted for within the dataset. They used the metrics of accuracy, precision, recall, and F1 score. From their testing, SVM performed the best with a precision of 100% for the healthy group and 86% for the sick group, with a recall of 81.25% for the healthy group and 100% for the sick group. Ultimately it was found that the classification and model performance can depend on the preprocessing of the data and feature selection (Bouqentar et al.). 

# **2.2 Gupta et al.** 

The study by Gupta et al. is a similar study to the Bouqentar et al. study. It uses the Cleveland and Hungarian datasets from the UCI libraries and uses Logistic Regression (LR), Random Forest (RF), Decision Tree (DT), K-Nearest Neighbor (KNN), and Support Vector Machine (SVM) to analyze and classify the data to predict heart disease. They also use the same metrics, accuracy, precision, recall, and F1 score. From their testing, the KNN model performed better than any of the other models with an accuracy of 90.16% for the Cleveland dataset and an accuracy of 93.44% for the Hungarian dataset (Gupta et al.). **2.3 Raman et al.** 

The study by Raman et al. was also similar to the other two studies, using the Framingham dataset and Cleveland subset from the UCI Heart Disease dataset. They used logistic regression, random forest, K-nearest neighbors, XGBoost, and a feedforward neural network to analyze the data and tested the accuracy of each model with accuracy, precision, recall, F1-score, Matthews correlation coefficient, AUROC, and Brier score as the metrics. The results were more varied among the machine learning algorithms and the datasets. For the Framingham dataset, logistic regression scored the highest AUROC, while random forest had the lowest Brier score, and the feed forward neural network had the highest accuracy. On the Cleveland subset, logistic regression performed the highest on accuracy, precision, recall, F1 score, and MCC, while KNN had the highest AUROC and lowest Brier score. The results from this study points to the fact that the best machine learning to use for classifying the data is dataset dependent (Raman et al.). 

Taken together, the studies come to the conclusion that no single model consistently wins across datasets, both between studies and within the same study. This is interesting because the comparison between these studies and the experiment here will be important, finding which of the machine learning models had an edge in this study. Further testing can potentially point to a reasoning behind why certain models perform better under certain conditions or datasets. 

**Section 3: Proposed Methodology** 

# **3.1 Statlog Heart Dataset** 

The Statlog (Heart) dataset from UCI Machine Learning Repository was used as the main dataset for both the training and testing. The dataset contains 270 observations with 13 attributes that contain different clinical information seen in Figure 1. Of the 270 observations, 120 had heart disease and 150 did not. None of the observations had any missing data. The data was split into training and testing sets for the three classification models. Python was used to implement the analysis, with the code and files being on Google Colab and GitHub ("Statlog (Heart)"). 

4 

|Variable|Description|
|---|---|
|age|Age of the Patient|
|sex|Sex of the Patient|
|chest-pain|Chest Pain Type|
|rest-bp|Resting Blood Pressure|
|serum-chol|Serum Cholesterol|
|fasting-blood-sugar|Fasting Blood Sugar > 120 mg/dl|
|electrocardiographic|Resting Electrocardiographic Results|
|max-heart-rate|Maximum Heart Rate Achieved|
|angina|Exercise Induced Angina|
|oldpeak|ST Depression Induced by Exercise Relative<br>to Rest|
|slope|Slope of the Peak Exercise ST Segment|
|major-vessels|Number of Major Vessels (0-3) Colored by<br>Fluoroscopy|
|thal|3 = Normal; 6 = Fixed Defect; 7 = Reversible<br>Defect|



Figure 1: List of the attributes and their descriptions in the Statlog (Heart) dataset. Data from the UCI Machine Learning Repository. **3.2 Exploratory Data Analysis** 

The data provided does have some interesting values that could potentially point to factors that the machine learning algorithms used to train and classify the different results. As stated earlier, there were 150 non-disease observations and 120 disease observations. Though the rest of the means of the data can be seen in the table: 

|Metric|Mean|
|---|---|
|Mean Age|54.433|
|Mean Chest Pain|3.174|
|Mean Resting Blood Pressure|131.344|
|Mean Cholesterol|249.659|



5 

|Mean Fasting Blood Sugar|0.148|
|---|---|
|Mean Electrocardiographic|1.022|
|Mean Maximum Heart Rate|149.677|
|Mean Angina|0.330|
|Mean Old Peak|1.050|
|Mean Slope|1.585|
|Mean Major Vessels|0.670|
|Mean Thalassemia|4.696|



Figure 2: List of the mean values of each of the attributes from the Statlog (Heart) dataset. **3.3 Data Preparation** 

Before working on the data itself, the data was changed from 1 being no heart disease and 2 being heart disease to 0 being no heart disease and 1 being heart disease. This fits more accurately to conventional binary encoding compared to the formatting of the Statlog (Heart) Dataset. 

From the dataset, 80 percent of the observations, 216 observations, was used as training data and 20 percent, 54 observations, was used as the testing data. 

In Python, random_state = 42 was used for reproducibility if the same tests are performed. For the logistic regression and k-nearest neighbors, the data was standardized using the equation 



<!-- Start of picture text -->
𝑥𝑠𝑡𝑎𝑛𝑑𝑎𝑟𝑑𝑖𝑧𝑒𝑑 = 𝑥− σ µ<br><!-- End of picture text -->

to subtract the mean and divides by the standard deviation to scale different features. This allows for accurate testing without the magnitudes of the features being considered. This is not necessary for random forest because the data is split by threshold over distance. 

# **3.4 Logistic Regression** 

The first of the three machine learning methods used was logistic regression. This method uses a logistic equation to model and make a decision on a binary dependent variable. For this data, each patient can be represented as a vector in the form 



<!-- Start of picture text -->
𝑋= (𝑥1, 𝑥2, ... , 𝑥13)<br><!-- End of picture text -->

The goal is to estimate if the patient is in the positive class 𝑌 = 1, which would mean the patient has a heart disease in this case. Logistic regression creates a linear combination: 

𝑧 = β0 + β1𝑥1 +... + β13𝑥13 where  is the patient’s value for feature i,  is the coefficient learned by the logistic regression, 𝑥𝑖 β𝑖 and β0 is the intercept. 

The model learns how strongly each feature contributes to if a patient has heart disease and adjusts the coefficients and intercept accordingly. More specifically, the training follows a process of maximizing the likelihood of the observed classifications. The model will select the coefficients that assign the high predicted probabilities to the classes observed in the data. This 

6 

allows  to have a range from negative to positive infinity. To fix this, the logistic function is 𝑧 used where 



<!-- Start of picture text -->
1<br>𝑃(𝑌= 1|𝑋) = σ(𝑧) = −𝑧<br>1+𝑒<br>2<br>-2 0 2<br><!-- End of picture text -->

Figure 3: Plot of the Logistic Curve 

which transforms  into a value between 0 and 1. For each of the observations within the data, 𝑧 once it has been transformed by the logistic function, it follows this piecewise function: 



<!-- Start of picture text -->
1,𝑃(𝑌=1|𝑋)≥0.5<br>𝑦 = {<br>0,𝑃(𝑌=1|𝑋)<0.5<br><!-- End of picture text -->

where values of 𝑦 = 1 means that the patient has heart disease and values of 𝑦 = 0 means that the patient does not have heart disease. 

# **3.5 K-Nearest Neighbors** 

The second machine learning method that was used was the K-Nearest Neighbor (KNN) algorithm. Instead of learning an equation like the logistic regression model, KNN remembers the training data and classifies the observations based on the proximity to the training data. To calculate the distance, say that there are two patients with feature vectors 

and , 𝑋= (𝑥1, ... , 𝑥13) 𝑍= (𝑧1, ... , 𝑧13) 

Using the standard measure for Euclidean distance, 



<!-- Start of picture text -->
13<br>2<br>𝑑(𝑋, 𝑍) = ∑(𝑥𝑗 −𝑧𝑗)<br>𝑗=1<br><!-- End of picture text -->

for each of the thirteen features of the observations. This is why the standardization of the data is important. A feature like serum cholesterol ranges from 126 to 564, whereas oldpeak ranges from 0 to 6.2. If the data was not standardized, features with larger numbers would automatically dominate the distance measurement compared to the smaller valued features. 

The distance between the test patient and the training observations are calculated and the k nearest values will be chosen. For the first test, k = 5 was chosen, so the five nearest neighbors to the test patient were chosen and compared. The classification of the five nearest neighbors are then compared and the side with the majority will have that classification given to the test patient. 

While k = 5 was originally used, there was no reason to assume that it was optimal. Thus, the hyperparameter was tuned and values of k from 1 through 20 were tested using five-fold cross-validation on the training data. The best mean validation accuracy occurred at k = 8 with an accuracy of 85.7%. The KNN model was then also trained on and evaluated the data with k = 8 to get more accurate results. 

7 

# **3.6 Random Forest** 

The third and final machine learning method that was used was Random Forest. The Random Forest machine learning algorithm uses a decision tree to divide the observations according to predictor values. Each observation that is analyzed goes down the tree that is divided by predictor values based on the training data. The splits in the features on the tree are determined by Gini impurity, which for C number of classes, follows the formula 



<!-- Start of picture text -->
𝐶<br>2<br>𝐺= 1 − ∑𝑝𝑖<br>𝑖=1<br><!-- End of picture text -->

where  is the proportion of observations that belong to class i. In this case, there were two 𝑝𝑖 

2 classes, so it is split up into the formula with being no heart disease and 𝐺= 1 −𝑝20 −𝑝1 𝑝0 𝑝1 being heart disease. The goal of the random tree model is to reduce the impurity of G, trying to get it as close to zero as possible. The random forest is used to further improve the purity of G as one tree’s training can become overfit, which is why 100 random trees were considered, allowing ^ ^ ^ for differences in the trees. Then, each tree makes a classification, 𝑦1<sup>, 𝑦</sup> 2<sup>, ... , 𝑦</sup> 100and chooses on heart disease or no heart disease based on the majority of the classifications. 

This structure also explains why the random forest model did not need to be standardized. Each decision on the tree is contained within its own units and splitting threshold. Standardization would not change the process of going through the tree. 

Finally, the random forest also produced a list of the most important features from its training, giving a weight of the impurity reduction from each feature. The top five can be seen in the table 

|chest-pain|0.129|
|---|---|
|max-heart-rate|0.118|
|oldpeak|0.110|
|major-vessels|0.108|
|thal|0.101|



Figure 4: Top Five Important Features for the Random Forest Model **3.7 Model Evaluation Metrics** 

There are four categories that each of the model’s predictions will end up in. They are True Positive (TP), where heart disease was predicted when it was present, True Negative (TN), where heart disease was not predicted when it was not there, False Positive (FP), where heart disease was predicted when it was not there, and False Negative (FN), where heart disease was not predicted when it was there. 

All of these come together in an accuracy formula following 



<!-- Start of picture text -->
𝑇𝑃 + 𝑇𝑁<br>𝐴𝑐𝑐𝑢𝑟𝑎𝑐𝑦= 𝑇𝑃 + 𝑇𝑁 + 𝐹𝑃 + 𝐹𝑁<br><!-- End of picture text -->

which measure the proportion of the observations that were classified correctly. The precision and recall of the models are also tested, with formulas 



<!-- Start of picture text -->
𝑇𝑃 𝑇𝑃<br>𝑃𝑟𝑒𝑐𝑖𝑠𝑖𝑜𝑛= 𝑇𝑃 + 𝐹𝑃 and 𝑅𝑒𝑐𝑎𝑙𝑙= 𝑇𝑃+𝐹𝑁 .<br><!-- End of picture text -->

8 

Precision asks, of the patients predicted to have heart disease, how many truly had it? Recall asks, of the patients who actually had heart disease, how many did the model identify? 

Combining the precision and recall through their harmonic means gives the F1 score in the formula 



<!-- Start of picture text -->
𝐹1 = 2 𝑃𝑟𝑒𝑐𝑖𝑠𝑖𝑜𝑛 + 𝑅𝑒𝑐𝑎𝑙𝑙 𝑃𝑟𝑒𝑐𝑖𝑠𝑖𝑜𝑛 * 𝑅𝑒𝑐𝑎𝑙𝑙 .<br><!-- End of picture text -->

Finally, there is the Receiver Operating Characteristic-Area Under the Curve (ROC-AUC). For each of the machine learning methods, different thresholds can change the results of the classification. The ROC plots the True against the False Positive Rate across the different thresholds to try to find the AUC. An AUC of 0.5 would be the same as random guessing, whereas an AUC of 1 would represent perfect separation. 

# **3.8 Cross-Validation** 

A five-fold cross-validation was completed, which splits the data into five subsets where each model is trained five times with each time using four of the subsets for the training and the last subset for the testing. The mean accuracy is then calculated among each of the five tests to assure that the data is not skewed from a specific split of the data. The standard deviation is also calculated to indicate the variance of the performance in the different splits of the data. 

# **Section 4: Experiment Setups and Result Discussion** 

# **4.1 Experimental Setup** 

All of the experiments were performed using Python in Google Colab. The Statlog (Heart) dataset was retrieved from the UCI Machine Learning Repository using the ucimlrepo package. Pandas and Numpy were used for the data manipulation, Scikit-learn was used to implement and evaluate the classification models, and Matplotlib was used to produce the visualizations of the data. 

From the 270 total observations, 216 were used as training observations and 54 were used as testing observations. The split was stratified, so the relative proportions of heart disease and non-heart disease observations were maintained. In these tests, 30 patients had no heart disease and 24 patients had heart disease. This split was used among the three models so the variance in data comes directly from the machine learning methods themselves, not from a difference in test data. 

Logistic regression was used with a maximum iteration (max_iter) of 1000 and was standardized. KNN used k = 5 as a baseline and was standardized. It was later tuned to k=8, while still being standardized. Random Forest used 100 decision trees and was not standardized. 

# **4.2 Baseline Results** 

The baseline results of the testing are as follows 

|Model|Accuracy|Precision|Recall|F1 Score|ROC-AUC|
|---|---|---|---|---|---|
|Logistic<br>Regression|0.852|0.786|0.917|0.846|0.899|
|KNN (k = 5)|0.796|0.724|0.875|0.792|0.875|
|Random<br>Forest|0.815|0.769|0.833|0.800|0.867|



Figure 5: Baseline Results 

From the table, it is clear that Logistic Regression performed the best out of the baseline models as it has the highest value across all metrics, beating out both KNN with k = 5 and 

9 

Random Forest. These results do not align with the original hypothesis that the Random Forest would provide the strongest predictive performance due to its ability to analyze nonlinear relationships. 

# **4.3 Confusion Matrices** 

The confusion matrices show the 2x2 matrix of the predictions that each model made. The top left is the TN, top right is the FP, bottom left is the FN, and the bottom right is the TP. 

For logistic regression, the total correct was 46, therefore 46/54 =0.852 is the accuracy of the model. There were eight mistakes, with only two being FN which is why the recall for logistic regression is so high. 



<!-- Start of picture text -->
Logistic Regression Confusion Matrix<br>22.5<br>20.0<br>No Heart Disease 24 6<br>17.5<br>15.0<br>12.5<br>True label<br>10.0<br>Heart Disease 2 22 7.5<br>5.0<br>2.5<br>No Heart Disease Heart Disease<br>Predicted label<br><!-- End of picture text -->

Figure 6: Confusion Matrix for Logistic Regression 

For KNN, it chose correctly 43 of the 54 times, which gave the accuracy of 0.796. There were also three more errors, which is reflected in the other metrics. 

10 

KNN Confusion Matrix 



<!-- Start of picture text -->
20.0<br>No Heart Disease 22 8 17.5<br>15.0<br>12.5<br>True label<br>10.0<br>Heart Disease 3 21 7.5<br>5.0<br>No Heart Disease Heart Disease<br>Predicted label<br><!-- End of picture text -->

Figure 7: Confusion Matrix for KNN (k = 5) 

The Random Forest actually made one less mistake than KNN, which explains the slightly better accuracy of 0.815. However, there were more FN compared to KNN, which explains how the two tests go back and forth on which is better. 

Random Forest Confusion Matrix 



<!-- Start of picture text -->
22.5<br>20.0<br>No Heart Disease 24 6<br>17.5<br>15.0<br>True label<br>12.5<br>10.0<br>Heart Disease 4 20<br>7.5<br>5.0<br>No Heart Disease Heart Disease<br>Predicted label<br><!-- End of picture text -->

# Figure 8: Confusion Matrix for Random Forest **4.4 Cross-Validation** 

Across the tests, only 54 observations were available. This split could favor one of the models more than the others, so a five-fold cross-validation was conducted. The results are in the table 

11 

|Model|Mean CV Accuracy|Standard Deviation|
|---|---|---|
|Logistic Regression|0.837|0.049|
|KNN (k = 5)|0.804|0.036|
|Random Forest|0.804|0.093|



Figure 9: Results of the Baseline Five-Fold Cross-Validation Test. 

As seen earlier, logistic regression still performs the best of the three models with a mean accuracy of 83.7% compared to the 80.4% of the other two models. 

While KNN and Random Forest both have the same mean cross-validation accuracy, the standard deviation shows the stability of the mean. KNN’s standard deviation is rather low, but Random Forest varied much more between the splits, ranging from 0.667 to 0.907, which suggests that the performance was much more sensitive to the particular observations chosen for training and validation. 

# **4.5 KNN Hyperparameter Tuning** 

For KNN, the parameter of k = 5 was an initial configuration chosen at random and the value of k can vary the results substantially. To test for a more accurate value of k, the 216 training observations were used to test k values from 1 to 20. From these tests, five-fold cross-validation was completed, the mean validation accuracy was taken, and the k value with the highest mean accuracy was chosen. 



<!-- Start of picture text -->
KNN Mean Cross-Validation Accuracy for Varying K<br>0.86<br>--- Best k = 8<br>0.85<br>0.84<br>0.83<br>0.82<br>Mean CV A c uracy<br>0.81<br>0.80<br>0.79<br>1 2 3 4 5 6 7 8 9 10 12 13 14 15 16 17 18 19 20<br>Number of Neighbors (k)<br><!-- End of picture text -->

Figure 10: Mean Five-Fold Cross-Validation Accuracy for KNN Across Values of k from 1 to 20. As the graph above shows, the result was that k = 8 was the most accurate with an accuracy of 0.857. The KNN model was then retrained using k = 8 and evaluated on the testing data with these comparative results: 

12 

|Metric|k = 5|k = 8|
|---|---|---|
|Accuracy|0.796|0.815|
|Precision|0.724|0.769|
|Recall|0.875|0.833|
|F1|0.792|0.800|
|ROC-AUC|0.875|0.890|



Figure 10: Comparison Between Metrics of KNN (k = 5) and KNN (k = 8) Tuning the hyperparameter improved the overall accuracy, precision, F1 score, and ROC-AUC of the KNN, but the recall did decrease from 87.5% to 83.3%. 

The confusion matrix shows the same results, with two less FP, but one more FN. 

KNN (k = 8) Confusion Matrix 



<!-- Start of picture text -->
22.5<br>20.0<br>No Heart Disease 24 6<br>17.5<br>15.0<br>True label<br>12.5<br>10.0<br>Heart Disease 4 20<br>7.5<br>5.0<br>No Heart Disease Heart Disease<br>Predicted label<br><!-- End of picture text -->

# Figure 11: Confusion Matrix for KNN (k = 8) **4.6 Random Forest Feature Importance** 

As stated before, the Random Forest model outputs a list of the parameters in the order of importance to the classification. A feature higher up on the list means that it was considered more impactful to the decision between heart disease and no heart disease whereas a value on the lower end of the list might not be as impactful. While these values are what the Random Forest assigned for predictive performance, they are by no means evidence that these variables cause heart disease. The graph shows a visualization of each of the different features as well as how they rank in importance. 

13 



<!-- Start of picture text -->
Random Forest Feature Importance<br>chest-pain<br>max-heart-rate<br>oldpeak<br>major-vessels<br>thal<br>serum-chol<br>Feature age<br>rest-bp<br>slope<br>angina<br>sex<br>electrocardiographic<br>fasting-blood-sugar<br>0.00 0.02 0.04 0.06 0.08 0.10 0.12<br>Feature Importance<br><!-- End of picture text -->

Figure 12: Random Forest Feature Importance 

**Section 5: Comparison** 

# **5.1 Overall Model Performance** 

The primary outcome is that logistic regression produced the strongest overall performance within the given dataset and parameters. In each of the metrics, accuracy, recall, F1 score, and ROC-AUC, logistic regression outperformed both KNN models and random forest. This means that it predicted more of the patients with and without heart disease correctly compared to the other two. For the other models, the baseline KNN had the lowest accuracy, while tuning it made it the same as the random forest model. All of the metrics for the tuned KNN and random forest were the same other than the ROC-AUC, which KNN with k = 8 was slightly higher. So the order of accuracy is logistic regression, KNN (k = 8), random forest, and KNN (k = 5). 

However, while logistic regression was more accurate compared to the other models, when comparing the actual values, logistic regression is not that much more accurate. Take the recall for example. Logistic regression accurately classified 22 of the 24 patients, while KNN and random forest correctly classified 20 of the 24. As for the false positives, each model incorrectly predicted 6 of the 30 non-heart disease observations as having heart disease. While the difference in the accuracy is not negligible, each model did perform rather well for the relatively small dataset. 

# **5.2 Model Complexity and Performance** 

The main hypothesis of the paper was that the random forest model would perform the best of the three models, as it is more complex and takes nonlinear trends into account compared to the more simple models of logistic regression and KNN. More generally, this can be explained to say that the hypothesis was that the more complex the machine learning model is, the better it would perform. However, the data shows the exact opposite of this. Logistic regression, the 

14 

simplest of the models, performed the best and random forest, the most complex, did not outperform the simpler logistic regression model. 

Why might this have happened? A possible explanation is that the dataset that was provided had only 270 observations, more flexible models such as random forest may be more sensitive to the particular observations available for training. This can be seen in the cross validation standard deviation. For logistic regression, the standard deviation was 0.049 whereas random forest had a standard deviation of 0.093. This means that random forest’s performance changed substantially based on which of the observations were used and suggests that it was more sensitive to the data provided in these tests, though it does not definitively establish a cause of the difference. If there was more data to go off of, the models might have performed differently. 

While overall complexity in the model did not improve the performance seen, tuning the hyperparameter of KNN did provide better results. When increasing the k value from 5 to 8, three more points closest to the test observation were considered for the classification. Tuning the hyperparameter and selecting the most accurate value of k did improve the KNN model’s performance, however it still did not outperform the logistic regression model. **5.3 Comparison with Previous Research** 

In general, it seems that, between the previous research and the current experience, the results on which machine learning method works the best for heart disease classification depends on the dataset and the setup for the experiment itself. This would make sense because across all of the tests, each of the models performed relatively well, with a few models in some of the tests performing noticeably worse. Overall, the models generally performed within a few percentage points of accuracy with each other, which, while not insignificant, doesn’t prove one model as decisively better than the others for these types of experiments. For direct comparisons, the performance of the three models used in this experiment will be analyzed, disregarding the models not analyzed in this experiment. More in depth results can be found in Section 2 or from the papers themselves. 

For the Bouqentar et al. experiment, the results were similar to this experiment. Logistic regression performed the best, then random forest and KNN tied or flipped back and forth for specific metrics. However, the random forest accuracy was much better than the KNN accuracy, matching the logistic regression model. While the SVM did outperform all three, a similar outcome can be seen when focusing on the scope of this experiment and their data. 

For the Gupta et al. experiment, the results were flipped. The KNN model performed the most accurately, with random forest being the second most accurate and logistic regression performing the worst. Despite KNN performing the most accurately in both the Cleveland and Hungarian datasets, KNN performed the worst in precision, recall, and F1 score in the Hungarian dataset, which would align with the results found in this experiment. 

For the Raman et al. experiment, the results did not have one model consistently outperforming others. For the Framingham dataset, random forest was more accurate than both logistic regression and KNN in that order. Random forest also scored a higher precision and lower Brier score compared to the other two, but logistic regression outperformed random forest in recall, F1 score, MCC, and AUROC. For the Cleveland subset, logistic regression had the highest accuracy, with KNN and random forest tied right behind it. Though for this dataset, other than KNN and random forest scoring a lower Brier score, logistic regression is better. 

15 

# **5.4 Limitations and Practical Considerations** 

The largest limitation of the testing is the relatively small dataset size of 270 samples, with an even smaller size of 54 observations for testing. A difference of one or two predictions can change the test accuracy by a large amount. For example, one more correct prediction would increase the accuracy by 1.852%. While this does not change the outcome of the tests that have been conducted, it is worth mentioning that a larger sample size might change the results in future testing. 

Another notable limitation is that only one dataset was tested, being the Statlog (Heart) dataset. Thus these results do not apply to all heart disease classification. These fit for this specific dataset and the experimental setup within this study. Different setups or datasets could result in different outcomes. 

A limitation of both logistic regression and KNN is that for some of the values in the dataset, categorical results are represented numerically. The experiment used these numerical values directly, which could influence both KNN and logistic regression because the numerical coding can imply numerical distance between the categories. Future testing can test the original numerical representation against one-hot categorical encoding to see if there is any significant difference. 

While the k value was tuned to find a more accurate KNN model, the random forest was used with the baseline configuration. Further testing could tune the various parameters, such as the number of trees, the maximum tree depth, or the number of features considered per split. As there was no tuning, the performance of random forest might have performed better. 

Finally, these tests are done purely through a machine learning standpoint and are by no means a true clinical interpretation of the predictors of heart disease. This experiment should be understood in the lens of data science analyzing medical data and not medical information itself. 

# **Section 6: Conclusion** 

The outcome of these tests aimed to show the difference in the accuracy of three machine learning algorithms when it comes to analyzing heart disease in patients. Logistic regression, k-nearest neighbors, and random forest were analyzed and were trained and tested on the Statlog (Heart) dataset from UCI Machine Learning Repository. Of the 270 observations, 216 were used for training and 54 were used for testing. 

Of the three models, the logistic regression performed the most accurately across all of the metrics. It had fewer false negatives produced in its analysis of the test data while keeping a comparable amount of false positives when compared to the other models and performed higher in a five-fold cross-validation test. The KNN hyperparameter was also tuned to a more accurate value of k, which did improve the accuracy overall, but not higher than the logistic regression. 

This is the outcome from the relatively small dataset, so the results should not be held universally to heart disease classification or machine learning accuracy in general. KNN was tuned, but the random forest values were not tuned, which could lead to a more accurate prediction. Overall, the outcome shows that logistic regression performs the best within this dataset with the initial conditions of the experimentation. 

# **Section 7: Acknowledgments** 

The author would like to thank Dr. Haiyan Wang, the professor of MAT 422 for providing guidance and the resources for this project. The author would also like to thank the UCI Machine Learning Repository for providing public access to the Statlog (Heart) dataset used in the study. 

16 

# **Section 8: Author Contributions** 

The author was responsible for all aspects of the project, including literature review, data preparation, implementation of the machine learning models, experimental analysis, visualizations, interpretations of the results, and preparation of the manuscript. 

# **Section 9: Data Availability** 

The dataset used in this study is the Statlog (Heart) dataset which is publicly available at the UCI Machine Learning Repository. The dataset can be accessed at <u>https://archive.ics.uci.edu/dataset/145/statlog+heart. The dataset was imported directly into</u> Python using ucimlrepo package with the dataset ID 145. 

The Python code used for the data preparation, model training, and evaluation will be accessible through the author’s MAT 422 GitHub repository. 

# **Section 10: References** 

Bouqentar, Mohammed Amine, et al. “Early Heart Disease Prediction Using Feature Engineering and Machine Learning Algorithms.” Heliyon, vol. 10, no. 19, 2024, e38731. ScienceDirect, https://doi.org/10.1016/j.heliyon.2024.e38731. 

- Centers for Disease Control and Prevention. “Heart Disease Facts.” CDC, 24 Oct. 2024, www.cdc.gov/heart-disease/data-research/facts-stats/. Accessed 29 Nov. 2026. 

- Gupta, Ayush, et al. “Analysis of Machine Learning Techniques for Prediction of Cardiac Diseases.” Procedia Computer Science, vol. 259, 2025, pp. 1937–1946. ScienceDirect, https://doi.org/10.1016/j.procs.2025.04.149. 

- Rajendra, Priyanka, and Shahram Latifi. “Prediction of Diabetes Using Logistic Regression and Ensemble Techniques.” Computer Methods and Programs in Biomedicine Update, vol. 1, 2021, article 100032. ScienceDirect, https://doi.org/10.1016/j.cmpbup.2021.100032. 

- Raman, Shreyas, et al. “Machine Learning for Coronary Heart Disease Prediction: Comparative Analysis of Framingham and Cleveland Subset of the UCI Dataset with SHAP-Based Interpretability.” Epidemiologia, vol. 7, no. 3, 2026, article 75. MDPI, https://doi.org/10.3390/epidemiologia7030075. 

- “Statlog (Heart).” UCI Machine Learning Repository, https://doi.org/10.24432/C57303. Accessed 29 Nov. 2026. 

