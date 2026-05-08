# ISA-444-Final-Project
This project dissects a hotel occupancy data frame and analyzes several different forecasting models. It compares and contrasts the accuracy of these models across several metrics and determines the best model for each hotel. Finally, it creates prediction plots for each hotel. 

## My Code is available in the following link:
https://colab.research.google.com/drive/15eJFkSWve7lm9R0j-C0Rsd3oIXp6kJhU?usp=sharing 

# 2. The Data
After installing all necessary library imports, I read and cleansed the data. This dataframe tracks hotel occupancy levels across 19 hotels and carries 60 days worth of "on the book" occupancy percentages. I discovered that two of the hotels (77 and 28) were missing copious amounts of data, so they were removed from the dataframe. I then made a copy of the data without all of the OTB columns to make it easier to use for the modeling. Lastly, I did a basic plot function to get an idea of the data I am working with

# 3. Splitting the Data
I then split the data into a training and test set. I used all of the data up until the last month (06-02-2023) for the training data, and the last month as the tests data. I then defined my StatsForecast models which included models = [
    Naive(),SeasonalNaive(season_length=4), AutoETS(season_length=4), AutoARIMA(season_length=4)]

# 4. Cross Validation for StatsForecast Models
Using a very basic cross validation function, I did a cv for the StatsForecast models (cv_df). As we are trying to predict the next month, I set the horizon to 28 and the number of windows to 5. sf = StatsForecast(models=models, freq='D')
cv_df = sf.cross_validation(
    df=train,
    h=28,
    n_windows=5,
    step_size = 28
)

# 5. Machine Learning Models
Moving into some more complex models, I chose a LightGBM model for my machine learning model. I applied a daily frequency as that is what we are trying to predict, as well as establishing lags from 28 days to 56 days. Since we are trying to forecast a 28 day horizon, lags from 1-2 months prior may be very useful. In addition I added lags for 60, 90, and 365 days to cover any seasonality that may be imbedded in the data. 

I then completed the cross validation using the same process as with the StatsForecast. It is important to note on this that the data frame used for the cross validation cannot be the training data as it was with the statsforecast. The LightGBM model uses the OTB data which I previosly removed in step 2. To fix this, I made another copy of the test data and added back the OTB_28 column as we are predicting the next 28 days, and used this data frame for the cross validation. 

# 6. Neural Forecasting Models
These models gave me the most difficulty, and after some research I concluded that it was because of the randomness of the models. Because they ran random models to find a match, they would only work sometimes. To combat this, I limited the number of samples to 1 as seen in the code below: 
nf_models = [ AutoNBEATS(h=28, num_samples = 1), AutoNHITS(h=28, num_samples = 1)
]
nf = NeuralForecast(
    models=nf_models,
    freq='D'
)
# 7. Neural Forecasting Cross Validation
I know we were supposed to have a 5-fold cross validation fo each model, but the only way I could get this code to work was to use 2 windows instead of 5, as seen below: 
cv_nf = nf.cross_validation(
    df=train_df_with_otb28,
    h=28,
    n_windows=2,
    step_size=28
)

# 8. TimeCoPilot Model
I elected to use the same Chronos model that we used in class for my TimeCoPilot model, which can beseen in the following code: tcf = TimeCopilotForecaster(
    models= [ Chronos(repo_id="amazon/chronos-bolt-small")]
  The Chronos model converts time-series data into a sequence representation and uses transformer-style deep learning to forecast future values. After creating the model, I then ran the cross validation using the same process as in the StatsForecast cv. 

# 9. Combining the Cross Validations for Evaluation
In oder to evaluate my models, I first needed 1 single cv for the evaluate function. To do this I had to combine all the previously mentioed cvs. I first defined the Key columns from each of my model, for example: sf_model_cols =['Naive', 'SeasonalNaive', 'AutoETS', 'AutoARIMA']. I then reset the indexes for each cv so they wuld be compatible for merging. 
To combine the cvs, I simply used the merge function which can be seen in the following code: 
cv_all = (
    cv_df[key_cols+sf_model_cols]
    .merge(cv_ml[key_cols+ml_model_cols], on=key_cols, how='outer')
    .merge(cv_nf[key_cols+ml_model_cols], on=key_cols, how='outer')
    .merge(cv_tcf[key_cols+tcf_model_cols], on=key_cols, how='outer')
)
Following this, I now had a single cross validation with data from each model.

# 10. and 11. Evaluating Results and Counting Model Wins
Using a simple evaluate() function and my combined cross validation, I was able to evalute each model on the following metrics: metrics=[mae, rmse, mape, bias]. Once my evaluation was complete, I began to make a "win_table" to count how many times each model performed the best across the 17 hotels. First, I needed to use melt to convert my data into long format. Once converted, I counted the wins using the following code: 
wins = eval_long.loc[
    eval_long.groupby(['unique_id', 'metric'])['value'].idxmin() ]
After counting wins, I structured them into a table by grouping the wins by model and metric. I then sorted them by total wins for convenience. 

# 12. Assigning Best Model to Hotel
To assign specific models to hotels, I created a copy of the data frame in order to rank models per hotel. I focused on MAE as the metric to determine which model is best for each hotel using the following code: 
rank_df['rank'] = rank_df.groupby(
    ['unique_id', 'metric']
)['value'].rank(method='min')
After this, I created a "best_models" table to assign the model with the lowest mae to each hotel. 

# 13. Forecasting Process
At this stage, I attempted to use my best models programming from # 12 to create forecasts for each hotel. I will acknowledge that this section of my code does not work. After some thorough research, I believe the root cause is due to the fact that 7 out of 8 models are trained on my "train" data frame, that only has 'unique_id', 'ds', and 'y' variables. My 8th model (the LighGBM) is trained on the train_with_otb28 dataframe. This dataframe has 'unique_id', 'ds', 'y', and 'otb_28', which I believe makes my forecast code have an error. The two different dataframes do not work together in the forecasting code in this section. To solve this issue, I believe using one datafranme across all models may work, or forecasting the models separately. However, I cannot forecast the models separately because they code will not be able to use the best_models framework across two different code sections. 

# 14. Plotting Forecasts
Because my forecasts do not work, this section does not work either. However, I believe the code to be correct under the assumption that my forecasting code did work. In theory, this part of the code would show a plot for each hotel that forecasts the next 28 days of occupancy based on the previous data points. 

-- I apologize for being unable to finish the project fully. I have tried my abosulute best and this was as far as I could make it. 





