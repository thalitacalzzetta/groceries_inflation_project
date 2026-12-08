#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 10:28:23 2026

@author: tcalzzetta
"""

import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (train_test_split)
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.formula.api as smf
from sklearn.metrics import mean_squared_error
from sklearn.metrics import (mean_absolute_error, r2_score)



#%% DATA REFERENCE.
df_groceries = pd.read_csv("us_average_prices_monthly (1.csv", sep=None, engine="python")

# Convert dates to datetime for consistent monthly alignment across datasets.

df_groceries["date"] = pd.to_datetime(df_groceries["date"])

# Correcting coffee category.

coffee = df_groceries["series_id"].eq("APU0000717311")
df_groceries.loc[coffee, "category"] = "Drinks"

# Focus on January 2015 through December 2025 (11 calendar years).

# Filtering data.

df_groceries = df_groceries[df_groceries["date"] < "2026-01-01"]

# Creating pivot table.

df_groceries__items = pd.pivot_table(df_groceries, values="price", index='date' , columns="item")

# Checking null values.

df_groceries__items.isna().sum().sort_values(ascending=False)

# Calculate the proportion of missing monthly prices for each item.

df_groceries__items.isna().mean().sort_values(ascending=False)

# Retain items with at most 9% missing observations (up to 11 of 132 months).
# This is a project-specific threshold, not a universal rule; 50 of 74 items remain.
# Note that overall completeness does not guarantee complete coverage at both endpoints.

df_groceries__items = df_groceries__items.loc[:, df_groceries__items.isna().mean() <= 0.09]

# Recheck missingness after filtering items:

df_groceries__items.isna().mean().sort_values(ascending=False)

# Examine missingness by month; many items are missing exactly one observation.

df_groceries__items.isna().sum(axis=1).sort_values(ascending=False)

# October 2025 is missing 47 of the 50 retained item prices.
# Fill internal gaps by linear interpolation; do not extrapolate at series endpoints.
# October 2025 estimates are especially uncertain and should be flagged in our presenation.

df_groceries__items = df_groceries__items.interpolate(method="linear", limit_area="inside")

# Verify missing values after interpolation. Preserve the original long-form

df_groceries__items.isna().sum()

# Creating pivot table.

df_categories = pd.pivot_table(df_groceries, values="price", index='date' , columns="category")

# Checking null values.

df_categories.isna().sum().sort_values(ascending=False)

# Calculate the proportion of missing monthly prices for each item.

df_categories.isna().mean().sort_values(ascending=False)

# Retain items with at most 9% missing observations.
# Note that overall completeness does not guarantee complete coverage at both endpoints.

df_categories = df_categories.loc[:, df_categories.isna().mean() <= 0.09]

# Recheck missingness after filtering items:

df_categories.isna().mean().sort_values(ascending=False)

# Same case from the items dataset. 
# Fill internal gaps by linear interpolation; do not extrapolate at series endpoints.
# October 2025 estimates are especially uncertain and should be flagged in our presentation.

df_categories = df_categories.interpolate(method="linear", limit_area="inside")

# Verify missing values after interpolation. Preserve the original long-form

df_categories.isna().sum()

df_index = pd.read_csv("Consumer_Price_Index.csv", sep=None, engine="python")

# Checking data type.

df_index.info()

# Transforming "observation_date" into date type.

df_index["observation_date"] = pd.to_datetime(df_index["observation_date"])
df_index.info()

# Setting new columns names.

columns = {
    "observation_date": "date",
    "CPIULFSL": "Consumer_Price_Index"}

df_index.rename(columns=columns, inplace=True)

# Filtering Data (2015-2025)

df_index = df_index[(df_index['date'] > "2014-12-01") & (df_index['date'] < "2026-01-01")]
df_index

# Checking missing values.

df_index.isna().sum()

# Checking which month is null.

df_index[df_index["Consumer_Price_Index"].isna()]

# October 2025 is missing in the CPI-excluding-food series (CPIULFSL).
# Estimate the missing index observation by linear interpolation. Highlight this situation in our presentation. 

df_index = df_index.interpolate(method="linear", limit_area="inside")
df_index.isna().sum()

# Setting "date" as the index of the dataset.

df_index = df_index.set_index("date")
df_index

df_wage = pd.read_csv("Average_Hourly_Wages.csv", sep=None, engine="python")

# Checking Data type

df_wage.info()

# Transforming "date" into date time. 

df_wage["observation_date"] = pd.to_datetime(df_wage["observation_date"])
df_wage.info()

# Setting new column names.

columns_wage = {
    "observation_date": "date",
    "CES0500000003": "Average_Hourly_Wage"
}

df_wage.rename(columns=columns_wage, inplace=True)

# Filtering Data (2015 - 2025).

df_wage = df_wage[(df_wage["date"] > "2014-12-01") & (df_wage["date"] < "2026-01-01")]
df_wage

# Checking missing values.

df_wage.isna().sum()

# Setting "date" as the index for the dataset.

df_wage = df_wage.set_index("date")
df_wage


# Join all three datasets on their monthly date indexes (inner join).
# Confirm the result has the expected 132 months and 52 columns, and check missing values.

df_join = [df_index, df_wage]

df_project_items = df_groceries__items.join(df_join, how="inner")
df_project_items.isna().sum()

# Join all three datasets for categories.
# Confirm the result has the expected 132 months and 52 columns, and check missing values.

df_join_cat = [df_index, df_wage]
df_project_categories = df_categories.join(df_join_cat, how="inner")
df_project_categories.isna().sum()

# Both datasets were created from the same original grocery dataset.
# The 9% missing-value threshold was applied independently to items
# and categories, followed by linear interpolation.
# Category averages may include items excluded from the item-level dataset.
# I can change it if you want to. 


#%% Calculating all the percentage change

df_pct_categories = (
    df_project_categories
    .pct_change()
    .dropna()
)


df_pct_categories.columns = (
    df_pct_categories.columns
    .str.replace(" ", "_")
    .str.replace(",", "", regex=False)
)

#%% Calculating percentage changes

# Percentage changes are used because the research question focuses on
# whether changes in grocery prices and inflation are associated with
# changes in hourly wages.

# The first row is removed because it has no previous month for comparison.
# The original price-level dataset is preserved in df_project_categories.

#%% 1.0 - Splitting the data (70% train and 30% test)

df_train, df_test = train_test_split(
    df_pct_categories,
    test_size=0.30,
    shuffle=False
)

df_train = df_train.copy()
df_test = df_test.copy()

#%% Splitting the data

# The data is split chronologically because the observations are monthly.
# Earlier observations are used for training, while later observations
# are reserved for testing the model.

    
    #%% Analyzing linear relationships

x_columns = df_train.drop(
    ["Average_Hourly_Wage"],
    axis=1
)

y_column = df_train["Average_Hourly_Wage"]

for predictor in list(x_columns.columns):

    plt.figure(figsize=(8, 5))

    sns.regplot(
        x=x_columns[predictor],
        y=y_column,
        ci=None,
        scatter_kws={"alpha": 0.7},
        line_kws={"color": "red"}
    )

    plt.xlabel(predictor)
    plt.ylabel(y_column.name)
    plt.title(
        f"{predictor} vs. {y_column.name}"
    )
    plt.grid()
    plt.show()
    
#%% Analyzing linear relationships

# Scatterplots are used to examine the individual linear relationship
# between each predictor and the percentage change in hourly wages.

# These plots are exploratory and do not prove that one variable causes
# changes in another variable.
    
#%% Checking correlation matrix. 

correlation_matrix = df_train.corr().round(3)

plt.figure(figsize=(12, 10))
sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

#%% Checking correlation matrix

# The correlation matrix measures the strength and direction of the
# linear relationships between the predictors and the response variable.

# Strong correlations among predictors may indicate multicollinearity.
# Multicollinearity can make individual regression coefficients less stable.

# Correlation is used as an exploratory measure and is not used alone
# to determine which variables should be removed from the model.

#%% Modeling - How closely does hourly wages follow inflation and grocery prices trend?

# 1.0 - Full model - All food categories and inflation index (variation consumer price index). 

# Defining predictors and responsive variables. 
x_full = x_columns

full_formula = (
    "Average_Hourly_Wage ~ "
    + " + ".join(x_columns.columns)
)

# Full Model.

model_full = smf.ols(full_formula, data=df_train).fit()
print(model_full.summary())

#%% Full model

# The full model includes all grocery categories and CPI percentage change.
# This model is used as the theory-based baseline because every category
# and inflation measure is relevant to the research question.

# The response variable is the monthly percentage change in hourly wages.

#%% Calculating VIF. +

x_full_vif = sm.add_constant(x_full)

vif_full_model = [
    variance_inflation_factor(x_full_vif, i)
    for i in range(x_full_vif.shape[1])
        if x_full_vif.columns[i] != "const"]

vif_columns = x_full_vif.columns[x_full_vif.columns != "const"]

vif_df = pd.DataFrame({
    "Predictor":vif_columns,
    "VIF":vif_full_model})

print(
    vif_df.sort_values(
        by="VIF",
        ascending=False
    )
)

#%% Calculating VIF

# VIF is used to identify multicollinearity among the predictors.

# A high VIF indicates that a predictor contains information similar to
# other predictors. However, VIF alone does not determine whether a
# variable should be removed.

# The constant is included only for the VIF calculation and is excluded
# from the reported VIF table.

#%% Adjusting the model based on the matrix and VIF values.

# Accordingly with the matrix, Bakery and grains, Meat, broad category and Vegetables are strongly correlated 
# with each other or with the response variable. VIF also showed high values for vegetables and bakery and grains.

#However, none of the variables has a vif higher than 10. Which lead us to test the model with  them and look at the p-value. 

#%% Partial f-test.

# Full model will be compared with the model eliminating the predictors with high p-values.

p_values = model_full.pvalues.sort_values(ascending=False).round(3)
print(p_values)

p_values_highest = (
    p_values[p_values > 0.05])
print(p_values_highest)


# Building reduced model.

columns_dropping = p_values_highest.index.to_list()

reduced_formula = (
    "Average_Hourly_Wage ~ "
    + " + ".join(
        column for column in x_columns.columns
        if column not in columns_dropping
    )
)


model_reduced_train = smf.ols(reduced_formula, data=df_train).fit()
print(model_reduced_train.summary())

# Comparing both models with Anova Table.

model_full_anova = smf.ols(
    full_formula,
    data=df_train
).fit()

model_reduced_anova = smf.ols(
    reduced_formula,
    data=df_train
).fit()

# Creating the ANOVA comparison table

anova_comparison = sm.stats.anova_lm(
    model_reduced_anova,
    model_full_anova
)

print(anova_comparison)

#%% Partial F-test

# Predictors with larger p-values are considered as candidates for a
# reduced model. The p-values are not used as the only basis for
# selecting the final model.

# The ANOVA comparison tests whether the removed predictors jointly
# improve the full model.

# If the ANOVA p-value is greater than 0.05, the reduced model does not
# significantly reduce the model's explanatory power compared with the
# full model.

#%% Evaluating VIF for reduced model.

# Calculating VIF. 

x_reduced = x_full.drop(columns_dropping, axis=1)
x_reduced_vif = sm.add_constant(x_reduced)

vif_reduced_model = [
    variance_inflation_factor(x_reduced_vif, i)
    for i in range(x_reduced_vif.shape[1])
        if x_reduced_vif.columns[i] != "const"]

vif_columns_reduced = x_reduced_vif.columns[x_reduced_vif.columns != "const"]

vif_df_reduced = pd.DataFrame({
    "Predictor":vif_columns_reduced,
    "VIF":vif_reduced_model})

print(
    vif_df_reduced.sort_values(
        by="VIF",
        ascending=False
    )
)


#%% Theory-informed reduced model

# Keep statistically important variables plus:
# - Eggs, because it had substantial variation
# - Drinks, because it showed notable negative variation
# - CPI, because inflation is central to your research question

p_values_theory = (
    p_values[p_values > 0.05]
    .drop(
        ["Consumer_Price_Index", "Eggs", "Drinks", "Intercept"],
        errors="ignore"
    )
)
print(p_values_theory)


# Building reduced model.

columns_dropping_theory = p_values_theory.index.to_list()

theory_formula = (
    "Average_Hourly_Wage ~ "
    + " + ".join(
        column for column in x_columns.columns
        if column not in columns_dropping_theory
    )
)


model_theory= smf.ols(theory_formula, data=df_train).fit()
print(model_theory.summary())

# Comparing both models with Anova Table.

model_full_anova = smf.ols(
    full_formula,
    data=df_train
).fit()

model_theory_anova = smf.ols(
    theory_formula,
    data=df_train
).fit()

# Creating the ANOVA comparison table

anova_comparison_theory = sm.stats.anova_lm(
    model_theory_anova,
    model_full_anova
)

print(anova_comparison_theory)

#%% Theory-informed reduced model

# Eggs is retained because it experienced substantial variation during
# the study period.

# Drinks is retained because it showed a notable negative variation.

# CPI is retained because inflation is central to the research question.

# These variables are retained for theoretical and economic importance,
# even if their individual p-values are not statistically significant.
# Therefore, they should not be interpreted as significant individual
# predictors unless their confidence intervals exclude zero.

#%% Evaluating VIF for theory model.

# Calculating VIF. 

x_theory = x_full.drop(columns_dropping_theory, axis=1)
x_theory = sm.add_constant(x_theory)

vif_theory_model = [
    variance_inflation_factor(x_theory, i)
    for i in range(x_theory.shape[1])
        if x_theory.columns[i] != "const"]

vif_columns_theory = x_theory.columns[x_theory.columns != "const"]

vif_theory_reduced = pd.DataFrame({
    "Predictor":vif_columns_theory,
    "VIF":vif_theory_model})

print(
    vif_theory_reduced.sort_values(
        by="VIF",
        ascending=False
    )
)

#%% Automated model selection.

# Defining stepwise function (using PRESS):
    
def stepwise_selection_press(
    data,
    response,
    initial_list=[],
    direction="both",
    scope=None,
    trace=True,
):
    """Replicates R's step() function using statsmodels OLS and PRESS."""
    if scope is None:
        scope = [c for c in data.columns if c != response]

    selected = list(initial_list)
    current_formula = (
        f"{response} ~ " + " + ".join(selected) if selected else f"{response} ~ 1"
    )
    current_model = smf.ols(current_formula, data=data).fit()
    
    # PRESS
    residuals = current_model.resid
    leverage = current_model.get_influence().hat_matrix_diag

    current_press = np.sum((residuals / (1 - leverage))**2)

    if trace:
        print(
            f"Initial Model: {current_formula} | PRESS: {current_press:.4f}"
        )

    while True:
        best_candidate = None
        best_press = current_press
        best_action = None

        # Try adding predictors (forward step)
        if direction in ["forward", "both"]:
            candidates_to_add = [c for c in scope if c not in selected]
            for candidate in candidates_to_add:
                test_vars = selected + [candidate]
                formula = f"{response} ~ " + " + ".join(test_vars)
                res = smf.ols(formula, data=data).fit()
                
                # PRESS
                residuals_res = res.resid
                leverage_res = res.get_influence().hat_matrix_diag

                press_res = np.sum((residuals_res / (1 - leverage_res))**2)
                
                if press_res < best_press:
                    best_press = press_res
                    best_candidate = candidate
                    best_action = "add"

        # Try removing predictors (backward step)
        if direction in ["backward", "both"]:
            for candidate in selected:
                test_vars = [c for c in selected if c != candidate]
                formula = (
                    f"{response} ~ " + " + ".join(test_vars)
                    if test_vars
                    else f"{response} ~ 1"
                )
                res = smf.ols(formula, data=data).fit()
                
                # PRESS
                residuals_res = res.resid
                leverage_res = res.get_influence().hat_matrix_diag

                press_res = np.sum((residuals_res / (1 - leverage_res))**2)
                
                if press_res < best_press:
                    best_press = press_res
                    best_candidate = candidate
                    best_action = "drop"

        # Check if an improvement was found
        if best_action == "add":
            selected.append(best_candidate)
            current_press = best_press
            if trace:
                print(
                    f"  + Added: {best_candidate} -> New PRESS: {current_press:.4f}"
                )
        elif best_action == "drop":
            selected.remove(best_candidate)
            current_press = best_press
            if trace:
                print(
                    f"  - Dropped: {best_candidate} -> New PRESS: {current_press:.4f}"
                )
        else:
            break

    final_formula = (
        f"{response} ~ " + " + ".join(selected) if selected else f"{response} ~ 1"
    )
    final_model = smf.ols(final_formula, data=data).fit()

    if trace:
        # PRESS
        residuals_final = final_model.resid
        leverage_final = final_model.get_influence().hat_matrix_diag

        press_final = np.sum((residuals_final / (1 - leverage_final))**2)
        
        print(
            f"Final Formula: {final_formula} | Final PRESS: {press_final:.4f}\n"
        )

    return final_model

#%% Stepwise Selection

# Eliminating "cont" from x_full.

x_full = x_full.copy()

result_step_press = stepwise_selection_press(
    df_train,
    response="Average_Hourly_Wage",
    initial_list=[],
    direction="both",
    scope=list(x_full.columns),
    trace=True)

print(result_step_press.summary())

#%% Comparing the 4 models (still using the training data): full, reduced, automated selection (stepwise) and theory-reduced model. 

# AIC, BIC, PRESS, R SQUARED ADJUSTED AND MALOW'S CP.

models_selection = {
    "Full Model": model_full,
    "Reduced Model": model_reduced_train,
    "Theory-Informed Reduced Model": model_theory,
    "Stepwise Selection": result_step_press}

comparison_validation = []

for model_name, model_values in models_selection.items():
    r_squared = (model_values.rsquared)
    r_squared_adj = (model_values.rsquared_adj)
    AIC = model_values.aic
    BIC = model_values.bic
    
    # Mallows' Cp
    
    n = model_values.nobs
    p = model_values.df_model + 1
    cp = (model_values.ssr / model_full.mse_resid) - n + 2*p

    # PRESS
    residuals = model_values.resid
    leverage = model_values.get_influence().hat_matrix_diag

    press = np.sum((residuals / (1 - leverage))**2)
    
    metrics = {
        "Model": model_name,
        "Rsquared":r_squared,
        "Rsquared Adj":r_squared_adj,
        "AIC":AIC,
        "BIC":BIC,
        "Mallow's CP":cp,
        "Press":press}
    
    comparison_validation.append(metrics)
    
model_validation_comparison = pd.DataFrame(
    comparison_validation)

model_validation_comparison = model_validation_comparison.set_index('Model')

pd.set_option(
    "display.max_columns",
    None
)

pd.set_option(
    "display.width",
    None
)

print(
    model_validation_comparison
    .round(4)
    .to_string()
)

# The Reduced Model and the Theory-Informed Reduced Model will be
# evaluated using the test dataset.

# The Reduced Model was selected because it had the strongest training
# model-selection results, including higher adjusted R-squared, lower AIC,
# lower BIC, and lower PRESS.

# The automated stepwise procedure selected the same predictors as the
# Reduced Model, providing additional support for this model structure.

# The Theory-Informed Reduced Model was retained for comparison because
# it keeps Eggs, Drinks, and Consumer Price Index due to their importance
# to the research question.

# The final model will be selected after comparing the models using
# test-set R-squared, RMSE, and MAE.

#%% Comparing the two selected models - F-test.


# Comparing both models with Anova Table.

model_reduced_anova = smf.ols(
    reduced_formula,
    data=df_train
).fit()

model_theory_anova = smf.ols(
    theory_formula,
    data=df_train
).fit()

# Creating the ANOVA comparison table

anova_comparison_final = sm.stats.anova_lm(
    model_reduced_anova,
    model_theory_anova
)

print(anova_comparison_final)

# The ANOVA comparison evaluated whether the theory-informed variables
# significantly improved the Reduced Model.

# The p-value was 0.576, which is greater than 0.05. Therefore, the
# theory-informed variables do not jointly provide significant additional
# explanatory power in the training data.

# We ill test the dataset with the reduced_model.

#%% Test Dataset - final model selection.

y_reduced_model = model_reduced_train.predict(df_test)
    
mse_test_reduced = mean_squared_error(df_test["Average_Hourly_Wage"], y_reduced_model)


actual_values = df_test["Average_Hourly_Wage"]

test_metrics_reduced = pd.DataFrame({
    "R-squared": [
        r2_score(actual_values, y_reduced_model)
    ],
    "MSE": [
        mean_squared_error(actual_values, y_reduced_model)
    ],
    "MAE": [
        mean_absolute_error(actual_values, y_reduced_model)
    ]
})

print(test_metrics_reduced.round(6))

#%% Final Reduced Model - Parameters

parameters_reduced = pd.DataFrame({
    "Coefficient": model_reduced_train.params,
    "P-value": model_reduced_train.pvalues,
    "Lower CI": model_reduced_train.conf_int()[0],
    "Upper CI": model_reduced_train.conf_int()[1]
})

print(parameters_reduced.round(6))

#%% Final Reduced Model - VIF

reduced_predictors = [
    column
    for column in model_reduced_train.model.exog_names
    if column != "Intercept"
]

x_reduced_vif = df_train[
    reduced_predictors
].copy()

x_reduced_vif = sm.add_constant(
    x_reduced_vif,
    has_constant="add"
)

vif_reduced_df = pd.DataFrame({
    "Predictor": [
        column
        for column in x_reduced_vif.columns
        if column != "const"
    ],
    "VIF": [
        variance_inflation_factor(
            x_reduced_vif.values,
            i
        )
        for i, column in enumerate(x_reduced_vif.columns)
        if column != "const"
    ]
})

print(
    vif_reduced_df.sort_values(
        by="VIF",
        ascending=False
    ).round(4)
)

#%% Final Reduced Model - Test Residuals

residuals_reduced = (
    actual_values - y_reduced_model
)

# Residuals vs. predicted values

plt.figure(figsize=(10, 6))

plt.scatter(
    y_reduced_model,
    residuals_reduced,
    alpha=0.7
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title(
    "Final Reduced Model: Test Residuals vs. Predicted Values"
)

plt.grid()
plt.tight_layout()
plt.show()


# Histogram of residuals

plt.figure(figsize=(10, 6))

plt.hist(
    residuals_reduced,
    bins=10,
    edgecolor="black"
)

plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.title(
    "Final Reduced Model: Test Histogram of Residuals"
)

plt.grid()
plt.tight_layout()
plt.show()


# Q-Q plot of residuals

sm.qqplot(
    residuals_reduced.dropna(),
    line="45",
    fit=True
)

plt.title(
    "Final Reduced Model: Test Q-Q Plot of Residuals"
)

plt.grid()
plt.tight_layout()
plt.show()

#%% Final Reduced Model - Correlation Heatmap

heatmap_columns = (
    reduced_predictors
    + ["Average_Hourly_Wage"]
)

correlation_matrix_reduced = (
    df_train[heatmap_columns]
    .corr()
    .round(3)
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    correlation_matrix_reduced,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title(
    "Final Reduced Model: Correlation Matrix"
)

plt.tight_layout()
plt.show()
