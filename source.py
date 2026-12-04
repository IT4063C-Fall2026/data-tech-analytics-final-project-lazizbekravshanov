#!/usr/bin/env python
# coding: utf-8

# # Early Warning Signs for Students at Risk of Failing 📝
# 
# ![Banner](./assets/banner.jpeg)

# ## Topic
# Schools often find out a student is failing only when final grades come out. At that point it is too late to help. If teachers and counselors could spot warning signs early in the year, they could step in with tutoring, parent meetings, or extra support.
# 
# This matters because failing a course is one of the strongest predictors of dropping out, and dropping out affects income, health, and job chances for life. Portugal, where this data comes from, had one of the highest school failure rates in Europe when the data was collected. Underage drinking is also a public health concern, so it is worth checking whether it is a real warning sign.
# 
# **Stakeholder:** a school counselor who wants to know which students to check on early in the year.

# In[ ]:


get_ipython().run_line_magic('pip', 'install pandas matplotlib seaborn lxml ucimlrepo scikit-learn plotly')


# ## Project Question
# 1. Which early signals best predict failing the year: first period grade (G1), absences, past failures, study time, or alcohol use?
# 2. How early can we tell? Does the G1 grade already separate students who pass from students who fail?
# 3. Do social habits like going out and weekend drinking still matter once we account for study time and past failures?

# ## What would an answer look like?
# **Hypothesis:** students with a low first period grade (G1) and one or more past class failures are much more likely to fail the course. Social habits like going out and alcohol use will matter less than grades and past failures.
# 
# * A ranked bar chart showing which signals are most related to failing (final grade G3 below 10 out of 20).
# * A line chart of fail rate by G1 grade range, showing where the risk jumps.
# * A simple watch list rule, for example: students with 1 or more past failures and G1 below 10 fail X percent of the time.
# 
# **Limitations:** the data covers only two schools in Portugal, habits are self reported, and the results show links, not proof of cause.

# ## Data Sources
# | # | Source | Type | Description |
# |---|---|---|---|
# | 1 | Kaggle: Student Alcohol Consumption (student-mat.csv) | File (CSV) | 395 students, math class |
# | 2 | UCI Machine Learning Repository: Student Performance (id 320), loaded with the ucimlrepo package | API | 649 students, Portuguese language class |
# | 3 | Wikipedia: Academic grading in Portugal | Scraped web page | What each range of the 0 to 20 grading scale means |
# 
# Sources 1 and 2 come from the same study (Cortez and Silva, 2008) of two high schools in Portugal. Source 1 is loaded from the Kaggle file and source 2 through the UCI API. They cover different classes and are linked by student attributes.
# 
# ### How the datasets relate
# * **Math and Portuguese:** many students took both classes. They are matched on school, sex, age, address, famsize, Pstatus, Medu, Fedu, Mjob, Fjob, reason, nursery, and internet.
# * **Grading scale:** joined on the final grade (G3) by grade range, which turns a number like 14 into a label like "Good" and confirms that below 10 means failing.

# In[2]:


import pandas as pd
import requests
from io import StringIO
from ucimlrepo import fetch_ucirepo

math_df = pd.read_csv("data/student-mat.csv", sep=",")
print(math_df.shape)
math_df.head()


# In[3]:


student_performance = fetch_ucirepo(id=320)
por_df = pd.concat(
    [student_performance.data.features, student_performance.data.targets],
    axis=1,
)
print(por_df.shape)
por_df.head()


# In[4]:


url = "https://en.wikipedia.org/wiki/Academic_grading_in_Portugal"
headers = {"User-Agent": "IT4063C student project"}
html = requests.get(url, headers=headers, timeout=30).text
tables = pd.read_html(StringIO(html))
print(f"Found {len(tables)} tables")
for i, table in enumerate(tables):
    print(i, table.shape)
    display(table.head())
grading_df = tables[1].copy()
grade_numbers = grading_df["Grade"].astype(str).str.findall(r"\d+(?:\.\d+)?")


# In[5]:


grading_df["max_grade"] = grade_numbers.str[0].astype(float)
grading_df["min_grade"] = grade_numbers.str[-1].astype(float)
grading_df


# In[6]:


merge_keys = ["school", "sex", "age", "address", "famsize", "Pstatus",
              "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet"]
both_df = math_df.merge(por_df, on=merge_keys, suffixes=("_mat", "_por"))
print(f"Students in both classes: {len(both_df)}")

math_labeled = pd.merge_asof(
    math_df.assign(G3=math_df["G3"].astype(float)).sort_values("G3"),
    grading_df[["min_grade", "Qualification"]].sort_values("min_grade"),
    left_on="G3",
    right_on="min_grade",
    direction="backward",
)
math_labeled["Qualification"].value_counts()


# ## Approach and Analysis
# 1. Load the three sources and merge the math and Portuguese data on student attributes.
# 2. Create a pass or fail label (G3 below 10 is fail) and add grade labels from the grading scale table.
# 3. Compare fail rates across each warning signal (G1 range, absences, past failures, study time, alcohol use) with bar and line charts.
# 4. Check which signals still matter when looked at together, using correlation and a simple logistic regression.
# 5. Turn the strongest signals into a simple watch list rule a counselor could use.

# # Checkpoint 2
# 
# ## Exploratory Data Analysis (EDA)
# To look at both classes together, I stack the math and Portuguese data into one table called `students` and add a `course` column. I also add a `failed` column, where 1 means the final grade (G3) is below 10 out of 20, which is failing according to the Portuguese grading scale.

# In[7]:


import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

students = pd.concat(
    [math_df.assign(course="Math"), por_df.assign(course="Portuguese")],
    ignore_index=True,
)
students["failed"] = (students["G3"] < 10).astype(int)

print(students.shape)
students.groupby("course")["failed"].agg(["size", "mean"]).round(3)


# In[8]:


print("Data types:")
print(students.dtypes.value_counts())
print("\nMissing values:", students.isna().sum().sum())
print("Duplicate rows in math:", math_df.duplicated().sum())
print("Duplicate rows in Portuguese:", por_df.duplicated().sum())

students[["age", "absences", "failures", "G1", "G2", "G3"]].describe().round(2)


# **First look at data quality:** there are no missing values and no duplicate rows in either file. 17 columns are stored as text, and 8 of those are yes/no answers that should become 0/1 numbers. The summary also shows two things to look into: some students have a final grade of 0, and absences go up to 75 while the median is only 2.

# In[9]:


plt.figure(figsize=(10, 5))
sns.histplot(data=students, x="G3", hue="course", bins=21)
plt.axvline(9.5, color="red", linestyle="--")
plt.title("Final grade (G3) distribution")
plt.xlabel("Final grade (0 to 20)")
plt.show()


# **Visualization 1: Final grade distribution.** Most grades fall between 8 and 15, and the red line shows the pass line of 10. Many more math students fall left of it than Portuguese students. The most important finding is the separate bar at 0: 38 math students and 15 Portuguese students have a final grade of 0. This looks like a data issue, which I investigate in the cleaning section.

# In[10]:


students["G1_band"] = pd.cut(
    students["G1"],
    bins=[-1, 7, 9, 11, 13, 20],
    labels=["0-7", "8-9", "10-11", "12-13", "14-20"],
)

plt.figure(figsize=(10, 5))
sns.barplot(data=students, x="G1_band", y="failed", hue="course", errorbar=None)
plt.title("Fail rate by first period grade (G1)")
plt.xlabel("First period grade range (G1)")
plt.ylabel("Share of students who failed the year")
plt.show()

students.groupby(["course", "G1_band"], observed=True)["failed"].mean().unstack().round(2)


# **Visualization 2: Fail rate by first period grade.** This answers my second question: yes, the first period grade already separates most students. Students with a G1 of 0 to 7 failed 90% of the time in math and 84% in Portuguese. Students with a G1 of 12 or higher almost never failed. The risky middle group is 8 to 11, which is where a counselor would get the most value from checking in early.

# In[11]:


signals = ["failed", "G1", "failures", "absences", "studytime",
           "goout", "Dalc", "Walc", "Medu", "Fedu", "age"]

plt.figure(figsize=(11, 8))
sns.heatmap(students[signals].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation between early signals and failing")
plt.show()


# **Visualization 3: Correlation heatmap.** The strongest link to failing is the first period grade (G1, -0.61), followed by past failures (0.37). Study time, going out, and alcohol use (Dalc, Walc) have only weak correlations with failing, between 0.08 and 0.11 in absolute value. Weekday and weekend drinking are strongly related to each other (0.63), so a model probably only needs one of them. Parents' education (Medu and Fedu) is also closely related (0.64).

# In[12]:


failures_rate = students.groupby(["failures", "course"])["failed"].mean().unstack()

failures_rate.plot(kind="bar", figsize=(10, 5), rot=0)
plt.title("Fail rate by number of past class failures")
plt.xlabel("Past class failures")
plt.ylabel("Fail rate")
plt.show()

failures_rate.round(2)


# **Visualization 4: Fail rate by past failures (pandas and matplotlib).** Past failures are a strong warning sign. In math, 25% of students with no past failures failed the year, compared to 82% of students with 2 past failures. Portuguese shows the same pattern, from 9% to 50%. Together with the heatmap, this partly answers my third question: social habits like going out and drinking matter a little, but much less than grades and past failures.

# In[13]:


plt.figure(figsize=(10, 4))
sns.boxplot(data=students, x="absences", y="course")
plt.title("School absences by course")
plt.xlabel("Number of absences")
plt.ylabel("")
plt.show()

print("Students with more than 30 absences:", (students["absences"] > 30).sum())


# **Visualization 5: Absences box plot.** Absences are very skewed. Most students have under 10, but a few have 40, 56, and even 75. Only 6 students have more than 30 absences. These values are possible, so they are not errors, but they can pull averages and models in one direction, so I cap them in the cleaning section.

# In[14]:


plt.figure(figsize=(7, 7))
sns.scatterplot(data=both_df, x="G3_mat", y="G3_por", alpha=0.5)
plt.axvline(9.5, color="red", linestyle="--")
plt.axhline(9.5, color="red", linestyle="--")
plt.title("Math vs Portuguese final grade (students in both classes)")
plt.xlabel("Math final grade (G3)")
plt.ylabel("Portuguese final grade (G3)")
plt.show()

print("Correlation:", round(both_df["G3_mat"].corr(both_df["G3_por"]), 2))


# **Visualization 6: Math vs Portuguese grades.** For the 382 students in both classes, the correlation is 0.48. Students who do well in one class usually do well in the other, but not always. Many students pass Portuguese and fail math (the top left area), so a student's risk should be checked per class, not just per student. The column of points at math grade 0 shows the same 0 grade issue from Visualization 1.

# ### Interactive Visualizations
# The six charts above are static. The next two charts are interactive (made with Plotly), so you can hover over any point or square to see the exact numbers, zoom in, and click the legend to hide or show a course.
# 
# > Note: GitHub does not show Plotly charts. To use them, open the notebook in VS Code or Jupyter. I also save each chart as an HTML file in the `assets` folder, which opens in any browser.

# In[ ]:


import plotly.express as px

fig = px.scatter(
    students,
    x="G1",
    y="G3",
    color="course",
    opacity=0.6,
    hover_data=["failures", "absences", "studytime", "school"],
    title="First period grade (G1) vs final grade (G3)",
    labels={"G1": "First period grade (G1)", "G3": "Final grade (G3)"},
)
fig.add_hline(y=9.5, line_dash="dash", line_color="red",
              annotation_text="Pass line (10)")
fig.write_html("assets/interactive_g1_vs_g3.html", include_plotlyjs="cdn")
fig.show()


# **Visualization 7: G1 vs final grade (interactive).** Almost every student sits close to a straight line, which shows that the first period grade is a strong preview of the final grade. Hovering over the points below the red pass line shows that many of them also have past failures or many absences. The dots at a final grade of 0 are the students who did not take the final exam.

# In[ ]:


risk_table = students.pivot_table(
    index="failures",
    columns="G1_band",
    values="failed",
    aggfunc="mean",
    observed=True,
)

fig = px.imshow(
    risk_table.round(2),
    text_auto=True,
    color_continuous_scale="Reds",
    title="Fail rate by first period grade (G1) and past failures",
    labels={"x": "First period grade range (G1)",
            "y": "Past class failures",
            "color": "Fail rate"},
)
# treat the grade ranges and failure counts as labels, not dates or numbers
fig.update_xaxes(type="category")
fig.update_yaxes(type="category")
fig.write_html("assets/interactive_risk_heatmap.html", include_plotlyjs="cdn")
fig.show()


# **Visualization 8: Risk heatmap (interactive).** Each square is the fail rate for one group of students. The darkest squares are in the bottom left, where students have a low G1 and past failures. Students with a G1 of 12 or higher almost never fail, even if they failed a class before. The one dark square at a G1 of 12 to 13 with 2 past failures is only a single student, so I don't read much into it. This heatmap is the basis for the watch list rule in the final summary.

# ## Data Cleaning and Transformation
# 
# ### Missing and duplicate values

# In[15]:


print("Missing values:", students.isna().sum().sum())
print("Full duplicate rows:", students.duplicated().sum())
print("Math rows sharing the 13 merge keys:", math_df.duplicated(subset=merge_keys).sum())
print("Portuguese rows sharing the 13 merge keys:", por_df.duplicated(subset=merge_keys).sum())


# There are no missing values and no full duplicate rows, so nothing needs to be filled or removed. However, 4 math rows and 12 Portuguese rows share the same 13 values I use to merge the two classes. These are different students who happen to look the same on those columns, not duplicates. It means the merge is not a perfect student ID, which is a limitation of this dataset that I note for the analysis.
# 
# ### Anomaly: final grade of 0

# In[16]:


zero_g3 = students[students["G3"] == 0]
print("Students with a final grade of 0:", len(zero_g3))
print("Highest absences in this group:", zero_g3["absences"].max())
display(zero_g3[["course", "G1", "G2", "G3", "absences"]].head())

students["no_final_exam"] = ((students["G3"] == 0) & (students["absences"] == 0)).astype(int)
students.groupby("course")["no_final_exam"].sum()


# All 53 students with a final grade of 0 also have 0 absences, and they had real grades earlier in the year (G1 up to 12). A student who never missed class but scored 0 does not make sense. The most likely meaning is that these students left the class or did not take the final exam, and the absences were not recorded after that.
# 
# I am keeping these students because leaving a class is exactly the outcome a counselor wants to prevent, so they still count as failed. I added a `no_final_exam` flag so I can test my results with and without them later.
# 
# ### Outliers: absences

# In[17]:


cap = students["absences"].quantile(0.99)
students["absences_capped"] = students["absences"].clip(upper=cap)

print(f"99th percentile of absences: {cap:.1f}")
print("Rows capped:", (students["absences"] > cap).sum())


# I capped absences at the 99th percentile (about 26). This changes only 11 rows. The original `absences` column is kept, and `absences_capped` will be used for modeling, so a few extreme values do not dominate the results.
# 
# ### Data type changes

# In[18]:


yes_no_cols = ["schoolsup", "famsup", "paid", "activities",
               "nursery", "higher", "internet", "romantic"]
for col in yes_no_cols:
    students[col] = (students[col] == "yes").astype(int)

nominal_cols = ["school", "sex", "address", "famsize", "Pstatus",
                "Mjob", "Fjob", "reason", "guardian", "course"]
students[nominal_cols] = students[nominal_cols].astype("category")

# Grade ranges come from the scraped grading table (grading_df)
students["grade_label"] = pd.cut(
    students["G3"],
    bins=[0, 3.5, 9.5, 13.5, 15.5, 17.5, 20.01],
    labels=["Poor", "Weak", "Sufficient", "Good", "Very good", "Excellent"],
    right=False,
)

print(students.shape, "missing:", students.isna().sum().sum())
students[["course", "G3", "grade_label", "failed", "no_final_exam", "absences_capped"]].sample(8, random_state=42)


# I made three type changes:
# * The 8 yes/no columns became 1 and 0 so they can be used in calculations and models.
# * The 10 text columns with no order (like school, job, and course) became the `category` type.
# * The final grade now has a label from the scraped Portuguese grading scale (Poor, Weak, Sufficient, Good, Very good, Excellent). The labels line up exactly with my `failed` column, since Poor and Weak are the failing labels, which confirms the pass line of 10.
# 
# The cleaned table has 1,044 rows, 39 columns, and no missing values.

# ## Machine Learning Plan
# 
# **Model type:** this is a classification problem. The target is `failed` (1 or 0). I plan to start with logistic regression because it is simple and easy to explain to a counselor, then compare it with a decision tree and a random forest.
# 
# **Features:** only information a school has early in the year: G1, past failures, absences, study time, going out, alcohol use, parents' education, and support columns. I will not use G2, because it comes too late in the year to give an early warning.
# 
# **Challenges I expect:**
# 1. **Imbalanced classes.** Only 15% of Portuguese students and 33% of math students failed. A model could look accurate by predicting "pass" for everyone.
# 2. **Small dataset.** There are only 395 math students, so a complex model could memorize the data instead of learning from it.
# 3. **The grade 0 group.** Students who likely left the class may look different from students who failed normally.
# 4. **Text columns.** Columns like Mjob and reason need to be converted into numbers.
# 
# **How I plan to address them:**
# 1. Use recall and F1 score instead of only accuracy, and try `class_weight="balanced"`, because missing a student who will fail is worse than checking in on a student who passes.
# 2. Use cross validation and keep the models simple.
# 3. Train with and without the `no_final_exam` students and compare the results.
# 4. Use one hot encoding (`pd.get_dummies`) for the category columns.

# # Checkpoint 3: Machine Learning
# 
# I follow the six step process from class:
# 1. **Ask:** can we predict early in the year which students will fail (final grade below 10)? This is a **classification** problem with two classes: passed (0) and failed (1).
# 2. **Prepare:** load the data, look for issues, and split it into training and test sets.
# 3. **Process:** build a scikit-learn pipeline that imputes, scales, and encodes the data.
# 4. **Analyze:** train several models and compare them with cross validation.
# 5. **Evaluate:** test the chosen model on the test set it has never seen.
# 6. **Share:** explain what the model learned and what a counselor could do with it.

# In[19]:


from sklearn.model_selection import train_test_split, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, make_scorer, classification_report,
                             ConfusionMatrixDisplay)


# ## Prepare: EDA to find issues before modeling
# 
# I start again from the raw math and Portuguese data so that all cleaning happens inside the scikit-learn pipeline, not by hand.

# In[20]:


ml_df = pd.concat(
    [math_df.assign(course="Math"), por_df.assign(course="Portuguese")],
    ignore_index=True,
)
ml_df["failed"] = (ml_df["G3"] < 10).astype(int)

print(ml_df.shape)
print("Missing values:", ml_df.isna().sum().sum())
print("\nShare of students who passed (0) and failed (1):")
print(ml_df["failed"].value_counts(normalize=True).round(3))
print("\nData types:")
print(ml_df.dtypes.value_counts())


# **Issues found and how I handle them:**
# * **Imbalanced classes:** only 22% of students failed. A model that always says "pass" would be 78% accurate and still useless, so I compare models on **recall** and **F1**, not only accuracy, and use `class_weight="balanced"`.
# * **Data leakage:** G2 and G3 are grades from later in the year, and G3 is how the target is made. Using them would be cheating, so I remove them. I keep G1 because a school has it early.
# * **Text columns:** 18 columns are text (like school, Mjob, and yes/no answers), so they need to be encoded as numbers.
# * **Different scales:** columns like absences (0 to 75) and G1 (0 to 20) have very different ranges, so numeric columns need scaling.
# * **Missing values:** there are none right now, but I still add an imputer to the pipeline so it works if new student data has gaps.
# * **Highly related columns:** the Checkpoint 2 heatmap showed that weekday and weekend drinking are strongly related (0.63), and so are mother's and father's education (0.64).
# 
# ## Process: add and remove features

# In[21]:


# New features: combine columns that are strongly related
ml_df["total_alcohol"] = ml_df["Dalc"] + ml_df["Walc"]
ml_df["parent_edu"] = ml_df["Medu"] + ml_df["Fedu"]

# Remove the target, the late grades (leakage), and the columns that were combined
X = ml_df.drop(columns=["G2", "G3", "failed", "Dalc", "Walc", "Medu", "Fedu"])
y = ml_df["failed"]

print("Features:", X.shape[1])
X.head()


# I added two features, `total_alcohol` and `parent_edu`, to replace four columns that carried almost the same information. I removed G2 and G3 to avoid leakage.
# 
# ## Prepare: split into training and test sets
# I use an 80/20 split with **stratify=y**. Because only 22% of students failed, a random split could put too few failing students in the test set by chance. Stratifying keeps the same fail rate in both sets, so the test results are fair. `random_state=42` makes the split the same every time I run the notebook.

# In[22]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("Training set:", X_train.shape, " Test set:", X_test.shape)
print("Fail rate in training set:", round(y_train.mean(), 3))
print("Fail rate in test set:", round(y_test.mean(), 3))


# Both sets have the same 22% fail rate, so the split worked as planned.
# 
# ## Process: the scikit-learn pipeline
# The pipeline has two parts:
# * **Numeric columns:** fill any missing values with the median, then scale them with `StandardScaler` so every column has a similar range.
# * **Categorical columns:** fill any missing values with the most common value, then turn them into 0/1 columns with `OneHotEncoder`. `handle_unknown="ignore"` keeps the model from crashing if it sees a new category later.
# 
# The pipeline is fit only on the training set, so no information from the test set leaks into the cleaning steps.

# In[23]:


numeric_cols = X.select_dtypes(include="number").columns.tolist()
categorical_cols = X.select_dtypes(exclude="number").columns.tolist()

print("Numeric columns:", len(numeric_cols))
print("Categorical columns:", len(categorical_cols))

numeric_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_cols),
    ("cat", categorical_pipeline, categorical_cols),
])

X_train_prepared = preprocessor.fit_transform(X_train)
print("Shape after the pipeline:", X_train_prepared.shape)


# After encoding, the 30 original features become 57 columns, all numeric and scaled.
# 
# ## Analyze: test multiple models with cross validation
# I compare five models. The baseline always predicts "pass", so any useful model has to beat it. I use 5 fold cross validation on the training set only, so the test set stays untouched until the end.

# In[24]:


models = {
    "Baseline (always pass)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
}

scoring = {
    "accuracy": "accuracy",
    "recall": "recall",
    "f1": make_scorer(f1_score, zero_division=0),
}

cv_results = []
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    scores = cross_validate(pipe, X_train, y_train, cv=5, scoring=scoring)
    cv_results.append({
        "Model": name,
        "CV accuracy": round(scores["test_accuracy"].mean(), 3),
        "CV recall": round(scores["test_recall"].mean(), 3),
        "CV F1": round(scores["test_f1"].mean(), 3),
    })

pd.DataFrame(cv_results).sort_values("CV F1", ascending=False)


# **What the cross validation shows:**
# * The baseline gets 78% accuracy but 0 recall, which proves accuracy alone is misleading here.
# * Random Forest, Logistic Regression, and the Decision Tree all do much better, with F1 scores around 0.70 to 0.73.
# * K-Nearest Neighbors finds only about a third of the failing students, so it is the weakest real model.

# In[25]:


test_results = []
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    test_results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, pred), 3),
        "Precision": round(precision_score(y_test, pred, zero_division=0), 3),
        "Recall": round(recall_score(y_test, pred), 3),
        "F1": round(f1_score(y_test, pred, zero_division=0), 3),
    })

pd.DataFrame(test_results).sort_values("F1", ascending=False)


# ## Evaluate: choosing a model
# The test set results match the cross validation, which means the models are not overfitting. Random Forest has a slightly higher F1, but I chose **Logistic Regression**:
# * Its F1 is almost the same (0.708 vs 0.712 on the test set).
# * It has higher **recall** (0.87 vs 0.80), so it catches more students who will fail. For an early warning tool, missing a struggling student is worse than checking in on a student who would have passed.
# * It is easy to explain. A counselor can see which factors raise or lower a student's risk.

# In[26]:


final_model = Pipeline([
    ("prep", preprocessor),
    ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
])
final_model.fit(X_train, y_train)
y_pred = final_model.predict(X_test)

print(classification_report(y_test, y_pred, target_names=["Passed", "Failed"]))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["Passed", "Failed"], cmap="Blues"
)
plt.title("Logistic Regression: test set results")
plt.show()


# On the 209 test students, the model found 40 of the 46 students who failed (87% recall). It also flagged some students who passed, which is an acceptable trade off for an early warning tool, since a check in from a counselor does no harm.
# 
# ## Share: what the model learned

# In[27]:


feature_names = final_model.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(final_model.named_steps["model"].coef_[0], index=feature_names)
top_coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(10)

plt.figure(figsize=(9, 5))
top_coefs.sort_values().plot(kind="barh", color="steelblue")
plt.title("Top 10 factors in the Logistic Regression model")
plt.xlabel("Effect on the chance of failing (positive = higher risk)")
plt.show()


# The first period grade (G1) is by far the strongest factor: a higher G1 means a much lower chance of failing. Being in the math course, attending the smaller MS school, and past class failures raise the risk. A few father's job categories also show up, but those groups are small, so I don't rely on them. Alcohol use is not in the top 10, which matches what I found in Checkpoint 2.
# 
# **Answer to my project questions:** a school can predict most failing students early in the year using the first period grade and past failures. A simple rule for counselors is to check in with any student who has a low G1 or at least one past failure.
# 
# **Limitations and next steps:**
# * About 382 students appear in both the math and Portuguese data, so the same student can be in both the training and test sets. A next step is to split by student instead of by row.
# * The data comes from only two schools in Portugal, so the model may not work the same way for other schools.
# * I could tune the model settings (for example with `GridSearchCV`) and test the model with and without the students who had a final grade of 0.

# # Final Summary and Conclusion
# 
# ## A simple watch list rule
# A counselor does not need to run a model to use these results. The code below tests a simple rule: **check in with any student whose first period grade (G1) is below 10, or who has failed a class before.**

# In[ ]:


students["on_watch_list"] = (students["G1"] < 10) | (students["failures"] >= 1)

watch_summary = students.groupby("on_watch_list")["failed"].agg(["size", "mean"])
watch_summary.columns = ["students", "fail_rate"]
print(watch_summary.round(3))

caught = students.loc[students["on_watch_list"], "failed"].sum() / students["failed"].sum()
print("\nShare of all failing students that the rule catches:", round(caught, 3))


# The rule puts about a third of the students on the watch list. More than half of those students fail the year, compared with only about 4% of the students not on the list. The rule catches about 88% of all failing students, which is close to the 87% recall of the logistic regression model, but it is much easier for a school to use.
# 
# ## Answers to my project questions
# 1. **Which early signals best predict failing?** The first period grade (G1) is by far the strongest signal, followed by past class failures. Absences and study time matter a little. Alcohol use is a weak signal.
# 2. **How early can we tell?** Very early. After the first grading period, students with a G1 of 0 to 7 failed most of the time, and students with a G1 of 12 or higher almost never failed. The risky middle group is a G1 of 8 to 11.
# 3. **Do social habits still matter?** Not much. Once G1 and past failures are in the model, going out and alcohol use are not among the top 10 factors.
# 
# **Hypothesis check:** my hypothesis was supported. Students with a low G1 and past failures are much more likely to fail, and social habits matter less than grades.
# 
# ## Challenges and what I learned
# * **Combining the data:** the math and Portuguese files have no student ID, so I had to match students on 13 background columns. I learned that merging without a clear key needs careful checking.
# * **The grade 0 group:** 53 students had a final grade of 0 but real grades earlier. This taught me to look at odd values before modeling instead of just removing them.
# * **Imbalanced classes:** only 22% of students failed, so accuracy alone was misleading. I learned to use recall and F1 and to pick the model that catches more failing students.
# * **Data leakage:** G2 and G3 come too late in the year to be early warnings, so I removed them. I learned that a model is only useful if it uses information that is available at the time the decision is made.

# ## Prior Feedback and Updates
# **Feedback received (Checkpoint 1 peer review on GitHub):** my reviewer liked the topic, the stakeholder, and the questions, and said using two datasets from the same study makes merging easier. They suggested two improvements:
# * State the hypothesis more directly, for example that students with lower G1 grades and past failures are more likely to fail.
# * Add Markdown cells that explain each step before the code, so the notebook is easier to follow.
# 
# **Changes made based on this feedback:**
# * I added a clear, one sentence hypothesis at the top of the "What would an answer look like?" section. My Checkpoint 3 model supports it: G1 and past failures are among the strongest factors, and alcohol is weak.
# * In Checkpoints 2 and 3, every code step now has a Markdown cell before it explaining what I am doing and a short write up after it explaining the result.
# 
# **Feedback received (Checkpoint 2 peer review):** my reviewer liked the topic but said the question could be too broad. Many things can cause a student to fail, not only alcohol, such as family, poverty, location, and school support. They also asked how a school could actually notice these warning signs early, and whether this is a school level or a country level issue.
# 
# **Changes made:**
# * In Checkpoint 2, I added a combined `students` table, explained how the math and Portuguese files are linked, and added a data cleaning section and a machine learning plan.
# * In Checkpoint 3, my model uses all the available factors (family, parents' education, school support, absences, past failures, and more), not only alcohol, which addresses the concern that the question focused too much on drinking.
# * To answer how a school can notice warning signs early, I limited the model to information a school has early in the year (G1 and background data) and removed the later grades G2 and G3.
# * The results show that alcohol is a weak signal compared to the first period grade and past failures. I also note in my limitations that the data only covers two schools in Portugal, so the results may not apply to other countries.

# ## Resources and References
# * Cortez, P. and Silva, A. (2008). Using Data Mining to Predict Secondary School Student Performance.
# * UCI Machine Learning Repository, Student Performance: https://archive.ics.uci.edu/dataset/320/student+performance
# * Kaggle, Student Alcohol Consumption: https://www.kaggle.com/datasets/uciml/student-alcohol-consumption
# * Wikipedia, Academic grading in Portugal: https://en.wikipedia.org/wiki/Academic_grading_in_Portugal
# * scikit-learn documentation (pipelines, model selection, and metrics): https://scikit-learn.org/stable/user_guide.html
# 

# In[28]:


# ⚠️ Make sure you run this cell at the end of your notebook before every submission!
get_ipython().system('jupyter nbconvert --to python source.ipynb')

