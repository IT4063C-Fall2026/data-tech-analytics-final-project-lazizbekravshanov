# Early Warning Signs for Students at Risk of Failing

## Project Overview
Schools often find out a student is failing only when final grades come out, which is too late to help. This project looks for warning signs a school counselor could see early in the year.

I combined three data sources: the Kaggle Student Alcohol Consumption file (math class), the UCI Student Performance dataset loaded through the `ucimlrepo` API (Portuguese class), and the Portuguese grading scale scraped from Wikipedia. I explored the data with 6 static and 2 interactive visualizations, cleaned it with a scikit-learn pipeline, and compared 5 classification models.

**Main findings:**
* The first period grade (G1) is the strongest early warning sign, followed by past class failures. Alcohol use is a weak signal.
* A Logistic Regression model found 87% of the students who failed in the test set.
* A simple rule works almost as well: check in with any student whose G1 is below 10 or who has failed a class before. This rule catches about 88% of failing students.

**Files:**
* `source.ipynb`: the full project notebook
* `assets/interactive_*.html`: the interactive charts, which open in any browser
* Presentation video: (add your link here)
* Presentation slides: (add your link here)

## Self Assessment and Reflection

### Self Assessment

| Category          | Score    |
| ----------------- | -------- |
| **Setup**         | 10 / 10 |
| **Execution**     | 20 / 20 |
| **Documentation** | 10 / 10 |
| **Presentation**  | 30 / 30 |
| **Total**         | 70 / 70 |

### Reflection

#### What went well?
Finding a clear answer went well. The first period grade and past failures turned out to be strong warning signs, and the results from the charts, the model, and the simple watch list rule all agreed with each other.

#### What did not go well?
Merging the math and Portuguese data was harder than I expected because there is no student ID. I had to match students on 13 background columns. I also found 53 students with a final grade of 0, which took time to understand.

#### What did you learn?
I learned how to combine data from a file, an API, and a web page, how to build a cleaning pipeline with scikit-learn, and why accuracy alone is not enough when the classes are imbalanced. I also learned to remove columns like G2 and G3 that would leak the answer into the model.

#### What would you do differently next time?
I would split the data by student instead of by row, so the same student cannot be in both the training and test sets. I would also tune the model with a grid search and try data from more schools.

---

## Getting Started
### Installing Dependencies

To ensure that you have all the dependencies installed, and that we can have a reproducible environment, we will be using `pipenv` to manage our dependencies. `pipenv` is a tool that allows us to create a virtual environment for our project, and install all the dependencies we need for our project. This ensures that we can have a reproducible environment, and that we can all run the same code.

```bash
pipenv install
```

This sets up a virtual environment for our project, and installs the following dependencies:

- `ipykernel`
- `jupyter`
- `notebook`
- `black`
  Throughout your analysis and development, you will need to install additional packages. You can can install any package you need using `pipenv install <package-name>`. For example, if you need to install `numpy`, you can do so by running:

```bash
pipenv install numpy
```

This will update update the `Pipfile` and `Pipfile.lock` files, and install the package in your virtual environment.

## Helpful Resources:
* [Markdown Syntax Cheatsheet](https://docs.github.com/en/get-started/writing-on-github/getting-started-with-writing-and-formatting-on-github/basic-writing-and-formatting-syntax)
* [Dataset options](https://it4063c.github.io/guides/datasets)