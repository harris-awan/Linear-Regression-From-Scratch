# Linear Regression & Gradient Descent From Scratch

This repository contains a ground-up mathematical implementation of parametric statistical learning. Instead of relying on high-level machine learning libraries, this project implements a simple linear regression model and its optimization engine—Gradient Descent—using pure mathematical workflows in NumPy.

🔗 **Live Notebook:** [View my original work on Kaggle](https://www.kaggle.com/code/harrisawan/linear-regression-from-scratch)

## 🧮 Mathematical Framework & Optimization
The model establishes a standard linear relationship mapping independent study hours ($X$) to dependent exam scores ($Y$):

$$Y = mX + b + \epsilon$$

Where $m$ represents the feature weight (slope), $b$ represents the baseline bias (intercept), and $\epsilon$ represents random environmental noise. 

Optimization is handled entirely via **Gradient Descent**, running through 1,000 iterations to iteratively calculate partial derivatives and minimize the Mean Squared Error (MSE) loss function:
* **Weight Update Function:** $\frac{\partial}{\partial m} = -\frac{2}{n} \sum X(Y - \hat{Y})$
* **Bias Update Function:** $\frac{\partial}{\partial b} = -\frac{2}{n} \sum (Y - \hat{Y})$

## 📊 Results & Algorithmic Verification
The custom algorithm started completely blind at baseline parameters of $m = 0, b = 0$. Over 1,000 algorithmic updates, the model successfully minimized total cost and isolated the core data signals, matching professional industry-standard implementations almost perfectly.

| Metric / Parameter | Custom Handbuilt Engine | Scikit-Learn Reference |
| :--- | :--- | :--- |
| **Slope ($m$)** | 4.6480 | 4.5913 |
| **Intercept ($b$)** | 21.7583 | 22.1295 |
| **Final MSE Loss** | 51.6500 | 51.6214 |

### Coefficient of Determination ($R^2$)
The model achieved a verified **$R^2$ score of 0.74**, meaning the calculated regression line successfully explains **74%** of the variance in student exam scores. The remaining **26%** represents the un-predictable background noise ($\epsilon$) intentionally injected into the simulation setup.

## 🛠️ Tech Stack
* **Languages:** Python
* **Libraries:** NumPy (Vectorized matrix math), Matplotlib & Seaborn (Loss convergence plotting and scatter line-of-best-fit tracking)
