# 💼 Data Science Salary Predictor

An interactive Machine Learning application that predicts annual salaries for data science professionals based on job-related and company-related attributes.

Built using **Python, Pandas, Scikit-learn, Random Forest Regression, and Streamlit**, this project combines data preprocessing, machine learning, model evaluation, and interactive data visualization in a web application.

## 🌐 Live Demo

[**Launch Data Science Salary Predictor**](https://salary-predictor-2mwzbpwuk2czficrjcszbl.streamlit.app/)

## ✨ Features

- **Salary Prediction:** Estimate annual salaries in USD using selected job and company attributes.
- **Data Exploration:** Explore salary trends across experience levels, job titles, and work years.
- **Interactive Dashboard:** Use Streamlit tabs to navigate between exploration, prediction, and model evaluation.
- **Data Preprocessing:** Remove duplicate records, handle missing target values, and group less frequent categories.
- **Machine Learning:** Train a Random Forest regression model for salary prediction.
- **Categorical Encoding:** Apply One-Hot Encoding to categorical input features.
- **Model Evaluation:** Compare model performance against a mean-prediction baseline using MAE and R².

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Application logic |
| Pandas | Data manipulation and preprocessing |
| Scikit-learn | Machine learning and evaluation |
| Random Forest Regressor | Salary prediction |
| Streamlit | Interactive web application |

## 📊 Dataset

The application uses the **Data Science Job Salaries** dataset (`ds_salaries.csv`).

The dataset contains information related to data science job salaries and associated employment attributes.

### Input Features

- Experience Level
- Employment Type
- Job Title
- Company Size
- Company Location
- Work Year
- Remote Work Ratio

### Prediction Target

- Annual Salary (USD)

## 🏗️ System Architecture

```text
          SALARY DATASET
                 |
                 v
          Data Preprocessing
                 |
                 v
        Remove Duplicates
        Handle Missing Values
        Group Rare Categories
                 |
                 v
         Feature Selection
                 |
                 v
         One-Hot Encoding
                 |
                 v
          Train-Test Split
              (80/20)
                 |
                 v
       Random Forest Regressor
                 |
                 v
          Model Evaluation
             MAE / R²
                 |
                 v
          Streamlit Dashboard
           /      |      \
          /       |       \
       Explore  Predict   Model
```

## ⚙️ How It Works

### 1. Data Loading and Preprocessing

The dataset is loaded using Pandas.

Preprocessing includes:

- Removing duplicate records.
- Removing rows with missing salary targets.
- Mapping experience-level codes to readable labels.
- Grouping less frequent job titles and company locations into an `Other` category.

### 2. Feature Engineering

The model uses categorical and numerical features.

Categorical features are transformed using Scikit-learn's `OneHotEncoder`, with unknown categories handled safely.

### 3. Model Training

The dataset is divided into training and testing subsets using an 80/20 split.

A Random Forest Regressor is trained with:

- 200 decision trees.
- Random state: 42.
- Parallel processing using available CPU cores.

### 4. Salary Prediction

Users select their job-related and company-related attributes through the Streamlit prediction interface.

The trained model processes these inputs and estimates annual salary in USD.

### 5. Model Evaluation

The application displays:

- Baseline Mean Absolute Error (MAE).
- Random Forest Model MAE.
- R² score.

The baseline predicts the average salary from the training dataset, allowing comparison with the trained model.

## 📈 Application Sections

### Explore
Visualize salary patterns through interactive charts:

- Average salary by experience level.
- Average salary by job title.
- Average salary by work year.

### Predict
Select employment and company attributes to generate an estimated annual salary.

### Model
View training information and compare model evaluation metrics.

## 📂 Project Structure

```text
salary-predictor/
│
├── app.py              # Streamlit dashboard
├── model.py            # Data preprocessing and ML pipeline
├── eval.py             # Cross-validation model comparison
├── ds_salaries.csv     # Salary dataset
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

## 💻 Installation and Setup

### Prerequisites

- Python 3.9 or later
- Git
- pip package manager

### 1. Clone the Repository

```bash
git clone https://github.com/puff9808-ctrl/salary-predictor.git

cd salary-predictor
```

### 2. Create a Virtual Environment

**Windows:**

```powershell
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

The `ds_salaries.csv` dataset is included in the repository. Ensure it remains in the project root directory.

## 🧪 Model Evaluation

The project includes an additional evaluation script that compares different regression models using 5-fold cross-validation.

Run:

```bash
python eval.py
```

The script evaluates:

- Mean prediction baseline.
- Random Forest with 100 trees.
- Random Forest with 300 trees.
- Random Forest with a maximum depth of 10.
- Random Forest with a minimum leaf size of 5.
- Gradient Boosting Regressor.

The models are compared using Mean Absolute Error (MAE), and the script identifies the best-performing configuration among the tested options.

**Note:** The cross-validation comparison script is separate from the Random Forest model used in the deployed Streamlit application.

## 🔮 Future Improvements

- Hyperparameter tuning and model optimization.
- Additional regression algorithms.
- Feature importance visualization.
- More detailed exploratory data analysis.
- Improved prediction explanations.
- Expanded datasets and updated salary trends.

## 🎯 Key Learning Outcomes

- Data cleaning and preprocessing.
- Exploratory data analysis.
- Feature engineering and categorical encoding.
- Random Forest regression.
- Machine learning pipelines.
- Model evaluation using MAE and R².
- Cross-validation and model comparison.
- Interactive dashboard development with Streamlit.

## 👨‍💻 Author

**Bhukya Gowtham Naik**

[GitHub Profile](https://github.com/puff9808-ctrl)

---

⭐ If you find this project useful, consider giving the repository a star.
