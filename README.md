# Data Cleaning Chatbot

## About the Project

Cleaning data is one of the most important steps in any data analysis or machine learning project. However, doing it manually can take a lot of time, especially when working with large datasets.

To make this process easier, I developed an **Data Cleaning Chatbot** using Python and Streamlit. This application helps users upload datasets, identify common data quality issues, and clean their data automatically.

## Project Objectives

The main goal of this project is to reduce manual effort in data cleaning and make the process easier for users.

- Automate common data cleaning tasks.
- Identify and handle missing and null values.
- Detect and manage outliers.
- Identify invalid data entries.
- Fix inconsistent data formats and category labels.
- Standardize date formats.
- Compare dataset quality before and after cleaning.
- 
## Features

### 1. Upload and Preview Dataset

Users can upload datasets in CSV, Excel, and Parquet formats. After uploading, the application displays a preview along with the total number of rows and columns.

### 2. Automated Data Cleaning

The application runs a cleaning pipeline that handles different types of data quality issues:

- **Missing Values:** Identifies and handles missing and null values.
- **Outliers:** Detects and manages unusual numerical values.
- **Invalid Data:** Identifies invalid or inconsistent entries.
- **Formatting Issues:** Standardizes inconsistent text and data formats.
- **Category Labels:** Corrects inconsistent categorical values.
- **Date Cleaning:** Detects date columns and converts valid dates into a standard format.

### 3. Data Profiling

Before cleaning, the application analyses the uploaded dataset and provides basic information such as:

- Total rows and columns.
- Missing values.
- Duplicate records.
- Column data types.

### 4. Before-and-After Cleaning Report

Once the cleaning process is completed, users can see how the dataset has changed.

The report includes:

- Number of rows before and after cleaning.
- Missing values before and after cleaning.
- Duplicate records before and after cleaning.

This helps users understand the impact of the cleaning process.

### 5. Automated Cleaning Pipeline

The application uses a modular cleaning pipeline to process uploaded datasets. Each cleaning task is handled by a separate Python module, making the code easier to maintain and update.

The pipeline combines different cleaning operations and produces a cleaned dataset that users can download for further analysis.

### 6. Download Cleaned Dataset

After cleaning, users can download the processed dataset and use it for further analysis, visualization, or machine learning projects.

## Technologies Used

| Technology | Purpose                        |
| ---------- | ------------------------------ |
| Python     | Core programming language      |
| Pandas     | Data manipulation and cleaning |
| NumPy      | Numerical operations           |
| Streamlit  | Building the web application   |
| OpenAI API | AI chatbot integration         |
| OpenPyXL   | Excel file handling            |
| PyArrow    | Parquet file support           |
| VS Code    | Development environment        |

## Project Structure

```text
data_cleaning_chatbot/
│
├── __pycache__
   ├── pipeline.cpython-314.pyc
├── .streamlit
   ├── config.toml
├── app.py
├── chatbot.py
├── check_env.py
├── data_loader.py
├── pipeline.py
├── profiler.py
├── report_generator.py
├── requirements.txt
│
├── cleaning/
   ├── missing_null_pipeline.py
   ├── outlier_pipeline.py
   ├── invalid_data_pipeline.py
   ├── formatting_pipeline.py
   ├── category_labels_pipeline.py
   └── date_cleaning.py

```

## Installation and Setup

Follow these steps to run the project on your local system.

**1. Clone the repository**

```bash
git clone https://github.com/your-username/ai-data-cleaning-chatbot.git
```

**2. Open the project folder**

```bash
cd ai-data-cleaning-chatbot
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

**4. Activate the environment (Windows)**

```bash
venv\Scripts\activate
```

**5. Install the required libraries**

```bash
pip install -r requirements.txt
```

**6. Configure the OpenAI API key**

Create a `.env` file in the project directory:

```env
OPENAI_API_KEY=your_api_key_here
```

**7. Run the application**

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## How the Application Works

1. Upload a dataset in CSV, Excel, or Parquet format.
2. Preview the uploaded dataset.
3. Analyse the dataset using the profiling module.
4. Run the automated data cleaning pipeline.
5. Identify and handle different data quality issues.
6. Generate a report comparing the dataset before and after cleaning.
7. Ask questions about the dataset using the AI chatbot.
8. Download the cleaned dataset.

## 💡 What I Learned

While developing this project, I gained practical experience in:

- Working with real-world datasets using Pandas and NumPy.
- Understanding different data quality issues.
- Building automated data cleaning pipelines.
- Organizing Python code into reusable modules.
- Developing interactive applications using Streamlit.
- Integrating the OpenAI API into a Python application.

## Future Improvements

I plan to improve this project by adding:

- More advanced data validation techniques.
- Additional data cleaning methods.
- Interactive charts and visualizations.
- Custom cleaning options for users.
- More detailed data quality reports.
- Improved AI-generated data insights.

---
If you find this project useful, feel free to star the repository!!
