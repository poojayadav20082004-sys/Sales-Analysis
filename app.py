from flask import Flask, render_template, request,redirect,url_for,jsonify
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import io
import base64
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns
import os
from io import StringIO
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score


app = Flask(__name__)

@app.route('/')
def home():
    return render_template('welcome.html')  # index.html should be in the 'templates' folder

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')

        # Just print the form data to confirm it's received
        print(f"User Signed Up:\nUsername: {username}\nEmail: {email}")

        # Redirect to login page
        return redirect(url_for('login'))

    return render_template('signup.html')
 

@app.route('/login')
def login():
    return render_template('login.html') 

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html') 

@app.route('/get-graph')
def generate_graph():
    plt.figure()
    plt.plot([1, 2, 3, 4], [10, 5, 8, 12])
    plt.title('Sample Graph')

    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    graph_url = "data:image/png;base64," + base64.b64encode(img.read()).decode()

    return jsonify({'graph': graph_url})

@app.route('/get-table')
def generate_table():
    df = pd.DataFrame({
        'A': [1, 2, 3],
        'B': [4, 5, 6]
    })
    table_html = df.to_html(classes='table table-bordered', index=False)
    return jsonify({'table': table_html})


from flask import render_template
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

@app.route('/data-cleaning')
def data_cleaning():
    try:
        sales_df = pd.read_csv('Sales_data_mod.csv')

        # 1. Handle Missing Values
        missing_before = sales_df.isnull().sum().to_frame('Missing').reset_index()
        missing_before.columns = ['Column', 'Missing']
        missing_before_html = missing_before.to_html(classes='table table-striped', index=False)

        sales_df.dropna(subset=['Quantity Ordered', 'Price Each', 'Order Date'], inplace=True)
        sales_df['Month'].fillna(sales_df['Month'].mode()[0], inplace=True)

        # 2. Remove Duplicates
        sales_df.drop_duplicates(subset=['Order ID'], inplace=True)

        # 3. Correct Data Types
        sales_df['Quantity Ordered'] = pd.to_numeric(sales_df['Quantity Ordered'], errors='coerce')
        sales_df['Price Each'] = pd.to_numeric(sales_df['Price Each'], errors='coerce')
        sales_df['Order Date'] = pd.to_datetime(sales_df['Order Date'], errors='coerce')
        sales_df['Month'] = sales_df['Month'].astype(int)
        sales_df['Hour'] = sales_df['Hour'].astype(int)
        sales_df = sales_df[sales_df['Month'] == 1]  # Optional filter

        # 4. Normalize numeric columns
        scaler = MinMaxScaler()
        numeric_cols = ['Quantity Ordered', 'Price Each', 'Sales']
        sales_df[numeric_cols] = scaler.fit_transform(sales_df[numeric_cols])

        # 5. Output generation
        shape_info = f"{sales_df.shape[0]} rows × {sales_df.shape[1]} columns"

        cleaned_head_html = sales_df.head().to_html(classes='table table-bordered table-hover', index=False, table_id='cleanedTable')

        missing_after = sales_df.isnull().sum().to_frame('Missing After').reset_index()
        missing_after.columns = ['Column', 'Missing']
        missing_after_html = missing_after.to_html(classes='table table-striped', index=False)

        dtypes = pd.DataFrame(sales_df.dtypes, columns=['Data Type']).reset_index()
        dtypes.columns = ['Column', 'Data Type']
        dtypes_html = dtypes.to_html(classes='table table-striped', index=False)

        return render_template(
            'data_cleaning.html',
            shape_info=shape_info,
            cleaned_head=cleaned_head_html,
            missing_before=missing_before_html,
            missing_after=missing_after_html,
            dtypes=dtypes_html
        )

    except Exception as e:
        return f"<h3>Error: {e}</h3>"


@app.route('/data-exploration')
def data_exploration():
    try:
        sales_df = pd.read_csv('Sales_data_mod.csv')
    except FileNotFoundError:
        return "Error: 'Sales_data.csv' not found."
    except pd.errors.ParserError:
        return "Error: Could not parse 'Sales_data.csv'."
    except Exception as e:
        return f"An unexpected error occurred: {e}"

    # Data Cleaning
    sales_df.dropna(subset=['Quantity Ordered', 'Price Each', 'Order Date'], inplace=True)
    sales_df['Month'].fillna(sales_df['Month'].mode()[0], inplace=True)
    sales_df.drop_duplicates(subset=['Order ID'], inplace=True)

    sales_df['Quantity Ordered'] = pd.to_numeric(sales_df['Quantity Ordered'], errors='coerce')
    sales_df['Price Each'] = pd.to_numeric(sales_df['Price Each'], errors='coerce')
    sales_df['Order Date'] = pd.to_datetime(sales_df['Order Date'], errors='coerce')
    sales_df['Month'] = sales_df['Month'].astype(int)
    sales_df['Hour'] = sales_df['Hour'].astype(int)
    sales_df = sales_df[sales_df['Month'] == 1]  
    sales_df['Sales'] = sales_df['Quantity Ordered'] * sales_df['Price Each']

    numerical_features = ['Quantity Ordered', 'Price Each', 'Sales']
    scaler = MinMaxScaler()
    sales_df[numerical_features] = scaler.fit_transform(sales_df[numerical_features])

    # Save plots to static folder
    if not os.path.exists('static'):
        os.makedirs('static')

    # Histogram Plot
    plt.figure(figsize=(15, 5))
    for i, col in enumerate(numerical_features):
        plt.subplot(1, 3, i + 1)
        sns.histplot(sales_df[col], kde=True)
        plt.title(f'Distribution of {col}')
    plt.tight_layout()
    plt.savefig('static/histograms.png')
    plt.close()

    # Scatter Plot
    plt.figure(figsize=(15, 5))
    for i, col in enumerate(['Quantity Ordered', 'Price Each']):
        plt.subplot(1, 2, i + 1)
        sns.scatterplot(x=sales_df[col], y=sales_df['Sales'])
        plt.title(f'{col} vs. Sales')
    plt.tight_layout()
    plt.savefig('static/scatterplots.png')
    plt.close()

    # Bar Plot
    plt.figure(figsize=(15, 5))
    for i, col in enumerate(['Product', 'City']):
        plt.subplot(1, 2, i + 1)
        sales_by_category = sales_df.groupby(col)['Sales'].mean()
        sns.barplot(x=sales_by_category.index, y=sales_by_category.values)
        plt.xticks(rotation=90)
        plt.title(f'Average Sales by {col}')
    plt.tight_layout()
    plt.savefig('static/barplots.png')
    plt.close()

    # 3. Box plots for 'Sales' across different 'Product' and 'City'
    plt.figure(figsize=(18, 6))
    for i, col in enumerate(['Product', 'City']):
        plt.subplot(1, 2, i + 1)
        sns.boxplot(x=sales_df[col], y=sales_df['Sales'])
        plt.xticks(rotation=90)
        plt.title(f'Sales Distribution by {col}')
    plt.tight_layout()
    plt.show()

    return render_template('data_exploration.html',
                           shape=sales_df.shape,
                           dtypes=sales_df.dtypes,
                           missing=sales_df.isnull().sum().to_dict())

@app.route('/data_visualization')
def data_visualization():
    try:
        sales_df = pd.read_csv('Sales_data_mod.csv')
    except Exception as e:
        return f"Error reading data: {e}"

    # Data Cleaning (as you've written)
    sales_df.dropna(subset=['Quantity Ordered', 'Price Each', 'Order Date'], inplace=True)
    sales_df['Month'].fillna(sales_df['Month'].mode()[0], inplace=True)
    sales_df.drop_duplicates(subset=['Order ID'], inplace=True)

    sales_df['Quantity Ordered'] = pd.to_numeric(sales_df['Quantity Ordered'], errors='coerce')
    sales_df['Price Each'] = pd.to_numeric(sales_df['Price Each'], errors='coerce')
    sales_df['Order Date'] = pd.to_datetime(sales_df['Order Date'], errors='coerce')
    sales_df['Month'] = sales_df['Month'].astype(int)
    sales_df['Hour'] = sales_df['Hour'].astype(int)
    sales_df = sales_df[sales_df['Month'] == 1]  

    sales_df['Sales'] = sales_df['Quantity Ordered'] * sales_df['Price Each']

    scaler = MinMaxScaler()
    numerical_features = ['Quantity Ordered', 'Price Each', 'Sales']
    sales_df[numerical_features] = scaler.fit_transform(sales_df[numerical_features])

    # Create plots directory if it doesn't exist
    plot_dir = os.path.join('static', 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    # Scatter plots
    plt.figure(figsize=(18, 6))
    for i, col in enumerate(['Quantity Ordered', 'Price Each']):
        plt.subplot(1, 2, i + 1)
        sns.scatterplot(x=sales_df[col], y=sales_df['Sales'], hue=sales_df['Month'], palette='viridis')
        plt.title(f'{col} vs. Sales (Colored by Month)')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, 'scatter.png'))
    plt.close()

    # Histograms
    plt.figure(figsize=(18, 6))
    for i, col in enumerate(['Product', 'City']):
        plt.subplot(1, 2, i + 1)
        if sales_df[col].nunique() < 20:
            sns.countplot(x=sales_df[col], order=sales_df[col].value_counts().index)
            plt.xticks(rotation=90)
        else:
            sns.histplot(sales_df[col], kde=True)
        plt.title(f'Distribution of {col}')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, 'hist.png'))
    plt.close()

    # Box plots
    plt.figure(figsize=(18, 6))
    for i, col in enumerate(['Product', 'City']):
        plt.subplot(1, 2, i + 1)
        sns.boxplot(x=sales_df[col], y=sales_df['Sales'])
        plt.xticks(rotation=90)
        plt.title(f'Sales Distribution by {col}')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, 'box.png'))
    plt.close()

    return render_template('data_visualization.html')

@app.route('/data_splitting')
def data_splitting():
    output = StringIO()

    try:
        sales_df = pd.read_csv('Sales_data_mod.csv')
        output.write("<h3>Initial Data Sample:</h3>")
        output.write(sales_df.head().to_html(classes='table table-bordered'))
        output.write(f"<p>Shape: {sales_df.shape}</p>")
    except FileNotFoundError:
        return "<h2>Error:</h2> 'Sales_data.csv' not found."
    except pd.errors.ParserError:
        return "<h2>Error:</h2> Could not parse 'Sales_data.csv'."
    except Exception as e:
        return f"<h2>Unexpected error:</h2> {e}"

    # Data Cleaning
    missing_values = sales_df.isnull().sum()
    output.write("<h3>Missing Values per Column:</h3>")
    output.write(missing_values.to_frame().to_html(classes='table table-bordered'))

    sales_df.dropna(subset=['Quantity Ordered', 'Price Each', 'Order Date'], inplace=True)
    sales_df['Month'].fillna(sales_df['Month'].mode()[0], inplace=True)
    sales_df.drop_duplicates(subset=['Order ID'], inplace=True)

    sales_df['Quantity Ordered'] = pd.to_numeric(sales_df['Quantity Ordered'], errors='coerce')
    sales_df['Price Each'] = pd.to_numeric(sales_df['Price Each'], errors='coerce')
    sales_df['Order Date'] = pd.to_datetime(sales_df['Order Date'], errors='coerce')
    sales_df['Month'] = sales_df['Month'].astype(int)
    sales_df['Hour'] = sales_df['Hour'].astype(int)
    sales_df = sales_df[sales_df['Month'] == 1]  

    # Normalization
    numerical_features = ['Quantity Ordered', 'Price Each', 'Sales']
    scaler = MinMaxScaler()
    sales_df[numerical_features] = scaler.fit_transform(sales_df[numerical_features])

    # Verifying data
    output.write(f"<p>Shape after cleaning: {sales_df.shape}</p>")
    output.write("<h3>Data Types After Cleaning:</h3>")
    output.write(sales_df.dtypes.to_frame().to_html(classes='table table-bordered'))
    output.write("<h3>Cleaned Data Sample:</h3>")
    output.write(sales_df.head().to_html(classes='table table-bordered'))
    output.write("<h3>Missing Values After Cleaning:</h3>")
    output.write(sales_df.isnull().sum().to_frame().to_html(classes='table table-bordered'))

    # Splitting
    X = sales_df.drop('Sales', axis=1)
    y = sales_df['Sales']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    output.write(f"<h3>Dataset Split Shapes:</h3>")
    output.write(f"<p>X_train: {X_train.shape}</p>")
    output.write(f"<p>X_test: {X_test.shape}</p>")
    output.write(f"<p>y_train: {y_train.shape}</p>")
    output.write(f"<p>y_test: {y_test.shape}</p>")

    result_html = output.getvalue()
    output.close()

    return render_template('data_splitting.html', result_html=result_html)

@app.route('/feature_engineering')
def feature_engineering():
    try:
        # Read your CSV file directly
        sales_df = pd.read_csv('Sales_data_mod.csv')

               # Calculate missing values before cleaning
        missing_values = sales_df.isnull().sum()
        missing_values = missing_values[missing_values > 0]

        # Plot missing values
        plt.figure(figsize=(10, 6))
        sns.barplot(x=missing_values.index, y=missing_values.values)
        plt.title('Missing Values per Column')
        plt.xticks(rotation=45)
        plt.tight_layout()

        # Save plot
        plot_filename = 'static/missing_values_plot.png'
        plt.savefig(plot_filename)
        plt.close()

        # Cleaning steps
        sales_df.dropna(subset=['Quantity Ordered', 'Price Each', 'Order Date'], inplace=True)
        sales_df['Month'].fillna(sales_df['Month'].mode()[0], inplace=True)
        sales_df.drop_duplicates(subset=['Order ID'], inplace=True)
        sales_df['Quantity Ordered'] = pd.to_numeric(sales_df['Quantity Ordered'], errors='coerce')
        sales_df['Price Each'] = pd.to_numeric(sales_df['Price Each'], errors='coerce')
        sales_df['Order Date'] = pd.to_datetime(sales_df['Order Date'], errors='coerce')

        # Feature Engineering
        sales_df['Month'] = sales_df['Order Date'].dt.month
        sales_df['Hour'] = sales_df['Order Date'].dt.hour
        sales_df['Quarter'] = sales_df['Order Date'].dt.quarter
        sales_df['Sales'] = sales_df['Quantity Ordered'] * sales_df['Price Each']
        sales_df = sales_df[sales_df['Month'] == 1]  

        # Normalize
        scaler = MinMaxScaler()
        numerical_features = ['Quantity Ordered', 'Price Each', 'Sales']
        sales_df[numerical_features] = scaler.fit_transform(sales_df[numerical_features])

        # Sales Growth Rate
        sales_df['Sales Growth Rate'] = sales_df.groupby('Product')['Sales'].transform(lambda x: x.pct_change())
        sales_df['Sales Growth Rate'] = sales_df['Sales Growth Rate'].fillna(0)
        sales_df['Sales Growth Rate'] = sales_df['Sales Growth Rate'].replace([np.inf, -np.inf], 0)
        sales_df['Sales Growth Rate'] = sales_df['Sales Growth Rate'].astype(float)
        sales_df['Month'] = sales_df['Month'].astype(int)
        sales_df['Quarter'] = sales_df['Quarter'].astype(int)
        sales_df = sales_df[sales_df['Month'] == 1]  

        # Create a plot of Sales Growth Rate by Product
        plt.figure(figsize=(16, 8))  # wider and taller for better spacing
        sns.boxplot(data=sales_df, x='Product', y='Sales Growth Rate')
        plt.title('Sales Growth Rate Distribution by Product')
        plt.xticks(rotation=75, ha='right')  # Rotate more and align right
        plt.tight_layout()


        sales_growth_plot = 'static/sales_growth_rate_plot.png'
        plt.savefig(sales_growth_plot)
        plt.close()

        # Convert DataFrame to HTML
        result_html = sales_df[['Product', 'Sales Growth Rate', 'Month', 'Quarter']].head(20) \
            .style.format({
        'Sales Growth Rate': '{:.2f}',
        'Month': '{:.0f}',
        'Quarter': '{:.0f}'
    }) \
    .set_table_attributes('class="table table-striped" style="width:100%;"') \
    .set_properties(subset=['Sales Growth Rate', 'Month', 'Quarter'], **{'text-align': 'right'}) \
    .hide(axis='index') \
    .to_html()


        missing_summary = missing_values.to_frame(name='Missing Count').to_html()
        return render_template('feature_engineering.html', table=result_html,missing_table=missing_summary)

    except Exception as e:
        return f"<h3>Error Occurred:</h3><p>{e}</p>"

@app.route('/model_evaluation')
def model_evaluation():
    try:
        sales_df = pd.read_csv('Sales_data_mod.csv')
    except Exception as e:
        return f"<h2>Error loading CSV: {e}</h2>"

    # EDA & Preprocessing
    sales_df.dropna(subset=['Quantity Ordered', 'Price Each', 'Order Date'], inplace=True)
    sales_df['Month'].fillna(sales_df['Month'].mode()[0], inplace=True)
    sales_df.drop_duplicates(subset=['Order ID'], inplace=True)
    sales_df['Quantity Ordered'] = pd.to_numeric(sales_df['Quantity Ordered'], errors='coerce')
    sales_df['Price Each'] = pd.to_numeric(sales_df['Price Each'], errors='coerce')
    sales_df['Order Date'] = pd.to_datetime(sales_df['Order Date'], errors='coerce')
    sales_df['Month'] = sales_df['Month'].astype(int)
    sales_df['Hour'] = sales_df['Hour'].astype(int)
    sales_df = sales_df[sales_df['Month'] == 1]  

    # Normalize
    numerical_features = ['Quantity Ordered', 'Price Each', 'Sales']
    scaler = MinMaxScaler()
    sales_df[numerical_features] = scaler.fit_transform(sales_df[numerical_features])

    # ML Preparation
    X = sales_df[['Quantity Ordered', 'Price Each', 'Month', 'Hour']]
    y = sales_df['Sales']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train models
    linear_model = LinearRegression()
    rf_model = RandomForestRegressor()

    linear_model.fit(X_train, y_train)
    rf_model.fit(X_train, y_train)

    # Predict
    linear_predictions = linear_model.predict(X_test)
    rf_predictions = rf_model.predict(X_test)

    # Evaluate
    results = {
        'Linear Regression': {
            'MSE': mean_squared_error(y_test, linear_predictions),
            'R2': r2_score(y_test, linear_predictions)
        },
        'Random Forest Regressor': {
            'MSE': mean_squared_error(y_test, rf_predictions),
            'R2': r2_score(y_test, rf_predictions)
        }
    }

    # Render to HTML
    return render_template('model_evaluation.html', results=results)

@app.route('/model_training')
def model_training():
    try:
        # Load data
        sales_df = pd.read_csv('Sales_data_mod.csv')

        # Handle Missing Values
        sales_df.dropna(subset=['Quantity Ordered', 'Price Each', 'Order Date'], inplace=True)
        sales_df['Month'].fillna(sales_df['Month'].mode()[0], inplace=True)

        # Remove Duplicates
        sales_df.drop_duplicates(subset=['Order ID'], inplace=True)

        # Correct Data Types
        sales_df['Quantity Ordered'] = pd.to_numeric(sales_df['Quantity Ordered'], errors='coerce')
        sales_df['Price Each'] = pd.to_numeric(sales_df['Price Each'], errors='coerce')
        sales_df['Order Date'] = pd.to_datetime(sales_df['Order Date'], errors='coerce')
        sales_df['Month'] = sales_df['Month'].astype(int)
        sales_df['Hour'] = sales_df['Hour'].astype(int)
        sales_df = sales_df[sales_df['Month'] == 1]  

        # Create 'Sales'
        sales_df['Sales'] = sales_df['Quantity Ordered'] * sales_df['Price Each']

        # Normalize
        scaler = MinMaxScaler()
        numerical_features = ['Quantity Ordered', 'Price Each', 'Sales']
        sales_df[numerical_features] = scaler.fit_transform(sales_df[numerical_features])

        # Train-Test Split
        X = sales_df.drop('Sales', axis=1)
        y = sales_df['Sales']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        numerical_cols = ['Quantity Ordered', 'Price Each', 'Month', 'Hour']
        X_train_num = X_train[numerical_cols]
        X_test_num = X_test[numerical_cols]

        # Train Models
        linear_model = LinearRegression()
        rf_model = RandomForestRegressor()

        linear_model.fit(X_train_num, y_train)
        rf_model.fit(X_train_num, y_train)

        # Predictions
        linear_predictions = linear_model.predict(X_test_num)
        rf_predictions = rf_model.predict(X_test_num)

        # Evaluation Metrics
        metrics = {
            "Linear Regression": {
                "MSE": round(mean_squared_error(y_test, linear_predictions), 4),
                "R2": round(r2_score(y_test, linear_predictions), 4)
            },
            "Random Forest": {
                "MSE": round(mean_squared_error(y_test, rf_predictions), 4),
                "R2": round(r2_score(y_test, rf_predictions), 4)
            }
        }

        # Save plots
        os.makedirs("static", exist_ok=True)

        # Plot for Linear Regression
        plt.figure()
        plt.scatter(y_test, linear_predictions, alpha=0.5)
        plt.xlabel("Actual Sales")
        plt.ylabel("Predicted Sales")
        plt.title("Linear Regression: Actual vs Predicted")
        linear_plot_path = "static/linear_plot.png"
        plt.savefig(linear_plot_path)
        plt.close()

        # Plot for Random Forest
        plt.figure()
        plt.scatter(y_test, rf_predictions, alpha=0.5, color='green')
        plt.xlabel("Actual Sales")
        plt.ylabel("Predicted Sales")
        plt.title("Random Forest: Actual vs Predicted")
        rf_plot_path = "static/rf_plot.png"
        plt.savefig(rf_plot_path)
        plt.close()

        # Convert data table to HTML
        table_html = sales_df.head().to_html(classes='table table-striped', index=False)

        return render_template("model_training.html", metrics=metrics, table_html=table_html,
                               linear_plot=linear_plot_path, rf_plot=rf_plot_path)

    except FileNotFoundError:
        return "Error: 'Sales_data.csv' not found."
    except Exception as e:
        return f"An unexpected error occurred: {e}"

@app.route('/data_cleaning_single_product')
def data_cleaning_single_product():
    try:
        target_product = "iPhone"
        sales_df = pd.read_csv('Sales_data_mod.csv')
        sales_df = sales_df[sales_df['Product'] == target_product]
        sales_df.dropna(subset=['Quantity Ordered', 'Price Each', 'Order Date'], inplace=True)
        sales_df['Quantity Ordered'] = pd.to_numeric(sales_df['Quantity Ordered'], errors='coerce')
        sales_df['Price Each'] = pd.to_numeric(sales_df['Price Each'], errors='coerce')
        sales_df['Order Date'] = pd.to_datetime(sales_df['Order Date'], errors='coerce')
        sales_df['Month'] = sales_df['Order Date'].dt.month
        sales_df['Hour'] = sales_df['Order Date'].dt.hour
        sales_df['Sales'] = sales_df['Quantity Ordered'] * sales_df['Price Each']
        scaler = MinMaxScaler()
        numerical = ['Quantity Ordered', 'Price Each', 'Sales']
        sales_df[numerical] = scaler.fit_transform(sales_df[numerical])
        cleaned_head = sales_df.head().to_html(classes='table', index=False)
        shape_info = f"{sales_df.shape[0]} rows × {sales_df.shape[1]} columns"
        return render_template(
            'data_cleaning_single_product.html',
            shape_info=shape_info,
            cleaned_head=cleaned_head,
            product=target_product
        )
    except Exception as e:
        return f"<h3>Error: {e}</h3>"

@app.route('/data_exploration_single_product')
def data_exploration_single_product():
    try:
        target_product = "iPhone"
        sales_df = pd.read_csv('Sales_data_mod.csv')

        # Clean and convert types
        sales_df.dropna(subset=['Quantity Ordered', 'Price Each', 'Order Date', 'Product'], inplace=True)
        sales_df['Quantity Ordered'] = pd.to_numeric(sales_df['Quantity Ordered'], errors='coerce')
        sales_df['Price Each'] = pd.to_numeric(sales_df['Price Each'], errors='coerce')
        sales_df['Order Date'] = pd.to_datetime(sales_df['Order Date'], errors='coerce')
        sales_df.dropna(subset=['Quantity Ordered', 'Price Each', 'Order Date'], inplace=True)

        # Extract features
        sales_df['Month'] = sales_df['Order Date'].dt.month
        sales_df['Hour'] = sales_df['Order Date'].dt.hour

        # Filter product
        sales_df = sales_df[sales_df['Product'] == target_product]

        # Handle empty or incorrect product case
        if sales_df.empty or sales_df['Price Each'].mean() <= 500:
            return f"<h3>⚠️ No valid data for '{target_product}' or price is too low. Please check your dataset.</h3>"

        # Calculate sales
        sales_df['Sales'] = sales_df['Quantity Ordered'] * sales_df['Price Each']
        sales_df.dropna(subset=['Sales'], inplace=True)

        # Create static directory if it doesn't exist
        os.makedirs('static', exist_ok=True)

        # 1. Histograms
        plt.figure(figsize=(15, 5))
        for i, col in enumerate(['Quantity Ordered', 'Price Each', 'Sales']):
            plt.subplot(1, 3, i + 1)
            sns.histplot(sales_df[col], kde=(col != 'Quantity Ordered'), bins=20, color='skyblue', edgecolor='black')
            plt.title(f'Distribution of {col}')
            plt.xlabel(col)
            plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig('static/hist_single_product.png')
        plt.close()

        # 2. Scatter Plot
        plt.figure(figsize=(10, 5))
        sns.scatterplot(x='Quantity Ordered', y='Sales', data=sales_df, color='green')
        plt.title(f'{target_product}: Quantity Ordered vs Sales')
        plt.xlabel("Quantity Ordered")
        plt.ylabel("Sales")
        plt.tight_layout()
        plt.savefig('static/scatter_single_product.png')
        plt.close()

        # 3. Box Plots
        plt.figure(figsize=(15, 5))
        for i, col in enumerate(['Quantity Ordered', 'Price Each', 'Sales']):
            plt.subplot(1, 3, i + 1)
            sns.boxplot(y=sales_df[col], color='orange')
            plt.title(f'Boxplot of {col}')
            plt.ylabel(col)
        plt.tight_layout()
        plt.savefig('static/boxplot_single_product.png')
        plt.close()

        # 4. Monthly Sales Bar Chart
        monthly_sales = sales_df.groupby('Month')['Sales'].sum().reset_index()
        plt.figure(figsize=(8, 5))
        sns.barplot(data=monthly_sales, x='Month', y='Sales', palette='Blues_d')
        plt.title(f'{target_product}: Total Sales by Month')
        plt.xlabel('Month')
        plt.ylabel('Total Sales')
        plt.tight_layout()
        plt.savefig('static/bar_monthly_sales.png')
        plt.close()

        # 5. Hourly Sales Bar Chart
        hourly_sales = sales_df.groupby('Hour')['Sales'].sum().reset_index()
        plt.figure(figsize=(10, 5))
        sns.barplot(data=hourly_sales, x='Hour', y='Sales', palette='Purples_d')
        plt.title(f'{target_product}: Total Sales by Hour')
        plt.xlabel('Hour of Day')
        plt.ylabel('Total Sales')
        plt.tight_layout()
        plt.savefig('static/bar_hourly_sales.png')
        plt.close()

        return render_template('data_exploration_single_product.html',
                               shape=sales_df.shape,
                               dtypes=sales_df.dtypes,
                               missing=sales_df.isnull().sum().to_dict(),
                               product=target_product)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"<h3>❌ Error in Data Exploration: {str(e)}</h3>"



@app.route('/data_splitting_single_product')
def data_splitting_single_product():
    try:
        target_product = "iPhone"
        sales_df = pd.read_csv('Sales_data_mod.csv')

        # Filter
        sales_df = sales_df[sales_df['Product'] == target_product]

        # Clean
        sales_df.dropna(subset=['Quantity Ordered', 'Price Each', 'Order Date'], inplace=True)
        sales_df['Quantity Ordered'] = pd.to_numeric(sales_df['Quantity Ordered'], errors='coerce')
        sales_df['Price Each'] = pd.to_numeric(sales_df['Price Each'], errors='coerce')
        sales_df['Order Date'] = pd.to_datetime(sales_df['Order Date'], errors='coerce')
        sales_df['Month'] = sales_df['Order Date'].dt.month
        sales_df['Hour'] = sales_df['Order Date'].dt.hour
        sales_df['Sales'] = sales_df['Quantity Ordered'] * sales_df['Price Each']

        # Normalize
        scaler = MinMaxScaler()
        features = ['Quantity Ordered', 'Price Each', 'Sales']
        sales_df[features] = scaler.fit_transform(sales_df[features])

        # Split data
        X = sales_df[['Quantity Ordered', 'Price Each', 'Month', 'Hour']]
        y = sales_df['Sales']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        return render_template('data_splitting_single_product.html', result_html=f"""
            <h3>Data Splitting for Product: {target_product}</h3>
            <p>Original shape: {sales_df.shape}</p>
            <p>X_train: {X_train.shape}, X_test: {X_test.shape}</p>
            <p>y_train: {y_train.shape}, y_test: {y_test.shape}</p>
            <h4>Sample Cleaned Data:</h4>
            {sales_df.head().to_html(classes='table table-bordered')}
        """)
    except Exception as e:
        return f"<h2>Error: {e}</h2>"

@app.route('/data_visualization_single_product')
def data_visualization_single_product():
    try:
        target_product = "iPhone"
        sales_df = pd.read_csv('Sales_data_mod.csv')

        # Step 1: Clean and convert types
        sales_df.dropna(subset=['Quantity Ordered', 'Price Each', 'Order Date', 'Product'], inplace=True)
        sales_df['Quantity Ordered'] = pd.to_numeric(sales_df['Quantity Ordered'], errors='coerce')
        sales_df['Price Each'] = pd.to_numeric(sales_df['Price Each'], errors='coerce')
        sales_df['Order Date'] = pd.to_datetime(sales_df['Order Date'], errors='coerce')

        # Step 2: Filter for specific product
        sales_df = sales_df[sales_df['Product'] == target_product].copy()
        sales_df.dropna(inplace=True)

        # Step 3: Feature engineering
        sales_df['Month'] = sales_df['Order Date'].dt.month
        sales_df['Hour'] = sales_df['Order Date'].dt.hour
        sales_df['Sales'] = sales_df['Quantity Ordered'] * sales_df['Price Each']

        # Step 4: Plot directory setup
        plot_dir = os.path.join('static', 'product_plots')
        os.makedirs(plot_dir, exist_ok=True)

        # --- Plot 1: Quantity vs Sales (Scatter Plot with Month Hue) ---
        plt.figure(figsize=(8, 5))
        sns.scatterplot(data=sales_df, x='Quantity Ordered', y='Sales', hue='Month', palette='cool')
        plt.title(f"{target_product} - Quantity vs Sales")
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, 'scatter_product.png'))
        plt.close()

        # --- Plot 2: Sales Distribution by Hour (Box Plot) ---
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=sales_df, x='Hour', y='Sales')
        plt.title(f"{target_product} - Sales Distribution by Hour")
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, 'box_hour_product.png'))
        plt.close()

        # Step 5: Render template
        return render_template('data_visualization_single_product.html', product=target_product)

    except Exception as e:
        return f"<h3>Error in Data Visualization: {e}</h3>"
@app.route('/feature_engineering_single_product')
def feature_engineering_single_product():
    try:
        import numpy as np  # Ensure numpy is imported
        import matplotlib.pyplot as plt
        import pandas as pd

        target_product = "iPhone"

        sales_df = pd.read_csv('Sales_data_mod.csv')

        # Filter and clean
        sales_df = sales_df[sales_df['Product'] == target_product]
        sales_df.dropna(subset=['Quantity Ordered', 'Price Each', 'Order Date'], inplace=True)
        sales_df['Quantity Ordered'] = pd.to_numeric(sales_df['Quantity Ordered'], errors='coerce')
        sales_df['Price Each'] = pd.to_numeric(sales_df['Price Each'], errors='coerce')
        sales_df['Order Date'] = pd.to_datetime(sales_df['Order Date'], errors='coerce')
        sales_df.dropna(subset=['Order Date'], inplace=True)

        # Feature engineering
        sales_df['Sales'] = sales_df['Quantity Ordered'] * sales_df['Price Each']
        monthly_sales = sales_df.resample('M', on='Order Date').sum()
        monthly_sales['Sales Growth Rate'] = (
            monthly_sales['Sales'].pct_change().fillna(0).replace([np.inf, -np.inf], 0)
        )
        monthly_sales = monthly_sales.reset_index()

        # Format values for better alignment in table
        monthly_sales['Sales'] = monthly_sales['Sales'].apply(lambda x: f"{x:,.2f}")
        monthly_sales['Sales Growth Rate'] = monthly_sales['Sales Growth Rate'].apply(lambda x: f"{x:.6f}")
        monthly_sales['Order Date'] = monthly_sales['Order Date'].dt.strftime('%Y-%m-%d')

        # Plot
        plt.figure(figsize=(10, 5))
        plt.plot(monthly_sales['Order Date'], monthly_sales['Sales Growth Rate'], color='blue', marker='o')
        plt.title("Monthly Sales Growth Rate - iPhone")
        plt.xlabel("Order Date")
        plt.ylabel("Sales Growth Rate")
        plt.xticks(rotation=45)
        plt.grid(True)
        plt.tight_layout()
        plot_path = 'static/single_product_growth.png'
        plt.savefig(plot_path)
        plt.close()

        # Table HTML
        table_html = monthly_sales[['Order Date', 'Sales', 'Sales Growth Rate']].head(10).to_html(
            classes='table table-striped table-bordered', index=False, justify='center'
        )

        return render_template(
            'feature_engineering_single_product.html',
            table=table_html,
            product=target_product
        )

    except Exception as e:
        return f"<h3>Error Occurred: {e}</h3>"

@app.route('/model_training_single_product')
def model_training_single_product():
    try:
        target_product = "iPhone"
        sales_df = pd.read_csv('Sales_data_mod.csv')

        # Clean data
        sales_df.dropna(subset=['Quantity Ordered', 'Price Each', 'Order Date', 'Product'], inplace=True)
        sales_df['Quantity Ordered'] = pd.to_numeric(sales_df['Quantity Ordered'], errors='coerce')
        sales_df['Price Each'] = pd.to_numeric(sales_df['Price Each'], errors='coerce')
        sales_df['Order Date'] = pd.to_datetime(sales_df['Order Date'], errors='coerce')
        sales_df.dropna(subset=['Order Date'], inplace=True)

        # Add new features
        sales_df['Month'] = sales_df['Order Date'].dt.month
        sales_df['Hour'] = sales_df['Order Date'].dt.hour

        # Filter for the target product
        sales_df = sales_df[sales_df['Product'] == target_product]
        sales_df['Sales'] = sales_df['Quantity Ordered'] * sales_df['Price Each']

        # Normalize numerical features
        scaler = MinMaxScaler()
        numerical_features = ['Quantity Ordered', 'Price Each', 'Sales']
        sales_df[numerical_features] = scaler.fit_transform(sales_df[numerical_features])

        # Features and Target
        X = sales_df[['Quantity Ordered', 'Price Each', 'Month', 'Hour']]
        y = sales_df['Sales']

        # Train/Test Split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train Models
        linear_model = LinearRegression()
        rf_model = RandomForestRegressor(random_state=42)
        linear_model.fit(X_train, y_train)
        rf_model.fit(X_train, y_train)

        # Predictions
        linear_preds = linear_model.predict(X_test)
        rf_preds = rf_model.predict(X_test)

        # Evaluation Metrics
        metrics = {
            "Linear Regression": {
                "MSE": round(mean_squared_error(y_test, linear_preds), 4),
                "R2": round(r2_score(y_test, linear_preds), 4)
            },
            "Random Forest": {
                "MSE": round(mean_squared_error(y_test, rf_preds), 4),
                "R2": round(r2_score(y_test, rf_preds), 4)
            }
        }

        # Feature Importance (Random Forest)
        feature_importance = sorted(
            zip(X.columns.tolist(), rf_model.feature_importances_),
            key=lambda x: x[1], reverse=True
        )

        # Save Plots
        os.makedirs("static", exist_ok=True)

        plt.figure()
        plt.scatter(y_test, linear_preds, alpha=0.5)
        plt.title(f"Linear Regression - {target_product}")
        plt.xlabel("Actual Sales")
        plt.ylabel("Predicted Sales")
        plt.savefig("static/linear_single_product.png")
        plt.close()

        plt.figure()
        plt.scatter(y_test, rf_preds, alpha=0.5, color='green')
        plt.title(f"Random Forest - {target_product}")
        plt.xlabel("Actual Sales")
        plt.ylabel("Predicted Sales")
        plt.savefig("static/rf_single_product.png")
        plt.close()

        # Sample data table
        table_html = sales_df.head().to_html(classes='table table-striped', index=False)

        return render_template(
            "model_training_single_product.html",
            metrics=metrics,
            table_html=table_html,
            linear_plot="static/linear_single_product.png",
            rf_plot="static/rf_single_product.png",
            feature_importance=feature_importance
        )

    except Exception as e:
        return f"<h3>Error: {e}</h3>"


@app.route('/model_evaluation_single_product')
def model_evaluation_single_product():
    try:
        target_product = "iPhone"
        sales_df = pd.read_csv('Sales_data_mod.csv')

        # Filter
        sales_df = sales_df[sales_df['Product'] == target_product]

        # Clean
        sales_df.dropna(subset=['Quantity Ordered', 'Price Each', 'Order Date'], inplace=True)
        sales_df['Quantity Ordered'] = pd.to_numeric(sales_df['Quantity Ordered'], errors='coerce')
        sales_df['Price Each'] = pd.to_numeric(sales_df['Price Each'], errors='coerce')
        sales_df['Order Date'] = pd.to_datetime(sales_df['Order Date'], errors='coerce')
        sales_df['Month'] = sales_df['Order Date'].dt.month
        sales_df['Hour'] = sales_df['Order Date'].dt.hour
        sales_df['Sales'] = sales_df['Quantity Ordered'] * sales_df['Price Each']

        # Normalize
        scaler = MinMaxScaler()
        numerical = ['Quantity Ordered', 'Price Each', 'Sales']
        sales_df[numerical] = scaler.fit_transform(sales_df[numerical])

        # Features & target
        X = sales_df[['Quantity Ordered', 'Price Each', 'Month', 'Hour']]
        y = sales_df['Sales']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train models
        linear_model = LinearRegression()
        rf_model = RandomForestRegressor()
        linear_model.fit(X_train, y_train)
        rf_model.fit(X_train, y_train)

        # Predict
        linear_preds = linear_model.predict(X_test)
        rf_preds = rf_model.predict(X_test)

        # Metrics
        results = {
            'Linear Regression': {
                'MSE': round(mean_squared_error(y_test, linear_preds), 4),
                'R2 Score': round(r2_score(y_test, linear_preds), 4)
            },
            'Random Forest Regressor': {
                'MSE': round(mean_squared_error(y_test, rf_preds), 4),
                'R2 Score': round(r2_score(y_test, rf_preds), 4)
            }
        }

        # Plots
        os.makedirs("static", exist_ok=True)

        plt.figure()
        plt.scatter(y_test, linear_preds, alpha=0.5)
        plt.xlabel("Actual Sales")
        plt.ylabel("Predicted Sales")
        plt.title(f"Linear Regression - {target_product}")
        linear_plot_path = "static/linear_eval_single_product.png"
        plt.savefig(linear_plot_path)
        plt.close()

        plt.figure()
        plt.scatter(y_test, rf_preds, alpha=0.5, color='green')
        plt.xlabel("Actual Sales")
        plt.ylabel("Predicted Sales")
        plt.title(f"Random Forest - {target_product}")
        rf_plot_path = "static/rf_eval_single_product.png"
        plt.savefig(rf_plot_path)
        plt.close()

        return render_template("model_evaluation_single_product.html",
                               results=results,
                               product=target_product,
                               linear_plot=linear_plot_path,
                               rf_plot=rf_plot_path)

    except Exception as e:
        return f"<h3>Error during model evaluation: {e}</h3>"

@app.route('/single_product_dashboard')
def single_product_dashboard():
    return render_template('single_product_dashboard.html')

if __name__ == '__main__':
    app.run(debug=True)



        
       
                
