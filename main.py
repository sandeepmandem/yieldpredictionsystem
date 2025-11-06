from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import mysql.connector
import os

app = Flask(__name__)
app.secret_key = os.urandom(24)

# ---------------- MySQL Connection ---------------- #
def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="sandeepsql0674",
        database="cropdb"
    )

# ---------------- Load and train crop & yield models ---------------- #
df = pd.read_csv('cropdata.csv')

# Encode crop names
le_crop = LabelEncoder()
df['CROP'] = le_crop.fit_transform(df['CROP'])

# Fill missing values
df[['N_SOIL','P_SOIL','K_SOIL','RAINFALL']] = df[['N_SOIL','P_SOIL','K_SOIL','RAINFALL']].fillna(
    df[['N_SOIL','P_SOIL','K_SOIL','RAINFALL']].mean()
)
df['CROP_PRICE'] = df['CROP_PRICE'].fillna(df['CROP_PRICE'].mean())

# Features and targets
X = df[['N_SOIL','P_SOIL','K_SOIL','TEMPERATURE','HUMIDITY','ph','RAINFALL']]
y_crop = df['CROP']
y_quantity = df['CROP_PRICE']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_crop_train, y_crop_test, y_quantity_train, y_quantity_test = train_test_split(
    X_scaled, y_crop, y_quantity, test_size=0.2, random_state=42
)

# Train models
crop_model = RandomForestClassifier(n_estimators=100, random_state=42)
crop_model.fit(X_train, y_crop_train)

quantity_model = RandomForestRegressor(n_estimators=100, random_state=42)
quantity_model.fit(X_train, y_quantity_train)

# ---------------- Flask Routes ---------------- #

# Redirect '/' to register page
@app.route('/')
def default():
    return redirect(url_for("register"))

# ---------------- Registration ---------------- #
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == "POST":
        username = request.form['username']
        password = request.form['password']

        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute("INSERT INTO users (username, password) VALUES (%s, %s)", (username, password))
            conn.commit()
            cursor.close()
            conn.close()
            flash("Registered successfully! Please login.", "success")
            return redirect(url_for("login"))
        except mysql.connector.IntegrityError:
            flash("Username already exists!", "error")
            return redirect(url_for("register"))

    return render_template("register.html")

# ---------------- Login ---------------- #
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == "POST":
        username = request.form['username']
        password = request.form['password']

        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM users WHERE username=%s AND password=%s", (username, password))
        user = cursor.fetchone()
        cursor.close()
        conn.close()

        if user:
            session['username'] = username
            return redirect(url_for("home"))
        else:
            flash("Invalid username or password!", "error")
            return redirect(url_for('login'))
    return render_template("login.html")

# ---------------- Home Page ---------------- #
@app.route('/home')
def home():
    if "username" in session:
        return render_template('index.html', username=session['username'])
    return redirect(url_for("login"))

# ---------------- Logout ---------------- #
@app.route('/logout')
def logout():
    session.pop('username', None)
    flash("Logged out successfully!", "success")
    return redirect(url_for("login"))

# ---------------- Crop Prediction API ---------------- #
@app.route('/predict', methods=['POST'])
def predict():
    if "username" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    temperature = float(request.form['temperature'])
    humidity = float(request.form['humidity'])
    ph = float(request.form['ph'])

    # Use mean values for N, P, K, rainfall
    n_soil = df['N_SOIL'].mean()
    p_soil = df['P_SOIL'].mean()
    k_soil = df['K_SOIL'].mean()
    rainfall = df['RAINFALL'].mean()

    user_data = pd.DataFrame({
        'N_SOIL':[n_soil],
        'P_SOIL':[p_soil],
        'K_SOIL':[k_soil],
        'TEMPERATURE':[temperature],
        'HUMIDITY':[humidity],
        'ph':[ph],
        'RAINFALL':[rainfall]
    })

    user_scaled = scaler.transform(user_data)

    crop_pred = le_crop.inverse_transform(crop_model.predict(user_scaled))[0]
    quantity_pred = quantity_model.predict(user_scaled)[0]

    return jsonify({'crop': crop_pred, 'quantity_per_hectare': round(quantity_pred, 2)})

# ---------------- Additional Pages ---------------- #
@app.route('/history')
def history():
    if "username" not in session:
        return redirect(url_for("login"))
    return render_template("history.html")

@app.route('/crop_info')
def crop_info():
    if "username" not in session:
        return redirect(url_for("login"))
    return render_template("crop_info.html")

@app.route('/weather')
def weather():
    if "username" not in session:
        return redirect(url_for("login"))
    return render_template("weather.html")

# ---------------- Run App ---------------- #
if __name__ == "__main__":
    app.run(debug=True)
