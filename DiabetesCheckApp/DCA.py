from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

saved_data = joblib.load('model.joblib')
model = saved_data['model']
target_names = saved_data['target_names']

@app.route('/', methods=["GET", "POST"])

def diabetesCheck():
    prediction = None

    if request.method == "POST":

        f1 = float(request.form["Sepal Length"])
        f2 = float(request.form["Sepal Width"])
        f3 = float(request.form["Petal Length"])
        f4 = float(request.form["Petal Width"])

        features = np.array([[f1, f2, f3, f4]])
        pred_index = model.predict(features)[0]
        prediction = target_names[pred_index]

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":

    app.run(host='0.0.0.0', debug=True, port=8080)


