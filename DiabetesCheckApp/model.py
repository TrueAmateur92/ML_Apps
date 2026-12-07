from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
import pandas as pd
import joblib

crap = load_iris()

df = pd.DataFrame(crap.data, columns=crap.feature_names,)
X_train, X_test, y_train, y_test = train_test_split(df, crap.target, test_size=0.3)

params = {
    'criterion':['gini', 'entropy', 'log_loss'],
}
rfc = RandomForestClassifier(n_estimators=100, max_samples=0.7)
clf = GridSearchCV(rfc, params, cv=5).fit(X_train, y_train)
print(clf.best_estimator_)

model = clf.best_estimator_

joblib.dump({"model":model, "target_names":crap.target_names}, "model.joblib")
print("Model saved successfully as model.joblib.")