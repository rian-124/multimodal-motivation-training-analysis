from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV


def create_model():

    base_model = GaussianNB()

    return CalibratedClassifierCV(base_model, cv=5)


def train_model(model, X, y):

    model.fit(X, y)

    return model