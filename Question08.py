import pandas as pd
from sklearn.linear_model import LinearRegression

def main():

    Data = {
        "StudyHours":[1,2,3,4,5,],
        "Marks"     :[50,55,60,65,70]

    }

    df = pd.DataFrame(Data)

    X = df[["StudyHours"]]
    Y = df["Marks"]

    model = LinearRegression()
    model.fit(X,Y)

    prediction = model.predict([[6]])

    print("Predicted Marks :",prediction[0])


if __name__ == "__main__":
    main()