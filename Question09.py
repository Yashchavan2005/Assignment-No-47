import pandas as pd
from sklearn.linear_model import  LinearRegression

def main():
    Data = {
        "StudyHours":[1,2,3,4,5],
        "SleepHours":[6,7,8,6,8],
        "Marks"     :[50,55,60,65,70]

    }

    df = pd.DataFrame(Data)

    X = df[["StudyHours", "SleepHours"]]
    Y = df["Marks"]

    model = LinearRegression()

    model.fit(X,Y)

    print("Cofficient:",model.coef_)
    print("Intercepet:",model.intercept_)


if __name__ == "__main__":
    main()  