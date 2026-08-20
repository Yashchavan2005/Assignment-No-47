import pandas as pd
from sklearn.linear_model import LinearRegression

def main():
    data = {
        "StudyHours":[1,2,3,4,5],
        "Marks" : [50,55,60,65,70]
    }

    df = pd.DataFrame(data)

    X = df[["StudyHours"]]
    Y = df["Marks"]

    model =LinearRegression()

    model.fit(X,Y)

    print("COefficient :",model.coef_[0])
    print("Intercepet :",model.intercept_)




if __name__ == "__main__":
    main()