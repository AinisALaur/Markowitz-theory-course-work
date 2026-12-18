import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def getDailyReturns(stocks):
    stockReturns = []
    for stock in stocks:
        stockReturns.append([stock[i] / stock[i - 1] - 1 for i in range(1, len(stock))])
    return stockReturns

def getDispersion(arr, avg):
    sum = 0
    n = len(arr)
    for x in arr:
        sum += np.pow(x - avg, 2)
    return np.sqrt(sum / n)

def cov(x, y):
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    return float(sum((x[i] - x_mean) * (y[i] - y_mean) for i in range(len(x))) / (len(x) - 1))

def getCovMatrix(stocks):
    n = len(stocks)
    matrix = []
    for i in range(n):
        temp = []
        for x in range(n):
            temp.append(cov(stocks[i], stocks[x]))
        matrix.append(temp)
    return matrix

def getLowerstRiskPortfolio(covMatrix):
    covMatrixInv = np.linalg.inv(covMatrix)
    onesCol = np.transpose((np.ones(len(covMatrix[0]))))
    a = covMatrixInv @ onesCol
    b = np.sum(a)
    return a / b

def getPortfolioReturn(B, returns):
    sum = 0
    for i in range(len(B)):
        sum += B[i] * returns[i]
    return sum

def getPortfolioRisk(B, matrix):
    return np.sqrt(B @ matrix @ np.transpose(B))

def getBestSharpeRatioPortfolio(returns, rf, covMatrix):
    covMatrixInv = np.linalg.inv(covMatrix)
    newReturns = np.transpose(np.array([x - rf for x in returns]))
    a = covMatrixInv @ newReturns
    b = np.sum(a)
    return a / b

def getEffectiveFrontierConsts(covMatrix, returns):
    covMatrixInv = np.linalg.inv(covMatrix)
    returnsT = np.transpose(returns)
    onesRow = np.ones(len(returns))
    onesCol = np.transpose(onesRow)

    d = ((returns @ covMatrixInv) @ returnsT) * ((onesRow @ covMatrixInv) @ onesCol) - np.pow(((returns @ covMatrixInv) @ onesCol), 2)
    a = ((onesRow @ covMatrixInv) @ onesCol) / d
    b = - 2 * ((returns @ covMatrixInv) @ onesCol) / d
    c = ((returns @ covMatrixInv) @ returnsT) / d
    return [a, b, c]

def getEffectiveFrontier(a, b, c, x):
    return np.sqrt(a * np.pow(x, 2) + b * x + c)

def getEffectiveFrontierWRiskyConsts(covMatrix, returns, rf):
    excess = np.array(returns) - rf
    H = excess @ np.linalg.inv(covMatrix) @ excess
    return H

def getEffectiveFrontierWRisky(H, rf, x):
    return np.abs(x - rf) / np.sqrt(H)

def getEffectiveFrontierMu(a, b, c, sigma, upper=True):
    sign = 1 if upper else -1
    return (-b + sign * np.sqrt(b ** 2 - 4 * a * (c - sigma ** 2))) / (2 * a)

def getEffectiveFrontierWRiskyMu(H, rf, sigma):
    return rf + np.sqrt(H) * sigma

symbols = ["AAPL", "META", "AMZN", "CSCO", "TSLA"]
# symbols = ["AMZN", "AVGO", "DIS", "BRKB"]
stocks = [pd.read_csv(f"{symbol}.csv")["Close/Last"] for symbol in symbols]
closePrices = [[float(x[1:]) for x in stock.to_numpy()][::-1] for stock in stocks]
days = len(closePrices[0])
stockDailyReturns = getDailyReturns(closePrices)
stocksAverages = [np.sum(x) / (251 // 21) for x in stockDailyReturns]
stockReturns = [prices[-1] / prices[0] - 1 for prices in closePrices]
stockDispersion = [getDispersion(stockDailyReturns[i], stocksAverages[i]) for i in range(len(stocks))]

for i in range(len(stocks)):
    print(f"{symbols[i]} graza: {stockReturns[i] * 100}%")
print("")

for i in range(len(stocks)):
    print(f"{symbols[i]} vidutine menesio graza: {stocksAverages[i] * 100}%")
print("")

for i in range(len(stocks)):
    print(f"{symbols[i]} grazu dispersija: ", stockDispersion[i])
print("")

covMmatrix = np.array(getCovMatrix(stockDailyReturns))
print("Kovariaciju matrica: ")
for row in covMmatrix:
    print([round(float(x), 5) for x in row])
print("")

print("Minimalios rizikos portfelis:")
B = getLowerstRiskPortfolio(covMmatrix)
for i in range(len(symbols)):
    print(f"{symbols[i]} -> {B[i]}")
print("")

portfolioProfit = getPortfolioReturn(B, stockReturns)
portfolioRisk = getPortfolioRisk(B, covMmatrix)
print(f"Minimalios rizikos portfelio graza: {round(portfolioProfit * 100, 4)}%")
print(f"Minimalios rizikos portfelio rizika: {portfolioRisk}")
print("")

rf = (1 +  0.044) ** (1 / 252) - 1
print("Didziausio pelno-rizikos koeficiento portfelis: ")
print("rf = ", rf)
bestSharpeB = getBestSharpeRatioPortfolio(stockReturns, rf, covMmatrix)
for i in range(len(symbols)):
    print(f"{symbols[i]} -> {bestSharpeB[i]}")
print("")

bestSharpeBProfit = getPortfolioReturn(bestSharpeB, stockReturns)
print(f"Didziausio pelno-rizikos koeficiento portfelio graza: {round(bestSharpeBProfit * 100, 4)}%")
print(f"Didziausio pelno-rizikos koeficiento portfelio rizika: {getPortfolioRisk(bestSharpeB, covMmatrix)}")
print("")

a, b, c = getEffectiveFrontierConsts(covMmatrix, stockReturns)
daily_rf = (rf / (days - 1))
rfReturns = [daily_rf] * (days - 1)
covMmatrix1 = np.array(getCovMatrix(stockDailyReturns))
H = getEffectiveFrontierWRiskyConsts(covMmatrix1, stockReturns, rf)

alpha = 0.5
newB = alpha * B + (1 - alpha) * bestSharpeB
newReturn = newB @ stockReturns
newRisk = np.sqrt(newB @ covMmatrix @ np.transpose(newB))

X = np.arange(0.1, 1, 0.0001)
plt.title("Efektyvumo fronto lygtys")
plt.xlabel("Rizika")
plt.ylabel("Graza")
plt.plot(getEffectiveFrontier(a,b,c, X), X, label = "Rizikingu aktyvu efektyvumo fronto lygtis")
plt.plot(getEffectiveFrontierWRisky(H, rf, X), X, label = "Rizikingu ir nerizikingo aktyvu efektyvumo fronto lygtis")
plt.scatter(getEffectiveFrontierWRisky(H, rf, bestSharpeBProfit), bestSharpeBProfit, color = 'red', label = 'Diziausias pelno-rizikos portfelis')
plt.scatter(portfolioRisk, portfolioProfit, color="blue", label="Minimalios rizikos portfelis")
plt.scatter(newRisk, newReturn, color="green", label="Naujas portfelis")
plt.legend(loc="upper left")
plt.show()