import numpy as np
import scipy as sp
import pandas as pd
import datetime as dt
import matplotlib.pyplot as plt
import sympy as smp
import yfinance as yf
import scienceplots
def get_stock_data(ticker, start_date, end_date):
    stock_data = yf.download(ticker, start=start_date, end=end_date)['Close']
    if stock_data.empty:
        print("No stock found")
        askInput()
        return
    returns = stock_data.pct_change()
    mean = returns.mean()
    variance = returns.cov()
    return mean, variance

#meanReturn,Variance = get_stock_data('AAPL','2021-01-01','2026-12-01')

def askInput():
    ticker = input("Enter the stock ticker symbol: ")
    start_date = input("Enter the start date (YYYY-MM-DD): ")
    end_date = input("Enter the end date (YYYY-MM-DD): ")
    meanReturn, Variance = get_stock_data(ticker, start_date, end_date)
    return ticker, meanReturn,Variance



ticker,meanReturn, Variance = askInput() 
#meanReturn,Variance = get_stock_data('AAPL','2021-01-01','2026-12-01')
# only need if wanting to increase to portfolio with multiple stocks weights = np.random.random(len(meanReturn))
weights = [1.0]


# real simulation 

mc_sims = 100
T = 252
meanM = np.full(shape=(T,len(meanReturn)),fill_value=meanReturn)
meanM = meanM.T
initial = 1000
portfoliosims = np.full(shape=(T,mc_sims), fill_value=0.0)
for m in range(mc_sims):
    Z = np.random.normal(size=(T,len(weights)))
    L = np.linalg.cholesky(Variance)
    dailyReturns = meanM + np.inner(L,Z)
    portfoliosims[:,m] = np.cumprod(np.inner(weights,dailyReturns.T)+1) * initial

plt.plot(portfoliosims)
plt.ylabel("Value")
plt.xlabel("days")
plt.title("MC Simulation of " +ticker +" based on historic mean returns")
plt.show()
