# Stock Market Prediction

## Introduction
Stock market is a very important part of economy of a country. Stocks have been one of the crucial factors that decided the fate of various organizations, ever since it was first in 1792. Many people invest on the stock market, so it is critical for them to buy/sell right stocks at the right time. 

Predicting stock prices using machine learning is an amazing option if people are unsure with choosing stocks. Prophet, an essential Facebook library is straight for approach predict future values of an element.

In this project, the stock prices of ebay and Delta Airlines have been predicted. There are several factors that affect stock prices, and some factors are discussed briefly.

## Prophet
Facebook's research team came with an easy implementation of forecasting using a powerful library called Prophet. The prophet blog states that an analyst rarely produces accurate forecasting data. This is one of the reasons why Facebook came up with an easier approach to solve complex problems that forecasts results. Prophet's team main goal is to to make it easier for experts and non-experts to make high quality forecasts that keep up with demand.

## Seaborn
Seaborn is a Python data visualization library based on matplotlib.It provides a high-level interface for drawing attractive and informative statistical graphics.



## Implementation
### Importing libraries

`import numpy as np`     
An essential library used for scientific computation.

`import matplotlib.pyplot as plt`    
Used for creating charts.

`import pandas as pd`
This library handles files.

`import datetime as dt`    
The datetime library contains classes for manipulating date and time in simple and complex ways.

`import seaborn as sb`    
Seaborn is a library based on matplotlib. It helps creating complex yet beautiful illustrations.

`from fbprophet import Prophet`    
The fbprophet is a library used for predicting future values.

`import warnings`    
This library is used to handle various warning.

`import matplotlib.dates as mdates` 


### Importing the dataset
`stockdata = pd.read_csv('Stockprices.csv')`    
The stock data was taken from Kaggle. The dataset contains stock prices of S&P companies between 2014 and 2018. 

`stockdata.head()`

`stockdata.describe()`

### Section 1: Predicting ebay's stock price
#### Cleaning data

`ebay = stockdata.loc[stockdata["Name"]=="EBAY"]`    
Creating a new dataset that contains only 'EBAY' stocks

`ebay.info()`   
Gives datatype of each column

`ebay.head()`

`ebay_df = ebay.copy()`   
Copying ebay dataframe to ebay_df dataframe to avoid setting warning

`ebay_df.loc[:,'date'] = pd.to_datetime(ebay_df.loc[:,'date'], format = '%Y/%m/%d')`   
Converting datatype of date to datetime 64

`ebay_df.info()`

#### Plotting of ebay stock price 

##### First plot(Close)
`f, (ax1, ax2) = plt.subplots(1,2, figsize=(14,5))`   
`ax1.plot(ebay_df['date'],ebay_df['close'])`   
`ax1.set_xlabel('Date',fontsize = 12)`   
`ax1.set_ylabel('Stock Price', fontsize=12)`   
`ax1.set_title('Ebay Close Price History')`   
`ax1.legend()`

##### Second subplot(High)
`ax1.plot(ebay_df['date'],ebay_df['high'],color='green')`  
`ax1.set_xlabel('Date',fontsize=12)`   
`ax1.set_ylabel('Stock Price',fontsize = 12)`   
`ax1.set_title('ebay High Price History')`   
`ax1.legend()`

##### Third subplot(Low)
`ax1.plot(ebay_df['date'],ebay_df['low'],color='red')`   
`ax1.set_xlabel('Date',fontsize=12)`   
`ax1.set_ylabel('Stock Price',fontsize=12)`   
`ax1.set_title('ebay Low Price History')`   
`ax1.legend()`

##### Fourth subplot(Volume)
`ax2.plot(ebay_df['date'],ebay_df['volume'], color='purple')`   
`ax2.set_xlabel('Date',fontsize=12)`   
`ax2.set_ylabel('Stock Price', fontsize = 12)`   
`ax2.set_title('ebay Volume History')`   
`ax2.legend()`


Visualizing the close,low,high prices and volume of the present and past ebay stock.

`ppt_df=ebay_df.drop(['open','high','low','volume','Name'], axis =1)`   
Creating a new dataframe ppt_df by dropping unnecessary columns. This is the dataframe on which Prophet is used.

`ppt_df.rename(columns={'close':'y' , 'date':'ds'}, inplace=True)`   
Renaming columns to plot charts with ease.

##### Using Prophet class from fbProphet library
`model = Prophet()`   
`model.fit(ppt_df)`   
Creating an object(model) and fitting it on the dataframe (ppt_df).

`future_prices=model.make_future_dataframe(periods=365)`   
Creating 365 future dates in addition to the existing dates on the dateframe (ppt_df) using make_future_dataframe method.

`forecast = model.predict(future_prices)`    
 Creating a dataframe that contains the predicted prices.

`forecast[['ds','yhat','yhat_lower','yhat_upper']].tail()`

##### Plotting future predictions  
`starting_date = dt.datetime(2018, 2, 8)`   
`starting_date1 = mdates.date2num(starting_date)`   
`trend_date = dt.datetime(2017,12,4)`   
`trend_date_1 = mdates.date2num(trend_date)`

`pointing_arrow = dt.datetime(2018, 2, 8)`   
`pointing_arrow_1 = mdates.date2num(pointing_arrow)`

`fig = model.plot(forecast)`   
`ax1 = fig.add_subplot(111)`  
`ax1.set_title("ebay Stock Price Forecast", fontsize=16)` 
`ax1.set_xlabel("Date", fontsize=12)`   
`ax1.set_ylabel("Close Price", fontsize=12)`

`ax1.annotate('Forecast \n Initialization', xy=(pointing_arrow_1, 42), xytext=(starting_date1,44),`
            `arrowprops=dict(facecolor='#d2691e', shrink=0.1))`

`ax1.annotate('Upward Trend', xy=(trend_date_1, 37), xytext=(trend_date_1,34),`
            `arrowprops=dict(facecolor='#39ff14', shrink=0.1),)`

`ax1.axhline(y=38, color='b', linestyle='-')`   
`plt.show()`

`fig2 = model.plot_components(forecast)`   
`plt.show()`

Creating a figure that contains trends and future prices of ebay stock



