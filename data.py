# Environment configuration (must be set before TF import)
import math
import os
from math import isnan

from sklearn.preprocessing import MinMaxScaler

from technical_indicator import load_technical_indicators

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable OneDNN optimizations
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'   # Suppress TF info logs

# Core scientific computing
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import timedelta, datetime
from numpy.lib.stride_tricks import sliding_window_view
import torch
import time

def load_data(raw, startdate, enddate):

    subfolder = "data"

    txt = os.path.join(subfolder, raw + ".txt")
    pkl = os.path.join(subfolder, raw + ".pkl")

    stock_list = [line.strip() for line in open(txt, "r")]

    try:
        data = pd.read_pickle(pkl)

    except FileNotFoundError:
        data = yf.download(stock_list, start=startdate, end=enddate, interval="1d", auto_adjust=False, prepost=False, ignore_tz= False)
        data.to_pickle(pkl)

    return data

def loop_date(temp_start):

    train1 = pd.to_datetime(temp_start)
    train3 = train1 + pd.offsets.MonthEnd(12 * 10)

    test1 = train3 + pd.DateOffset(days=1)
    test2 = train3 + pd.offsets.MonthEnd(3)

    train2 = train3 - pd.offsets.MonthBegin(3)
    next_day = train1 + pd.offsets.MonthBegin(3)

    train1 = train1.strftime('%Y-%m-%d')
    train2 = train2.strftime('%Y-%m-%d')
    train3 = train3.strftime('%Y-%m-%d')
    test1 = test1.strftime('%Y-%m-%d')
    test2 = test2.strftime('%Y-%m-%d')

    print("training period: " + str(train1) + " , " + str(train2) + " , " + str(train3))
    print("testing period : " + str(test1) + " , " + str(test2) )

    return train1, train2, train3, test1, test2, next_day

def time_split_date(start_date, end_date, ratio):

    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)

    day_diff = (end_date - start_date).days

    split_date = start_date + timedelta(days=int(day_diff * ratio))

    start_date = start_date.strftime('%Y-%m-%d')
    split_date = split_date.strftime('%Y-%m-%d')
    end_date = end_date.strftime('%Y-%m-%d')

    print('start : ' + start_date + ' , ' + split_date + ' , ' + end_date)

    return start_date, split_date, end_date


def lookback(date, lookback, date_direction):

    date = datetime.strptime(date, '%Y-%m-%d')

    if date_direction == 'minus':
        date = date - timedelta(days=lookback) + timedelta(days=1)

    if date_direction == 'add':
        date = date + timedelta(days=lookback) - timedelta(days=1)

    date = date.strftime('%Y-%m-%d')

    print('lookback_date : ' + date)

    return date


def replace_zero_to_epsilon(data):

    # epsilon = 1e-10
    epsilon = 1
    data = data.replace(0, epsilon)

    return data

def get_pd_stock(data):

    adj = data['Adj Close']
    close = data['Close']
    high = data['High']
    low = data['Low']
    open = data['Open']
    volume = data['Volume']

    return adj, close, high, low, open, volume

def compute_min_max(data):

    data = ( data - np.nanmin(data) ) / (np.nanmax(data) - np.nanmin(data) )

    return data

def computes_relative_price(data, *other):

    s0 = data_swap( np.log(data/other[0]) )
    s1 = data_swap( np.log(data/other[1]) )
    s2 = data_swap( np.log(data/other[2]) )
    s3 = data_swap( np.log(data/other[3]) )

    return s0, s1, s2, s3


def swap_data(data):

    adj, close, high, low, open, volume = get_pd_stock(data)
    reshaped_data = []

    adj = data_swap(adj)
    close = data_swap(close)
    high = data_swap(high)
    low = data_swap(low)
    open = data_swap(open)
    volume = data_swap(volume)

    return adj, close, high, low, open, volume


def basic_swap_data(data):

    adj, close, high, low, open, volume = swap_data(data)

    return np.concatenate((adj, close, high, low, open, volume), axis=2)

def data_log(data, train1, train2):

    mask = (data.index >= train1) & (data.index <= train2)
    data = data[mask]
    price_log, rel_price, indicators = load_technical_indicators(basic_swap_data(data))

    return np.concatenate((price_log, rel_price, indicators), axis=2)

def data_swap(data):
    #only for one dim each

    data = np.array(data)
    s0, s1 = np.shape(data)
    nums_stocks = s1 // 1
    nums_stocks = int(nums_stocks)
    data = data.reshape(s0, nums_stocks, 1).swapaxes(0, 1)

    return data

def gen_time_series_data(meta, time_step, stock_name):

    print("generating time series data")
    saved = []
    meta, d_shape = read_memmap_numpy_file(stock_name, 'ind_org')

    if not os.path.exists(stock_name + '_ind.dat'):
        strides = sliding_window_view(meta, window_shape=(time_step), axis=1).reshape(-1, time_step, d_shape[2])
        write_memmap_numpy_file(strides, stock_name, 'ind', np.shape(strides))

    meta, d_shape = read_memmap_numpy_file(stock_name, 'ind')

    if not os.path.exists(stock_name + '_mask.dat'):
        write_memmap_numpy_file(meta - meta, stock_name, 'mask', np.shape(meta))

    mask, d_shape = read_memmap_numpy_file(stock_name, 'mask')
    meta, d_shape = read_memmap_numpy_file(stock_name, 'ind')

    if not os.path.exists(stock_name + '_fil.dat'):
        meta = meta[~np.isnan(np.sum(mask, axis=(1, 2)))]
        write_memmap_numpy_file(meta, stock_name, 'fil', np.shape(meta))

    meta, _ = read_memmap_numpy_file(stock_name, 'fil')

    if not os.path.exists(stock_name + '_tensor.pt'):
        torch.save(torch.from_numpy(meta.copy()), stock_name + '_tensor.pt')

    print('load completed')

def read_memmap_numpy_file(stock_name, npy_name):

    d_shape = np.load(stock_name  + '_' + npy_name + '.npy')
    meta = np.memmap(filename=stock_name  + '_' + npy_name + '.dat', dtype='float32', mode='r',
                      shape=(d_shape))

    return meta, d_shape

def write_memmap_numpy_file(filtered_data, stock_name ,npy_name, d_shape):

    f0, f1, f2 = np.shape(filtered_data)
    np.save(stock_name + '_' + npy_name + '.npy', d_shape)
    fp = np.memmap(stock_name + '_' + npy_name + '.dat', dtype='float32', mode='w+', shape=(d_shape))
    fp[:] = filtered_data[:]
    fp.flush()
    del fp

def seq_data(org_data, date, date2, length, stock_name):

    ind_name = stock_name + '_ind_org.dat'
    shape_name = stock_name + '_ind_org.npy'
    data = []

    if not os.path.exists(ind_name) and not os.path.exists(shape_name):
        data = data_log(org_data, date, date2)
        data = data.astype(np.float32)
        write_memmap_numpy_file(data, stock_name, 'ind_org', np.shape(data))

    gen_time_series_data(data, time_step=length, stock_name=stock_name)
