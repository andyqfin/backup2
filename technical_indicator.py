import sys
import warnings
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from concurrent.futures import ThreadPoolExecutor
import math
from numba import njit


def load_technical_indicators(basic_data):

    print('load_technical_indicators')
    array = []

    print('daily log price')
    price_log = load_log_roc(basic_data, 2)
    price_log[:,:,0:5] = load_scale('price_log', price_log[:,:,0:5], None, None, array)
    price_log[:,:,5:6] = load_scale('price_log_v', price_log[:,:,5:6], None, None, array)

    print('relative price position')
    rel_price = compute_relative(basic_data)
    rel_price = load_scale('rel_price', rel_price, None, None, array)

    print('log rate of change')
    log_roc = load_indicator_periods(basic_data, load_log_roc, None, 'period')
    log_roc_price_list = load_index(log_roc, 6, [0,1,2,3,4])
    log_roc_volume_list = load_index(log_roc, 6, [5])
    log_roc[:,:,log_roc_price_list] = load_scale('log_roc', log_roc[:,:,log_roc_price_list], None, None, array)
    log_roc[:,:,log_roc_volume_list] = load_scale('log_roc_v', log_roc[:,:,log_roc_volume_list], None, None, array)

    print('moving average')
    ma = ma_method(basic_data)
    ma_price_list = load_index(ma, 6, [0,1,2,3,4])
    ma_volume_list = load_index(ma, 6, [5])
    ma[:,:,ma_price_list] = load_scale('ma', ma[:,:,ma_price_list], None, None, array)
    ma[:,:,ma_volume_list] = load_scale('ma_v', ma[:,:,ma_volume_list], None, None, array)

    print('macd')
    macd = macd_set_params(basic_data)
    dif_dem_list = load_index(macd, 3, [0,1])
    osc_list = load_index(macd, 3, [2])
    macd[:,:,dif_dem_list] = load_scale('macd_dif_dem', macd[:,:,dif_dem_list], None, None, array)
    macd[:,:,osc_list] = load_scale('macd_osc', macd[:,:,osc_list], None, None, array)

    print('Relative Strength Index (RSI)')
    rsi = load_rsi_func(basic_data)
    rsi = load_scale('rsi', rsi, 0, 100, array)

    print('Stochastic RSI')
    stoch_rsi = load_stoch_rsi_func(basic_data)
    stoch_rsi = load_scale('stoch_rsi', stoch_rsi, 0, 1, array)

    print('KDJ, also known as the stochastic indicator')
    kdj = kdj_set_params(basic_data)
    kd_list = load_index(kdj, 3, [0,1])
    j_list = load_index(kdj, 3, [2])
    kdj[:,:,kd_list] = load_scale('kdj_kd', kdj[:,:,kd_list], 0, 100, array)
    kdj[:,:,j_list] = load_scale('kdj_j', kdj[:,:,j_list], -200, 300, array)

    print('money flow index')
    mfi = load_indicator_periods(basic_data, load_mfi_func, None, 'period')
    mfi = load_scale('mfi', mfi, 0, 100, array)

    print('Relative Vigor Index')
    rvi = load_rvi_func(basic_data)
    rvi = load_scale('rvi', rvi, -1, 1, array)

    # Bollinger Bands
    print('Bollinger Bands')
    boll = load_boll_func(basic_data)
    boll_up_down_list = load_index(boll, 20, [0,1,2,3,4,5,6,7,8,9])
    boll_b_list = load_index(boll, 20, [10,11,12,13,14])
    boll_brand_list = load_index(boll, 20, [15,16,17,18,19])
    boll[:,:,boll_up_down_list] = load_scale('boll_up_down', boll[:,:,boll_up_down_list], None, None, array)
    boll[:,:,boll_b_list] = load_scale('boll_b', boll[:,:,boll_b_list], 0, 1, array)
    boll[:,:,boll_brand_list] = load_scale('boll_brand', boll[:,:,boll_brand_list], None, None, array)

    # standard deviation
    vola = load_vola(basic_data)
    vola_price_list = load_index(vola, 6, [0,1,2,3,4])
    vola_vol_list = load_index(vola, 6, [5])
    vola[:,:,vola_price_list] = load_scale('vola_price', vola[:,:,vola_price_list], 0, None, array)
    vola[:,:,vola_vol_list] = load_scale('vola_vol', vola[:,:,vola_vol_list], 0, None, array)

    # on balance volume
    obv = load_indicator_periods(basic_data, load_on_balance_volume, None, 'period')
    obv = load_scale('obv', obv, None, None, array)

    # average true range, log data
    atr = load_log_average_true_range(basic_data)
    atr = load_scale('atr', atr, 0, None, array)

    cmo = load_indicator_periods(basic_data, load_cmo, None, 'period')
    cmo = load_scale('cmo', cmo, -100, 100, array)

    cmf = load_indicator_periods(basic_data, load_cmf, None, 'period')
    cmf = load_scale('cmf', cmf, -1, 1, array)

    #relative volume, log data
    rvol = load_indicator_periods(basic_data, load_relative_volume, None, 'period')
    rvol = load_scale('rvol', rvol, 0, None, array)

    indicators = np.concatenate((log_roc, ma, macd, rsi, stoch_rsi, kdj, mfi,
                             rvi, boll, vola, obv, atr, cmo, cmf, rvol), axis=2)

    save_array(array)

    return price_log, rel_price, indicators

def save_array(array):

    with open('output.txt', 'w') as f:
        for item in array:
            f.write(f"{item}\n")


def load_index(x, value, index_array):

    return [i + j for i in range(0, np.shape(x)[2], value) for j in index_array]

def load_scale(name, x, min_v, max_v, array):

    if min_v is None and max_v is None:
        min_v, max_v = load_log_range(x)

    if min_v == 0 and max_v is None:
        max_v = round_up(np.nanmax(x))

    x = (x - min_v) / (max_v - min_v)
    array.append([name, min_v, max_v])

    return x

def round_up(x, decimals=3):

    factor = 10 ** decimals
    return math.ceil(x * factor) / factor

def load_log_range(x):

    min_val, max_val = np.nanmin(x), np.nanmax(x)
    max_v = round_up(max( abs(min_val), abs(max_val) ))
    min_v = -max_v
    return min_v, max_v

def compute_relative(x):

    # relative log price position
    # adj, close, high, low, open, volume = swap_data(data)

    adj, close, high, low, open = [x[:, :, i:i + 1] for i in range(5)]

    rel_adj = computes_relative_price(adj, close, high, low, open )
    rel_close = computes_relative_price(close, adj, high, low, open)
    rel_high = computes_relative_price(high, adj, close, low, open)
    rel_low = computes_relative_price(low, adj, close, high, open)
    rel_open = computes_relative_price(open, low, adj, close, high)

    return np.concatenate((rel_adj, rel_close, rel_high, rel_low, rel_open), axis=2)

def computes_relative_price(data, *other):
    # relative log price position
    # adj, close, high, low, open, volume = swap_data(data)

    v = np.log(data / other[0])
    v2 = np.log(data / other[1])
    v3 = np.log(data / other[2])
    v4 = np.log(data / other[3])

    return np.concatenate((v, v2, v3, v4), axis=2)

def load_relative_volume(x, period):

    # Relative Volume (RVOL)
    # adj, close, high, low, open, volume = swap_data(data)
    x = np.log(x)

    vol = x[:,:,5:6]

    vol_slide = sliding_window_view(vol, window_shape=period, axis=1).transpose(0, 1, 3, 2)
    vol_mean = nan_pad(np.apply_along_axis(np.mean, axis=2, arr= vol_slide), period - 1)

    return vol / vol_mean

def load_stoch_rsi_func(basic_data):

    stoch_rsi = load_indicator_periods(basic_data, load_stoch_rsi, 'sma', 'period2')
    stoch_rsi2 = load_indicator_periods(basic_data, load_stoch_rsi, 'ema', 'period2')

    return np.concatenate((stoch_rsi, stoch_rsi2), axis=2)

def load_stoch_rsi(x, period, avg_method):

    # print('stoch_rsi')

    rsi = rsi_func(x, period, avg_method)

    rsi_slide = sliding_window_view(rsi, window_shape=period, axis=1).transpose(0, 1, 3, 2)
    rsi_min = nan_pad(np.apply_along_axis(np.min, axis=2, arr= rsi_slide), period -1)
    rsi_max = nan_pad(np.apply_along_axis(np.max, axis=2, arr= rsi_slide), period -1)

    denominator = rsi_max - rsi_min

    with np.errstate(invalid='ignore', divide='ignore'):
        stoch_rsi = np.where( denominator == 0, 50,
            (rsi - rsi_min) / denominator
        )

    return stoch_rsi

def load_cmf(x, period):

    # Chaikin Money Flow
    # adj, close, high, low, open, volume = swap_data(data)
    # print('Chaikin Money Flow')

    # Money Flow Multiplier
    # mfm = ( ( x[:,:, 1:2] - x[:, :, 3:4] ) - (x[:, :, 2:3] - x[:, :, 1:2]) ) / (x[:, :, 2:3] - x[:, :, 3:4])

    numerator = (x[:, :, 1:2] - x[:, :, 3:4]) - (x[:, :, 2:3] - x[:, :, 1:2])
    denominator = x[:, :, 2:3] - x[:, :, 3:4]

    # Use np.divide to perform safe division
    mfm = np.divide(numerator, denominator, out= np.full_like(denominator, np.nan), where=(denominator != 0) & (~np.isnan(denominator)))

    #money flow volume
    volume = x[:,:,5:6]
    mfv = mfm * volume

    mfv = sliding_window_view(mfv, window_shape=period, axis=1).transpose(0, 1, 3, 2)
    mfv = np.apply_along_axis(np.sum, axis=2, arr= mfv)

    volume_slide = sliding_window_view(volume, window_shape=period, axis=1).transpose(0, 1, 3, 2)
    volume_value = np.apply_along_axis(np.sum, axis=2, arr= volume_slide)

    cmf = mfv / volume_value

    return nan_pad(cmf, period - 1)

def load_cmo(x, period):

    # adj, close, high, low, open, volume = swap_data(data)
    # Chande Momentum Oscillator
    # print('Chande Momentum Oscillator')

    price_diff = x[:,1:,0:5] - x[:,:-1,0:5]
    price_diff = nan_pad(price_diff, 1)

    gains = np.where(price_diff > 0, price_diff, np.where(np.isnan(price_diff), np.nan, 0))
    loss = np.where(price_diff < 0, -price_diff, np.where(np.isnan(price_diff), np.nan, 0))

    gains = sliding_window_view(gains, window_shape=period, axis=1).transpose(0, 1, 3, 2)
    gains = np.apply_along_axis(np.sum, axis=2, arr= gains)

    loss = sliding_window_view(loss, window_shape=period, axis=1).transpose(0, 1, 3, 2)
    loss = np.apply_along_axis(np.sum, axis=2, arr= loss)

    value = (gains - loss) / (gains + loss) * 100

    return nan_pad(value, period - 1 )

def load_log_average_true_range(x):

    # adj, close, high, low, open, volume = swap_data(data)
    # log average true range

    print('average true range')
    x = np.log(x)
    prev_close = nan_pad(x[:, :-1, 1:2], 1)
    atr_value = np.maximum(x[:,:,2:3], prev_close) - np.minimum(x[:,:,3:4], prev_close)
    atr_sma = load_indicator_periods(atr_value, sma_func, 'standard', 'period')
    atr_ema = load_indicator_periods(atr_value, ema_func, 'standard', 'period')

    return np.concatenate((atr_value, atr_sma, atr_ema), axis=2)

def load_rvi_func(x):

    # relative vigor index
    # adj, close, high, low, open, volume = swap_data(data)
    print('average method for relative vigor index')
    # rvi = ( x[:, :, 1:2] - x[:, :, 4:5] ) / ( x[:, :, 2:3] - x[:, :, 3:4] )

    denominator = x[:, :, 2:3] - x[:, :, 3:4]
    rvi = np.divide(x[:, :, 1:2] - x[:, :, 4:5], denominator,
                    out=np.full_like(denominator, np.nan),
                    where=denominator != 0)

    rvi_sma = load_indicator_periods(rvi, sma_func, 'standard', 'period')
    rvi_ema = load_indicator_periods(rvi, ema_func, 'standard', 'period')

    return np.concatenate((rvi, rvi_sma, rvi_ema), axis=2)

def load_on_balance_volume(x, period):

    #on balance volume
    # adj, close, high, low, open, volume = swap_data(data)
    close = x[:, :, 0:1]
    volume = np.log( x[:, 1:, 5:6])

    close = close[:,1:,:] - close[:,:-1,:]
    pos_vol = np.where(close > 0, volume, 0)
    neg_vol = np.where(close < 0, volume, 0)

    pos_vol = sliding_window_view(pos_vol, window_shape=period, axis=1).transpose(0, 1, 3, 2)
    pos_vol = np.apply_along_axis(np.sum, axis=2, arr= pos_vol)

    neg_vol = sliding_window_view(neg_vol, window_shape=period, axis=1).transpose(0, 1, 3, 2)
    neg_vol = np.apply_along_axis(np.sum, axis=2, arr= neg_vol)
    obv = pos_vol - neg_vol

    # as price diff, no need for period - 1
    return nan_pad(obv, period)

def load_boll_func(basic_data):

    boll = load_indicator_periods(basic_data, boll_func, 'sma', 'period')
    boll2 = load_indicator_periods(basic_data, boll_func, 'ema', 'period')
    return np.concatenate((boll, boll2), axis=2)

def boll_func(x, period, ma):
    # price volatility
    x = x[:, :, 0:5]

    # Bollinger Bands
    if ma == 'sma':
        mid_band, vola = sma_func(x, period, 'standard'), volatility(x, period)
    elif ma == 'ema':
        mid_band, vola = ema_func(x, period, 'standard'), volatility(x, period)

    upper_band = mid_band + 2 * vola
    lower_band = mid_band - 2 * vola
    lower_band = np.where(lower_band <= 0, 1e-30, lower_band)

    value, value2 = np.log(x / upper_band), np.log(lower_band / x)

    value = np.where(np.isnan(x), np.nan, np.log(x / upper_band))
    value2 = np.where(np.isnan(x), np.nan, np.log(lower_band / x))

    b_value = (x - lower_band) / (upper_band - lower_band)
    bandwidth = (upper_band - lower_band) / mid_band

    return np.concatenate((value, value2, b_value, bandwidth), axis=2)

def load_log_roc(x, period):

    # rate of change, log_roc
    log_roc = sliding_window_view(x, window_shape=period, axis=1).transpose(0, 1, 3, 2)
    log_roc = np.apply_along_axis(get_log_roc, axis=2, arr= log_roc)
    return nan_pad(log_roc, period-1)


def get_log_roc(x):

    # return np.log(x[-1] / x[0])

    return math.log(x[-1] / x[0])


def load_vola(x):

    x = np.log( x[:,1:,:] /  x[:,:-1,:] )
    x = nan_pad(x, 1)
    return load_indicator_periods(x[:,:,:], volatility, None, 'period')

def load_mfi_func(x, period):

    #money flow index
    tp = (x[:,:,2:3] + x[:,:,3:4] + x[:,:,1:2] ) / 3
    mf = tp * x[:,:,5:6]

    tp_diff = nan_pad(( tp[:, 1:, :] - tp[:, :-1,:] ), 1)
    mf_shifted = nan_pad(mf[:, 1:, :], 1)

    pos_mf = np.where(tp_diff > 0, mf_shifted, np.where(np.isnan(mf_shifted), np.nan, 0))
    neg_mf = np.where(tp_diff < 0, mf_shifted, np.where(np.isnan(mf_shifted), np.nan, 0))

    pos_mf = sliding_window_view(pos_mf, window_shape=period, axis=1).transpose(0, 1, 3, 2)
    pos_mf = np.apply_along_axis(np.sum, axis=2, arr= pos_mf)

    neg_mf = sliding_window_view(neg_mf, window_shape=period, axis=1).transpose(0, 1, 3, 2)
    neg_mf = np.apply_along_axis(np.sum, axis=2, arr= neg_mf)

    pos_mf = nan_pad(pos_mf, period-1)
    neg_mf = nan_pad(neg_mf, period-1)

    return pos_mf / (pos_mf + neg_mf) * 100

def ma_method(basic_data):

    sma = load_indicator_periods(basic_data, sma_func, 'log_price_ratio', 'period')
    ema = load_indicator_periods(basic_data, ema_func, 'log_price_ratio', 'period')

    sma2 = load_indicator_periods(basic_data, sma_func, 'ratio', 'period')
    ema2 = load_indicator_periods(basic_data, ema_func, 'ratio', 'period')

    return np.concatenate((sma, ema, sma2, ema2), axis=2)


def load_rsi_func(x):

    rsi = load_indicator_periods(x, rsi_func, 'sma', 'period')
    rsi2 = load_indicator_periods(x, rsi_func, 'ema', 'period')
    return np.concatenate((rsi, rsi2), axis=2)

def kdj_set_params(basic_data):

    methods = ['sma', 'ema']
    params = [(14, 3, 3), (5, 3, 3), (20, 5, 5)]

    print('kdj', params, methods)

    kd_all = [
        kdj_indicator(basic_data, k, d, d_slow, method)
        for method in methods
        for k, d, d_slow in params
    ]

    return np.concatenate(kd_all, axis=2)

def macd_set_params(x):

    params = [(12, 26, 9), (5, 13, 9), (5, 35, 5), (6, 40, 4), (8, 17, 9)]
    print('log macd', params)
    macd_list = [macd_func(x, fast, slow, signal) for fast, slow, signal in params]
    return np.concatenate(macd_list, axis=2)

def load_indicator_periods(x, func, average_method_str, period_str):

    v_list = []

    if period_str == 'period':
        periods = [5, 10, 15, 20, 30, 40, 50, 60, 100, 120, 200, 240]
    elif period_str == 'period2':
        periods = [5, 10, 15, 20, 30, 40, 50, 60, 100, 120]
        periods = [5, 120]
    if average_method_str is None:
        print(func.__name__, periods)
        v_list = [func(x, tp) for tp in periods]

    if average_method_str is not None:
            print(func.__name__, periods, average_method_str)
            v_list = [func(x, tp, average_method_str) for tp in periods]

    return np.concatenate(v_list, axis=2)


def volatility(x, period):

    slide = sliding_window_view(x, window_shape=period, axis=1).transpose(0, 1, 3, 2)
    vola = np.apply_along_axis(np.std, axis=2, arr= slide)
    return nan_pad(vola, period - 1)

def nan_pad(x, sub_period):

    nan_pad_area = np.full(( np.shape(x)[0], sub_period, np.shape(x)[2]), np.nan)
    return np.concatenate([nan_pad_area, x], axis=1)

def sma_func(x, period, method):

    if method == 'log_price_ratio':
        x = np.log(x[:, 1:, :]  / x[:, :-1, :] )
        x = nan_pad(x, 1)

    slide = sliding_window_view(x, window_shape=period, axis=1).transpose(0, 1, 3, 2)
    sma = np.apply_along_axis(np.mean, axis=2, arr= slide)
    sma = nan_pad(sma, period - 1)

    if method in ['standard', 'log_price_ratio']:
        return sma
    elif method == 'ratio':
        return np.log(x / sma)

    return None

def ema_func(x, period, method):

    if method == 'log_price_ratio':
        x = np.log(x[:, 1:, :]  / x[:, :-1, :] )
        x = nan_pad(x, 1)

    slide = sliding_window_view(x, window_shape=period, axis=1).transpose(0, 1, 3, 2)
    ema = np.apply_along_axis(exponential_moving_average, axis=2, arr=slide)
    ema = nan_pad(ema, period - 1)

    if method in ['standard', 'log_price_ratio']:
        return ema
    elif method == 'ratio':
        return np.log(x / ema)

    return None

@njit(fastmath=True, cache=True)
def exponential_moving_average(x):

    if np.isnan(x).any():
        return np.nan

    alpha, val = 2 / (len(x) + 1), x[0]

    for i in range(1, len(x)):
        val = alpha * x[i] + (1 - alpha) * val

    # [val := alpha * x[i] + (1 - alpha) * val for i in range(1, len(x))]

    return val


    # alpha = 2 / (len(x) + 1)
    # result = np.empty_like(x)
    # result[0] = x[0]
    #
    # for i in range(1, len(x)):
    #     result[i] = alpha * x[i] + (1 - alpha) * result[i - 1]
    #
    # return result[-1]

def macd_func(x, short_period, long_period, signal_period):

    # moving_average_convergence_divergence standard setting
    # 12 periods, short period, fast period
    # 26 periods, long_period, slow period
    # dif = fast ema - slow ema
    # signal = 9, ema the dif => macd

    # log macd
    x = np.log(x)

    if short_period >= long_period:
        warnings.warn("macd, short_period should not >= long_period", UserWarning)
        sys.exit("program end")

    # print('load macd', short_period, long_period, signal_period)

    fast_slide = sliding_window_view(x, window_shape=short_period, axis=1).transpose(0, 1, 3, 2)
    long_ema = np.apply_along_axis(exponential_moving_average, axis=2, arr= fast_slide)

    slow_slide = sliding_window_view(x, window_shape=long_period, axis=1).transpose(0, 1, 3, 2)
    short_ema = np.apply_along_axis(exponential_moving_average, axis=2, arr= slow_slide)

    min_len = min(short_ema.shape[1], long_ema.shape[1])
    dif = short_ema[:, -min_len:, :] - long_ema[:, -min_len:, :]

    signal_slide = sliding_window_view(dif, window_shape=signal_period, axis=1).transpose(0, 1, 3, 2)
    dem = np.apply_along_axis(exponential_moving_average, axis=2, arr= signal_slide)

    dif = nan_pad(dif, long_period - 1)
    dem = nan_pad(dem, long_period - 1 + signal_period - 1 )
    osc = dif - dem

    return np.concatenate((dif, dem, osc), axis=2)

import pandas as pd

def rsi_func(x, period, average_method_str):

    x = x[:, 1:, :] - x[:, :-1, :]
    average_method = average_method_func(average_method_str)

    gains = np.where(np.isnan(x), np.nan, np.where(x > 0, x, 0))
    loss = np.where(np.isnan(x), np.nan, np.where(x < 0, -x, 0))

    gains = sliding_window_view(gains, window_shape=period, axis=1).transpose(0, 1, 3, 2)
    loss = sliding_window_view(loss, window_shape=period, axis=1).transpose(0, 1, 3, 2)

    up_ma = np.apply_along_axis(average_method, axis=2, arr= gains)
    down_ma = np.apply_along_axis(average_method, axis=2, arr= loss)

    with np.errstate(divide='ignore', invalid='ignore'):
        rsi = np.where(
            (up_ma == 0) & (down_ma == 0), 50,  # 完全横盘，设为中性值 50
            np.where(down_ma == 0, 100,  # 没有下跌，强势上涨
                     np.where(up_ma == 0, 0,  # 没有上涨，弱势下跌
                              up_ma / (up_ma + down_ma) * 100))  # 正常计算
        )
    return nan_pad(rsi, period - 1 + 1)

def average_method_func(average_method_str):

    if average_method_str == 'ema':
        return exponential_moving_average

    if average_method_str == 'sma':
        return np.mean

    return None

def kdj_indicator(x, period, period2, period3, average_method_str):

    # adj, close, high, low, open, volume = swap_data(data)

    # print('kd', period, period2, period3, average_method_str)

    adj = sliding_window_view( x[:,:,1:2], window_shape=period, axis=1).transpose(0, 1, 3, 2)
    adj = np.apply_along_axis(get_value, axis=2, arr = adj)

    high = sliding_window_view( x[:,:,2:3], window_shape=period, axis=1).transpose(0, 1, 3, 2)
    high = np.apply_along_axis(get_max, axis=2, arr=high)

    low = sliding_window_view(x[:,:,3:4], window_shape=period, axis=1).transpose(0, 1, 3, 2)
    low = np.apply_along_axis(get_min, axis=2, arr= low)

    k_value = (adj - low) / (high - low) * 100
    k_value = nan_pad(k_value, period -1)

    average_method = average_method_func(average_method_str)

    d_value_window = sliding_window_view(k_value, window_shape=period2, axis=1).transpose(0, 1, 3, 2)
    d_value = np.apply_along_axis(average_method, axis=2, arr= d_value_window)
    d_value = nan_pad(d_value, period2 - 1)

    d_value_slow = sliding_window_view(d_value, window_shape=period3, axis=1).transpose(0, 1, 3, 2)
    d_value_slow = np.apply_along_axis(average_method, axis=2, arr= d_value_slow)
    d_value_slow = nan_pad(d_value_slow, period3 - 1)

    j_value = 3 * k_value - 2 * d_value
    j_value2 = 3 * d_value - 2 * d_value_slow

    return np.concatenate((k_value, d_value, d_value_slow, j_value, j_value2), axis=2)

def get_value(x):

    if np.isnan(x).any():
        return np.nan

    return x[-1]

def get_max(x):

    if np.isnan(x).any():
        return np.nan

    return np.max(x)

def get_min(x):

    if np.isnan(x).any():
        return np.nan

    return np.min(x)

# import numpy as np
# import matplotlib.pyplot as plt
#
# # 模擬 10 天的絕對價格與成交量資料
# high      = np.array([101, 103, 104, 105, 107, 106, 89, 109, 89, 113])
# low       = np.array([99, 100, 101, 102, 103, 102, 86, 105, 86, 109])
# close     = np.array([100, 102, 103, 104, 106, 105, 88, 108, 88, 112])
# volume    = np.array([1500, 1600, 1700, 1650, 1750, 1800, 1900, 1600, 2000, 2050])
#
# # ============== 傳統 MFI 計算 ====================
# typical_price = (high + low + close) / 3
# raw_money_flow = typical_price * volume
#
# tp_diff = typical_price[1:] - typical_price[:-1]
# positive_flow = np.where(tp_diff > 0, raw_money_flow[1:], 0)
# negative_flow = np.where(tp_diff < 0, raw_money_flow[1:], 0)
#
# money_flow_ratio = np.sum(positive_flow) / (np.sum(negative_flow) + 1e-6)
# mfi = 100 - 100 / (1 + money_flow_ratio)
#
# # ============== Log-MFI 計算 =====================
# log_high   = np.log(high)
# log_low    = np.log(low)
# log_close  = np.log(close)
# log_volume = np.log(volume)
#
# log_tp = (log_high + log_low + log_close) / 3
# log_tp_change = log_tp[1:] - log_tp[:-1]
# # log_volume = log_volume[1:]
# log_volume = log_volume[1:] - log_volume[:-1]
#
# log_volume = np.abs(log_volume)
#
# log_pos_flow = np.where(log_tp_change > 0,  log_tp_change, 0)
# log_neg_flow = np.where(log_tp_change < 0,  -log_tp_change, 0)
#
# log_pos_flow = log_pos_flow * log_volume
# log_neg_flow = log_neg_flow * log_volume
# log_money_ratio = np.sum(log_pos_flow) / (np.sum(log_neg_flow) + 1e-6)
# print(log_tp_change)
# print(log_volume)
# log_mfi = 100 - 100 / (1 + log_money_ratio)
#
# # ============== 結果比較 =====================
# print(f"傳統 MFI 指標：{mfi:.2f}")
# print(f"對數 Log-MFI 指標：{log_mfi:.2f}")
#
# # ============== 圖表呈現 =====================
# plt.figure(figsize=(10, 5))
# plt.plot(range(1, 10), typical_price[1:], label='典型價格', color='gray', linestyle='--')
# plt.axhline(y=typical_price.mean(), color='lightgray', linestyle='dotted')
#
# plt.bar(0, mfi, width=0.4, label='傳統 MFI', color='blue')
# plt.bar(1, log_mfi, width=0.4, label='對數 Log-MFI', color='green')
#
# plt.xticks([0, 1], ['MFI', 'Log-MFI'])
# plt.title("傳統 MFI vs 對數 MFI")
# plt.ylabel("指標值 (0–100範圍)")
# plt.legend()
# plt.grid(True)
# plt.show()
