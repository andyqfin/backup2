import random
import warnings

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import math
import subprocess

import torch.jit as jit
from sympy import sequence

from torchinfo import summary
from torch.utils.data import random_split, IterableDataset
from torch import Tensor
from torch.nn import Parameter

from torch.utils.data import DataLoader, TensorDataset, Sampler

from tqdm.auto import tqdm

from model_general import check_cuda, general_setting_train, compute_loss, learning_param, \
    save_checkpoint, load_dataset_only, create_random_split_loaders

import torch
from torch.utils.data import Dataset

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset
import torch.distributed as dist

import argparse

import torch.distributed as dist

import gc
import io

from data import read_memmap_numpy_file
import torch.multiprocessing as mp
import re

class ReLULSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout=0.0):
        super(ReLULSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout)

        self.w_ih = nn.ModuleList()
        self.w_hh = nn.ModuleList()

        for i in range(num_layers):
            input_dim = input_size if i == 0 else hidden_size
            self.w_ih.append(nn.Linear(input_dim, 4 * hidden_size))
            self.w_hh.append(nn.Linear(hidden_size, 4 * hidden_size))

    def forward(self, input, hidden=None):

        batch_size, seq_len, _ = input.size()

        if hidden is None:
            h = [torch.zeros(batch_size, self.hidden_size, device=input.device) for _ in range(self.num_layers)]
            c = [torch.zeros(batch_size, self.hidden_size, device=input.device) for _ in range(self.num_layers)]
        else:
            h, c = list(hidden[0]), list(hidden[1])

        outputs = []

        for t in range(seq_len):
            x = input[:, t, :]
            hy, cy = [], []
            for i in range(self.num_layers):
                gates = self.w_ih[i](x) + self.w_hh[i](h[i])
                i_gate, f_gate, c_gate, o_gate = gates.chunk(4, dim=1)

                i_gate = torch.sigmoid(i_gate)
                f_gate = torch.sigmoid(f_gate)
                c_gate = F.relu(c_gate)
                o_gate = torch.sigmoid(o_gate)

                c_new = f_gate * c[i] + i_gate * c_gate
                h_new = o_gate * torch.tanh(c_new)

                x = self.dropout(h_new)

                hy.append(h_new)
                cy.append(c_new)

            h, c = hy, cy
            outputs.append(h[-1].unsqueeze(1))  # 只保留最后一层输出

        output = torch.cat(outputs, dim=1)  # [batch, seq_len, hidden_size]
        h_n = torch.stack(h)  # [num_layers, batch, hidden_size]
        c_n = torch.stack(c)  # [num_layers, batch, hidden_size]

        return output, (h_n, c_n)

class TimeSeriesDataset(Dataset):
    def __init__(self, data):

        self.x = data[:, :-1, :]  # [N, T-1, D]
        self.y = data[:, -1:, 0:6]   # [N, D]

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

class TimeSeriesIterableDataset(IterableDataset):
    def __init__(self, data):
        self.data = data
        self.length = data.shape[0]  # store sample count

        self.nums_time = data.shape[1] - 1
        self.nums_dim = data.shape[2]

    def __iter__(self):
        for i in range(self.data.shape[0]):
            x = self.data[i, :-1, :]      # [T-1, D]
            y = self.data[i, -1:, 0:6]    # [1, D]
            yield x, y

class Forecast_model_lstm(nn.Module):
    def __init__(self, input_dim, units, layers, dropout, act):
        super(Forecast_model_lstm, self).__init__()

        self.input = nn.LSTM(input_dim, units, num_layers=layers, batch_first=True)

        if act == 'relu':
            self.hidden = ReLULSTM(units, units, num_layers=layers, dropout=dropout)

        self.linear = nn.Linear(units, 6)

    def forward(self, x):

        x, _ = self.input(x)  # 先通过标准 LSTM 输入层
        x = x[:, -1, :].unsqueeze(1)
        x = self.linear(x)
        return x

def load_lstm_forecast(model, model_file, data):

    return 0


# def data_split_id2(tensor):
#
#     stock_name = "stock_2013_2022"
#     meta, _ = read_memmap_numpy_file(stock_name, 'fil')
#     for i, x in enumerate(meta):
#         print(i)
#         torch.save(torch.from_numpy(x.copy()), f"data_id/id-{i}.pt")
#
#     print('split id completed')




class TensorFileDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir="data_id"):
        self.data_dir = data_dir

        self.files = sorted(
            [f for f in os.listdir(data_dir) if f.endswith(".pt")],
            key=lambda x: int(re.search(r'\d+', x).group())
        )

        data = torch.load(os.path.join(self.data_dir, self.files[0])).to('cuda')

        self.device = check_cuda()
        self.d_shape = data.shape

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = os.path.join(self.data_dir, self.files[idx])
        data = torch.load(path).to(self.device)
        x = data[:-1, :]
        y = data[-1:, 0:6]
        return x, y


class TimeSeriesDataset(Dataset):
    def __init__(self, data):

        self.x = data[:, :-1, :]  # [N, T-1, D]
        self.y = data[:, -1:, 0:6]   # [N, D]

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


from concurrent.futures import ThreadPoolExecutor
import torch


def data_split_id2(tensor):
    stock_name = "stock_2013_2022"
    meta, _ = read_memmap_numpy_file(stock_name, 'fil')

    def save_and_print(i, x):
        torch.save(torch.from_numpy(x.copy()), f"data_id/id-{i}.pt")

    with ThreadPoolExecutor() as executor:
        for i, x in enumerate(meta):
            executor.submit(save_and_print, i, x)

    print('split id completed')

def run_lstm_forecast_model(setting, stock_name, units, layers, act):

    samples, timesteps, input_dim = np.load(stock_name  + '_' + 'fil' + '.npy')
    model_name = f'Forecast_model_lstm_{timesteps}_{units}_{layers}_{act}'

    model = Forecast_model_lstm(input_dim, units, layers, 0, act)

    if setting == 'train':
        print('start model training')

        # tensor = torch.load(stock_name + '_tensor.pt', mmap=True)
        # c_epoch_loss = train_lstm_forecast(tensor, model, model_name)

        # data_split_id2(tensor)

        tensor = TensorFileDataset(data_dir="data_id")
        c_epoch_loss = train_lstm_forecast_split_dataset(tensor, model, model_name)
        # batch_size = 32
        # tensor = TimeSeriesIterableDataset(torch.load(stock_name + '_tensor.pt', mmap=True))

        # c_epoch_loss = train_lstm_forecast2(tensor, model, model_name)
        return c_epoch_loss
    if setting == 'load':
        tensor = torch.load(stock_name + '_tensor.pt', mmap=True)
        latent = load_lstm_forecast(model, model_name, tensor)
        return latent
    if setting == 'restore':
        a = 0

    return 0

def train_lstm_forecast(tensor, model, model_file):

    device = check_cuda()
    model = model.to(device)
    batch_size, lr, max_epoch, patience, criterion, best_loss, loss_save, p_count = general_setting_train(tensor, model, split=False)
    current_lr, optimizer, scheduler = learning_param(model, lr)

    c_epoch_loss, save_loss = 0, np.empty((2,0) )

    dataset = TimeSeriesDataset(tensor)
    cur_avg_loss = math.inf
    counter = 0

    for epoch in range(max_epoch):

        train_dataloader, valid_dataloader = create_random_split_loaders(dataset, batch_size)
        loop = tqdm(enumerate(train_dataloader), total=len(train_dataloader), leave=True)
        model.train()
        last_index = len(loop) - 1

        counter = 0
        cur_avg_loss = 0

        for index, (inputs, targets) in loop:

            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()

            counter = counter + 1
            cur_avg_loss = cur_avg_loss + (loss.item() - cur_avg_loss) / counter

            loop.set_description( f'Epoch[{epoch}]' )
            loop.set_postfix(loss=loss.item())

            if index == last_index:

                # t_epoch_loss = compute_loss(model, train_dataloader, criterion)
                c_epoch_loss = compute_loss(model, valid_dataloader, criterion)

                best_loss, saved, p_count = save_checkpoint(loss_save, model, scheduler, model_file, save_loss, cur_avg_loss, c_epoch_loss, best_loss, p_count)

                current_lr = scheduler.get_last_lr()[0]
                scheduler.step(c_epoch_loss)
                bad = scheduler.state_dict()['num_bad_epochs']

                loop.set_postfix(loss=c_epoch_loss)
                loop.set_description(f'Epoch[{epoch}] LR: {current_lr:.1e} bad:{bad} train loss: {cur_avg_loss:.6e} valid loss: {c_epoch_loss:.6e} saved: {saved} patience: {p_count} ')

            optimizer.step()

            del inputs, targets, outputs, loss

        if p_count > patience:
            print(f"Stopping early at epoch {epoch}")
            break

    print("Training complete.")

    return c_epoch_loss

def random_split_dataset(model, full_dataset, ratio):

    model.train()
    train_size = int(ratio * len(full_dataset))
    valid_size = len(full_dataset) - train_size
    train_data, valid_data = random_split(full_dataset, [train_size, valid_size])
    last_index, counter, avg_loss = len(train_data) - 1, 0, 0
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    valid_loader = DataLoader(valid_data, batch_size=32, shuffle=False)

    return train_loader, valid_loader, last_index, counter, avg_loss

def train_lstm_forecast_split_dataset(tensor, model, model_file):

    mp.set_start_method('spawn', force=True)

    device = check_cuda()
    model = model.to(device)
    batch_size, lr, max_epoch, patience, criterion, best_loss, loss_save, p_count = general_setting_train(tensor, model, split=True)
    current_lr, optimizer, scheduler = learning_param(model, lr)

    c_epoch_loss, save_loss = 0, np.empty((2,0) )
    cur_avg_loss = math.inf
    counter = 0


    for epoch in range(max_epoch):

        train_loader, valid_loader, last_index, counter, cur_avg_loss = random_split_dataset(model, tensor, 0.8)
        loop =  tqdm(enumerate(train_loader), total=len(train_loader), leave=True)

        for index, (inputs, targets) in loop:

            if index != last_index:
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()

                counter = counter + 1
                cur_avg_loss = cur_avg_loss + (loss.item() - cur_avg_loss) / counter

                loop.set_description( f'Epoch[{epoch}] {index}' )
                loop.set_postfix(loss=loss.item())

                print('train okay')
                c_epoch_loss = compute_loss(model, valid_loader, criterion)
                print('valid okay')

            if index == last_index:
                c_epoch_loss = compute_loss(model, (inputs, targets), criterion)

                best_loss, saved, p_count = save_checkpoint(loss_save, model, scheduler, model_file, save_loss, cur_avg_loss, c_epoch_loss, best_loss, p_count)

                current_lr = scheduler.get_last_lr()[0]
                scheduler.step(c_epoch_loss)
                bad = scheduler.state_dict()['num_bad_epochs']

                loop.set_postfix(loss=c_epoch_loss)
                loop.set_description(f'Epoch[{epoch}] LR: {current_lr:.1e} bad:{bad} train loss: {cur_avg_loss:.6e} valid loss: {c_epoch_loss:.6e} saved: {saved} patience: {p_count} ')

            optimizer.step()

            # del inputs, targets, outputs, loss

        torch.cuda.empty_cache()

        if p_count > patience:
            print(f"Stopping early at epoch {epoch}")
            break

    print("Training complete.")

    return c_epoch_loss
