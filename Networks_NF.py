import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool
from torch.utils.tensorboard import SummaryWriter
import numpy as np

import pyro
import pyro.distributions as dist
import pyro.distributions.transforms as T
from Setup import *

import os
os.environ["CUDA_DEVICE_ORDER"] ="PCI_BUS_ID"  

import sys


gpu_index = 0
    
device = torch.device(f"cuda:{gpu_index}" if torch.cuda.is_available() else "cpu")
print(device)
writer = SummaryWriter(log_dir="runs/"+study_name)


def create_condDist(targe_dimension, context_dimension, count_bins, hidden_dims, device):
    
    conditional_transforms = []
  
    dist_base2 = dist.Normal(torch.zeros(targe_dimension, device = device), torch.ones(targe_dimension, device = device))

  
    conditional_transforms.append(T.conditional_spline(targe_dimension, context_dim=context_dimension, bound=5, count_bins=count_bins, hidden_dims=hidden_dims))
 
    dist_x2_given_x1 = dist.ConditionalTransformedDistribution(dist_base2, conditional_transforms)

    return dist_x2_given_x1, conditional_transforms

class DeepSets_Block(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, global_dim = 0):
        super(DeepSets_Block, self).__init__()
        
        self.global_dim = global_dim
        
        input_dim += global_dim
        
        self.phi = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )
        
        self.rho = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            # nn.Dropout(0.5),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, batch , x, updated_x, u):
        if self.global_dim != 0:
            x = torch.cat([x,u[batch]], dim=1)
        updated_node = self.phi(x)
        mean_pooling = global_mean_pool(updated_node, batch)
        
        out = self.rho(mean_pooling)
        return out, updated_node
    
class DeepSets(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_blocks, global_dim = 0):
        super(DeepSets, self).__init__()
        self.blocks = nn.ModuleList([
            DeepSets_Block(input_dim, hidden_dim, output_dim if i == (num_blocks - 1) else 8, global_dim if i == 0 else 8)
            for i in range(num_blocks)
        ])
    
    def forward(self, data):
        x = data.x
        
        updated_node = x

        out = data.u[:,0].reshape(-1,1)
        for block in self.blocks:
            out, updated_node = block(data.batch, x, updated_node, out)
        return out
    
def calc_loss(data, k, b, out, criterion, moment=False):
    target = torch.log10(data.y)
    
    if moment:
        predict = (torch.log10(data.v_dis) - b)/k + out[:,0].reshape(-1,1)
        error = out[:,1]
        error = error[:, None]

        # Predict the std
        loss_mean = torch.mean(torch.sum((predict - target)**2., axis=1), axis=0)
        loss_std = torch.mean(torch.sum(((target - predict)**2 - error)**2., axis=1) , axis=0)
        loss = torch.log10(loss_mean) + torch.log10(loss_std)
    
    else:
        predict = (torch.log10(data.v_dis) - b)/k + out
        
        
        # MSE Loss
        
        loss = torch.nn.MSELoss()(predict, target)
    
    return loss

def train(dist_x2_given_x1,model, k, b, train_Loader, valid_Loader ,optimizer, criterion, epoch, include_global=False, moment=False):
    model.train()
    model.include_global = include_global
    total_loss = 0
    total_valid_loss = 0
    model.to(device)
    
    for data in train_Loader:
        
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data)
        
        target = torch.log10(data.y) - (torch.log10(data.v_dis) - b)/k
        
        
        ln_p_x2_given_x1 = dist_x2_given_x1.condition(out).log_prob(target)
        loss = -(ln_p_x2_given_x1).mean()

        # loss = calc_loss(data, k, b, out,criterion, moment)
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    
    model.eval()
    with torch.no_grad():
        for data in valid_Loader:
            data = data.to(device)
            out = model(data)
            
            target = torch.log10(data.y) - (torch.log10(data.v_dis) - b)/k
            
            
            ln_p_x2_given_x1 = dist_x2_given_x1.condition(out).log_prob(target)
            loss = -(ln_p_x2_given_x1).mean()
           
            # loss = calc_loss(data, k, b, out, criterion ,moment)
            
            total_valid_loss += loss.item() * data.num_graphs
    
    writer.add_scalars("Loss", {"train": total_loss/len(train_Loader.dataset), "valid": total_valid_loss/len(valid_Loader.dataset)}, epoch)
    
    return total_loss / len(train_Loader.dataset), total_valid_loss / len(valid_Loader.dataset)

def evaluate(dist_x2_given_x1 ,model, k, b, loader, include_global=False, moment=False):
    targets = []
    predicts = np.array([])
    originals = []
    v_dises = []
    
    richness = []
    concentration = []
    
    model.eval()
    model.include_global = include_global
    total_loss = 0
    
    model.to(device)
    # dist_x2_given_x1.to(device)
    
    flowSamples = np.array([])
    with torch.no_grad():
        for data in loader:
            
            # print progress
            if len(targets) % 100 == 0:
                print("Progress: ", len(targets), " / ", len(loader.dataset), flush=True)
            
            data = data.to(device)
            out = model(data)
            
            target = torch.log10(data.y) - (torch.log10(data.v_dis) - b)/k
            
            ln_p_x2_given_x1 = dist_x2_given_x1.condition(out).log_prob(target)
            loss = -(ln_p_x2_given_x1).mean()
            
            flowSample = dist_x2_given_x1.condition(out).sample(torch.Size([1000,out.shape[0]]))
            
            
            
            flowMean = torch.mean(flowSample, dim=0)
            flowSTD = torch.std(flowSample, dim=0)
            
            error = flowSTD
            
            predict = (torch.log10(data.v_dis) - b)/k + flowMean
            
            predict = torch.hstack((predict, error))
           
            
            original = (torch.log10(data.v_dis) - b)/k 
            
            flowSample = flowSample.squeeze().T + original
            
            target = torch.log10(data.y)
            
            v_dis = torch.log10(data.v_dis)
            
            if moment:
                error = out[:,1]
                error = error[:, None]
                predict = torch.hstack((predict, error))
            
            targets.extend(target.cpu().numpy())
            if predicts.size == 0:
                predicts = predict.cpu().numpy()
            else:
                predicts = np.vstack((predicts, predict.cpu().numpy()))
            originals.extend(original.cpu().numpy())
            v_dises.extend(v_dis.cpu().numpy())

            if flowSamples.size == 0:
                flowSamples = flowSample.cpu().numpy()
            else:
                flowSamples = np.vstack((flowSamples, flowSample.cpu().numpy()))
            
            richness.extend(data.richness.cpu().numpy())
            concentration.extend(data.u[:,1].cpu().numpy())
            
            total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset), targets, predicts, originals, v_dises, flowSamples, richness, concentration
